"""Data-parallel training: one run (variant x seed) uses every GPU at once.

Launched by train.py with one process per GPU (rank). Per optimisation step each rank gets
batch_size / world_size images, gradients are averaged across ranks (DDP), and BatchNorm is
converted to SyncBatchNorm so its statistics are computed over the full global batch. This
uses the same nominal global batch size, but does not guarantee numeric
equivalence to a different training framework or optimizer implementation.

Validation, checkpointing, early stopping and the final test evaluation run on rank 0 on the
full sets; the stop decision is broadcast so all ranks leave the epoch loop together.
Checkpoints hold the plain (unwrapped) state_dict, so build_model(variant).load_state_dict()
works as before (the notebook relies on this).
"""
import os
import time

import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .engine import _worker_init, evaluate, make_loader, save_json, seed_everything
from .losses import get_loss
from .model import build_model


def _bcast(value, device, src=0):
    if not dist.is_initialized():  # single GPU: one process, nothing to share
        return float(value)
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.broadcast(t, src)
    return t.item()


def run_job_ddp(variant, seed, datasets, cfg, device, rank, world, log):
    """Train + evaluate one (variant, seed) on all ranks. Returns results dict on rank 0, else None."""
    out_dir = os.path.join(cfg["runs_dir"], variant, f"seed{seed}")
    best_path = os.path.join(out_dir, "best.pt")
    hist_path = os.path.join(out_dir, "history.csv")
    lf = get_loss(cfg["loss"], w_bce=cfg["bce_weight"],
                  w_dice=cfg["dice_weight"], smooth=cfg["dice_smooth"])
    bs, nw = cfg["batch_size"], cfg["num_workers"]
    seed_everything(seed)
    model = build_model(variant, **cfg["model_kwargs"]).to(device)

    # reuse only a FINISHED run: last.pt is written when training ends (early stop or max epochs),
    # so best.pt without last.pt means an interrupted run, which is retrained from scratch
    finished = os.path.exists(best_path) and os.path.exists(os.path.join(out_dir, "last.pt"))
    skip = finished and not cfg["force_retrain"]
    if os.path.exists(best_path) and not finished:
        log("found best.pt from an interrupted run (no last.pt) -> retraining from scratch")
    if skip:
        log(f"[skip] found finished run in {out_dir} -> loading (use --force-retrain to retrain)")
    else:
        if world > 1:
            net = DDP(torch.nn.SyncBatchNorm.convert_sync_batchnorm(model), device_ids=[device.index])
            raw = net.module  # same parameters as `model`, with SyncBatchNorm layers
        else:  # single GPU: plain model, no DDP / process group (works on Windows, which lacks NCCL)
            net = raw = model
        sampler = DistributedSampler(datasets["train"], world, rank, shuffle=True, seed=seed)
        g = torch.Generator(); g.manual_seed(seed + rank)
        tl = DataLoader(datasets["train"], batch_size=bs // world, sampler=sampler, num_workers=nw,
                        pin_memory=True, worker_init_fn=_worker_init, generator=g,
                        persistent_workers=nw > 0)
        vl = make_loader(datasets["val"], bs, False, seed, nw) if rank == 0 else None
        # optional: after every epoch save the weights and evaluate them on the test set.
        # Monitoring only: model selection and early stopping still use validation loss.
        epoch_test = cfg.get("epoch_test", False)
        epoch_dir = os.path.join(out_dir, "epochs")
        epoch_csv = os.path.join(out_dir, "test_per_epoch.csv")
        tl_test = make_loader(datasets["test"], bs, False, seed, nw) if (epoch_test and rank == 0) else None
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
        scaler = torch.amp.GradScaler("cuda") if cfg["amp"] else None
        os.makedirs(out_dir, exist_ok=True)
        if epoch_test:
            os.makedirs(epoch_dir, exist_ok=True)

        best, best_ep, wait, rows, test_rows = float("inf"), 0, 0, [], []
        for ep in range(1, cfg["max_epochs"] + 1):
            t0 = time.time()
            sampler.set_epoch(ep)
            net.train()
            tot = torch.zeros(2, device=device, dtype=torch.float64)
            for x, y, _ in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=scaler is not None):
                    loss = lf(net(x), y)
                if scaler is not None:
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                else:
                    loss.backward(); opt.step()
                tot[0] += loss.detach() * x.size(0); tot[1] += x.size(0)
            if world > 1:
                dist.all_reduce(tot)
            tr_loss = (tot[0] / tot[1]).item()

            stop = 0.0
            if rank == 0:
                val = evaluate(raw, vl, device, lf)
                row = dict(epoch=ep, train_loss=tr_loss, val_loss=val["loss"], val_dice=val["mean_dice"],
                           val_jaccard=val["mean_jaccard"], lr=opt.param_groups[0]["lr"],
                           time_s=time.time() - t0, gpus=world)
                rows.append(row)
                pd.DataFrame(rows).to_csv(hist_path, index=False)
                improved = val["loss"] < best
                if improved:
                    best, best_ep = val["loss"], ep
                    torch.save({"model": raw.state_dict(), "epoch": ep, "val": val,
                                "config": getattr(raw, "config", None),
                                "experiment": {k: cfg.get(k) for k in (
                                    "dataset_name", "data_layout", "split_seed", "val_frac",
                                    "batch_size", "lr", "loss", "bce_weight", "dice_weight",
                                    "dice_smooth", "augment", "max_epochs", "patience",
                                    "start_from", "threshold")},
                                "model_kwargs": cfg["model_kwargs"],
                                "seed": seed, "variant": variant,
                                "implementation": "paper_equations_pytorch_v0.2"}, best_path)
                if ep > cfg["start_from"]:  # Keras EarlyStopping(start_from_epoch, patience)
                    wait = 0 if improved else wait + 1
                test_msg = ""
                if epoch_test:
                    ck_path = os.path.join(epoch_dir, f"epoch_{ep:03d}.pt")
                    torch.save({"model": raw.state_dict(), "epoch": ep, "val": val, "seed": seed,
                                "variant": variant, "model_kwargs": cfg["model_kwargs"]}, ck_path)
                    te, te_img = evaluate(raw, tl_test, device, lf, cfg["threshold"], return_per_image=True)
                    te_img.to_csv(os.path.join(epoch_dir, f"epoch_{ep:03d}_test_per_image.csv"), index=False)
                    test_rows.append(dict(
                        epoch=ep, train_loss=tr_loss, val_loss=val["loss"], val_dice=val["mean_dice"],
                        val_jaccard=val["mean_jaccard"], best_val_so_far=improved, test_loss=te["loss"],
                        **{f"test_{k}": v for k, v in te.items() if k != "loss"},
                        checkpoint=os.path.relpath(ck_path, out_dir)))
                    pd.DataFrame(test_rows).to_csv(epoch_csv, index=False)
                    test_msg = f" | test dice {te['mean_dice']:.4f} J {te['mean_jaccard']:.4f}"
                log(f"ep {ep:3d} | train {tr_loss:.4f} | val {val['loss']:.4f} dice {val['mean_dice']:.4f} "
                    f"J {val['mean_jaccard']:.4f}{test_msg} | {time.time() - t0:.0f}s" + (" *" if improved else ""))
                if wait >= cfg["patience"]:
                    log(f"early stop at epoch {ep}; best epoch {best_ep} (val loss {best:.4f})")
                    stop = 1.0
            if _bcast(stop, device):
                break
        if rank == 0:
            torch.save({"model": raw.state_dict(), "epoch": ep}, os.path.join(out_dir, "last.pt"))
        del net, tl, opt

    if world > 1:
        dist.barrier()
    if rank != 0:
        return None
    # final evaluation on rank 0 with a plain model and the best checkpoint
    model = build_model(variant, **cfg["model_kwargs"]).to(device)
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    vl = make_loader(datasets["val"], bs, False, seed, nw)
    val_res = evaluate(model, vl, device, lf, cfg["threshold"])
    test_res, per_img = evaluate(model, make_loader(datasets["test"], bs, False, seed, nw),
                                 device, lf, cfg["threshold"], return_per_image=True)
    per_img.to_csv(os.path.join(out_dir, "test_per_image.csv"), index=False)
    res = dict(variant=variant, seed=seed, val=val_res, test=test_res, gpus=world)
    save_json(res, os.path.join(out_dir, "results.json"))
    log(f"[{variant} seed {seed}] TEST dice {test_res['mean_dice']:.4f}  J {test_res['mean_jaccard']:.4f}")
    return res
