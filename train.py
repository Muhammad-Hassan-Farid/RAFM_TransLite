#!/usr/bin/env python
"""Multi-GPU training for RAFM-TransLite on ISIC 2018.

Runs (variant x seed) are trained one at a time, and each run uses every selected GPU via
DistributedDataParallel: the global batch of 24 is split across GPUs (12 + 12 on 2 GPUs),
gradients are averaged and BatchNorm is synchronised (SyncBatchNorm), so the effective batch size is 24. This is not evidence of bitwise or framework-level
 equivalence with the Keras experiments described in the submitted manuscript.
See rafm/ddp.py.

Examples
    python train.py                                   # rafm_translite, seed 42, all GPUs
    python RUN_REVIEWER_ABLATIONS.py --data-root /path/to/ISIC2017_official # one seed per configuration
    python train.py --gpus 1 --seeds 42               # one run on GPU 1
    python train.py --force-retrain                   # ignore existing best.pt checkpoints

Logs: runs/isic2018/<variant>/seed<seed>/train.log (also echoed here).
"""
import argparse
import os
import datetime
import json
import socket
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
# On this machine NCCL's direct GPU-to-GPU (P2P) path hangs: the two GPUs sit on different
# PCIe host bridges ("NODE" in `nvidia-smi topo -m`). Route through host memory instead;
# negligible cost for a 0.8 M-parameter model. Override with NCCL_P2P_DISABLE=0.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from rafm.data import SegDataset, check_splits, make_splits  # noqa: E402
from rafm.official_data import make_official_splits, audit_official_splits  # noqa: E402
from rafm.engine import save_json  # noqa: E402
from rafm.model import VARIANTS  # noqa: E402
from rafm.ddp import run_job_ddp  # noqa: E402
from rafm.runner import summarize  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=["rafm_translite"],
                   help=f"'all' or any of {list(VARIANTS)}")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--gpus", nargs="+", type=int, default=None, help="GPU ids (default: all visible)")
    p.add_argument("--data-root", default=os.path.join(ROOT, "ISIC2018_official"))
    p.add_argument("--data-layout", choices=["grouped_augmented", "official"],
                   default="official", help="paper-style official splits; or original custom triplicate layout")
    p.add_argument("--dataset-name", choices=["isic2016", "isic2017", "isic2018"],
                   default="isic2018", help="PH2 is external test ONLY; cannot train on PH2")
    p.add_argument("--enforce-manuscript-counts", action="store_true",
                   help="reject splits whose image counts differ from manuscript dataset table")
    p.add_argument("--runs-dir", default=os.path.join(ROOT, "runs", "isic2018"))
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=24, help="global batch, split across GPUs")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--widths", type=int, nargs=4, default=[8,16,32,64],
                   help="encoder channel widths; not uniquely identified by manuscript")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--fmtb-depth", type=int, default=2)
    p.add_argument("--mlp-ratio", type=float, default=8.0)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--focal-level", type=int, default=2)
    p.add_argument("--region-kernel", type=int, default=3)
    p.add_argument("--focal-window", type=int, default=3)
    p.add_argument("--focal-factor", type=int, default=2)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=9)
    p.add_argument("--start-from", type=int, default=10)
    p.add_argument("--loss", default="bce_dice", choices=["bce", "dice", "bce_dice"])
    p.add_argument("--bce-weight", type=float, default=0.5,
                   help="BCE coefficient: manuscript omits numeric lambda; author must verify")
    p.add_argument("--dice-weight", type=float, default=0.5,
                   help="Dice coefficient: manuscript omits numeric lambda; author must verify")
    p.add_argument("--dice-smooth", type=float, default=1.0,
                   help="Soft Dice epsilon; manuscript omits numeric epsilon")
    p.add_argument("--augment", action="store_true", help="extra on-the-fly flips/rotations")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU")
    p.add_argument("--no-cache", action="store_true", help="do not preload images into RAM")
    p.add_argument("--amp", action="store_true", help="fp16 mixed precision")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--skip-split-check", action="store_true")
    a = p.parse_args()
    if a.variants == ["all"]:
        a.variants = list(VARIANTS)
    bad = [v for v in a.variants if v not in VARIANTS]
    if bad:
        p.error(f"unknown variant(s) {bad}; choose from {list(VARIANTS)}")
    return a


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ddp_worker(rank, gpus, port, job_list, splits, cfg):
    """One process per GPU. All ranks walk through the same job list, one run at a time."""
    try:  # die with the parent (Ctrl-C / killed notebook) instead of holding the GPU forever
        import ctypes, signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass
    # harmless: 1x1-conv weight grads have unusual strides on their size-1 dims
    warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")
    world, gpu = len(gpus), gpus[rank]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    if world > 1:  # multi-GPU only; a single GPU runs without a process group
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=device,
                                timeout=datetime.timedelta(minutes=30))
    cache = not cfg["no_cache"]
    ds = dict(train=SegDataset(splits["train"], augment=cfg["augment"], cache=cache),
              val=SegDataset(splits["val"], cache=cache),
              test=SegDataset(splits["test"], cache=cache))
    if cache:
        for name, d in ds.items():
            if rank == 0 or name == "train":   # only rank 0 evaluates
                d.preload()
    try:
        for variant, seed in job_list:
            out_dir = os.path.join(cfg["runs_dir"], variant, f"seed{seed}")
            os.makedirs(out_dir, exist_ok=True)
            tag = f"[{variant} s{seed}]"
            fh = open(os.path.join(out_dir, "train.log"), "a") if rank == 0 else None

            def log(msg):
                if rank != 0:
                    return
                line = f"{time.strftime('%H:%M:%S')} {msg}"
                fh.write(line + "\n"); fh.flush()
                print(f"{tag} {line}", flush=True)

            if world == 1:
                log(f"start on 1 GPU [{gpu}]: batch {cfg['batch_size']}, no data parallelism")
            else:
                log(f"start on {world} GPU(s) {gpus}: batch {cfg['batch_size']} = "
                    f"{world} x {cfg['batch_size'] // world}, SyncBatchNorm")
            run_job_ddp(variant, seed, ds, cfg, device, rank, world, log)
            if fh:
                fh.close()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_workers(gpus, port, job_list, splits, cfg):
    """One GPU: run in this process. Several GPUs: one DDP process per GPU (Linux / NCCL)."""
    if len(gpus) == 1:
        ddp_worker(0, gpus, port, job_list, splits, cfg)
    else:
        mp.spawn(ddp_worker, args=(gpus, port, job_list, splits, cfg), nprocs=len(gpus), join=True)


def main():
    a = parse_args()
    n_vis = torch.cuda.device_count()
    if n_vis == 0:
        sys.exit("No CUDA GPU visible.")
    gpus = a.gpus if a.gpus is not None else list(range(n_vis))
    cfg = dict(runs_dir=a.runs_dir, batch_size=a.batch_size, num_workers=a.num_workers, lr=a.lr,
               max_epochs=a.max_epochs, patience=a.patience, start_from=a.start_from, loss=a.loss,
               amp=a.amp, force_retrain=a.force_retrain, threshold=a.threshold,
               augment=a.augment, no_cache=a.no_cache,
               bce_weight=a.bce_weight, dice_weight=a.dice_weight, dice_smooth=a.dice_smooth,
               data_layout=a.data_layout, dataset_name=a.dataset_name,
               split_seed=a.split_seed, val_frac=a.val_frac,
               model_kwargs=dict(widths=tuple(a.widths), window=a.window,
                  fmtb_depth=a.fmtb_depth, mlp_ratio=a.mlp_ratio, heads=a.heads,
                  focal_level=a.focal_level, region_kernel=a.region_kernel,
                  focal_window=a.focal_window, focal_factor=a.focal_factor))

    if a.data_layout == "grouped_augmented":
        if a.dataset_name != "isic2018":
            sys.exit("grouped_augmented layout is defined only for ISIC 2018 author data")
        splits = make_splits(a.data_root, val_frac=a.val_frac, split_seed=a.split_seed)
    else:
        splits = make_official_splits(a.data_root, dataset_name=a.dataset_name,
                                      val_frac=a.val_frac, split_seed=a.split_seed,
                                      enforce_counts=a.enforce_manuscript_counts)
    os.makedirs(a.runs_dir, exist_ok=True)
    if not a.skip_split_check:
        if a.data_layout == "grouped_augmented":
            split_report = check_splits(splits)
        else:
            split_report = audit_official_splits(splits, dataset_name=a.dataset_name,
                 enforce_counts=a.enforce_manuscript_counts)
        save_json(split_report, os.path.join(a.runs_dir, "split_report.json"))
    for name in ("train", "val", "test"):
        pd.DataFrame(splits[name], columns=["id", "image", "mask"]).to_csv(
            os.path.join(a.runs_dir, f"split_{name}.csv"), index=False)

    if a.batch_size % len(gpus):
        sys.exit(f"--batch-size {a.batch_size} is not divisible by {len(gpus)} GPUs")
    job_list = [(v, s) for v in a.variants for s in a.seeds]
    print(f"{len(job_list)} run(s), one at a time, each on GPU(s) {gpus}: {job_list}", flush=True)
    save_json(dict(cfg, variants=a.variants, seeds=a.seeds, gpus=gpus,
                   data_layout=a.data_layout, dataset_name=a.dataset_name,
                   data_root=a.data_root, split_seed=a.split_seed, val_frac=a.val_frac),
              os.path.join(a.runs_dir, "train_config.json"))

    port = free_port()
    t0 = time.time()
    run_workers(gpus, port, job_list, splits, cfg)

    done = []
    for v, s in job_list:
        p = os.path.join(a.runs_dir, v, f"seed{s}", "results.json")
        if os.path.exists(p):
            with open(p) as f:
                done.append(json.load(f))
    print(f"\nfinished in {(time.time() - t0) / 60:.1f} min: {len(done)}/{len(job_list)} run(s) have results",
          flush=True)

    rows = []
    for v in a.variants:
        res_v = sorted([r for r in done if r["variant"] == v], key=lambda r: r["seed"])
        if not res_v:
            continue
        per_seed, sm = summarize(res_v, "mean_")
        _, sm_g = summarize(res_v, "global_")
        sm.to_csv(os.path.join(a.runs_dir, v, "summary_test.csv"))
        sm_g.to_csv(os.path.join(a.runs_dir, v, "summary_test_global.csv"))
        print(f"\n=== {v}  (test, per-image mean over {len(res_v)} seed(s)) ===")
        print(per_seed.round(4).to_string())
        print(sm[["mean ± SD"]].to_string())
        rows.append(pd.Series(sm["mean ± SD"], name=v))
    if len(rows) > 1:
        abl = pd.DataFrame(rows)
        abl.to_csv(os.path.join(a.runs_dir, "ablation_test.csv"))
        print("\n=== all variants ===\n" + abl.to_string())
    sys.exit(0 if len(done) == len(job_list) else 1)


if __name__ == "__main__":
    main()
