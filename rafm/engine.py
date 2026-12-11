"""Training / evaluation loop.

Paper settings (Sec. 4.3) are the defaults: Adam(lr=1e-3, betas=(0.9, 0.999)), batch 24,
early stopping on validation loss that starts after epoch 10 with patience 9, best model
selected on validation loss only, threshold 0.5. The test set is touched only by
`evaluate` after training.
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .losses import get_loss
from .metrics import MetricAccumulator


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s + wid)
    random.seed(s + wid)


def make_loader(ds, batch_size, shuffle, seed=0, num_workers=4):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      worker_init_fn=_worker_init, generator=g,
                      persistent_workers=num_workers > 0)


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None, thr=0.5, return_per_image=False):
    model.eval()
    acc = MetricAccumulator()
    tot, n = 0.0, 0
    for x, y, ids in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if loss_fn is not None:
            tot += loss_fn(logits, y).item() * x.size(0)
            n += x.size(0)
        acc.update(logits, y, ids, thr)
    out = acc.compute()
    if loss_fn is not None:
        out["loss"] = tot / max(n, 1)
    if return_per_image:
        per = pd.DataFrame(acc.per_image())
        per.insert(0, "id", acc.ids)
        return out, per
    return out


def train_one_epoch(model, loader, opt, loss_fn, device, scaler=None):
    model.train()
    tot, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        tot += loss.item() * x.size(0)
        n += x.size(0)
    return tot / n


def fit(model, train_loader, val_loader, out_dir, device, lr=1e-3, betas=(0.9, 0.999),
        max_epochs=200, patience=9, start_from_epoch=10, loss="bce_dice",
        w_bce=0.5, w_dice=0.5, dice_smooth=1.0, amp=False,
        force_retrain=False, log=print):
    """Train with early stopping; saves best.pt (lowest val loss), last.pt and history.csv.

    If out_dir/best.pt exists and force_retrain is False, training is skipped and the
    best checkpoint is loaded instead.
    """
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")
    hist_path = os.path.join(out_dir, "history.csv")
    model.to(device)

    if os.path.exists(best_path) and not force_retrain:
        log(f"[skip] found {best_path} -> loading (set FORCE_RETRAIN=True to retrain)")
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        return pd.read_csv(hist_path) if os.path.exists(hist_path) else None

    loss_fn = get_loss(loss, w_bce=w_bce, w_dice=w_dice, smooth=dice_smooth)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    scaler = torch.amp.GradScaler("cuda") if (amp and device.type == "cuda") else None

    best, best_ep, wait, rows = float("inf"), 0, 0, []
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, opt, loss_fn, device, scaler)
        val = evaluate(model, val_loader, device, loss_fn)
        row = dict(epoch=ep, train_loss=tr_loss, val_loss=val["loss"], val_dice=val["mean_dice"],
                   val_jaccard=val["mean_jaccard"], lr=opt.param_groups[0]["lr"], time_s=time.time() - t0)
        rows.append(row)
        pd.DataFrame(rows).to_csv(hist_path, index=False)

        improved = val["loss"] < best
        if improved:
            best, best_ep = val["loss"], ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val": val,
                        "config": getattr(model, "config", None)}, best_path)
        # Keras-style EarlyStopping(start_from_epoch=10, patience=9)
        if ep > start_from_epoch:
            wait = 0 if improved else wait + 1
        log(f"ep {ep:3d} | train {tr_loss:.4f} | val {val['loss']:.4f} dice {val['mean_dice']:.4f} "
            f"J {val['mean_jaccard']:.4f} | {row['time_s']:.0f}s" + (" *" if improved else ""))
        if wait >= patience:
            log(f"early stop at epoch {ep}; best epoch {best_ep} (val loss {best:.4f})")
            break

    torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(out_dir, "last.pt"))
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    return pd.DataFrame(rows)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
