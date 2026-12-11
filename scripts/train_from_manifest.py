#!/usr/bin/env python
"""Train RAFM variants (x seeds) on a precomputed split manifest.

Same training code and defaults as train.py (DDP over the given GPUs, global batch 24,
Adam 1e-3, BCE+Dice 0.5/0.5, max 200 epochs, early stopping on val loss with patience 9
after epoch 10, threshold 0.5). The only difference: train/val/test come from a JSON
manifest written by rafm.grouped_isic (lesion-grouped, leakage-audited splits) instead
of being built from a folder.

    python scripts/train_from_manifest.py --manifest runs_multiseed/isic2016/split_manifest.json \
        --runs-dir runs_multiseed/isic2016 --dataset-name isic2016 --seeds 42 123 2026
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("NCCL_P2P_DISABLE", "1")  # see train.py
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

import train  # noqa: E402  (ddp_worker, free_port)
from rafm.engine import save_json  # noqa: E402
from rafm.model import VARIANTS  # noqa: E402
from rafm.runner import summarize  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--variants", nargs="+", default=["rafm_translite"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--gpus", nargs="+", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=9)
    p.add_argument("--start-from", type=int, default=10)
    p.add_argument("--loss", default="bce_dice", choices=["bce", "dice", "bce_dice"])
    p.add_argument("--bce-weight", type=float, default=0.5)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--dice-smooth", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--epoch-test", action="store_true",
                   help="after every epoch save epochs/epoch_NNN.pt and evaluate it on the test set "
                        "(-> test_per_epoch.csv); selection/early stopping still use val loss")
    a = p.parse_args()
    bad = [v for v in a.variants if v not in VARIANTS]
    if bad:
        p.error(f"unknown variant(s) {bad}; choose from {list(VARIANTS)}")

    with open(a.manifest) as f:
        man = json.load(f)
    splits = {k: [tuple(r) for r in man[k]] for k in ("train", "val", "test")}
    gpus = a.gpus if a.gpus is not None else list(range(torch.cuda.device_count()))
    if not gpus:
        sys.exit("No CUDA GPU visible.")
    if a.batch_size % len(gpus):
        sys.exit(f"--batch-size {a.batch_size} is not divisible by {len(gpus)} GPUs")

    cfg = dict(runs_dir=a.runs_dir, batch_size=a.batch_size, num_workers=a.num_workers, lr=a.lr,
               max_epochs=a.max_epochs, patience=a.patience, start_from=a.start_from, loss=a.loss,
               amp=a.amp, force_retrain=a.force_retrain, threshold=a.threshold,
               augment=a.augment, no_cache=a.no_cache, epoch_test=a.epoch_test,
               bce_weight=a.bce_weight, dice_weight=a.dice_weight, dice_smooth=a.dice_smooth,
               data_layout="grouped_manifest", dataset_name=a.dataset_name,
               split_seed=man["info"]["split_seed"], val_frac=man["info"]["val_frac"],
               model_kwargs=dict(widths=(8, 16, 32, 64), window=8, fmtb_depth=2, mlp_ratio=8.0,
                                 heads=4, focal_level=2, region_kernel=3, focal_window=3,
                                 focal_factor=2))
    os.makedirs(a.runs_dir, exist_ok=True)
    save_json(dict(cfg, variants=a.variants, seeds=a.seeds, gpus=gpus, manifest=os.path.abspath(a.manifest),
                   split_info=man["info"]), os.path.join(a.runs_dir, "train_config.json"))

    job_list = [(v, s) for v in a.variants for s in a.seeds]
    print(f"{a.dataset_name}: train {len(splits['train'])}, val {len(splits['val'])}, "
          f"test {len(splits['test'])}; {len(job_list)} run(s) on GPU(s) {gpus}: {job_list}", flush=True)
    t0 = time.time()
    train.run_workers(gpus, train.free_port(), job_list, splits, cfg)

    done = []
    for v, s in job_list:
        rp = os.path.join(a.runs_dir, v, f"seed{s}", "results.json")
        if os.path.exists(rp):
            with open(rp) as f:
                done.append(json.load(f))
    print(f"\nfinished in {(time.time() - t0) / 60:.1f} min: {len(done)}/{len(job_list)} run(s) have results",
          flush=True)
    for v in a.variants:
        res_v = sorted([r for r in done if r["variant"] == v], key=lambda r: r["seed"])
        if res_v:
            per_seed, sm = summarize(res_v, "mean_")
            sm.to_csv(os.path.join(a.runs_dir, v, "summary_test.csv"))
            print(f"\n=== {a.dataset_name} / {v} (test, per-image mean, {len(res_v)} seed(s)) ===")
            print(per_seed.round(4).to_string())
            print(sm[["mean ± SD"]].to_string())
    sys.exit(0 if len(done) == len(job_list) else 1)


if __name__ == "__main__":
    main()
