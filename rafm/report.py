"""Outputs for the 3-seed notebook: exclusion reasons, mismatch sample images,
test-prediction examples and summary figures.

Exclusion reasons (one per excluded training item, in this priority order):
  duplicate_of_test_lesion   the lesion itself is in the official test set (all copies excluded)
  test_image_wrong_mask      the item IS an official test image, paired with another lesion's mask
  test_image_with_test_mask  the item IS an official test image, paired with its own test mask
  image_mask_inconsistent    image or mask does not match the other copies of its lesion
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .grouped_isic import _grey, _ifeat, _mask, _variants, list_dataset

REASON_TEXT = {
    "test_image_wrong_mask": "official TEST image paired with ANOTHER lesion's mask",
    "test_image_with_test_mask": "official TEST image paired with its own TEST mask",
    "duplicate_of_test_lesion": "train lesion that duplicates a TEST lesion",
    "image_mask_inconsistent": "image or mask does not match the other copies of its lesion",
}


def classify_exclusions(audit, root, iou_thresh=0.8):
    """Add mask_iou_vs_test and reason columns to the audit table."""
    _, _, sx, sy = list_dataset(root)
    df = audit.copy()
    df["mask_iou_vs_test"] = np.nan
    for i, r in df[df.test_image].iterrows():
        iv = np.stack([_ifeat(v) for v in _variants(_grey(r["image"]), Image.BILINEAR)])
        k = int((iv @ _ifeat(np.asarray(_grey(sx[r["test_match"]])))).argmax())  # aligning transform
        mv = _variants(_mask(r["mask"]), Image.NEAREST)[k] > 127      # whole mask, not just the disc
        tm = np.asarray(_mask(sy[r["test_match"]])) > 127
        u = (mv | tm).sum()
        df.at[i, "mask_iou_vs_test"] = (mv & tm).sum() / u if u else 1.0
    reason = pd.Series("", index=df.index, dtype=object)
    reason[df.test_group] = "duplicate_of_test_lesion"
    free = reason == ""
    reason[free & df.test_image & (df.mask_iou_vs_test < iou_thresh)] = "test_image_wrong_mask"
    reason[free & df.test_image & (df.mask_iou_vs_test >= iou_thresh)] = "test_image_with_test_mask"
    reason[(reason == "") & df.group_inconsistent] = "image_mask_inconsistent"
    df["reason"] = reason
    return df


def _overlay(img_path, mask_path, color, size=220):
    x = np.asarray(Image.open(img_path).convert("RGB").resize((size, size))).copy()
    m = np.asarray(Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)) > 0
    e = (m ^ np.roll(m, 2, 0)) | (m ^ np.roll(m, 2, 1))
    x[e] = color
    return x


def _panels(r, df, sx, sy, val_copy, label=""):
    """Three (image, title, colour) panels explaining one excluded item."""
    g = df[df.group == r["group"]]
    ref = g[(g["copy"] == val_copy) & (g.id != r["id"])]
    ref = ref.iloc[0] if len(ref) else g[g.id != r["id"]].iloc[0]
    t = int(r["test_match"])
    return [
        (_overlay(r["image"], r["mask"], (255, 0, 0)),
         (f"[{label}]\n" if label else "") + f"TRAIN id {r['id']} with its paired mask", "red"),
        (_overlay(ref["image"], ref["mask"], (0, 200, 0)),
         f"same lesion slot, copy id {ref['id']}\nwith its own mask", "green"),
        (_overlay(sx[t], sy[t], (0, 120, 255)),
         f"official TEST id {t} with its test mask\n(image match r = {r['test_corr']:.3f})", "#0060c0"),
    ]


def _draw(rows, suptitle, path):
    fig, ax = plt.subplots(len(rows), 3, figsize=(10.5, 3.6 * len(rows) + 0.6), squeeze=False)
    for i, panels in enumerate(rows):
        for j, (img, title, col) in enumerate(panels):
            ax[i, j].imshow(img)
            ax[i, j].set_title(title, color=col, fontsize=9.5)
            ax[i, j].axis("off")
    h = fig.get_size_inches()[1]
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / h))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_mismatch_samples(df, root, out_dir, val_copy, dataset, n=12, seed=0):
    """Write <out_dir>/<reason>/NN_train<id>_test<id>.png, one file per sample,
    plus <out_dir>/overview.png with up to 3 samples per reason. Returns the sample table."""
    _, _, sx, sy = list_dataset(root)
    os.makedirs(out_dir, exist_ok=True)
    picked, overview = [], []
    for reason in REASON_TEXT:
        sub = df[df.reason == reason]
        if reason == "duplicate_of_test_lesion":
            sub = sub[sub["copy"] == val_copy]  # one item per lesion
        if sub.empty:
            continue
        sub = sub.sample(min(n, len(sub)), random_state=seed).sort_values("id")
        d = os.path.join(out_dir, reason)
        os.makedirs(d, exist_ok=True)
        for k, (_, r) in enumerate(sub.iterrows()):
            p = _panels(r, df, sx, sy, val_copy, label=reason)
            fn = os.path.join(d, f"{k + 1:02d}_train{r['id']}_test{int(r['test_match'])}.png")
            _draw([p], f"{dataset}: {REASON_TEXT[reason]}", fn)
            if k < 3:
                overview.append((reason, p))
            picked.append(dict(dataset=dataset, reason=reason, train_id=r["id"], lesion=r["group"],
                               test_id=int(r["test_match"]), image_match_r=round(r["test_corr"], 4),
                               mask_iou_vs_test=r["mask_iou_vs_test"], file=os.path.relpath(fn, out_dir)))
    if overview:
        _draw([p for _, p in overview],
              f"{dataset}: excluded training items, up to 3 per reason\n"
              "red = as paired in train folder | green = correct lesion for that slot | blue = matching test image",
              os.path.join(out_dir, "overview.png"))
    tab = pd.DataFrame(picked)
    tab.to_csv(os.path.join(out_dir, "samples.csv"), index=False)
    return tab


# ----------------------------------------------------------------------------- results
def save_prediction_examples(run_dir, test_items, out_png, title, device="cpu", n_each=2):
    """Best / median / worst test cases (by Dice) for one trained seed:
    image | ground truth (green) + prediction (red) | error map (FP red, FN blue)."""
    import torch
    from .model import build_model
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = build_model(ck["variant"], **ck.get("model_kwargs", {}))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    thr = ck.get("experiment", {}).get("threshold", 0.5)
    per = pd.read_csv(os.path.join(run_dir, "test_per_image.csv")).sort_values("dice", ascending=False)
    mid = len(per) // 2
    pick = pd.concat([per.head(n_each).assign(case="best"),
                      per.iloc[mid - n_each // 2: mid - n_each // 2 + n_each].assign(case="median"),
                      per.tail(n_each).assign(case="worst")])
    paths = {str(i): (x, y) for i, x, y in test_items}
    fig, ax = plt.subplots(len(pick), 3, figsize=(9, 3.1 * len(pick) + 0.5), squeeze=False)
    for i, r in enumerate(pick.itertuples()):
        xp, yp = paths[str(r.id)]
        x = np.asarray(Image.open(xp).convert("RGB").resize((256, 256)))
        gt = np.asarray(Image.open(yp).convert("L").resize((256, 256), Image.NEAREST)) > 0
        with torch.no_grad():
            t = torch.from_numpy(x.copy()).permute(2, 0, 1).float()[None].to(device) / 255.0
            pr = (torch.sigmoid(model(t))[0, 0].cpu().numpy() > thr)
        ov = x.copy()
        for m, c in ((gt, (0, 220, 0)), (pr, (255, 0, 0))):
            e = (m ^ np.roll(m, 2, 0)) | (m ^ np.roll(m, 2, 1))
            ov[e] = c
        err = np.full((256, 256, 3), 255, np.uint8)
        err[gt & pr] = (200, 200, 200)
        err[pr & ~gt] = (230, 40, 40)
        err[gt & ~pr] = (40, 80, 230)
        for j, (im, tt) in enumerate(((x, f"{r.case}: test {r.id}"),
                                      (ov, f"GT green / pred red  Dice {r.dice:.3f}"),
                                      (err, "TP grey, FP red, FN blue"))):
            ax[i, j].imshow(im)
            ax[i, j].set_title(tt, fontsize=9)
            ax[i, j].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_size_inches()[1]))
    fig.savefig(out_png, dpi=90)
    plt.close(fig)


def plot_validation_curves(runs_root, datasets, variant, seeds, out_png):
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 4.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], datasets):
        for s in seeds:
            h = os.path.join(runs_root, name, variant, f"seed{s}", "history.csv")
            if os.path.exists(h):
                d = pd.read_csv(h)
                line, = ax.plot(d.epoch, d.val_dice, label=f"seed {s}")
                b = d.loc[d.val_loss.idxmin()]
                ax.plot(b.epoch, b.val_dice, "o", color=line.get_color())
        ax.set_title(f"{name}: validation Dice per epoch (dot = selected checkpoint)", fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
        ax.legend()
    axes[0, 0].set_ylabel("validation Dice")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    return fig


def plot_test_metrics(per_seed, metrics, out_png):
    """Per-seed test scores (dots) with mean ± SD (bar + error line) for each dataset."""
    names = list(dict.fromkeys(per_seed.dataset))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.8), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        for k, name in enumerate(names):
            v = per_seed.loc[per_seed.dataset == name, m].to_numpy()
            ax.bar(k, v.mean(), width=.55, color="#c9d6ea", edgecolor="#4a6fa5")
            if len(v) > 1:
                ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), color="#22385c", capsize=5)
            ax.plot(np.full(len(v), k) + np.linspace(-.12, .12, len(v)), v, "o", color="#22385c", ms=4)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(f"test {m}")
        lo = per_seed[m].min()
        ax.set_ylim(max(0, lo - 0.08), 1.0)
        ax.grid(axis="y", alpha=.3)
    fig.suptitle("Per-seed test metrics (dots) and mean ± SD over seeds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    return fig


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def df_to_md(df):
    """Markdown table from a DataFrame (index included), without the tabulate dependency."""
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)
