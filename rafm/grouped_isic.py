"""Audit + leakage-safe splits for the pre-augmented ISIC2016 / ISIC2017 256x256 folders.

Folder layout (as found in data/ISIC2016_256x256 and data/ISIC2017_256x256):
    train/x/<id>.png  train/y/<id>.{png,tiff}    N lesions x C augmented copies
    test/x/<id>.jpg   test/y/<id>.{tif,tiff}     official test set, originals only

Train id  g + c*N  (g = 1..N, c = 0..C-1)  is copy c of lesion g. Copies are
rotations (incl. 45 deg), flips and brightness/colour changes of the same lesion.

The audit checks every training pair and flags:
  * group_inconsistent  image or mask does not match the other copies of its lesion
  * test_image          image is (a flip/rotation of) an official TEST image (corr >= 0.97)
  * test_group          at least half the copies of the lesion are test images, i.e. the
                        lesion itself is in the test set -> all its copies are excluded
On the current data this finds the official test images written into the end of the
last train block (ISIC2016 ids 5022-5400, with wrong masks; ISIC2017 ids 7401-8000).

Splits: whole lesions are assigned to train or val (val_frac of the clean lesions,
shuffled with split_seed). Val holds ONE copy per lesion (the un-rotated copy whose
colour statistics are closest to the test set); train holds all clean copies of the
remaining lesions. Test is the official test folder, untouched.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import pandas as pd
from PIL import Image

_S = 48  # thumbnail size for matching
_yy, _xx = np.mgrid[:_S, :_S]
_DISC = ((_yy - _S / 2 + .5) ** 2 + (_xx - _S / 2 + .5) ** 2) < (_S * 0.42) ** 2  # ignores 45-deg corners
_ANGLES = (0, 90, 180, 270, 45, 135, 225, 315)
_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _index(folder):
    out = {}
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if ext.lower() in _EXTS and stem.isdigit():
            out[int(stem)] = os.path.join(folder, f)
    return out


def list_dataset(root):
    tx, ty = _index(os.path.join(root, "train", "x")), _index(os.path.join(root, "train", "y"))
    sx, sy = _index(os.path.join(root, "test", "x")), _index(os.path.join(root, "test", "y"))
    if set(tx) != set(ty) or set(sx) != set(sy):
        raise ValueError(f"{root}: image and mask ids differ")
    return tx, ty, sx, sy


def _grey(p):
    return Image.open(p).convert("L").resize((_S, _S), Image.BILINEAR)


def _mask(p):
    m = np.asarray(Image.open(p).convert("L")) > 0
    return Image.fromarray((m * 255).astype(np.uint8)).resize((_S, _S), Image.NEAREST)


def _variants(im, resample):
    out = []
    for flip in (False, True):
        b = im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im
        out += [np.asarray(b.rotate(a, resample=resample)) for a in _ANGLES]
    return out


def _ifeat(a):
    v = a[_DISC].astype(np.float32)
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def _img_feats(p):   # 16 x F: all flips/rotations
    return np.stack([_ifeat(v) for v in _variants(_grey(p), Image.BILINEAR)])


def _mask_feats(p):  # 16 x F boolean
    return np.stack([v[_DISC] > 127 for v in _variants(_mask(p), Image.NEAREST)])


def audit_dataset(root, n_copies, img_thresh=0.80, mask_thresh=0.80, test_thresh=0.97, verbose=True):
    """Return one row per training item with match scores and exclusion flags."""
    tx, ty, sx, sy = list_dataset(root)
    n = len(tx)
    if n % n_copies or set(tx) != set(range(1, n + 1)):
        raise ValueError(f"{root}: {n} train ids are not 1..N*{n_copies}")
    N = n // n_copies

    test_ids = sorted(sx)
    T = np.stack([_ifeat(np.asarray(_grey(sx[t]))) for t in test_ids])   # canonical test feats

    rows = []
    for g in range(1, N + 1):
        ids = [g + c * N for c in range(n_copies)]
        I = [_img_feats(tx[i]) for i in ids]
        M = [_mask_feats(ty[i]) for i in ids]
        for c, i in enumerate(ids):
            others = [o for o in range(n_copies) if o != c]
            img_s = max(float((I[c] @ I[o][0]).max()) for o in others)
            inter = [(M[c] & M[o][0][None]).sum(1) for o in others]
            union = [(M[c] | M[o][0][None]).sum(1) for o in others]
            msk_s = max(float(np.where(u > 0, it / np.maximum(u, 1), 1.0).max())
                        for it, u in zip(inter, union))
            tc = (I[c] @ T.T).max(0)
            k = int(tc.argmax())
            rows.append(dict(id=i, group=g, copy=c, image=tx[i], mask=ty[i],
                             img_score=img_s, mask_iou=msk_s,
                             test_corr=float(tc[k]), test_match=test_ids[k]))
    df = pd.DataFrame(rows)
    df["group_inconsistent"] = (df.img_score < img_thresh) | (df.mask_iou < mask_thresh)
    df["test_image"] = df.test_corr >= test_thresh
    # a lesion is a test lesion when at least half of its copies match a test image
    # (single matching copies are the injected test images and are dropped on their own)
    frac = df.groupby("group").test_image.mean()
    leaked = set(frac[frac >= 0.5].index)
    df["test_group"] = df.group.isin(leaked)
    df["exclude"] = df.group_inconsistent | df.test_image | df.test_group
    if verbose:
        print(f"{root}: {N} lesions x {n_copies} copies = {n} train items, {len(test_ids)} test images")
        print(f"  group-inconsistent items : {int(df.group_inconsistent.sum())}")
        print(f"  items that ARE test images: {int(df.test_image.sum())}  "
              f"(id range {df.loc[df.test_image,'id'].min()}-{df.loc[df.test_image,'id'].max()})"
              if df.test_image.any() else "  items that ARE test images: 0")
        print(f"  lesions that duplicate a test lesion (dropped whole): {len(leaked)}")
        print(f"  -> excluded {int(df.exclude.sum())} items, kept {int((~df.exclude).sum())}")
    return df


def pick_val_copy(root, n_copies, sample=300):
    """Un-rotated copy (no black corners) whose colour stats are closest to the test set."""
    tx, _, sx, _ = list_dataset(root)
    N = len(tx) // n_copies

    def stats(paths):
        a = np.stack([np.asarray(Image.open(p).convert("RGB").resize((64, 64)), np.float32) for p in paths])
        return a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0), float((a.sum(-1) < 15).mean())

    tm, ts, _ = stats([sx[i] for i in sorted(sx)[:sample]])
    dist = {}
    for c in range(n_copies):
        m, s, black = stats([tx[g + c * N] for g in range(1, min(N, sample) + 1)])
        if black < 0.01:
            dist[c] = float(np.abs(m - tm).sum() + np.abs(s - ts).sum())
    best = min(dist.values())
    return min(c for c, d in dist.items() if d <= best + 0.5)  # ties -> lowest copy index


def make_splits(audit, root, val_copy, val_frac=0.10, split_seed=42):
    """Lesion-grouped train/val split from clean items + the official test set."""
    _, _, sx, sy = list_dataset(root)
    clean = audit[~audit.exclude]
    groups = sorted(set(clean.group) & set(clean.loc[clean["copy"] == val_copy, "group"]))
    rng = random.Random(split_seed)
    rng.shuffle(groups)
    n_val = int(round(len(groups) * val_frac))
    val_g = set(groups[:n_val])
    tr = clean[~clean.group.isin(val_g)].sort_values("id")
    va = clean[clean.group.isin(val_g) & (clean["copy"] == val_copy)].sort_values("id")
    as_list = lambda d: [(f"tr{r.id}", r.image, r.mask) for r in d.itertuples()]
    test = [(f"te{i}", sx[i], sy[i]) for i in sorted(sx)]
    splits = dict(train=as_list(tr), val=as_list(va), test=test)
    # sanity: no lesion in both train and val, no file reused
    assert not (set(tr.group) & set(va.group))
    files = [p for k in ("train", "val", "test") for _, p, _ in splits[k]]
    assert len(files) == len(set(files))
    splits["info"] = dict(root=os.path.abspath(root), val_copy=int(val_copy), val_frac=val_frac,
                          split_seed=split_seed, n_train=len(splits["train"]),
                          n_val=len(splits["val"]), n_test=len(test),
                          train_lesions=int(tr.group.nunique()), val_lesions=len(val_g),
                          excluded_items=int(audit.exclude.sum()))
    return splits


def make_random_splits(audit, root, val_copy, test_frac=0.20, val_frac=0.10, split_seed=42):
    """Pool the train AND test folders of one dataset, then split randomly BY LESION.

    Pool of lesions:
      * every official test image starts as its own lesion (test-folder image + mask);
      * every train lesion g holds its clean copies (all g + k*N that match each other);
      * copies of test images planted in the train folder are dropped (the test folder
        already holds those images, so each image is counted once). They are the
        test-matching items of a lesion that is NOT itself a test lesion, or the
        inconsistent items of one that is;
      * a train lesion that duplicates test image(s) is linked to them, and everything
        linked (train lesions + test images) becomes ONE lesion, so the same lesion
        never sits in two partitions.
    Lesions are shuffled with split_seed: test_frac -> test, val_frac -> val, rest -> train
    (fractions of all lesions). Val/test hold ONE image per lesion (a test-folder image if
    the lesion has one, else the un-rotated copy `val_copy`); train holds every image of
    its lesions (all augmented copies)."""
    _, _, sx, sy = list_dataset(root)
    planted = (audit.test_image & ~audit.test_group) | (audit.group_inconsistent & audit.test_group)
    usable = audit[~planted & ~audit.group_inconsistent]

    parent = {}
    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a, b):
        parent[find(a)] = find(b)

    items = {f"te{t}": [(f"te{t}", sx[t], sy[t])] for t in sorted(sx)}
    reps = {f"te{t}": (f"te{t}", sx[t], sy[t]) for t in sorted(sx)}
    for k in items:
        find(k)
    for g, rows in usable.groupby("group"):
        key = f"tr{g}"
        items[key] = [(f"tr{r.id}", r.image, r.mask) for r in rows.sort_values("id").itertuples()]
        rep = rows[rows["copy"] == val_copy]
        rep = rep.iloc[0] if len(rep) else rows.sort_values("copy").iloc[0]
        reps[key] = (f"tr{rep['id']}", rep["image"], rep["mask"])  # rep.mask would be Series.mask()
        find(key)
        for t in set(rows.loc[rows.test_image, "test_match"]):
            union(key, f"te{int(t)}")

    lesions = {}
    for k in sorted(items, key=lambda k: (k[:2] != "te", int(k[2:]))):  # test-folder members first
        root_k = find(k)
        L = lesions.setdefault(root_k, dict(members=[], rep=None, parts=[]))
        L["members"] += items[k]
        L["parts"].append(k)
        if L["rep"] is None:
            L["rep"] = reps[k]  # test-folder image if any, else the train val_copy
    merged = {k: v["parts"] for k, v in lesions.items() if len(v["parts"]) > 1}

    keys = sorted(lesions)
    random.Random(split_seed).shuffle(keys)
    n_test = int(round(len(keys) * test_frac))
    n_val = int(round(len(keys) * val_frac))
    part = dict(test=keys[:n_test], val=keys[n_test:n_test + n_val], train=keys[n_test + n_val:])
    splits = dict(
        train=[m for k in sorted(part["train"]) for m in lesions[k]["members"]],
        val=[lesions[k]["rep"] for k in sorted(part["val"])],
        test=[lesions[k]["rep"] for k in sorted(part["test"])],
    )
    files = [p for k in ("train", "val", "test") for _, p, _ in splits[k]]
    assert len(files) == len(set(files)), "a file is used twice"
    has_test = lambda k: any(p.startswith("te") for p in lesions[k]["parts"])
    splits["info"] = dict(
        root=os.path.abspath(root), split_mode="random_pooled", val_copy=int(val_copy),
        test_frac=test_frac, val_frac=val_frac, split_seed=split_seed,
        n_lesions=len(keys), n_train=len(splits["train"]), n_val=len(splits["val"]),
        n_test=len(splits["test"]), train_lesions=len(part["train"]), val_lesions=len(part["val"]),
        test_lesions=len(part["test"]), merged_lesions=len(merged),
        dropped_planted_test_copies=int(planted.sum()),
        excluded_items=int((planted | audit.group_inconsistent).sum()),
        lesion_source={p: {"from_test_folder": sum(map(has_test, ks)),
                           "from_train_folder_only": sum(not has_test(k) for k in ks)}
                       for p, ks in part.items()})
    splits["lesions"] = {k: dict(parts=v["parts"], images=[m[0] for m in v["members"]])
                         for k, v in sorted(lesions.items())}
    splits["partition"] = {k: sorted(v) for k, v in part.items()}
    return splits


def save_manifest(splits, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:  # write fully, then rename: never leaves a half-written manifest
        json.dump(splits, f, indent=1)
    os.replace(tmp, path)
