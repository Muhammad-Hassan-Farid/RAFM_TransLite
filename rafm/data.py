"""ISIC 2018 (pre-resized 256x256) data loading with a leakage-safe validation split.

Folder layout:
    ISIC2018_256x256/train/x/{id}.jpg   train/y/{id}.tiff
    ISIC2018_256x256/test/x/{id}.jpg    test/y/{id}.tif

The provided train folder is PRE-AUGMENTED 3x (verified on the data):
    ids 1 .. N            originals
    ids N+1 .. 2N         brightness-adjusted copies of 1..N (same masks)
    ids 2N+1 .. 3N        vertical flips of 1..N
so image i, i+N and i+2N form one "group". The validation split is therefore drawn by
GROUP: a held-out group contributes only its original image to validation, and none of
its three copies is used for training.
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _ids(folder):
    return sorted(int(os.path.splitext(f)[0]) for f in os.listdir(folder)
                  if not f.startswith("."))


def _find(folder, stem, exts):
    for e in exts:
        p = os.path.join(folder, f"{stem}{e}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{folder}/{stem}.*")


def list_pairs(root, split):
    """Return [(id, image_path, mask_path)] for 'train' or 'test'."""
    xdir, ydir = os.path.join(root, split, "x"), os.path.join(root, split, "y")
    xi, yi = _ids(xdir), _ids(ydir)
    if xi != yi:
        raise ValueError(f"{split}: image ids and mask ids differ")
    return [(i, _find(xdir, i, [".jpg", ".png"]), _find(ydir, i, [".tiff", ".tif", ".png"]))
            for i in xi]


def make_splits(root, val_frac=0.10, split_seed=42, n_copies=3):
    """Group-aware train/val split + test list.

    Returns dict with lists of (id, img, mask) for 'train', 'val', 'test' and the
    group bookkeeping used by `check_splits`.
    """
    train_all = list_pairs(root, "train")
    test = list_pairs(root, "test")
    n_total = len(train_all)
    if n_total % n_copies:
        raise ValueError(f"{n_total} train images is not a multiple of {n_copies}")
    n_orig = n_total // n_copies
    by_id = {i: (i, x, y) for i, x, y in train_all}

    groups = list(range(1, n_orig + 1))
    rng = random.Random(split_seed)
    rng.shuffle(groups)
    n_val = int(round(val_frac * n_orig))
    val_groups = sorted(groups[:n_val])
    train_groups = sorted(groups[n_val:])

    train = [by_id[g + c * n_orig] for g in train_groups for c in range(n_copies)]
    val = [by_id[g] for g in val_groups]  # originals only
    return dict(train=train, val=val, test=test, n_orig=n_orig, n_copies=n_copies,
                train_groups=train_groups, val_groups=val_groups)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_image(path):
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask(path):
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


class SegDataset(Dataset):
    """Returns (image float[3,H,W] in [0,1], mask float[1,H,W] in {0,1}, id).

    augment=True adds random flips / 90-degree rotations on the fly (OFF by default,
    because the training folder is already augmented).
    cache=True keeps all decoded arrays in RAM (~1.3 GB for the full train set).
    """

    def __init__(self, items, size=256, augment=False, cache=False):
        self.items, self.size, self.augment = items, size, augment
        self._cache = {} if cache else None

    def __len__(self):
        return len(self.items)

    def _load(self, idx):
        if self._cache is not None and idx in self._cache:
            return self._cache[idx]
        i, xp, yp = self.items[idx]
        x, y = load_image(xp), load_mask(yp)
        if x.shape[:2] != (self.size, self.size):
            x = np.asarray(Image.fromarray(x).resize((self.size, self.size), Image.BILINEAR))
            y = np.asarray(Image.fromarray(y).resize((self.size, self.size), Image.NEAREST))
        if self._cache is not None:
            self._cache[idx] = (x, y)
        return x, y

    def preload(self, threads=16):
        """Decode every item into the RAM cache now (before DataLoader workers fork, so
        they share it copy-on-write instead of each decoding and caching its own copy)."""
        from concurrent.futures import ThreadPoolExecutor
        if self._cache is None:
            self._cache = {}
        with ThreadPoolExecutor(threads) as ex:
            for idx, xy in zip(range(len(self)), ex.map(self._load, range(len(self)))):
                self._cache[idx] = xy
        return self

    def __getitem__(self, idx):
        x, y = self._load(idx)
        if self.augment:
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[::-1], y[::-1]
            k = random.randint(0, 3)
            x, y = np.rot90(x, k), np.rot90(y, k)
        x = torch.from_numpy(np.ascontiguousarray(x).copy()).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(y).copy())[None].float()
        return x, y, self.items[idx][0]


# --------------------------------------------------------------------------- #
# Sanity checks
# --------------------------------------------------------------------------- #
def _thumb(path, s=32):
    return np.asarray(Image.open(path).convert("L").resize((s, s), Image.BILINEAR), dtype=np.float32)


def check_splits(splits, n_dup_check=None, dup_thresh=2.0, verbose=True):
    """Verify the split is leakage-free. Raises AssertionError on any violation.

    Checks
      1. group structure: copy i+2N is the exact vertical flip of i, and i+N has the
         same mask as i (checked on a sample of groups)
      2. no group id appears in both train and val; val holds only originals
      3. no file is used twice across train / val / test
      4. every test image is compared with every train/val original (and their flips /
         rotations) for near-duplicates (mean abs diff on 32x32 grey thumbnails)
      5. image/mask stats per split (lesion pixel fraction)
    """
    rep = {}
    N, C = splits["n_orig"], splits["n_copies"]
    tr, va, te = splits["train"], splits["val"], splits["test"]
    by_id = {i: (x, y) for i, x, y in tr + va}

    # 1. group structure (sample)
    rng = random.Random(0)
    sample = rng.sample(splits["train_groups"], min(30, len(splits["train_groups"])))
    flip_err, mask_err = 0.0, 0
    for g in sample:
        a = load_image(by_id[g][0]).astype(np.float32)
        if C >= 3:
            b = load_image(by_id[g + 2 * N][0]).astype(np.float32)
            flip_err = max(flip_err, float(np.abs(a[::-1] - b).mean()))
        if C >= 2:
            mask_err += int((load_mask(by_id[g][1]) != load_mask(by_id[g + N][1])).sum() > 0)
    rep["copy3_is_vflip_max_err"] = flip_err
    rep["copy2_mask_mismatch"] = mask_err
    assert flip_err < 3.0, "copy 3 is not a vertical flip of the original -> group layout differs"
    assert mask_err == 0, "copy 2 masks differ from originals -> group layout differs"

    # 2. group disjointness
    tg, vg = set(splits["train_groups"]), set(splits["val_groups"])
    assert not (tg & vg), "group in both train and val"
    assert len(tg) + len(vg) == N
    train_groups_seen = {((i - 1) % N) + 1 for i, _, _ in tr}
    assert train_groups_seen == tg
    assert all(i <= N for i, _, _ in va), "val must contain originals only"
    assert not ({((i - 1) % N) + 1 for i, _, _ in va} & train_groups_seen), "val group leaks into train"

    # 3. no file reuse
    files = [x for _, x, _ in tr + va + te]
    assert len(files) == len(set(files)), "a file is used twice"

    # 4. test vs train/val near-duplicates (all 8 dihedral transforms)
    origs = [by_id[g][0] for g in range(1, N + 1)]
    bank = np.stack([_thumb(p) for p in origs])
    tests = te if n_dup_check is None else te[:n_dup_check]
    nearest = []
    for _, xp, _ in tests:
        t = _thumb(xp)
        best = np.inf
        for k in range(4):
            for v in (t, t[::-1]):
                r = np.rot90(v, k)
                best = min(best, float(np.abs(bank - r).mean((1, 2)).min()))
        nearest.append(best)
    nearest = np.array(nearest)
    rep["test_nearest_train_dist_min"] = float(nearest.min())
    rep["test_nearest_train_dist_median"] = float(np.median(nearest))
    rep["test_near_duplicates"] = int((nearest < dup_thresh).sum())

    # 5. stats
    for name, items in (("train", tr), ("val", va), ("test", te)):
        fr = [load_mask(y).mean() for _, _, y in items[:: max(1, len(items) // 300)]]
        rep[f"{name}_n"] = len(items)
        rep[f"{name}_lesion_frac_mean"] = float(np.mean(fr))
    rep["train_groups"], rep["val_groups"] = len(tg), len(vg)

    if verbose:
        print(f"Originals (groups): {N}  x {C} copies = {N * C} train-folder images")
        print(f"train : {rep['train_n']:5d} images  ({rep['train_groups']} groups x {C} copies)")
        print(f"val   : {rep['val_n']:5d} images  ({rep['val_groups']} groups, originals only)")
        print(f"test  : {rep['test_n']:5d} images")
        print(f"[ok] copy 3 == vflip(original): max abs err {flip_err:.3f}")
        print(f"[ok] copy 2 masks == original masks on {len(sample)} sampled groups")
        print("[ok] train / val groups disjoint, val = originals only, no file reused")
        print(f"test -> nearest train/val original (32px grey, 8 flips/rots): "
              f"min {rep['test_nearest_train_dist_min']:.2f}, median {rep['test_nearest_train_dist_median']:.2f}; "
              f"{rep['test_near_duplicates']} test images below {dup_thresh} (possible duplicates)")
        print("lesion pixel fraction: " + ", ".join(
            f"{s} {rep[s + '_lesion_frac_mean']:.3f}" for s in ("train", "val", "test")))
    return rep
