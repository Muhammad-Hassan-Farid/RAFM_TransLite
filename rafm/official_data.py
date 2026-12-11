"""Strict split handling for the official ISIC datasets and external PH2 evaluation.

The paper specifies these *dataset roles*, not an exact on-disk folder naming convention:
 ISIC 2016: 900 official training -> 810/90 internal train/val; 379 official test.
 ISIC 2017: 1250 train, 150 OFFICIAL validation, 600 test.
 ISIC 2018: 2594 official training -> 2335/259 internal train/val; 1000 test.
 PH2: 200 external test images only; NEVER used to fit or choose weights.

This module does NOT download data or verify that a folder is an official archive.
For external PH2/alternate layouts use the CSV manifest reader.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path


EXPECTED_COUNTS = {
    'isic2016': {'train': 810, 'val': 90, 'test': 379},
    'isic2017': {'train': 1250, 'val': 150, 'test': 600},
    'isic2018': {'train': 2335, 'val': 259, 'test': 1000},
    'ph2': {'test': 200},
}
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
MASK_SUFFIXES = ('_segmentation', '_mask', '_groundtruth', '_gt', '_lesion')


def _stem_of_mask(p: Path) -> str:
    s = p.stem
    lower = s.lower()
    for suffix in MASK_SUFFIXES:
        if lower.endswith(suffix):
            return s[:-len(suffix)]
    return s


def _partition_directories(root: Path, split: str):
    split_root = root / split
    for images, masks in [(split_root/'images', split_root/'masks'),
                          (split_root/'x', split_root/'y'),
                          (split_root/'images', split_root/'labels')]:
        if images.is_dir() and masks.is_dir():
            return images, masks
    raise FileNotFoundError(f'{split}: expected {split_root}/images and masks, or x and y')


def list_partition(root, split):
    """Pair arbitrary filename stems, including ISIC_0000000 and *_segmentation."""
    imdir, mdir = _partition_directories(Path(root), split)
    def scan(d, mask=False):
        out = {}
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            stem = _stem_of_mask(p) if mask else p.stem
            if stem in out:
                raise ValueError(f'Duplicate {stem} in {d}: {p} and {out[stem]}')
            out[stem] = str(p.resolve())
        return out
    images, masks = scan(imdir), scan(mdir, mask=True)
    if set(images) != set(masks):
        only_im = sorted(set(images)-set(masks))[:8]
        only_mask = sorted(set(masks)-set(images))[:8]
        raise ValueError(f'{split} image/mask mismatch: images only={only_im}, masks only={only_mask}')
    if not images:
        raise ValueError(f'No image/mask pairs in {imdir}')
    return [(stem, images[stem], masks[stem]) for stem in sorted(images)]


def make_official_splits(root, dataset_name='isic2018', split_seed=42, val_frac=0.1,
                         enforce_counts=False):
    """Never borrow from the official test partition for validation or training."""
    ds = dataset_name.lower()
    if ds not in ('isic2016','isic2017','isic2018'):
        raise ValueError('Only ISIC datasets can be used for training: PH2 is external test only')
    train_all = list_partition(root, 'train')
    test = list_partition(root, 'test')
    if ds == 'isic2017':
        val = list_partition(root, 'val')
        train = train_all
        source = 'official'
    else:
        if not 0 < val_frac < 1:
            raise ValueError('Internal val fraction must be between 0 and 1')
        n_val = int(round(len(train_all)*val_frac))
        if not 0 < n_val < len(train_all):
            raise ValueError('Internal validation would be empty or exhaust training')
        keys = list(range(len(train_all)))
        random.Random(split_seed).shuffle(keys)
        selected = set(keys[:n_val])
        train = [p for i,p in enumerate(train_all) if i not in selected]
        val = [p for i,p in enumerate(train_all) if i in selected]
        source = 'internal_from_official_train'
    out = dict(train=train, val=val, test=test, val_source=source,
               dataset_name=ds, split_seed=split_seed)
    audit_official_splits(out, dataset_name=ds, enforce_counts=enforce_counts)
    return out


def audit_official_splits(splits, dataset_name=None, enforce_counts=False):
    """Assert no duplicate image identifiers and no file overlaps across partitions."""
    sets = {name:{str(row[0]) for row in splits[name]} for name in ('train','val','test')}
    paths = {name:{str(Path(row[1]).resolve()) for row in splits[name]} for name in ('train','val','test')}
    for a,b in [('train','val'), ('train','test'), ('val','test')]:
        if sets[a] & sets[b] or paths[a] & paths[b]:
            raise ValueError(f'Leakage: {a} overlaps with {b}')
    counts = {name:len(splits[name]) for name in sets}
    if enforce_counts and dataset_name:
        expected=EXPECTED_COUNTS[dataset_name]
        if counts!=expected:
            raise ValueError(f'Partition counts {counts} do not match manuscript {expected}; '
                             'inspect files and protocol instead of ignoring the mismatch')
    return {'counts':counts,'validation_source':splits.get('val_source'),
            'verified_leakage_free_ids':True,
            'official_dataset_identity_verified':False}


def load_pairs_csv(path):
    """CSV with id,image,mask columns; relative paths resolved next to CSV."""
    p=Path(path).resolve()
    with p.open(newline='') as f:
        reader=csv.DictReader(f)
        if not {'id','image','mask'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV must contain id,image,mask')
        rows=[]
        for row in reader:
            x=Path(row['image']); y=Path(row['mask'])
            if not x.is_absolute(): x=p.parent/x
            if not y.is_absolute(): y=p.parent/y
            if not (x.is_file() and y.is_file()):
                raise FileNotFoundError(f'Image or mask missing for {row["id"]}: {x}, {y}')
            rows.append((row['id'],str(x.resolve()),str(y.resolve())))
        if len({row[0] for row in rows})!=len(rows):
            raise ValueError('Duplicate image ids in manifest')
        if not rows: raise ValueError('Manifest has no images')
        return rows
