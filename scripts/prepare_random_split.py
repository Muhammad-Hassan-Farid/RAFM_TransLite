"""Random train/val/test split of data/ISIC2017_256x256 (NOT the official ISIC split).

Source layout:
    train/x/<id>.png, train/y/<id>.png    N originals x --n-copies augmented versions:
                                          id i is an original (1..N); i+N, i+2N, ... are its
                                          copies (darker, flipped, brighter, ...)
    test/x/<id>.jpg,  test/y/<id>.tif     originals, no copies

All images are loaded, grouped by original (an original + its copies = one lesion), and
the lesions are randomly shuffled with --split-seed:
    test  = --test-frac of the originals              (originals only)
    val   = --val-frac of the remaining originals     (originals only)
    train = the rest, plus the augmented copies of those originals that have them
Splitting is done per ORIGINAL, so an image and its augmented copies never end up in
different partitions (no leakage). Output is in the folder layout the runner reads:
    <out>/{train,val,test}/{images,masks}

Usage:
    python scripts/prepare_isic2017_random_split.py
"""
import argparse
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ids(d):
    return {int(f.stem): f for f in d.iterdir() if f.is_file() and f.stem.isdigit()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=ROOT / "data" / "ISIC2017_256x256")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "ISIC_random_split")
    p.add_argument("--n-copies", type=int, default=6)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of the non-test originals")
    p.add_argument("--split-seed", type=int, default=42)
    a = p.parse_args()

    tx, ty = ids(a.src / "train" / "x"), ids(a.src / "train" / "y")
    sx, sy = ids(a.src / "test" / "x"), ids(a.src / "test" / "y")
    assert set(tx) == set(ty) and set(sx) == set(sy), "image/mask ids differ"
    assert len(tx) % a.n_copies == 0
    n = len(tx) // a.n_copies
    assert set(tx) == set(range(1, len(tx) + 1)), "train ids are not contiguous"

    # One entry per original: (unique name, [(image, mask), ...] with original first)
    groups = []
    for g in range(1, n + 1):
        members = [(f"tr{g + c * n}", tx[g + c * n], ty[g + c * n]) for c in range(a.n_copies)]
        groups.append((f"tr{g}", members))
    for i in sorted(sx):
        groups.append((f"te{i}", [(f"te{i}", sx[i], sy[i])]))

    order = list(range(len(groups)))
    random.Random(a.split_seed).shuffle(order)
    n_test = int(round(len(groups) * a.test_frac))
    rest = order[n_test:]
    n_val = int(round(len(rest) * a.val_frac))
    parts = dict(test=order[:n_test], val=rest[:n_val], train=rest[n_val:])

    if a.out.exists():
        shutil.rmtree(a.out)
    counts = {}
    for split, idx in parts.items():
        (a.out / split / "images").mkdir(parents=True)
        (a.out / split / "masks").mkdir(parents=True)
        k = 0
        for j in sorted(idx):
            members = groups[j][1] if split == "train" else groups[j][1][:1]  # val/test: originals only
            for name, img, msk in members:
                shutil.copy2(img, a.out / split / "images" / f"{name}{img.suffix}")
                shutil.copy2(msk, a.out / split / "masks" / f"{name}{msk.suffix}")
                k += 1
        counts[split] = k

    manifest = dict(
        source=str(a.src), split_seed=a.split_seed, test_frac=a.test_frac, val_frac=a.val_frac,
        originals_total=len(groups),
        originals=dict(train=len(parts["train"]), val=len(parts["val"]), test=len(parts["test"])),
        images=counts,
        members={s: sorted(groups[j][0] for j in idx) for s, idx in parts.items()},
        note="Random split of pooled originals (official ISIC train+test). NOT the official "
             "ISIC 2017 partition. Augmented copies are in train only, with their original.")
    (a.out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("originals:", manifest["originals"], "| images:", counts, "->", a.out)


if __name__ == "__main__":
    main()
