#!/usr/bin/env python3
"""Evaluate a RAFM checkpoint on a test partition or an id,image,mask CSV manifest."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch

from rafm.data import SegDataset
from rafm.engine import evaluate, get_device, make_loader
from rafm.model import build_model
from rafm.official_data import list_partition, load_pairs_csv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument(
        "--data-root",
        type=Path,
        help="dataset root containing test/images + test/masks (or test/x + test/y)",
    )
    data.add_argument(
        "--manifest",
        type=Path,
        help="CSV with id,image,mask columns; relative paths resolve beside the CSV",
    )
    parser.add_argument("--dataset-name", default=None, help="label recorded in metrics.json")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_results"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override the checkpoint threshold (default: checkpoint value, or 0.5)",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    return args


def select_device(name):
    if name == "auto":
        return get_device()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested, but MPS is not available")
    return torch.device(name)


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Checkpoint must contain a 'model' state dict")
    variant = checkpoint.get("variant")
    if not isinstance(variant, str):
        raise ValueError("Checkpoint is missing its model 'variant' metadata")
    model_kwargs = checkpoint.get("model_kwargs", {})
    if not isinstance(model_kwargs, dict):
        raise ValueError("Checkpoint 'model_kwargs' must be a dictionary")

    if args.manifest is not None:
        items = load_pairs_csv(args.manifest)
        dataset_label = args.dataset_name or args.manifest.stem
    else:
        items = list_partition(args.data_root, "test")
        dataset_label = args.dataset_name or args.data_root.name
    if not items:
        raise ValueError("No image/mask pairs found to evaluate")

    experiment = checkpoint.get("experiment", {})
    checkpoint_threshold = (
        experiment.get("threshold", 0.5) if isinstance(experiment, dict) else 0.5
    )
    threshold = args.threshold if args.threshold is not None else float(checkpoint_threshold)
    if not 0 <= threshold <= 1:
        raise ValueError(f"Checkpoint threshold is outside [0, 1]: {threshold}")

    device = select_device(args.device)
    model = build_model(variant, **model_kwargs)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)

    dataset = SegDataset(items)
    loader = make_loader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    metrics, per_image = evaluate(
        model, loader, device, thr=threshold, return_per_image=True
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(args.output_dir / "per_image.csv", index=False)
    summary = {
        "dataset": dataset_label,
        "split": "test",
        "checkpoint": args.checkpoint.name,
        "variant": variant,
        "seed": checkpoint.get("seed"),
        "threshold": threshold,
        "n_images": len(items),
        "device": str(device),
        "metrics": metrics,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
