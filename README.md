# RAFM-TransLite

PyTorch implementation and trained checkpoints for RAFM-TransLite skin-lesion
segmentation. The repository includes training code, a standalone evaluation
script, result summaries, and best-validation checkpoints for ISIC 2016, 2017,
and 2018. It does **not** include ISIC or PH2 image/mask datasets.

This is research code, not a medical device or a clinically validated system.
No software license has been selected yet; until a license is added, reuse and
redistribution of the code are not granted.

## Repository contents

- `train.py`, `scripts/`: training and experiment utilities
- `test.py`: evaluate a saved checkpoint without running training
- `rafm/`: model, data loading, metrics, and training implementation
- `model_weights/README.md`: checkpoint index and SHA-256 checksums
- `RAFM_3seeds_bestonly_outputs/`: best/last checkpoints and recorded ISIC results
- `RAFM_3seeds_bestonly_PH2_outputs/`: PH2 result tables and figures; PH2 input
  images and masks are not included

## Setup

The checked-in `requirements.txt` pins a CUDA-enabled PyTorch build for NVIDIA
GPU training. Install it in a compatible Linux/NVIDIA environment:

```bash
python -m pip install -r requirements.txt
```

For CPU or Apple Silicon evaluation, install a PyTorch build appropriate for
your platform, then install the remaining packages from `requirements.txt`
without its CUDA-specific PyTorch pin and extra index setting.

## Data

Obtain each dataset from its official source and follow its terms of use. Keep
the data outside this repository. For official ISIC folder-based loading, the
data root should contain the applicable partitions in either `images/` and
`masks/` folders or `x/` and `y/` folders:

```text
ISIC2017/
  train/images/  train/masks/
  val/images/    val/masks/
  test/images/   test/masks/
```

ISIC 2016 and ISIC 2018 training create an internal validation split from the
training partition; ISIC 2017 uses its official validation partition. PH2 is
for external evaluation only and must not be used to fit or select checkpoints.

## Train

Example for ISIC 2017, using one NVIDIA GPU:

```bash
python train.py \
  --data-root /path/to/ISIC2017 \
  --dataset-name isic2017 \
  --seeds 42 123 2024 \
  --gpus 0
```

See `python train.py --help` for the supported datasets, options, and defaults.
Training writes checkpoints and run metadata under `runs/` by default. To use
the precomputed manifest workflow instead, see
[`scripts/train_from_manifest.py`](scripts/train_from_manifest.py).

## Evaluate a checkpoint

Evaluate the official test partition without training:

```bash
python test.py \
  --checkpoint RAFM_3seeds_bestonly_outputs/3_training_runs/isic2017/rafm_translite/seed42/best.pt \
  --data-root /path/to/ISIC2017 \
  --dataset-name isic2017 \
  --output-dir evaluation/isic2017_seed42
```

The evaluator uses the threshold stored in the checkpoint (0.5 if it is absent).
It writes `metrics.json` and `per_image.csv` to the output directory. The data
root must have a `test/` partition. To evaluate another dataset layout, provide
a CSV manifest with `id,image,mask` columns instead; image and mask paths may be
absolute or relative to the manifest:

```bash
python test.py \
  --checkpoint /path/to/best.pt \
  --manifest /path/to/test_pairs.csv \
  --dataset-name PH2 \
  --output-dir evaluation/ph2_seed42
```

## Checkpoints and results

The nine `best.pt` checkpoints were selected by validation loss, one for each
ISIC training dataset and seed (42, 123, 2024). They are stored under
`RAFM_3seeds_bestonly_outputs/3_training_runs/`; their exact paths and hashes
are listed in [`model_weights/README.md`](model_weights/README.md). `last.pt`
files are retained alongside them as end-of-run checkpoints.

The recorded ISIC metrics are in
[`RAFM_3seeds_bestonly_outputs/README.md`](RAFM_3seeds_bestonly_outputs/README.md).
The PH2 metrics are in
[`RAFM_3seeds_bestonly_PH2_outputs/README.md`](RAFM_3seeds_bestonly_PH2_outputs/README.md).
PH2 data must be obtained separately; the PH2 notebook reads a user-supplied
dataset and creates a local cache that is excluded from version control.
