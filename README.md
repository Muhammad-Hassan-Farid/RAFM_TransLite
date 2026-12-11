# RAFM-TransLite — reviewer-essential ablations (one seed)

This package contains **only 12** controlled experiments on ISIC 2017, run once each with **seed 42**. The final RAFM-TransLite model is unchanged (811,091 trainable parameters). The script creates original results by training the provided code; **it does not contain trained weights or invented Dice values.**

## 1. Prepare data

Use the same official ISIC 2017 training, validation and test partitions as in the revised manuscript:

```
ISIC2017_official/
  train/images/        train/masks/
  val/images/          val/masks/
  test/images/         test/masks/
```

Masks must match input image IDs (see `data/README.md`). For a manuscript-consistent comparison, use the actual official split rather than a random 2017 split.

## 2. Install dependencies

`requirements.txt` installs the GPU (CUDA 13.2) build of PyTorch, `torch==2.15.0+cu132`, from the PyTorch package index. It needs an NVIDIA driver that supports CUDA 13.2:

```bash
python -m pip install -r requirements.txt
```

## 3. Run all 12 experiments with ONE command

From the extracted folder, execute:

```bash
python RUN_REVIEWER_ABLATIONS.py --data-root /path/to/ISIC2017_official
```

The program uses GPU 0, batch size 24, image size 256 x 256, Adam (LR 0.001), maximum 200 epochs with validation early stopping, fixed 0.5 threshold, BCE+Dice (0.5/0.5), the same split for all variants, and seed 42. It runs experiments **sequentially**, not concurrently. Completed jobs are reused on restart when the recorded configuration hash matches.

If your GPU requires reduced memory, you may add `--batch-size 12`, but then **run all 12 with that same batch size** and report it; such results will not match the original batch-24 protocol.

For a no-training check first: `python RUN_REVIEWER_ABLATIONS.py --smoke-test`.

## 4. Which 12 experiments?

**Six existing manuscript comparisons:** `baseline`, `baseline_raam`, `baseline_rafm`, `raam_swin`, `rafm_swin`, `rafm_translite`.

**Six additional controls requested by the reviewers:**

| Code name | Reviewer question addressed |
|---|---|
| `skip_conv3` | Is an ordinary skip convolution sufficient? |
| `skip_cbam` | Does established channel-spatial attention match RAFM? |
| `rafm_no_region` | Does the regional component contribute? |
| `rafm_no_global` | Does global context contribute? |
| `rafm_dwconv3` | Can a convolutional bottleneck replace FMTB? |
| `rafm_deep_only` | Does modulation at all skip levels matter? |

All model comparisons use identical training and evaluation settings apart from their specified architecture. Parameter counts may differ, and all differences are reported.

## 5. Outputs

The single runner produces these files in `ablation_outputs/`:

- `experiment_plan.csv` — configurations, seed, parameter counts and hashes
- `jobs/<experiment>/.../seed42/best.pt` — best validation-selected checkpoint
- `jobs/<experiment>/.../seed42/results.json` and `test_per_image.csv` — measured metrics
- `jobs/<experiment>/efficiency_profile.json` — measured GFLOPs, GPU/CPU latency and peak allocated CUDA memory
- `analysis/latex_ablation_table.tex`, `single_seed_results.csv`, `paired_case_statistics.csv` — tabulated results and paired test-case analyses
- `jobs/<experiment>/.../seed42/boundary/` and `qualitative/` — boundary scores and traceable masks/feature responses for selected variants

The per-image statistics are **conditional on the one trained seed**; no across-seed standard deviations can be inferred. Compare the new 12-run table against **new results generated from this package**, not against historical model counts or scores from an earlier implementation.

## Important

This package focuses only on **architectural reviewer comments**. It does **not** retrain the nine literature-comparison methods or resolve historical PH2 checkpoint identifiers. Clinical deployment is not established by these ablations.
