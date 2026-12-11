# Pretrained checkpoints

The nine recommended inference checkpoints are the `best.pt` files selected by
validation loss. Each was trained on the corresponding ISIC dataset with the
listed seed. The files are kept with the training records rather than duplicated
here:

| Training dataset | Seed | Checkpoint |
| --- | ---: | --- |
| ISIC 2016 | 42 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2016/rafm_translite/seed42/best.pt) |
| ISIC 2016 | 123 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2016/rafm_translite/seed123/best.pt) |
| ISIC 2016 | 2024 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2016/rafm_translite/seed2024/best.pt) |
| ISIC 2017 | 42 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2017/rafm_translite/seed42/best.pt) |
| ISIC 2017 | 123 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2017/rafm_translite/seed123/best.pt) |
| ISIC 2017 | 2024 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2017/rafm_translite/seed2024/best.pt) |
| ISIC 2018 | 42 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2018/rafm_translite/seed42/best.pt) |
| ISIC 2018 | 123 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2018/rafm_translite/seed123/best.pt) |
| ISIC 2018 | 2024 | [best.pt](../RAFM_3seeds_bestonly_outputs/3_training_runs/isic2018/rafm_translite/seed2024/best.pt) |

Verify the files from the repository root with:

```bash
shasum -a 256 -c model_weights/SHA256SUMS
```

Evaluate a checkpoint with the standalone [`test.py`](../test.py) script. See
the repository [README](../README.md) for setup and data layout instructions.
