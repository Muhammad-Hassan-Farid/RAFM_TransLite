"""Cross-seed summary of test results (Table 5 format). Training itself is in rafm/ddp.py."""
import pandas as pd

METRICS = ("acc", "dice", "jaccard", "sens", "spec")


def summarize(results, prefix="mean_"):
    """Per-seed table and mean / SD over seeds of the test metrics."""
    rows = pd.DataFrame([{**{k[len(prefix):]: v for k, v in r["test"].items() if k.startswith(prefix)},
                          "seed": r["seed"]} for r in results]).set_index("seed")[list(METRICS)]
    if len(rows) > 1:
        summary = rows.agg(["mean", "std"]).T
        summary["mean ± SD"] = summary.apply(lambda s: f"{s['mean']:.4f} ± {s['std']:.4f}", axis=1)
    else:  # one seed: SD is undefined, so report the value only (no NaN)
        summary = rows.agg(["mean"]).T
        summary["mean ± SD"] = summary["mean"].map(lambda v: f"{v:.4f}")
    return rows, summary
