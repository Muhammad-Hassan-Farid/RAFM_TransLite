#!/usr/bin/env python3
"""Summarize completed ablations, including single-seed case-paired comparisons.

All measurements are loaded from real predictions. For a single training seed,
paired case bootstrap confidence intervals quantify case-to-case variation
conditional on that seed; they do NOT quantify training-seed variability.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from ablation.registry import all_experiments
from rafm.model import count_params, build_model

METRICS = ("dice", "jaccard", "acc", "sens", "spec")


def latex_escape(s):
    return s.replace('_', r'\_').replace('%', r'\%')


def per_case_matrix(runs_dir, exp_id, variant):
    """Return image-level seed-average Dice, restricted to cases in all available seeds."""
    path = Path(runs_dir) / "jobs" / exp_id / variant
    frames = []
    for f in sorted(path.glob("seed*/test_per_image.csv")):
        df = pd.read_csv(f, dtype={"id": str})
        if df["id"].duplicated().any() or not {"id", "dice"}.issubset(df.columns):
            raise ValueError(f"Duplicate ids / missing metrics in {f}")
        s = f.parent.name
        frames.append(df[["id", "dice"]].rename(columns={"dice": s}).set_index("id"))
    if not frames:
        return pd.DataFrame()
    mat = pd.concat(frames, axis=1, join="inner").sort_index()
    if mat.empty:
        raise ValueError(f"No aligned cases across seeds for {exp_id}")
    return mat


def empirical_paired(a, b, boots=2000, permutations=5000, seed=2026):
    """A and B are paired image-level Dice values, conditional on the available trained seeds."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    n = d.size
    mean = float(d.mean())
    # Resample cases, not individual seed-case rows (avoids pseudoreplication).
    b_means = np.empty(boots)
    for k in range(boots):
        b_means[k] = d[rng.integers(0, n, n)].mean()
    ci = np.quantile(b_means, [0.025, 0.975])
    extreme = 0
    for _ in range(permutations):
        randomized = d * rng.choice([-1., 1.], size=n)
        extreme += abs(randomized.mean()) >= abs(mean)
    p = (extreme + 1) / (permutations + 1)
    return dict(n_cases=n, mean_delta_dice=mean, ci95_lower=float(ci[0]),
                ci95_upper=float(ci[1]), permutation_p_two_sided=float(p),
                method="paired case bootstrap CI; paired sign-flip permutation p; case means over matched seeds")


def summary(root):
    root = Path(root)
    out = root / "analysis"
    out.mkdir(exist_ok=True, parents=True)
    specs = all_experiments()
    rows = []
    run_rows = []
    profiles = []
    for exp in specs:
        d = root / "jobs" / exp.id
        if not d.is_dir():
            continue
        per_run = []
        for sf in sorted((d / exp.variant).glob("seed*/results.json")):
            res = json.loads(sf.read_text())
            seed_dir = sf.parent
            # It is only a completed run if checkpoint and prediction file exist.
            if not (seed_dir / "best.pt").exists() or not (seed_dir / "test_per_image.csv").exists():
                continue
            rec = {"experiment": exp.id, "family": exp.family, "variant": exp.variant,
                   "seed": res["seed"], "parameters": count_params(build_model(exp.variant)),
                   "checkpoint": str(seed_dir / "best.pt")}
            for metric in METRICS:
                rec[metric] = res["test"][f"mean_{metric}"]
                rec["global_" + metric] = res["test"][f"global_{metric}"]
            per_run.append(rec)
            run_rows.append(rec)
        if not per_run:
            continue
        st = {"experiment": exp.id, "family": exp.family, "variant": exp.variant,
              "parameters": per_run[0]["parameters"], "n_seeds": len(per_run),
              "seeds": ",".join(str(r["seed"]) for r in per_run)}
        for metric in METRICS:
            values = np.array([r[metric] for r in per_run], dtype=float)
            st[metric + "_mean"] = float(values.mean())
            st[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        rows.append(st)
        profile = d / "efficiency_profile.json"
        if profile.exists():
            data = json.loads(profile.read_text())
            for info in data.get("results", []):
                profiles.append({"experiment": exp.id, "variant": exp.variant,
                    "device": info.get("device_argument"),
                    "gflops": info.get("GFLOPs"), "gmacs": info.get("GMACs"),
                    "latency_ms": info.get("latency_ms_per_image_mean"),
                    "peak_memory_allocated_mib": info.get("cuda_peak_memory", {}).get("max_memory_allocated_mib")})
    sr = pd.DataFrame(rows)
    rr = pd.DataFrame(run_rows)
    if rr.empty:
        print("No finished results yet; only an experiment plan exists. No tables invented.")
        return
    rr.to_csv(out / "raw_single_seed_metrics.csv", index=False)
    sr = sr.drop(columns=[c for c in sr.columns if c.endswith("_sd")])
    sr.to_csv(out / "single_seed_results.csv", index=False)
    if profiles:
        pd.DataFrame(profiles).to_csv(out / "efficiency.csv", index=False)
    with (out / "latex_ablation_table.tex").open("w") as f:
        f.write("% NEWLY MEASURED RESULTS from completed runs only. Not historical published values.\n")
        f.write("% Fixed single training seed; Dice/IoU are per-image macro averages.\n")
        f.write(r"\begin{tabular}{lrrrr}" + "\n" + r"\toprule" + "\n")
        f.write(r"Configuration & Params (M) & Dice & Jaccard & Seed \\" + "\n" + r"\midrule" + "\n")
        for _, x in sr.iterrows():
            f.write(f"{latex_escape(x['experiment'])} & {x['parameters']/1e6:.3f} & "
                    f"{x['dice_mean']:.4f} & {x['jaccard_mean']:.4f} & 42 "
                    + r"\\" + "\n")
        f.write(r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    # Require same exact set of seeds and cases, and same test split, for pairwise cases.
    base = per_case_matrix(root, "rafm_translite", "rafm_translite")
    if not base.empty:
        pairs = []
        for exp in specs:
            if exp.id == "rafm_translite":
                continue
            other = per_case_matrix(root, exp.id, exp.variant)
            if other.empty:
                continue
            seeds = sorted(set(base.columns) & set(other.columns))
            if len(seeds) < 1:
                continue
            # Skip if experiments have different seed identities; never compare unpaired runs.
            if set(seeds) != set(base.columns) or set(seeds) != set(other.columns):
                continue
            if set(base.index) != set(other.index):
                continue
            delta = empirical_paired(base[seeds].mean(axis=1).to_numpy(),
                                     other[seeds].mean(axis=1).to_numpy())
            pairs.append(dict(comparator=exp.id, reference="rafm_translite", n_seeds=len(seeds),
                              training_seed_variance_assessed=(len(seeds)>1),
                              inference_scope=("case-level only, conditional on one training seed"
                                               if len(seeds)==1 else "case-level across matched seeds"),
                              **delta))
        if pairs:
            pvals = np.array([v["permutation_p_two_sided"] for v in pairs])
            order = np.argsort(pvals)
            # Holm familywise correction across all completed exploratory comparisons.
            adjusted = np.empty(len(pvals))
            prev = 0.0
            for i, idx in enumerate(order):
                prev = max(prev, min(1., pvals[idx] * (len(pvals)-i)))
                adjusted[idx] = prev
            for i, row in enumerate(pairs):
                row["holm_adjusted_p"] = float(adjusted[i])
            pd.DataFrame(pairs).to_csv(out / "paired_case_statistics.csv", index=False)
    (out / "INTERPRETATION_NOTES.txt").write_text(
        "These tables contain only measured new runs from this code and splits.\n"
        "Report the new PyTorch results separately from the manuscript's historical figures.\n"
        "Sample SD is across trained seeds and is unavailable for one-seed results.\n"
        "One-seed paired case confidence intervals are conditional on that fixed trained model; they do not assess training variability.\n"
        "For exploratory paired testing, each test case's Dice was averaged across matched seeds.\n"
        "Paired CIs resample test cases; p-values use paired sign flips with Holm correction.\n"
        "No results from different test sets or mismatched seed sets are pooled.\n"
        "Select checkpoints on validation loss only. No test-set hyperparameter tuning.\n")
    print(f"Summarized {len(sr)} configurations, {len(rr)} completed seed runs into {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, required=True)
    a = p.parse_args()
    summary(a.runs_dir)


if __name__ == "__main__":
    main()
