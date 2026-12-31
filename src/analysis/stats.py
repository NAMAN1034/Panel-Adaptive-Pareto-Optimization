"""
paired wilcoxon for adaptive vs each baseline on the main
comparison metrics. bonferroni across the 3 comparisons per metric.
cohens d paired.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

summ_path = Path("results/tables/phase7_heldout_summary.csv")
out_path = Path("results/tables/phase7_stats.csv")

df = pd.read_csv(summ_path)

METRICS = ["heldout_cvar", "heldout_hv", "heldout_mean",
           "breadth_9.03", "breadth_9.2", "breadth_9.4"]
BASELINES = ["fixed", "random", "prevalence"]


def paired_wilcoxon(a, b):
    diffs = a - b
    n_nonzero = int((diffs != 0).sum())
    if n_nonzero == 0:
        return float("nan"), float("nan")
    stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(stat), float(p)


def cohens_d_paired(a, b):
    d = a - b
    sd = d.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(d.mean() / sd)


rows = []
for metric in METRICS:
    ad = df[df["condition"] == "adaptive"].set_index("seed")[metric]
    for bl in BASELINES:
        bd = df[df["condition"] == bl].set_index("seed")[metric]
        common = sorted(ad.index.intersection(bd.index))
        a = ad.loc[common].values
        b = bd.loc[common].values
        if len(common) < 2:
            continue
        stat, p = paired_wilcoxon(a, b)
        d = cohens_d_paired(a, b)
        n_wins = int((a > b).sum())
        rows.append({
            "metric": metric,
            "baseline": bl,
            "n_pairs": len(common),
            "mean_adaptive": float(a.mean()),
            "mean_baseline": float(b.mean()),
            "delta": float(a.mean() - b.mean()),
            "n_adaptive_wins": n_wins,
            "W": stat,
            "p_value": p,
            "cohens_d": d,
        })

out = pd.DataFrame(rows)
out["p_bonferroni"] = out["p_value"] * 3
out["sig_bonf_0.05"] = out["p_bonferroni"] < 0.05

out.to_csv(out_path, index=False)
print(f"wrote {out_path}  ({len(out)} rows)\n")
print(out.round(4).to_string(index=False))