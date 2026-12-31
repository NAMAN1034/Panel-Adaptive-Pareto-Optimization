"""
paired wilcoxon for the dms validation coverage metric.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

dms_path = Path("results/tables/phase7_dms_validation.csv")
out_path = Path("results/tables/phase7_dms_stats.csv")

df = pd.read_csv(dms_path)
print(f"loaded {len(df)} rows from {dms_path}")
print(f"conditions: {sorted(df['condition'].unique().tolist())}")
print(f"sources: {sorted(df['dms_source'].unique().tolist())}")

COVERAGE = "mean_predicted_escape_coverage"
BASELINES = ["fixed", "random", "prevalence"]
SOURCES = ["TRO11_3BNC117", "BF520_3BNC117"]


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
for source in SOURCES:
    ad = df[(df["condition"] == "adaptive") & (df["dms_source"] == source)].set_index("seed")[COVERAGE]
    for bl in BASELINES:
        bd = df[(df["condition"] == bl) & (df["dms_source"] == source)].set_index("seed")[COVERAGE]
        common = sorted(ad.index.intersection(bd.index))
        a = ad.loc[common].values
        b = bd.loc[common].values
        if len(common) < 2:
            continue
        stat, p = paired_wilcoxon(a, b)
        d = cohens_d_paired(a, b)
        n_wins = int((a > b).sum())
        rows.append({
            "dms_source": source,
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
out["p_bonferroni"] = out["p_value"] * 6  # 3 baselines x 2 sources
out["sig_bonf_0.05"] = out["p_bonferroni"] < 0.05

out.to_csv(out_path, index=False)
print(f"\nwrote {out_path}  ({len(out)} rows)\n")
print(out.round(4).to_string(index=False))