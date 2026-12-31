"""
Read all 40 final.json files from results/phase6_runs and build
heldout_summary.csv (40 rows).
"""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

results_dir = Path("results/tables/phase6_runs")
out_dir = Path("results/tables")
out_dir.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["adaptive", "fixed", "random", "prevalence"]
SEEDS = list(range(10))


def load_final(cond, seed):
    p = results_dir / f"{cond}_rep{seed}" / "final.json"
    if not p.exists():
        return None
    return json.load(open(p))


def main():
    rows = []
    missing = []

    for cond in CONDITIONS:
        for seed in SEEDS:
            d = load_final(cond, seed)
            if d is None:
                missing.append(f"{cond}_rep{seed}")
                continue
            hb = d.get("heldout_breadth", {})
            rows.append({
                "condition": cond,
                "seed": seed,
                "heldout_cvar": d["heldout_cvar"],
                "heldout_mean": d["heldout_mean"],
                "heldout_hv": d["heldout_hv"],
                "breadth_9.03": hb.get("breadth_9.03", np.nan),
                "breadth_9.2": hb.get("breadth_9.2", np.nan),
                "breadth_9.4": hb.get("breadth_9.4", np.nan),
                "n_pareto": d.get("n_pareto", np.nan),
                "oracle_pairs": d.get("oracle_pairs_total", np.nan),
                "embed_calls": d.get("embed_calls_total", np.nan),
            })

    if missing:
        print(f"WARNING: missing {len(missing)} final.json files")
        for m in missing:
            print(f"  {m}")

    df = pd.DataFrame(rows)
    if df.empty:
        print(f"\nERROR: no final.json files found under {results_dir}")
        return
    df = df.sort_values(["condition", "seed"]).reset_index(drop=True)
    out_path = out_dir / "phase7_heldout_summary.csv"
    df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}  ({len(df)} rows)")

    print("\n=== per-condition mean +- std ===")
    for metric in ["heldout_cvar", "heldout_hv", "heldout_mean",
                   "breadth_9.03", "breadth_9.2", "breadth_9.4"]:
        print(f"\n{metric}:")
        g = df.groupby("condition")[metric].agg(["mean", "std", "min", "max"])
        print(g.round(4).to_string())

    # iteration summary from the 30 looping conditions
    iter_frames = []
    iter_missing = []
    for cond in ["adaptive", "random", "prevalence"]:
        for seed in SEEDS:
            p = results_dir / f"{cond}_rep{seed}" / "iterations.csv"
            if not p.exists():
                iter_missing.append(f"{cond}_rep{seed}")
                continue
            iter_frames.append(pd.read_csv(p))

    if iter_missing:
        print(f"\nWARNING: missing {len(iter_missing)} iterations.csv files")
        for m in iter_missing:
            print(f"  {m}")

    if iter_frames:
        it_df = pd.concat(iter_frames, ignore_index=True)
        it_path = out_dir / "phase7_iteration_summary.csv"
        it_df.to_csv(it_path, index=False)
        print(f"\nwrote {it_path}  ({len(it_df)} rows)")
        print(f"  conditions: {sorted(it_df['condition'].unique().tolist())}")
    else:
        print("\nWARNING: no iterations.csv found")

    print("\n7.1 done.")


if __name__ == "__main__":
    main()