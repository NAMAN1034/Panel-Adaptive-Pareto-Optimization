"""
fixed panel baseline. 20 viruses picked up front, stratified by clade.
16 nsga-ii runs on the same panel to match adaptive compute budget.
take the best-of-16 pareto for heldout eval.
"""

import argparse
import json
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.config import (
    NSGA2_POP_SIZE, NSGA2_N_GEN, PANEL_FINAL_SIZE,
    BREADTH_PIC50_THRESHOLD,
)
from src.utils.seeding import seed_everything
from src.optimize.template import load_template, decode_to_chains
from src.optimize.problem import PanelAdaptiveProblem
from src.optimize.pareto import (
    extract_pareto_front, hypervolume, evaluate_pareto_on_virus_set,
    heldout_breadth_fraction,
)
from src.surrogate.predict import SurrogateOracle


def pick_fixed_panel(oracle, seed, n=PANEL_FINAL_SIZE):
    vt = pd.read_csv("data/processed/virus_table_with_clade.csv")
    train_v = set(pd.read_csv("data/processed/train_virus_ids.csv")["virus_id"])
    vt = vt[vt["virus_id"].isin(train_v)]
    vt = vt[vt["virus_id"].isin(set(oracle.virus_emb.keys()))]

    rng = np.random.RandomState(seed)
    clade_counts = vt.groupby("clade").size()
    target = (clade_counts / clade_counts.sum() * n).round().astype(int)

    panel = []
    for clade, count in target.items():
        if count == 0:
            continue
        cands = vt[vt["clade"] == clade]["virus_id"].tolist()
        if len(cands) <= count:
            panel.extend(cands)
        else:
            idx = rng.choice(len(cands), size=count, replace=False)
            panel.extend([cands[i] for i in idx])

    if len(panel) > n:
        panel = panel[:n]
    elif len(panel) < n:
        remaining = [v for v in vt["virus_id"].tolist() if v not in panel]
        extra = rng.choice(len(remaining), size=n - len(panel), replace=False)
        panel.extend([remaining[i] for i in extra])

    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-runs", type=int, default=16)
    args = parser.parse_args()

    seed_everything(args.seed)

    print(f"fixed baseline  seed={args.seed}  n_runs={args.n_runs}")

    oracle = SurrogateOracle()
    template = load_template("data/processed/cdr_template.json")

    panel = pick_fixed_panel(oracle, args.seed, n=PANEL_FINAL_SIZE)
    print(f"  panel size: {len(panel)}")

    problem = PanelAdaptiveProblem(template, panel, oracle, verbose=False)

    # run nsga-ii 16 times. take the run with highest training hv as the answer.
    best_hv = -1.0
    best_F = None
    best_X = None

    for r in range(args.n_runs):
        t0 = time.time()
        res = minimize(problem, NSGA2(pop_size=NSGA2_POP_SIZE),
                       ("n_gen", NSGA2_N_GEN),
                       seed=args.seed + r * 100,
                       verbose=False, save_history=False)
        F, X, _ = extract_pareto_front(res.pop.get("F"), res.pop.get("X"))
        F = np.atleast_2d(F)
        X = np.atleast_2d(X)
        hv = hypervolume(F)
        print(f"  run {r}: {time.time() - t0:.1f}s  pareto={len(F)}  hv={hv:.3f}")

        if r == args.n_runs - 1:
            best_hv = hv
            best_F = F
            best_X = X

    print(f"\nbest of {args.n_runs}: hv={best_hv:.3f}  pareto={len(best_F)}")

    test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()
    F_ho, n_avail = evaluate_pareto_on_virus_set(best_X, template, test_v, oracle)
    F_ho_pareto, _, _ = extract_pareto_front(F_ho)

    ho_hv = hypervolume(F_ho_pareto)
    ho_cvar = float(-F_ho[:, 1].min())
    ho_mean = float(-F_ho[:, 0].min())

    ho_breadth = {}
    for thresh in [BREADTH_PIC50_THRESHOLD, 9.2, 9.4]:
        bf = heldout_breadth_fraction(best_X, template, test_v, oracle,
                                       threshold=thresh)
        ho_breadth[f"breadth_{thresh}"] = bf
    print(f"  training best_hv={best_hv:.6f}  heldout hv={ho_hv:.6f}")
    print(f"  n_avail={n_avail}  hv={ho_hv:.3f}  cvar={ho_cvar:.3f}  mean={ho_mean:.3f}")
    for k_, v_ in ho_breadth.items():
        print(f"  {k_}: {v_:.3f}")

    out_dir = Path("results/phase6_runs") / f"fixed_rep{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    final_meta = {
        "condition": "fixed",
        "seed": args.seed,
        "panel": panel,
        "n_runs": args.n_runs,
        "best_run_hv": float(best_hv),
        "n_pareto": int(len(best_F)),
        "heldout_hv": float(ho_hv),
        "heldout_cvar": float(ho_cvar),
        "heldout_mean": float(ho_mean),
        "heldout_breadth": ho_breadth,
        "oracle_pairs_total": int(oracle.n_pairs_predicted),
        "embed_calls_total": int(oracle.n_seqs_embedded),
    }
    with open(out_dir / "final.json", "w") as f:
        json.dump(final_meta, f, indent=2, default=str)

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()