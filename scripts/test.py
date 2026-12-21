"""
phase 4.1 smoke test.
runs a tiny nsga-ii (pop=10, gen=3) against a 5-virus panel sampled from
the training split with clade stratification.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np
import pandas as pd

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.optimize.template import load_template, template_x, decode_to_chains
from src.optimize.problem import PanelAdaptiveProblem
from src.surrogate.predict import SurrogateOracle


def pick_stratified_panel(vt_path, train_v_path, oracle, n=5, seed=0):
    vt = pd.read_csv(vt_path)
    train_v = set(pd.read_csv(train_v_path)["virus_id"])
    vt = vt[vt["virus_id"].isin(train_v)]

    cache_v = set(oracle.virus_emb.keys())
    n_before = len(vt)
    vt = vt[vt["virus_id"].isin(cache_v)]
    print(f"  filtered train viruses to cache-available: {n_before} -> {len(vt)}")

    clade_counts = vt.groupby("clade").size().sort_values(ascending=False)
    top_clades = clade_counts.head(n).index.tolist()
    print(f"  top {n} clades: {top_clades}")

    rng = np.random.RandomState(seed)
    panel, picked = [], []
    for c in top_clades:
        cands = vt[vt["clade"] == c]["virus_id"].tolist()
        if len(cands) == 0:
            print(f"  WARNING: clade {c} has 0 cached viruses, skipping")
            continue
        chosen = cands[rng.randint(len(cands))]
        panel.append(chosen)
        picked.append(c)
    return panel, picked


def main():
    print("PHASE 4.1 SMOKE TEST")
    print("\n[1/4] loading surrogate oracle...")
    t0 = time.time()
    oracle = SurrogateOracle()
    print(f"  loaded in {time.time() - t0:.1f}s")

    print("\n[2/4] loading vrc01 template...")
    template = load_template("data/processed/cdr_template.json")
    print(f"  n_var = {template['n_var']}")

    print("\n[3/4] picking 5-virus stratified panel...")
    panel, clades = pick_stratified_panel(
    "data/processed/virus_table_with_clade.csv",
    "data/processed/train_virus_ids.csv",
    oracle,
    n=5, seed=0,
    )
    print(f"  panel: {panel}")
    print(f"  clades: {clades}")

    # quick template roundtrip check
    print("\n[template roundtrip] decode(encode(template)) == template...")
    x_tpl = template_x(template)
    ht, lt = decode_to_chains(x_tpl, template)
    assert ht == template["heavy_seq"], "heavy roundtrip failed"
    assert lt == template["light_seq"], "light roundtrip failed"
    print("  roundtrip PASSED")

    print("\n[4/4] nsga-ii (pop=10, gen=3)...")
    problem = PanelAdaptiveProblem(template, panel, oracle, verbose=True)
    algorithm = NSGA2(pop_size=10)

    t0 = time.time()
    res = minimize(problem, algorithm, ("n_gen", 3),
                   seed=0, verbose=False, save_history=False)
    print(f"  finished in {time.time() - t0:.1f}s")

    # result verification
    F_pop = res.pop.get("F")
    X_pop = res.pop.get("X")
    print(f"\nfinal pop F shape: {F_pop.shape}")
    print(f"pop F[:5]:\n{F_pop[:5]}")
    print(f"pop F min/max/mean: {F_pop.min(0)} / {F_pop.max(0)} / {F_pop.mean(0)}")

    assert F_pop.shape == (10, 2), f"bad F shape {F_pop.shape}"
    assert (F_pop < 0).all(), "F MUST be negative (pymoo minimizes)"
    print("\n[check] F is negative -- PASSED")

    F_pareto = np.atleast_2d(res.F)
    X_pareto = np.atleast_2d(res.X)
    print(f"\npareto front size: {len(X_pareto)}")
    print(f"pareto F:\n{F_pareto}")

    assert len(X_pareto) >= 1, "empty pareto front"
    print("[check] pareto front non-empty -- PASSED")

    h0, l0 = decode_to_chains(X_pareto[0], template)
    print(f"\npareto[0]: heavy len={len(h0)}  light len={len(l0)}")
    assert len(h0) == len(template["heavy_seq"])
    assert len(l0) == len(template["light_seq"])

    # pareto front should be in range
    potency_pareto = -F_pareto[:, 0]
    breadth_pareto = -F_pareto[:, 1]
    print(f"\npareto potency range: {potency_pareto.min():.2f} to {potency_pareto.max():.2f}")
    print(f"pareto breadth range: {breadth_pareto.min():.2f} to {breadth_pareto.max():.2f}")

    if potency_pareto.min() < 5 or potency_pareto.max() > 15:
        print("  WARNING: potency outside expected ~7-13 range")
    if breadth_pareto.min() < 5 or breadth_pareto.max() > 15:
        print("  WARNING: breadth outside expected ~7-13 range")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()