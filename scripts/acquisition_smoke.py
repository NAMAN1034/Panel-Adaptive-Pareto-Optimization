"""
smoke test for EHVI acquisition function on a small panel of viruses.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np
import pandas as pd

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.optimize.template import load_template, decode_to_chains
from src.optimize.problem import PanelAdaptiveProblem
from src.optimize.pareto import (
    extract_pareto_front, hypervolume, summarize_pareto, REF_POINT,
)
from src.optimize.proposer import MutationProposer
from src.acquisition.ehvi import EHVIAcquisition, subsample_candidates
from src.surrogate.predict import SurrogateOracle


PANEL = ["1HD9K_D0_070816_C3_S35", "VB52_J9", "GX8C_31",
         "BJOX027000_02_1", "92RW008"]
N_SAMPLE = 50


def main():
    print("\n[1] loading oracle + template...")
    oracle = SurrogateOracle()
    template = load_template("data/processed/cdr_template.json")

    print("\n[2] nsga-ii (pop=10, gen=3) on 5-virus panel...")
    problem = PanelAdaptiveProblem(template, PANEL, oracle, verbose=False)
    algorithm = NSGA2(pop_size=10)
    t0 = time.time()
    res = minimize(problem, algorithm, ("n_gen", 3),
                   seed=0, verbose=False, save_history=False)
    print(f"  finished in {time.time() - t0:.1f}s")

    F_pop = res.pop.get("F")
    X_pop = res.pop.get("X")
    F_pareto, X_pareto, _ = extract_pareto_front(F_pop, X_pop)
    print(f"  pareto front size: {len(F_pareto)}")
    print(f"  pareto F:\n{F_pareto}")

    X_pareto = np.atleast_2d(X_pareto)
    pareto_ab_seqs = [decode_to_chains(x, template) for x in X_pareto]
    print(f"  decoded {len(pareto_ab_seqs)} pareto antibodies")

    print("\n[3] proposing candidates on panel...")
    proposer = MutationProposer(seed=0)
    single_pool, salt_pool = proposer.propose_all(PANEL, n_saltation_per_virus=100)
    print(f"  full pool: {len(single_pool)} single + {len(salt_pool)} salt")

    print(f"\n[4] subsampling {N_SAMPLE} candidates...")
    sampled = subsample_candidates(single_pool, salt_pool,
                                   n_total=N_SAMPLE, seed=0)
    cand_seqs = [c["sequence"] for c in sampled]
    print(f"  {len(cand_seqs)} candidate sequences to score")

    print(f"\n[5] ehvi scoring (n_mc=32, lambda=0.1)...")
    acq = EHVIAcquisition(oracle, ref_point=REF_POINT,
                          n_mc_samples=32, lambda_=0.1,
                          cvar_alpha=0.2, seed=0)
    t0 = time.time()
    details = acq.score_candidates(cand_seqs, pareto_ab_seqs, PANEL)
    print(f"  scored in {time.time() - t0:.1f}s")


    scores = details["scores"]
    ehvi = details["ehvi"]
    std_norm = details["std_norm"]
    raw_std = details["raw_std"]
    current_hv = details["current_hv"]

    print(f"\n[6] results summary:")
    print(f"  current_hv:  {current_hv:.4f}")
    print(f"  ehvi:        min={ehvi.min():.4f}  median={np.median(ehvi):.4f}  "
          f"max={ehvi.max():.4f}  mean={ehvi.mean():.4f}")
    print(f"  raw_std:     min={raw_std.min():.4f}  median={np.median(raw_std):.4f}  "
          f"max={raw_std.max():.4f}")
    print(f"  std_norm:    min={std_norm.min():.4f}  max={std_norm.max():.4f}")
    print(f"  scores:      min={scores.min():.4f}  median={np.median(scores):.4f}  "
          f"max={scores.max():.4f}")

    assert not np.any(np.isnan(scores)), "NaN in scores"
    assert not np.any(np.isnan(ehvi)), "NaN in ehvi"
    assert not np.any(np.isnan(std_norm)), "NaN in std_norm"
    assert len(np.unique(scores)) > 1, "all scores are identical -- something wrong"

    # ehvi sign check
    if ehvi.mean() < 0:
        print(f"\n  NOTE: ehvi is on average NEGATIVE ({ehvi.mean():.4f}). "
              f"this is expected -- adding a virus typically makes the panel "
              f"harder, so HV drops. argmax(ehvi) picks the least-challenging "
              f"candidate. if i want most-challenging, use argmin or negate ehvi.")
    else:
        print(f"\n  NOTE: ehvi is on average POSITIVE ({ehvi.mean():.4f}).")

    # std_norm should be exactly in [0, 1] after min-max
    assert std_norm.min() >= -1e-9, f"std_norm min < 0: {std_norm.min()}"
    assert std_norm.max() <= 1 + 1e-9, f"std_norm max > 1: {std_norm.max()}"
    assert abs(std_norm.min()) < 1e-6, "std_norm min should be ~0 after min-max"
    assert abs(std_norm.max() - 1.0) < 1e-6, "std_norm max should be ~1 after min-max"

    assert current_hv > 0, f"current_hv should be positive: {current_hv}"

    # top candidate
    best_idx = int(np.argmax(scores))
    best = sampled[best_idx]
    print(f"\n[7] top candidate:")
    print(f"  idx: {best_idx}")
    print(f"  method: {best.get('method')}")
    print(f"  n_mutations: {best.get('n_mutations')}")
    print(f"  score: {scores[best_idx]:.4f}")
    print(f"  ehvi: {ehvi[best_idx]:.4f}")
    print(f"  std_norm: {std_norm[best_idx]:.4f}")

    # verify top candidate isn't a duplicate of a parent panel virus
    for v in PANEL:
        parent_seq = proposer.get_virus_sequence(v)
        assert best["sequence"] != parent_seq, "top candidate == parent sequence!"
    print(f"  top candidate differs from all panel parents  PASSED")

    print(f"\n[8] exploration contribution:")
    print(f"  max(lambda * std_norm):  {0.1 * std_norm.max():.4f}")
    print(f"  ehvi range:              {ehvi.max() - ehvi.min():.4f}")
    print(f"  ratio (exploration / exploitation): "
          f"{0.1 * (std_norm.max() - std_norm.min()) / max(abs(ehvi.max() - ehvi.min()), 1e-9):.4f}")
    print(f"  <- if << 1, acquisition is exploitation-dominated. "
          f"this is documented behavior at lambda=0.1 (Entry 38 decision).")

    print("EHVI ACQUISITION SMOKE TEST PASSED")
    print(f"  top candidate: {best.get('method')} with {best.get('n_mutations')} mutations")

    print("  init panel=5 -> nsga-ii -> ehvi -> add top-1 -> repeat until panel=9")


if __name__ == "__main__":
    main()