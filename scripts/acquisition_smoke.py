"""
smoke test for ehvi acquisition on a 5-virus panel.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.optimize.template import load_template, decode_to_chains
from src.optimize.problem import PanelAdaptiveProblem
from src.optimize.pareto import extract_pareto_front
from src.optimize.proposer import MutationProposer
from src.acquisition.ehvi import EHVIAcquisition
from src.surrogate.predict import SurrogateOracle


PANEL = ["1HD9K_D0_070816_C3_S35", "VB52_J9", "GX8C_31",
         "BJOX027000_02_1", "92RW008"]


def main():
    print("loading oracle...")
    oracle = SurrogateOracle()
    template = load_template("data/processed/cdr_template.json")

    print("running nsga-ii on 5-virus panel...")
    problem = PanelAdaptiveProblem(template, PANEL, oracle, verbose=False)
    t0 = time.time()
    res = minimize(problem, NSGA2(pop_size=10), ("n_gen", 3),
                   seed=0, verbose=False, save_history=False)
    print(f"  done in {time.time() - t0:.1f}s")

    F_pop = res.pop.get("F")
    X_pop = res.pop.get("X")
    F_pareto, X_pareto, _ = extract_pareto_front(F_pop, X_pop)
    print(f"  pareto size: {len(F_pareto)}")

    X_pareto = np.atleast_2d(X_pareto)
    pareto_seqs = [decode_to_chains(x, template) for x in X_pareto]
    print(f"  decoded {len(pareto_seqs)} pareto abs")

    print("proposing candidates...")
    proposer = MutationProposer(seed=0)
    single, salt = proposer.propose_all(PANEL, n_saltation_per_virus=100)
    print(f"  pool: {len(single)} single + {len(salt)} salt")

    print("scoring 50 candidates...")
    acq = EHVIAcquisition(oracle, seed=0)
    t0 = time.time()
    best, details, sampled = acq.select_next(
        single, salt, pareto_seqs, PANEL, n_sample=50, seed=0
    )
    print(f"  done in {time.time() - t0:.1f}s")

    scores = details["scores"]
    ehvi = details["ehvi"]
    std_norm = details["std_norm"]

    print(f"  ehvi:   min={ehvi.min():.4f}  median={np.median(ehvi):.4f}  "
          f"max={ehvi.max():.4f}  mean={ehvi.mean():.4f}")
    print(f"  scores: min={scores.min():.4f}  max={scores.max():.4f}")
    print(f"  current hv: {details['current_hv']:.4f}")

    best_idx = int(np.argmax(scores))
    print(f"  best: method={best['method']}  n_mut={best['n_mutations']}  "
          f"score={scores[best_idx]:.4f}  ehvi={ehvi[best_idx]:.4f}")

    assert not np.any(np.isnan(scores)), "nan in scores"
    assert not np.any(np.isnan(ehvi)), "nan in ehvi"
    assert std_norm.min() >= -1e-9 and std_norm.max() <= 1 + 1e-9
    assert len(np.unique(scores)) > 1, "all scores identical"

    # ehvi should be mostly negative because adding viruses makes panel harder
    if ehvi.mean() < 0:
        print("  ehvi mean is negative (expected). argmax picks hardest candidate.")
    else:
        print(f"  WARNING: ehvi mean is positive ({ehvi.mean():.4f})")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()