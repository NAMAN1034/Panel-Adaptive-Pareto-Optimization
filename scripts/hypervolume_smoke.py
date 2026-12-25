"""
synthetic tests:
  1. extract_pareto_front on non-dominated / dominated / single-dominator cases
  2. hypervolume on single-point, two-point, and ordering tests (hand-verified)
real tests:
  3. tiny nsga-ii run (pop=10, gen=3), extract pareto, compute HV
  4. held-out eval on 536 test viruses (cache-available subset)
  5. held-out breadth fraction (pIC50 > 6.0)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np
import pandas as pd

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

from src.optimize.template import load_template
from src.optimize.problem import PanelAdaptiveProblem
from src.config import BREADTH_PIC50_THRESHOLD
from src.optimize.pareto import (
    extract_pareto_front, hypervolume, summarize_pareto,
    evaluate_pareto_on_virus_set, heldout_breadth_fraction,
    REF_POINT,
)
from src.surrogate.predict import SurrogateOracle


def test_pareto_synthetic():
    print("\n[synthetic] pareto extraction")
    F = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    Fp, _, idx = extract_pareto_front(F)
    assert len(Fp) == 4, f"expected 4 non-dominated, got {len(Fp)}"
    print(f"  case 1 (all non-dom): {len(Fp)} points  PASSED")

    F = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 2.0], [4.0, 4.0], [5.0, 1.0]])
    # (4,4) dominated by (2,3)
    Fp, _, idx = extract_pareto_front(F)
    assert len(Fp) == 4, f"expected 4, got {len(Fp)}"
    assert 3 not in idx, "dominated point should be excluded"
    print(f"  case 2 (one dominated): {len(Fp)} points  PASSED")

    F = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    Fp, _, _ = extract_pareto_front(F)
    assert len(Fp) == 1
    print(f"  case 3 (single dominator): 1 point  PASSED")


def test_hv_synthetic():
    print("\n[synthetic] hypervolume")
    ref = np.array([-6.5, -6.5])

    # single point: HV = (9.37 - 6.5) * (9.25 - 6.5)
    F = np.array([[-9.37, -9.25]])
    hv = hypervolume(F, ref)
    expected = (9.37 - 6.5) * (9.25 - 6.5)
    assert abs(hv - expected) < 1e-2, f"expected {expected}, got {hv}"
    print(f"  case 1 (single point): HV={hv:.3f}  PASSED")

    F = np.array([[-9.5, -8.5], [-8.5, -9.5]])
    hv = hypervolume(F, ref)
    assert abs(hv - 8.0) < 1e-2, f"expected 8.0, got {hv}"
    print(f"  case 2 (two non-dom): HV={hv:.3f}  PASSED")

    F_better = np.array([[-9.5, -9.5], [-9.4, -9.4]])
    F_worse = np.array([[-8.5, -8.5], [-8.4, -8.4]])
    hv_b = hypervolume(F_better, ref)
    hv_w = hypervolume(F_worse, ref)
    assert hv_b > hv_w
    print(f"  case 3 (ordering): better={hv_b:.2f} > worse={hv_w:.2f}  PASSED")


def pick_panel(vt_path, train_v_path, oracle, n=5, seed=0):
    vt = pd.read_csv(vt_path)
    train_v = set(pd.read_csv(train_v_path)["virus_id"])
    vt = vt[vt["virus_id"].isin(train_v)]
    cache_v = set(oracle.virus_emb.keys())
    vt = vt[vt["virus_id"].isin(cache_v)]
    top_clades = vt.groupby("clade").size().sort_values(ascending=False).head(n).index.tolist()
    rng = np.random.RandomState(seed)
    panel = []
    for c in top_clades:
        cands = vt[vt["clade"] == c]["virus_id"].tolist()
        panel.append(cands[rng.randint(len(cands))])
    return panel, top_clades


def test_real_nsga2():
    print("\n[real] nsga-ii + held-out eval")

    print("  loading oracle...")
    oracle = SurrogateOracle()
    print("  loading template...")
    template = load_template("data/processed/cdr_template.json")

    print("  picking 5-virus panel (same as 4.1 smoke)...")
    panel, clades = pick_panel(
        "data/processed/virus_table_with_clade.csv",
        "data/processed/train_virus_ids.csv",
        oracle, n=5, seed=0,
    )
    print(f"  panel: {panel}")

    print("  nsga-ii (pop=10, gen=3)...")
    problem = PanelAdaptiveProblem(template, panel, oracle, verbose=False)
    algorithm = NSGA2(pop_size=10)
    t0 = time.time()
    res = minimize(problem, algorithm, ("n_gen", 3),
                   seed=0, verbose=False, save_history=False)
    print(f"  finished in {time.time() - t0:.1f}s")

    # extract pareto from final pop
    F_pop = res.pop.get("F")
    X_pop = res.pop.get("X")
    F_pareto, X_pareto, _ = extract_pareto_front(F_pop, X_pop)
    print(f"\n  pareto front size: {len(F_pareto)}")
    print(f"  pareto F:\n{F_pareto}")

    hv_train = hypervolume(F_pareto)
    summary = summarize_pareto(F_pareto)
    print(f"\n  training HV (ref {REF_POINT}): {hv_train:.4f}")
    print(f"  summary: n={summary['n']}  "
          f"best_potency={summary['best_potency']:.2f}  "
          f"best_breadth={summary['best_breadth']:.2f}")

    print("\n  held-out evaluation...")
    test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()
    train_v = set(pd.read_csv("data/processed/train_virus_ids.csv")["virus_id"])
    assert set(test_v).isdisjoint(train_v), "train/test virus LEAKAGE!"
    print(f"  test viruses: {len(test_v)} total, "
          f"{sum(1 for v in test_v if v in oracle.virus_emb)} in cache")

    F_ho, n_avail = evaluate_pareto_on_virus_set(
        X_pareto, template, test_v, oracle
    )
    print(f"  held-out F on {n_avail} viruses:")
    print(F_ho)
    ho_potency = -F_ho[:, 0]
    ho_breadth = -F_ho[:, 1]
    print(f"  held-out potency range: {ho_potency.min():.2f} to {ho_potency.max():.2f}")
    print(f"  held-out breadth range: {ho_breadth.min():.2f} to {ho_breadth.max():.2f}")

    assert ho_potency.min() > 5, f"held-out potency too low: {ho_potency.min()}"
    assert ho_potency.max() < 15, f"held-out potency too high: {ho_potency.max()}"
    print("  held-out potency range OK")

    hv_ho = hypervolume(F_ho)
    print(f"\n  held-out HV: {hv_ho:.4f}")

    bf = heldout_breadth_fraction(X_pareto, template, test_v, oracle, threshold=BREADTH_PIC50_THRESHOLD)
    for thresh in [8.0, 8.5, 9.0, 9.2, 9.5, 10.0]:
        bf_t = heldout_breadth_fraction(X_pareto, template, test_v, oracle,
                                     threshold=thresh)
    print(f"  breadth fraction (pIC50 > {thresh}): {bf_t:.3f}")
    print(f"  held-out breadth fraction (pIC50 > {BREADTH_PIC50_THRESHOLD}): {bf:.3f}")

    assert 0.0 <= bf <= 1.0, f"breadth fraction out of range: {bf}"

    return hv_train, hv_ho, bf, len(F_pareto)


def main():
    print("=" * 60)
    print("PHASE 4.2 HYPERVOLUME SMOKE TEST")
    print("=" * 60)

    test_pareto_synthetic()
    test_hv_synthetic()
    hv_train, hv_ho, bf, n_pareto = test_real_nsga2()

    print("HYPERVOLUME SMOKE TEST PASSED")
    print(f"  pareto front size:   {n_pareto}")
    print(f"  training HV:         {hv_train:.4f}")
    print(f"  held-out HV:         {hv_ho:.4f}")
    print(f"  held-out breadth:    {bf:.3f}")


if __name__ == "__main__":
    main()