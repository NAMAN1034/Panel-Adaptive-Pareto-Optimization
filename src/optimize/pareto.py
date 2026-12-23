"""
hypervolume uses a FIXED reference point across all conditions and replicates
so numbers are comparable. default ref = (-6.5, -6.5) in F-space (minimization),
which is strictly worse (larger) than any achievable objective since training
pIC50 min is 7.176 -> negated F = -7.176 < -6.5.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from src.optimize.template import decode_to_chains

# fixed reference point for hypervolume.
# pymoo HV expects MINIMIZATION objective space, ref point must be WORSE
REF_POINT = np.array([-6.5, -6.5])

TRAINING_PIC50_MIN = 7.176
TRAINING_PIC50_MAX = 13.176


def extract_pareto_front(F, X=None):
    F = np.atleast_2d(F)
    if len(F) == 0:
        Xp = None if X is None else np.zeros((0, 0))
        return np.zeros((0, 2)), Xp, np.array([], dtype=int)

    pareto_idx = NonDominatedSorting().do(F, only_non_dominated_front=True)
    pareto_idx = np.sort(np.asarray(pareto_idx, dtype=int))

    F_pareto = F[pareto_idx]
    X_pareto = None
    if X is not None:
        X_pareto = np.atleast_2d(X)[pareto_idx]

    return F_pareto, X_pareto, pareto_idx


def hypervolume(F_pareto, ref_point=None):
    if ref_point is None:
        ref_point = REF_POINT
    F_pareto = np.atleast_2d(F_pareto)
    if len(F_pareto) == 0:
        return 0.0

    # idempotent: filter dominated points if any snuck in
    F_nd, _, _ = extract_pareto_front(F_pareto)
    if len(F_nd) == 0:
        return 0.0

    if not np.all(F_nd <= ref_point):
        worst = F_nd.max(axis=0)
        raise ValueError(
            f"reference point {ref_point} is not worse than all pareto points. "
            f"worst pareto point per dim: {worst}. "
            f"ref must be larger than {worst} component-wise. "
            f"either update REF_POINT or investigate surrogate output."
        )

    ind = HV(ref_point=np.asarray(ref_point, dtype=float))
    return float(ind(F_nd))


def evaluate_pareto_on_virus_set(X_pareto, template, virus_ids, oracle,
                                  cvar_alpha=0.2):
    X_arr = np.atleast_2d(X_pareto)
    if len(X_arr) == 0:
        return np.zeros((0, 2)), 0

    avail = [v for v in virus_ids if v in oracle.virus_emb]
    n_avail = len(avail)
    if n_avail == 0:
        return np.zeros((len(X_arr), 2)), 0

    ab_seqs = [decode_to_chains(x, template) for x in X_arr]
    mean, _ = oracle.predict_antibodies_vs_viruses(ab_seqs, avail)
    if mean.shape != (len(X_arr), n_avail):
        raise RuntimeError(
            f"unexpected prediction shape {mean.shape}, "
            f"expected ({len(X_arr)}, {n_avail})"
        )

    k = max(1, int(np.ceil(cvar_alpha * n_avail)))
    F = np.empty((len(X_arr), 2), dtype=float)
    for i in range(len(X_arr)):
        vals = mean[i]
        F[i, 0] = -vals.mean()
        F[i, 1] = -np.sort(vals)[:k].mean()

    return F, n_avail


def heldout_breadth_fraction(X_pareto, template, virus_ids, oracle,
                              threshold=6.0):
    X_arr = np.atleast_2d(X_pareto)
    if len(X_arr) == 0:
        return 0.0
    avail = [v for v in virus_ids if v in oracle.virus_emb]
    if not avail:
        return 0.0
    ab_seqs = [decode_to_chains(x, template) for x in X_arr]
    mean, _ = oracle.predict_antibodies_vs_viruses(ab_seqs, avail)
    covers = (mean > threshold).any(axis=0)  
    return float(covers.mean())


def summarize_pareto(F_pareto):
    # just logging for a simple summary
    F_pareto = np.atleast_2d(F_pareto)
    if len(F_pareto) == 0:
        return {"n": 0, "best_potency": float("nan"),
                "best_breadth": float("nan"), "hv": 0.0}
    return {
        "n": len(F_pareto),
        # F is negated, so most-negative F -> highest pIC50
        "best_potency": float(-F_pareto[:, 0].min()),
        "best_breadth": float(-F_pareto[:, 1].min()),
        "hv": hypervolume(F_pareto),
    }


def get_reference_point():
    return REF_POINT.copy()