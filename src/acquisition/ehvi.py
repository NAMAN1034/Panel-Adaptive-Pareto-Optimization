"""
ehvi acquisition function.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.config import (
    REF_POINT, ACQ_LAMBDA, ACQ_N_MC, CVAR_ALPHA,
    SUBSAMPLE_TOTAL, SUBSAMPLE_RATIO,
)
from src.optimize.pareto import hypervolume


def subsample_candidates(single_pool, salt_pool, n_total=SUBSAMPLE_TOTAL, seed=0):
    pwm = [c for c in salt_pool if c.get("method") == "pwm"]
    dms = [c for c in salt_pool if c.get("method") == "dms"]

    r_single, r_pwm, r_dms = SUBSAMPLE_RATIO
    n_single = int(n_total * r_single)
    n_pwm = int(n_total * r_pwm)
    n_dms = n_total - n_single - n_pwm

    rng = np.random.RandomState(seed)

    def take(pool, k):
        if k <= 0 or len(pool) == 0:
            return []
        if len(pool) <= k:
            return list(pool)
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in idx]

    sampled = take(single_pool, n_single) + take(pwm, n_pwm) + take(dms, n_dms)

    print(f"  subsample: {len(single_pool)} single / {len(pwm)} pwm / "
          f"{len(dms)} dms -> "
          f"{sum(1 for c in sampled if c.get('method') == 'single_point')} / "
          f"{sum(1 for c in sampled if c.get('method') == 'pwm')} / "
          f"{sum(1 for c in sampled if c.get('method') == 'dms')}")
    return sampled


class EHVIAcquisition:
    def __init__(self, oracle, ref_point=REF_POINT, n_mc_samples=ACQ_N_MC,
                 lambda_=ACQ_LAMBDA, cvar_alpha=CVAR_ALPHA, seed=0):
        self.oracle = oracle
        self.ref_point = np.asarray(ref_point, dtype=float)
        self.n_mc = n_mc_samples
        self.lam = lambda_
        self.cvar_alpha = cvar_alpha
        self.rng = np.random.RandomState(seed)

    def _compute_F(self, preds, k):
        n = preds.shape[0]
        F = np.empty((n, 2), dtype=float)
        for i in range(n):
            vals = preds[i]
            F[i, 0] = -vals.mean()
            F[i, 1] = -np.sort(vals)[:k].mean()
        return F

    def score_candidates(self, candidate_virus_seqs, pareto_ab_seqs, panel_virus_ids):
        n_cand = len(candidate_virus_seqs)
        n_pareto = len(pareto_ab_seqs)
        n_panel = len(panel_virus_ids)

        if n_cand == 0 or n_pareto == 0:
            raise ValueError("empty candidate or pareto pool")

        panel_preds, _ = self.oracle.predict_antibodies_vs_viruses(
            pareto_ab_seqs, panel_virus_ids
        )

        # use same k for current and augmented so the comparison is apples to apples
        k_current = max(1, int(np.ceil(self.cvar_alpha * n_panel)))
        current_F = self._compute_F(panel_preds, k_current)
        current_hv = hypervolume(current_F, self.ref_point)

        cand_mean, cand_std = self.oracle.predict_antibodies_vs_virus_seqs(
            pareto_ab_seqs, candidate_virus_seqs
        )

        ehvi_vals = np.zeros(n_cand)
        mean_std = np.zeros(n_cand)

        for c in range(n_cand):
            mu = cand_mean[:, c]
            sigma = cand_std[:, c]

            improvements = np.empty(self.n_mc)
            for s in range(self.n_mc):
                y = mu + sigma * self.rng.randn(n_pareto)
                aug = np.column_stack([panel_preds, y])
                new_F = self._compute_F(aug, k_current)
                new_hv = hypervolume(new_F, self.ref_point)
                improvements[s] = new_hv - current_hv

            ehvi_vals[c] = improvements.mean()
            mean_std[c] = sigma.mean()

        if mean_std.max() - mean_std.min() < 1e-9:
            std_norm = np.zeros_like(mean_std)
        else:
            std_norm = (mean_std - mean_std.min()) / (mean_std.max() - mean_std.min())

        # hard candidates have negative ehvi. negate so argmax picks them
        scores = -ehvi_vals + self.lam * std_norm

        return {
            "scores": scores,
            "ehvi": ehvi_vals,
            "std_norm": std_norm,
            "raw_std": mean_std,
            "current_hv": current_hv,
            "current_F": current_F,
        }

    def select_next(self, single_pool, salt_pool, pareto_ab_seqs,
                    panel_virus_ids, n_sample=SUBSAMPLE_TOTAL, seed=0):
        sampled = subsample_candidates(single_pool, salt_pool,
                                       n_total=n_sample, seed=seed)
        cand_seqs = [c["sequence"] for c in sampled]
        details = self.score_candidates(cand_seqs, pareto_ab_seqs, panel_virus_ids)
        best_idx = int(np.argmax(details["scores"]))
        return sampled[best_idx], details, sampled