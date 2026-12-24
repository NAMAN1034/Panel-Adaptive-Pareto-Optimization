"""
EHVI acquisition function for antibody-virus optimization.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.optimize.pareto import (
    extract_pareto_front,
    hypervolume,
    REF_POINT,
)


def subsample_candidates(single_pool, salt_pool, n_total=100, seed=0):
    pwm_pool = [c for c in salt_pool if c.get("method") == "pwm"]
    dms_pool = [c for c in salt_pool if c.get("method") == "dms"]

    n_single = n_total // 2
    n_pwm = n_total // 4
    n_dms = n_total - n_single - n_pwm

    rng = np.random.RandomState(seed)

    def _sample(lst, k):
        if len(lst) <= k:
            return list(lst)
        idx = rng.choice(len(lst), size=k, replace=False)
        return [lst[i] for i in idx]

    sampled = (
        _sample(single_pool, n_single)
        + _sample(pwm_pool, n_pwm)
        + _sample(dms_pool, n_dms)
    )

    print(f"  subsample: {len(single_pool)} single / {len(pwm_pool)} pwm / "
          f"{len(dms_pool)} dms -> kept "
          f"{sum(1 for c in sampled if c.get('method') == 'single_point')} / "
          f"{sum(1 for c in sampled if c.get('method') == 'pwm')} / "
          f"{sum(1 for c in sampled if c.get('method') == 'dms')}")
    return sampled


class EHVIAcquisition:
    def __init__(self,
                 oracle,
                 ref_point=REF_POINT,
                 n_mc_samples=32,
                 lambda_=0.1,
                 cvar_alpha=0.2,
                 seed=0):
        self.oracle = oracle
        self.ref_point = np.asarray(ref_point, dtype=float)
        self.n_mc_samples = n_mc_samples
        self.lambda_ = lambda_
        self.cvar_alpha = cvar_alpha
        self.rng = np.random.RandomState(seed)

    def _compute_F(self, panel_preds, cvar_k):
        n_abs = panel_preds.shape[0]
        F = np.empty((n_abs, 2), dtype=float)
        for i in range(n_abs):
            vals = panel_preds[i]
            F[i, 0] = -vals.mean()
            F[i, 1] = -np.sort(vals)[:cvar_k].mean()
        return F

    def score_candidates(self,
                         candidate_virus_seqs,
                         pareto_ab_seqs,
                         panel_virus_ids):
        n_cand = len(candidate_virus_seqs)
        n_pareto = len(pareto_ab_seqs)
        n_panel = len(panel_virus_ids)

        if n_cand == 0:
            return {
                "scores": np.zeros(0), "ehvi": np.zeros(0),
                "std_norm": np.zeros(0), "raw_std": np.zeros(0),
                "current_hv": 0.0, "current_F": np.zeros((n_pareto, 2)),
            }
        if n_pareto == 0:
            raise ValueError("pareto_ab_seqs is empty -- can't score candidates "
                             "without a pareto front")

        # Pareto abs vs current panel (recompute to get current F)
        pareto_panel_preds, _ = self.oracle.predict_antibodies_vs_viruses(
            pareto_ab_seqs, panel_virus_ids
        )  # (n_pareto, n_panel)
        if pareto_panel_preds.shape != (n_pareto, n_panel):
            raise RuntimeError(
                f"unexpected pareto panel preds shape {pareto_panel_preds.shape}, "
                f"expected ({n_pareto}, {n_panel})"
            )

        k_panel = max(1, int(np.ceil(self.cvar_alpha * n_panel)))
        current_F = self._compute_F(pareto_panel_preds, k_panel)
        current_hv = hypervolume(current_F, self.ref_point)

        # candidate preds vs pareto abs
        cand_mean, cand_std = self.oracle.predict_antibodies_vs_virus_seqs(
            pareto_ab_seqs, candidate_virus_seqs
        )
        if cand_mean.shape != (n_pareto, n_cand):
            raise RuntimeError(
                f"unexpected candidate preds shape {cand_mean.shape}, "
                f"expected ({n_pareto}, {n_cand})"
            )

        # EHVI comp for each candidate: sample from N(mu, sigma) for each pareto ab, compute
        k_new = max(1, int(np.ceil(self.cvar_alpha * (n_panel + 1))))
        n_mc = self.n_mc_samples

        ehvi_vals = np.zeros(n_cand)
        mean_std_vals = np.zeros(n_cand)

        for c in range(n_cand):
            mu_c = cand_mean[:, c]     
            sigma_c = cand_std[:, c] 

            improvements = np.empty(n_mc)
            for s in range(n_mc):
                y_s = mu_c + sigma_c * self.rng.randn(n_pareto)

                new_F = np.empty((n_pareto, 2), dtype=float)
                for i in range(n_pareto):
                    aug = np.concatenate([pareto_panel_preds[i], [y_s[i]]])
                    new_F[i, 0] = -aug.mean()
                    new_F[i, 1] = -np.sort(aug)[:k_new].mean()

                new_F_pareto, _, _ = extract_pareto_front(new_F)
                new_hv = hypervolume(new_F_pareto, self.ref_point)

                improvements[s] = new_hv - current_hv

            ehvi_vals[c] = improvements.mean()
            mean_std_vals[c] = sigma_c.mean()

        std_min, std_max = mean_std_vals.min(), mean_std_vals.max()
        if std_max - std_min < 1e-9:
            std_norm = np.zeros_like(mean_std_vals)
        else:
            std_norm = (mean_std_vals - std_min) / (std_max - std_min)

        scores = -ehvi_vals + self.lambda_ * std_norm

        return {
            "scores": scores,
            "ehvi": ehvi_vals,
            "std_norm": std_norm,
            "raw_std": mean_std_vals,
            "current_hv": current_hv,
            "current_F": current_F,
        }

    def select_next(self,
                    single_pool, salt_pool,
                    pareto_ab_seqs, panel_virus_ids,
                    n_sample=100, seed=0):
        sampled = subsample_candidates(single_pool, salt_pool,
                                       n_total=n_sample, seed=seed)
        cand_seqs = [c["sequence"] for c in sampled]
        details = self.score_candidates(cand_seqs, pareto_ab_seqs, panel_virus_ids)
        best_idx = int(np.argmax(details["scores"]))
        return sampled[best_idx], details, sampled