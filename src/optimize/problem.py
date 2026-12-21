"""
pymoo problem subclass for the panel-adaptive antibody optimization.
genotype: 55 ints (one per cdr position, 0-19 index into AA_ORDER).
phenotype: full vh + vl sequences after grafting cdrs onto the vrc01 template.
objectives (BOTH NEGATED because pymoo minimizes):
  f1 = -mean(pIC50 across panel)           -> potency
  f2 = -CVaR_0.2(pIC50 across panel)       -> breadth
cvar cutoff: k = max(1, ceil(0.2 * n_panel))
  panel=5 -> k=1 (single worst virus)
  panel=9 -> k=2 (worst 2 viruses)
deviates a little from the exact 20% at small panel sizes but the intent
(focus on the tail, not the mean) is preserved.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from pymoo.core.problem import Problem

from src.optimize.template import decode_to_chains


class PanelAdaptiveProblem(Problem):
    def __init__(self, template, panel_virus_ids, surrogate, cvar_alpha=0.2, verbose=False):
        self.template = template
        self.panel_virus_ids = list(panel_virus_ids)
        self.surrogate = surrogate
        self.cvar_alpha = cvar_alpha
        self.verbose = verbose
        self.n_panel = len(panel_virus_ids)
        # hard check
        missing = [v for v in panel_virus_ids if v not in surrogate.virus_emb]
        if missing:
            raise ValueError(f"panel viruses not in cache: {missing}")

        # CVaR cutoff
        self.cvar_k = max(1, int(np.ceil(cvar_alpha * self.n_panel)))
        print(f"PanelAdaptiveProblem: n_panel={self.n_panel}  cvar_k={self.cvar_k}")

        self._x_to_chains = {}

        self._eval_count = 0

        n = template["n_var"]
        super().__init__(
            n_var=n,
            n_obj=2,
            n_ieq_constr=0,
            xl=np.zeros(n, dtype=int),
            xu=np.full(n, 19, dtype=int),
            vtype="int",
        )

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.atleast_2d(X)
        n_pop = X.shape[0]

        if n_pop == 0:
            out["F"] = np.zeros((0, 2))
            return

        ab_seqs = []
        n_novel = 0
        for row in X:
            x_key = tuple(int(v) for v in row)
            if x_key not in self._x_to_chains:
                self._x_to_chains[x_key] = decode_to_chains(row, self.template)
                n_novel += 1
            ab_seqs.append(self._x_to_chains[x_key])

        # predict pIC50 against panel. shape (n_pop, n_panel)
        mean, _ = self.surrogate.predict_antibodies_vs_viruses(
            ab_seqs, self.panel_virus_ids
        )

        if mean.shape != (n_pop, self.n_panel):
            raise RuntimeError(
                f"surrogate returned {mean.shape}, expected ({n_pop}, {self.n_panel})"
            )

        # NEGATE both objectives!
        F = np.empty((n_pop, 2), dtype=float)
        k = self.cvar_k
        for i in range(n_pop):
            vals = mean[i]
            F[i, 0] = -vals.mean()                 
            F[i, 1] = -np.sort(vals)[:k].mean()    

        self._eval_count += 1
        if self.verbose and (self._eval_count <= 3 or self._eval_count % 5 == 0):
            print(f"  eval #{self._eval_count}: pop={n_pop}  novel={n_novel}  "
                  f"potency={F[:,0].mean():.2f}  breadth={F[:,1].mean():.2f}")

        out["F"] = F