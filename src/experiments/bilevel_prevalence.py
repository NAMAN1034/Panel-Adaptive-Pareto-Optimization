"""
prevalence baseline. same 5 start, at each iter pick candidate weighted by
lanl frequency of its mutations. high prevalence = common mutation = easy.
same mutation cap. same subsample as adaptive.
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
    NSGA2_POP_SIZE, NSGA2_N_GEN, PANEL_INIT_SIZE, PANEL_FINAL_SIZE,
    BREADTH_PIC50_THRESHOLD, MAX_MUT_FROM_SEED, SUBSAMPLE_TOTAL,
)
from src.utils.seeding import seed_everything
from src.optimize.template import load_template, decode_to_chains
from src.optimize.problem import PanelAdaptiveProblem
from src.optimize.pareto import (
    extract_pareto_front, hypervolume, evaluate_pareto_on_virus_set,
    heldout_breadth_fraction,
)
from src.optimize.proposer import MutationProposer
from src.acquisition.ehvi import subsample_candidates
from src.surrogate.predict import SurrogateOracle


def pick_init_panel(oracle, seed, n=PANEL_INIT_SIZE):
    vt = pd.read_csv("data/processed/virus_table_with_clade.csv")
    train_v = set(pd.read_csv("data/processed/train_virus_ids.csv")["virus_id"])
    vt = vt[vt["virus_id"].isin(train_v)]
    vt = vt[vt["virus_id"].isin(set(oracle.virus_emb.keys()))]

    top_clades = (vt.groupby("clade").size()
                  .sort_values(ascending=False).head(n).index.tolist())
    rng = np.random.RandomState(seed)

    panel = []
    for c in top_clades:
        cands = vt[vt["clade"] == c]["virus_id"].tolist()
        if cands:
            panel.append(cands[rng.randint(len(cands))])
    return panel


def register_novel_virus(oracle, proposer, seq, new_id):
    emb = oracle._embed_viruses_batched([seq])[0]
    oracle.virus_emb[new_id] = emb
    proposer._seq_cache[new_id] = seq


def run_nsga2(template, panel, oracle, seed):
    problem = PanelAdaptiveProblem(template, panel, oracle, verbose=False)
    res = minimize(problem, NSGA2(pop_size=NSGA2_POP_SIZE),
                   ("n_gen", NSGA2_N_GEN),
                   seed=seed, verbose=False, save_history=False)
    return extract_pareto_front(res.pop.get("F"), res.pop.get("X"))


def candidate_prevalence(cand, proposer):
    # single point has mut and hxb2_pos. saltation has mutations list.
    # for saltation, average the pwm freq of the introduced aas.
    if "mutations" in cand:
        freqs = []
        for m in cand["mutations"]:
            epi_i = m["ungapped_pos"] - 424
            if 0 <= epi_i < 86:
                try:
                    freqs.append(float(proposer.pwm.iloc[epi_i][m["new_aa"]]))
                except (KeyError, IndexError):
                    pass
        return float(np.mean(freqs)) if freqs else 0.0
    else:
        epi_i = cand["hxb2_pos"] - 425
        if 0 <= epi_i < 86:
            try:
                return float(proposer.pwm.iloc[epi_i][cand["mut"]])
            except (KeyError, IndexError):
                return 0.0
        return 0.0


def pick_prevalence(sampled, panel_meta, proposer, rng):
    prevs = np.array([candidate_prevalence(c, proposer) for c in sampled])
    if prevs.sum() <= 0:
        return None, None, None

    available = np.ones(len(sampled), dtype=bool)
    for _ in range(len(sampled)):
        w = prevs * available
        if w.sum() <= 0:
            break
        w = w / w.sum()
        idx = int(rng.choice(len(sampled), p=w))

        cand = sampled[idx]
        parent = cand.get("parent_id")
        if parent not in panel_meta:
            available[idx] = False
            continue
        new_n = panel_meta[parent]["n_mut_from_seed"] + cand["n_mutations"]
        if new_n <= MAX_MUT_FROM_SEED:
            return cand, idx, int(new_n)
        available[idx] = False

    return None, None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-additions", type=int, default=None)
    args = parser.parse_args()

    n_additions = (args.n_additions if args.n_additions is not None
                   else PANEL_FINAL_SIZE - PANEL_INIT_SIZE)
    seed = args.seed

    seed_everything(seed)

    print(f"prevalence  seed={seed}  n_additions={n_additions}")

    oracle = SurrogateOracle()
    template = load_template("data/processed/cdr_template.json")
    proposer = MutationProposer(seed=seed)
    rng = np.random.RandomState(seed)

    panel = pick_init_panel(oracle, seed, n=PANEL_INIT_SIZE)
    print(f"  panel: {panel}")
    panel_meta = {vid: {"seed": vid, "n_mut_from_seed": 0} for vid in panel}

    iteration_rows = []

    for it in range(n_additions):
        print(f"\n--- iter {it}  panel_size={len(panel)} ---")

        print("  nsga-ii...")
        t0 = time.time()
        F_par, X_par, _ = run_nsga2(template, panel, oracle, seed + it * 100)
        print(f"    {time.time() - t0:.1f}s  pareto={len(F_par)}")

        F_par = np.atleast_2d(F_par)
        X_par = np.atleast_2d(X_par)
        hv = hypervolume(F_par)
        cvar = float(-F_par[:, 1].min())
        mean_pot = float(-F_par[:, 0].min())
        print(f"    hv={hv:.3f}  cvar={cvar:.3f}  mean={mean_pot:.3f}")

        print("  proposing candidates...")
        single, salt = proposer.propose_all(panel, n_saltation_per_virus=100)

        sampled = subsample_candidates(single, salt, n_total=SUBSAMPLE_TOTAL,
                                       seed=seed + it * 1000)
        best, best_idx, new_n = pick_prevalence(sampled, panel_meta, proposer, rng)

        if best is None:
            print("  WARNING: mutation cap rejected every candidate. stopping early.")
            break

        picked_seed = panel_meta[best["parent_id"]]["seed"]
        prev_val = candidate_prevalence(best, proposer)
        print(f"  picked: {best['method']}  n_mut={best['n_mutations']}  "
              f"n_from_seed={new_n}  seed={picked_seed}  prev={prev_val:.3f}")

        new_id = f"panel_rep{seed}_iter{it}"
        register_novel_virus(oracle, proposer, best["sequence"], new_id)
        panel.append(new_id)
        panel_meta[new_id] = {
            "seed": picked_seed,
            "n_mut_from_seed": new_n,
        }

        iteration_rows.append({
            "condition": "prevalence",
            "replicate": seed,
            "iteration": it,
            "panel_size": len(panel),
            "hypervolume": hv,
            "cvar_pIC50": cvar,
            "mean_pIC50": mean_pot,
            "oracle_pairs": oracle.n_pairs_predicted,
            "embed_calls": oracle.n_seqs_embedded,
            "variant_method": best["method"],
            "variant_n_mut": best["n_mutations"],
            "n_mut_from_seed": new_n,
            "picked_seed": picked_seed,
            "prevalence": prev_val,
        })

        save_dir = Path("results/phase6_runs") / f"prevalence_rep{seed}"
        save_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(iteration_rows).to_csv(save_dir / "iterations.csv", index=False)

    print("\nfinal nsga-ii on full panel...")
    t0 = time.time()
    F_final, X_final, _ = run_nsga2(template, panel, oracle, seed + 99999)
    print(f"  {time.time() - t0:.1f}s  pareto={len(F_final)}")

    F_final = np.atleast_2d(F_final)
    X_final = np.atleast_2d(X_final)
    final_seqs = [decode_to_chains(x, template) for x in X_final]

    test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()
    F_ho, n_avail = evaluate_pareto_on_virus_set(X_final, template, test_v, oracle)
    F_ho_pareto, _, _ = extract_pareto_front(F_ho)

    ho_hv = hypervolume(F_ho_pareto)
    ho_cvar = float(-F_ho[:, 1].min())
    ho_mean = float(-F_ho[:, 0].min())

    ho_breadth = {}
    for thresh in [BREADTH_PIC50_THRESHOLD, 9.2, 9.4]:
        bf = heldout_breadth_fraction(X_final, template, test_v, oracle,
                                       threshold=thresh)
        ho_breadth[f"breadth_{thresh}"] = bf

    print(f"  n_avail={n_avail}  hv={ho_hv:.3f}  cvar={ho_cvar:.3f}  mean={ho_mean:.3f}")
    for k_, v_ in ho_breadth.items():
        print(f"  {k_}: {v_:.3f}")

    out_dir = Path("results/phase6_runs") / f"prevalence_rep{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    final_meta = {
        "condition": "prevalence",
        "seed": seed,
        "final_panel": panel,
        "final_panel_meta": panel_meta,
        "n_pareto": int(len(F_final)),
        "training_hv": float(hv),
        "training_cvar": float(cvar),
        "training_mean": float(mean_pot),
        "heldout_hv": float(ho_hv),
        "heldout_cvar": float(ho_cvar),
        "heldout_mean": float(ho_mean),
        "heldout_breadth": ho_breadth,
        "oracle_pairs_total": int(oracle.n_pairs_predicted),
        "embed_calls_total": int(oracle.n_seqs_embedded),
    }
    with open(out_dir / "final.json", "w") as f:
        json.dump(final_meta, f, indent=2, default=str)

    pareto_js = {"F": F_final.tolist(), "X": X_final.tolist(), "sequences": final_seqs}
    with open(out_dir / "final_pareto.json", "w") as f:
        json.dump(pareto_js, f, default=str)

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()