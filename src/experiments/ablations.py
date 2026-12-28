"""
ablation runner for phase 6. one script, six variants.
the main adaptive condition (ensemble_10, alpha_0.2) is not here,
reuse results/phase6_runs/adaptive_rep*/final.json for that.

variants:
  no_saltation  - saltation disabled, only single-point candidates
  lambda_0      - exploration bonus off, pure ehvi
  ensemble_1    - only 1 of the 10 rf models used
  ensemble_5    - only 5 of the 10 rf models used
  alpha_0.1     - cvar cutoff at 10 percent instead of 20
  alpha_0.4     - cvar cutoff at 40 percent instead of 20

for alpha ablations, heldout eval always uses alpha=0.2 so all
subconditions are compared on the same metric.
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
from src.acquisition.ehvi import EHVIAcquisition, subsample_candidates
from src.surrogate.predict import SurrogateOracle


ABLATIONS = {
    "no_saltation": {"use_saltation": False, "lambda_": 0.1, "alpha_train": 0.2, "n_models": 10},
    "lambda_0":     {"use_saltation": True,  "lambda_": 0.0, "alpha_train": 0.2, "n_models": 10},
    "ensemble_1":   {"use_saltation": True,  "lambda_": 0.1, "alpha_train": 0.2, "n_models": 1},
    "ensemble_5":   {"use_saltation": True,  "lambda_": 0.1, "alpha_train": 0.2, "n_models": 5},
    "alpha_0.1":    {"use_saltation": True,  "lambda_": 0.1, "alpha_train": 0.1, "n_models": 10},
    "alpha_0.4":    {"use_saltation": True,  "lambda_": 0.1, "alpha_train": 0.4, "n_models": 10},
}

HELDOUT_ALPHA = 0.2  # always compare on 0.2 regardless of training alpha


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


def run_nsga2(template, panel, oracle, seed, alpha_train):
    problem = PanelAdaptiveProblem(template, panel, oracle,
                                   cvar_alpha=alpha_train, verbose=False)
    res = minimize(problem, NSGA2(pop_size=NSGA2_POP_SIZE),
                   ("n_gen", NSGA2_N_GEN),
                   seed=seed, verbose=False, save_history=False)
    return extract_pareto_front(res.pop.get("F"), res.pop.get("X"))


def filter_and_pick(sampled, details, panel_meta):
    order = np.argsort(-details["scores"])
    for idx in order:
        cand = sampled[int(idx)]
        parent = cand.get("parent_id")
        if parent not in panel_meta:
            continue
        new_n = panel_meta[parent]["n_mut_from_seed"] + cand["n_mutations"]
        if new_n <= MAX_MUT_FROM_SEED:
            return cand, int(idx), int(new_n)
    return None, None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", required=True, choices=list(ABLATIONS.keys()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-additions", type=int, default=None)
    args = parser.parse_args()

    cfg = ABLATIONS[args.ablation]
    n_additions = (args.n_additions if args.n_additions is not None
                   else PANEL_FINAL_SIZE - PANEL_INIT_SIZE)
    seed = args.seed

    seed_everything(seed)

    print(f"ablation={args.ablation}  seed={seed}  n_additions={n_additions}")
    print(f"  config: {cfg}")

    oracle = SurrogateOracle()
    if cfg["n_models"] < 10:
        oracle.models = oracle.models[:cfg["n_models"]]
        print(f"  sliced oracle to {len(oracle.models)} models")

    template = load_template("data/processed/cdr_template.json")
    proposer = MutationProposer(seed=seed)
    acq = EHVIAcquisition(oracle, seed=seed,
                         lambda_=cfg["lambda_"],
                         cvar_alpha=cfg["alpha_train"])

    panel = pick_init_panel(oracle, seed, n=PANEL_INIT_SIZE)
    print(f"  panel: {panel}")
    panel_meta = {vid: {"seed": vid, "n_mut_from_seed": 0} for vid in panel}

    iteration_rows = []

    for it in range(n_additions):
        print(f"\n--- iter {it}  panel_size={len(panel)} ---")

        print("  nsga-ii...")
        t0 = time.time()
        F_par, X_par, _ = run_nsga2(template, panel, oracle,
                                     seed + it * 100, cfg["alpha_train"])
        print(f"    {time.time() - t0:.1f}s  pareto={len(F_par)}")

        F_par = np.atleast_2d(F_par)
        X_par = np.atleast_2d(X_par)
        pareto_seqs = [decode_to_chains(x, template) for x in X_par]

        hv = hypervolume(F_par)
        cvar_train = float(-F_par[:, 1].min())
        mean_pot = float(-F_par[:, 0].min())
        print(f"    hv={hv:.3f}  cvar_train={cvar_train:.3f}  mean={mean_pot:.3f}")

        print("  proposing candidates...")
        n_salt = 100 if cfg["use_saltation"] else 0
        single, salt = proposer.propose_all(panel, n_saltation_per_virus=n_salt)

        print("  scoring candidates...")
        t0 = time.time()
        sampled = subsample_candidates(single, salt, n_total=SUBSAMPLE_TOTAL,
                                       seed=seed + it * 1000)
        cand_seqs = [c["sequence"] for c in sampled]
        details = acq.score_candidates(cand_seqs, pareto_seqs, panel)
        print(f"    {time.time() - t0:.1f}s")

        best, best_idx, new_n = filter_and_pick(sampled, details, panel_meta)
        if best is None:
            print("  WARNING: mutation cap rejected every candidate. stopping early.")
            break

        picked_seed = panel_meta[best["parent_id"]]["seed"]
        print(f"  picked: {best['method']}  n_mut={best['n_mutations']}  "
              f"n_from_seed={new_n}  seed={picked_seed}  "
              f"ehvi={details['ehvi'][best_idx]:.3f}")

        new_id = f"panel_rep{seed}_iter{it}"
        register_novel_virus(oracle, proposer, best["sequence"], new_id)
        panel.append(new_id)
        panel_meta[new_id] = {
            "seed": picked_seed,
            "n_mut_from_seed": new_n,
        }

        iteration_rows.append({
            "ablation": args.ablation,
            "seed": seed,
            "iteration": it,
            "panel_size": len(panel),
            "hypervolume": hv,
            "cvar_pIC50_train": cvar_train,
            "mean_pIC50_train": mean_pot,
            "oracle_pairs": oracle.n_pairs_predicted,
            "embed_calls": oracle.n_seqs_embedded,
            "variant_method": best["method"],
            "variant_n_mut": best["n_mutations"],
            "n_mut_from_seed": new_n,
            "picked_seed": picked_seed,
        })

        save_dir = (Path("results/tables/phase6_ablations")
                    / args.ablation / f"adaptive_rep{seed}")
        save_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(iteration_rows).to_csv(save_dir / "iterations.csv", index=False)

    print("\nfinal nsga-ii on full panel...")
    t0 = time.time()
    F_final, X_final, _ = run_nsga2(template, panel, oracle,
                                     seed + 99999, cfg["alpha_train"])
    print(f"  {time.time() - t0:.1f}s  pareto={len(F_final)}")

    F_final = np.atleast_2d(F_final)
    X_final = np.atleast_2d(X_final)
    final_seqs = [decode_to_chains(x, template) for x in X_final]

    print(f"\nheldout eval (alpha={HELDOUT_ALPHA})...")
    test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()
    F_ho, n_avail = evaluate_pareto_on_virus_set(X_final, template, test_v, oracle,
                                                   cvar_alpha=HELDOUT_ALPHA)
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

    out_dir = (Path("results/tables/phase6_ablations")
               / args.ablation / f"adaptive_rep{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    final_meta = {
        "ablation": args.ablation,
        "seed": seed,
        "config": cfg,
        "heldout_alpha": HELDOUT_ALPHA,
        "final_panel": panel,
        "final_panel_meta": panel_meta,
        "n_pareto": int(len(F_final)),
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