"""
bi-level loop for experiment
"""

from curses.panel import panel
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
    extract_pareto_front, hypervolume, REF_POINT,
    evaluate_pareto_on_virus_set, heldout_breadth_fraction,
)
from src.optimize.proposer import MutationProposer
from src.acquisition.ehvi import EHVIAcquisition
from src.surrogate.predict import SurrogateOracle


def pick_initial_panel(vt_path, train_v_path, oracle, n=5, seed=0):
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


def register_novel_virus(oracle, proposer, virus_seq, new_id):
    emb = oracle._embed_viruses_batched([virus_seq])[0]
    oracle.virus_emb[new_id] = emb
    proposer._seq_cache[new_id] = virus_seq
    return new_id


def run_bilevel_replicate(oracle, template, proposer, seed=0,
                          n_initial=5, n_additions=4,
                          pop_size=50, n_generations=15,
                          n_candidates_per_iter=100,
                          n_mc_samples=32, lambda_=0.1):
    print("=" * 60)
    print(f"PHASE 5.2 BI-LEVEL LOOP -- EXPERIMENTAL, seed={seed}")
    print("=" * 60)

    print("\ninit panel (stratified, cache-filtered)...")
    panel, clades = pick_initial_panel(
        "data/processed/virus_table_with_clade.csv",
        "data/processed/train_virus_ids.csv",
        oracle, n=n_initial, seed=seed,
    )
    print(f"  panel: {panel}")
    print(f"  clades: {clades}")

    acq = EHVIAcquisition(
        oracle, ref_point=REF_POINT,
        n_mc_samples=n_mc_samples, lambda_=lambda_,
        cvar_alpha=0.2, seed=seed,
    )

    history = []

    for iter_idx in range(n_additions):
        print(f"\n{'='*60}")
        print(f"ITERATION {iter_idx}  (current panel size {len(panel)})")
        print("=" * 60)

        # nsga ii
        print(f"\n  nsga-ii (pop={pop_size}, gen={n_generations})...")
        problem = PanelAdaptiveProblem(template, panel, oracle, verbose=False)
        algorithm = NSGA2(pop_size=pop_size)
        t0 = time.time()
        res = minimize(problem, algorithm, ("n_gen", n_generations),
                       seed=seed + iter_idx, verbose=False, save_history=False)
        nsga_time = time.time() - t0
        print(f"    finished in {nsga_time:.1f}s")

        F_pop = res.pop.get("F")
        X_pop = res.pop.get("X")
        F_pareto, X_pareto, _ = extract_pareto_front(F_pop, X_pop)
        X_pareto = np.atleast_2d(X_pareto)

        hv = hypervolume(F_pareto)
        best_potency = -F_pareto[:, 0].min()
        best_breadth = -F_pareto[:, 1].min()
        print(f"    pareto size={len(F_pareto)}  hv={hv:.4f}  "
              f"potency={best_potency:.2f}  breadth={best_breadth:.2f}")

        # candidate proposer
        print(f"\n  proposing candidates on current panel...")
        t0 = time.time()
        single_pool, salt_pool = proposer.propose_all(
            panel, n_saltation_per_virus=100,
        )
        print(f"    {len(single_pool)} single + {len(salt_pool)} salt "
              f"in {time.time()-t0:.1f}s")

        # score and pick
        print(f"\n  ehvi scoring (n_sample={n_candidates_per_iter})...")
        pareto_ab_seqs = [decode_to_chains(x, template) for x in X_pareto]
        t0 = time.time()
        best_cand, details, _ = acq.select_next(
            single_pool, salt_pool, pareto_ab_seqs, panel,
            n_sample=n_candidates_per_iter, seed=seed + iter_idx,
        )
        score_time = time.time() - t0
        print(f"    scored in {score_time:.1f}s")

        best_idx = int(np.argmax(details["scores"]))
        print(f"    top: {best_cand.get('method')}  "
              f"n_mut={best_cand.get('n_mutations')}  "
              f"ehvi={details['ehvi'][best_idx]:.4f}  "
              f"score={details['scores'][best_idx]:.4f}  "
              f"std_norm={details['std_norm'][best_idx]:.4f}")

        # register new viruses
        new_id = f"panel_rep{seed}_iter{iter_idx}"
        register_novel_virus(oracle, proposer, best_cand["sequence"], new_id)   # ← added proposer as 2nd arg
        panel.append(new_id)
        print(f"    added {new_id} -> panel size {len(panel)}")

        # log
        history.append({
            "iteration": iter_idx,
            "panel_size_before_add": len(panel) - 1,
            "hv": hv,
            "cvar_pIC50": best_breadth,
            "mean_pIC50": best_potency,
            "n_pareto": len(F_pareto),
            "variant_added_id": new_id,
            "variant_added_parent": best_cand.get("parent_id"),
            "variant_added_method": best_cand.get("method"),
            "variant_added_n_mutations": best_cand.get("n_mutations"),
            "ehvi_selected": float(details["ehvi"][best_idx]),
            "score_selected": float(details["scores"][best_idx]),
            "std_norm_selected": float(details["std_norm"][best_idx]),
            "oracle_calls_total": oracle._n_predict_pairs,
            "embed_calls_total": oracle._n_embed_calls,
            "nsga_time_s": round(nsga_time, 1),
            "score_time_s": round(score_time, 1),
        })

    # final nsga-ii
    print(f"\n{'='*60}")
    print(f"FINAL NSGA-II (panel size {len(panel)})")
    print("=" * 60)
    problem = PanelAdaptiveProblem(template, panel, oracle, verbose=False)
    algorithm = NSGA2(pop_size=pop_size)
    t0 = time.time()
    res = minimize(problem, algorithm, ("n_gen", n_generations),
                   seed=seed + n_additions, verbose=False, save_history=False)
    print(f"  finished in {time.time()-t0:.1f}s")

    F_pop = res.pop.get("F")
    X_pop = res.pop.get("X")
    F_pareto, X_pareto, _ = extract_pareto_front(F_pop, X_pop)
    X_pareto = np.atleast_2d(X_pareto)

    hv_final = hypervolume(F_pareto)
    best_potency_final = -F_pareto[:, 0].min()
    best_breadth_final = -F_pareto[:, 1].min()
    print(f"  pareto size={len(F_pareto)}  hv={hv_final:.4f}  "
          f"potency={best_potency_final:.2f}  breadth={best_breadth_final:.2f}")

    # held-out eval
    print("\nheld-out evaluation (test_virus_ids.csv, never seen before)...")
    test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()
    F_ho, n_avail = evaluate_pareto_on_virus_set(X_pareto, template, test_v, oracle)
    hv_ho = hypervolume(F_ho)
    ho_potency = -F_ho[:, 0]
    ho_breadth = -F_ho[:, 1]
    bf_7 = heldout_breadth_fraction(X_pareto, template, test_v, oracle, threshold=7.0)
    bf_75 = heldout_breadth_fraction(X_pareto, template, test_v, oracle, threshold=7.5)
    print(f"  breadth fraction (pIC50 > 7.0): {bf_7:.3f}")
    print(f"  breadth fraction (pIC50 > 7.5): {bf_75:.3f}")
    print(f"  {n_avail} held-out viruses")
    print(f"  hv={hv_ho:.4f}")
    print(f"  potency range: {ho_potency.min():.2f} - {ho_potency.max():.2f}")
    print(f"  breadth range: {ho_breadth.min():.2f} - {ho_breadth.max():.2f}")
    print(f"  breadth fraction (pIC50 > 6.0): {bf:.3f}")

    # save
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    hist_df = pd.DataFrame(history)
    hist_path = f"results/tables/phase5_experimental_rep{seed}.csv"
    hist_df.to_csv(hist_path, index=False)
    print(f"\nsaved history: {hist_path}")

    final_row = {
        "condition": "experimental",
        "seed": seed,
        "n_initial_panel": n_initial,
        "n_additions": n_additions,
        "final_panel_size": len(panel),
        "final_panel": "|".join(panel),
        "final_hv_train": hv_final,
        "final_potency_train": best_potency_final,
        "final_breadth_train": best_breadth_final,
        "final_pareto_size": len(F_pareto),
        "hv_heldout": hv_ho,
        "heldout_potency_best": float(ho_potency.max()),
        "heldout_breadth_best": float(ho_breadth.max()),
        "heldout_breadth_fraction": bf,
        "n_heldout_viruses": n_avail,
        "total_oracle_pairs": oracle._n_predict_pairs,
        "total_embed_calls": oracle._n_embed_calls,
        "heldout_breadth_fraction_7": bf_7,
        "heldout_breadth_fraction_75": bf_75,
    }
    final_path = f"results/tables/phase5_final_rep{seed}.csv"
    pd.DataFrame([final_row]).to_csv(final_path, index=False)
    print(f"saved final:   {final_path}")

    return history, final_row


def main():
    print("=" * 60)
    print("PHASE 5.2 BI-LEVEL LOOP -- EXPERIMENTAL, 1 REPLICATE (seed=0)")
    print("=" * 60)

    print("\nloading oracle...")
    oracle = SurrogateOracle()

    print("\nloading template...")
    template = load_template("data/processed/cdr_template.json")

    print("\nloading proposer...")
    proposer = MutationProposer(seed=0)

    history, final_row = run_bilevel_replicate(
        oracle, template, proposer, seed=0,
    )

    print("REPLICATE COMPLETE")
    print("=" * 60)
    print(f"  final panel size:  {final_row['final_panel_size']}")
    print(f"  final HV (train):  {final_row['final_hv_train']:.4f}")
    print(f"  held-out HV:       {final_row['hv_heldout']:.4f}")
    print(f"  held-out breadth:  {final_row['heldout_breadth_fraction']:.3f}")
    print(f"  oracle pairs:      {final_row['total_oracle_pairs']}")
    print(f"  embed calls:       {final_row['total_embed_calls']}")
    print("\nNEXT: run 9 more replicates (seeds 1-9), then baselines in phase 6")


if __name__ == "__main__":
    main()