"""
1. surrogate gate: does the surrogate rank escape mutations correctly for
   3bnc117 against the dms ground truth?
2. design validation: for all 40 pareto antibody sets, predict escape
   scores against 3bnc117 dms mutations, compute correlations + predicted
   escape coverage.
threshold = 8.0 (ic50 1.5 ug/ml) for maintains neutralization.
tro11 ref from tro11_to_hxb.csv sequential_wt.
bf520 ref from radford 2023 site_numbering_map.csv sequential_wt
(top-level bf520_to_hxb.csv has tro11's sequence - dont use it).
"""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error

from src.surrogate.predict import SurrogateOracle
from src.utils.seeding import seed_everything

seed_everything(0)

ESCAPE_THRESHOLD = 8.0

TRO11_MAP = "data/raw/dms/TRO11_to_HXB.csv"
BF520_MAP = "data/raw/dms/Radford_2023_BF520/results/site_numbering/site_numbering_map.csv"


def build_ref_and_map(path):
    sm = pd.read_csv(path)
    sm = sm.sort_values("sequential_site").reset_index(drop=True)
    ref = "".join(sm["sequential_wt"].astype(str).tolist())
    hmap = {}
    for _, row in sm.iterrows():
        try:
            hxb2 = int(row["reference_site"])
        except (ValueError, TypeError):
            continue
        hmap[hxb2] = int(row["sequential_site"])
    return ref, hmap


def build_variants(subset, refs, maps):
    out = []
    n_skip = 0
    for _, row in subset.iterrows():
        source = row["dms_source"]
        hxb2 = int(row["hxb2_site"])
        wt = str(row["wildtype"])
        mut = str(row["mutant"])
        ref = refs[source]
        hmap = maps[source]

        if hxb2 not in hmap:
            n_skip += 1
            continue
        seq_site = hmap[hxb2]
        if ref[seq_site - 1] != wt:
            n_skip += 1
            continue

        variant = ref[:seq_site - 1] + mut + ref[seq_site:]
        out.append({
            "dms_source": source,
            "hxb2_site": hxb2,
            "wildtype": wt,
            "mutant": mut,
            "mut_effect": float(row["mut_effect"]),
            "escape_tier": row["escape_tier"],
            "variant_seq": variant,
        })
    return out, n_skip


def main():
    print("building references...")
    tro11_ref, tro11_map = build_ref_and_map(TRO11_MAP)
    bf520_ref, bf520_map = build_ref_and_map(BF520_MAP)
    print(f"  tro11: {len(tro11_ref)} aa, {len(tro11_map)} hxb2 sites")
    print(f"  bf520: {len(bf520_ref)} aa, {len(bf520_map)} hxb2 sites")
    print(f"  tro11 first 10: {tro11_ref[:10]}")
    print(f"  bf520 first 10: {bf520_ref[:10]}")

    refs = {"TRO11_3BNC117": tro11_ref, "BF520_3BNC117": bf520_ref}
    maps = {"TRO11_3BNC117": tro11_map, "BF520_3BNC117": bf520_map}

    dms = pd.read_csv("data/interim/dms_escape_mutations.csv")
    dms = dms[dms["antibody_target"] == "3BNC117"].copy()
    dms = dms[dms["dms_source"].isin(["TRO11_3BNC117", "BF520_3BNC117"])].copy()
    dms = dms[dms["mut_effect"].notna()].copy()

    corr_set = dms[dms["escape_tier"].isin(["strong", "moderate"])].copy()
    strong_set = dms[dms["escape_tier"] == "strong"].copy()
    print(f"\ncorr set: {len(corr_set)}  strong set: {len(strong_set)}")

    corr_variants, n_skip = build_variants(corr_set, refs, maps)
    print(f"  corr variants: {len(corr_variants)}, skipped {n_skip}")
    strong_variants, n_skip = build_variants(strong_set, refs, maps)
    print(f"  strong variants: {len(strong_variants)}, skipped {n_skip}")

    if len(corr_variants) < 10:
        print("too few corr variants built. check site map and reference reconstruction.")
        return

    print("\nloading oracle...")
    oracle = SurrogateOracle()

    all_virus_seqs = list(set(
        [v["variant_seq"] for v in corr_variants] +
        [v["variant_seq"] for v in strong_variants] +
        [tro11_ref, bf520_ref]
    ))
    print(f"\nembedding {len(all_virus_seqs)} unique viruses...")
    virus_embs = oracle._embed_viruses_batched(all_virus_seqs)
    seq_to_col = {s: i for i, s in enumerate(all_virus_seqs)}

    pareto_by_cond_seed = {}
    unique_chain_set = set()
    for cond in ["adaptive", "fixed", "random", "prevalence"]:
        for seed in range(10):
            p = Path(f"results/phase6_runs/{cond}_rep{seed}/final_pareto.json")
            if not p.exists():
                print(f"  MISSING: {p}")
                continue
            d = json.load(open(p))
            seqs = d["sequences"]
            pareto_by_cond_seed[(cond, seed)] = seqs
            for chain in seqs:
                unique_chain_set.add((chain[0], chain[1]))

    unique_chains = list(unique_chain_set)
    print(f"\nunique pareto chains: {len(unique_chains)}")
    pareto_ab_embs = oracle._embed_antibodies_batched(unique_chains)
    chain_to_idx = {c: i for i, c in enumerate(unique_chains)}

    h_3bnc = oracle.heavy_emb["3BNC117"]
    l_3bnc = oracle.light_emb["3BNC117"]
    ab_3bnc_feat = np.concatenate([h_3bnc, l_3bnc])

    all_ab_feats = list(pareto_ab_embs) + [ab_3bnc_feat]
    n_abs = len(all_ab_feats)
    n_vir = len(all_virus_seqs)
    print(f"\nprediction matrix: {n_abs} abs x {n_vir} viruses = {n_abs*n_vir} pairs")

    X = np.empty((n_abs * n_vir, 3840), dtype=np.float32)
    idx = 0
    for i in range(n_abs):
        ab_f = all_ab_feats[i]
        for j in range(n_vir):
            X[idx] = np.concatenate([ab_f, virus_embs[j]])
            idx += 1

    print("predicting...")
    mean_all, _ = oracle._predict_from_features(X)
    mean_all = mean_all.reshape(n_abs, n_vir)
    print(f"  shape: {mean_all.shape}")

    # surrogate gate
    print("\n=== surrogate gate: 3BNC117 ===")
    gate_idx = n_abs - 1
    gate_rows = []
    for v in corr_variants:
        var_col = seq_to_col[v["variant_seq"]]
        ref_col = seq_to_col[refs[v["dms_source"]]]
        pic50_ref = float(mean_all[gate_idx, ref_col])
        pic50_var = float(mean_all[gate_idx, var_col])
        gate_rows.append({
            "dms_source": v["dms_source"],
            "hxb2_site": v["hxb2_site"],
            "wildtype": v["wildtype"],
            "mutant": v["mutant"],
            "mut_effect": v["mut_effect"],
            "pred_escape": pic50_ref - pic50_var,
            "escape_tier": v["escape_tier"],
        })
    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv("results/tables/phase7_surrogate_gate_raw.csv", index=False)

    gate_summary = []
    for source in ["TRO11_3BNC117", "BF520_3BNC117"]:
        sub = gate_df[gate_df["dms_source"] == source]
        if len(sub) < 3:
            continue
        pr, pp = pearsonr(sub["pred_escape"], sub["mut_effect"])
        sr, sp = spearmanr(sub["pred_escape"], sub["mut_effect"])
        rmse = float(np.sqrt(mean_squared_error(sub["mut_effect"], sub["pred_escape"])))
        gate_summary.append({
            "antibody": "3BNC117",
            "dms_source": source,
            "n_mutations": len(sub),
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp,
            "rmse": rmse,
        })

    gate_summary = pd.DataFrame(gate_summary)
    gate_summary.to_csv("results/tables/phase7_surrogate_gate.csv", index=False)
    print(gate_summary.round(4).to_string(index=False))

    if (gate_summary["pearson_r"] > 0.3).all():
        verdict = "PASS"
    elif (gate_summary["pearson_r"] > 0.3).any():
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    print(f"\ngate verdict: {verdict} (pearson_r > 0.3 threshold)")

    # design validation
    print("\n=== design validation ===")
    stats_rows = []
    cov_rows = []

    for (cond, seed), seqs in pareto_by_cond_seed.items():
        for j, chain in enumerate(seqs):
            ab_idx = chain_to_idx[(chain[0], chain[1])]
            pred_row = mean_all[ab_idx]

            for source in ["TRO11_3BNC117", "BF520_3BNC117"]:
                ref_col = seq_to_col[refs[source]]
                pic50_ref = float(pred_row[ref_col])

                source_vars = [v for v in corr_variants if v["dms_source"] == source]
                pred_escapes = np.array([
                    pic50_ref - float(pred_row[seq_to_col[v["variant_seq"]]])
                    for v in source_vars
                ])
                measured = np.array([v["mut_effect"] for v in source_vars])

                if len(pred_escapes) < 3:
                    continue

                pr, _ = pearsonr(pred_escapes, measured)
                sr, _ = spearmanr(pred_escapes, measured)
                rmse = float(np.sqrt(mean_squared_error(measured, pred_escapes)))

                n_top = max(1, int(round(0.1 * len(pred_escapes))))
                top_pred = set(np.argsort(-pred_escapes)[:n_top])
                top_meas = set(np.argsort(-measured)[:n_top])
                overlap = len(top_pred & top_meas) / n_top

                stats_rows.append({
                    "condition": cond,
                    "seed": seed,
                    "pareto_idx": j,
                    "dms_source": source,
                    "n_mutations": len(pred_escapes),
                    "pearson_r": pr,
                    "spearman_rho": sr,
                    "rmse": rmse,
                    "top10pct_overlap": overlap,
                })

            for source in ["TRO11_3BNC117", "BF520_3BNC117"]:
                source_strong = [v for v in strong_variants if v["dms_source"] == source]
                if not source_strong:
                    continue
                n_cov = sum(
                    1 for v in source_strong
                    if float(pred_row[seq_to_col[v["variant_seq"]]]) > ESCAPE_THRESHOLD
                )
                cov_rows.append({
                    "condition": cond,
                    "seed": seed,
                    "pareto_idx": j,
                    "dms_source": source,
                    "predicted_escape_coverage": n_cov / len(source_strong),
                })

    stats_df = pd.DataFrame(stats_rows)
    cov_df = pd.DataFrame(cov_rows)
    stats_df.to_csv("results/tables/phase7_dms_validation_raw_stats.csv", index=False)
    cov_df.to_csv("results/tables/phase7_dms_validation_raw_cov.csv", index=False)

    stats_agg = stats_df.groupby(["condition", "seed", "dms_source"])[
        ["pearson_r", "spearman_rho", "rmse", "top10pct_overlap"]
    ].mean().reset_index().rename(columns={
        "pearson_r": "mean_pearson_r",
        "spearman_rho": "mean_spearman_rho",
        "rmse": "mean_rmse",
        "top10pct_overlap": "mean_top10pct_overlap",
    })
    cov_agg_mean = cov_df.groupby(["condition", "seed", "dms_source"])[
        "predicted_escape_coverage"
    ].mean().reset_index().rename(columns={
        "predicted_escape_coverage": "mean_predicted_escape_coverage",
    })
    cov_agg_max = cov_df.groupby(["condition", "seed", "dms_source"])[
        "predicted_escape_coverage"
    ].max().reset_index().rename(columns={
        "predicted_escape_coverage": "max_predicted_escape_coverage",
    })

    final_df = stats_agg.merge(cov_agg_mean, on=["condition", "seed", "dms_source"])
    final_df = final_df.merge(cov_agg_max, on=["condition", "seed", "dms_source"])
    final_df.to_csv("results/tables/phase7_dms_validation.csv", index=False)

    print(f"\nwrote results/tables/phase7_dms_validation.csv ({len(final_df)} rows)")

    print("\nsummary (mean across seeds):")
    print(final_df.groupby(["condition", "dms_source"])[
        ["mean_pearson_r", "mean_spearman_rho", "mean_predicted_escape_coverage"]
    ].mean().round(3).to_string())

    print("\n7.2 done.")


if __name__ == "__main__":
    main()