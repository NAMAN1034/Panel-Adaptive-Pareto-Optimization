import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.seeding import seed_everything

seed_everything(0)

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = Path("results/tables")

# okabe-ito palette (colorblind safe)
COLORS = {
    "adaptive": "#0072B2",
    "fixed": "#D55E00",
    "random": "#009E73",
    "prevalence": "#CC79A7",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.color": "#D9DEE5",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
    "savefig.dpi": 320,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def bootstrap_ci(vals, n_boot=5000, ci=95):
    vals = np.asarray(vals)
    if len(vals) == 0:
        return np.nan, np.nan
    rng = np.random.RandomState(0)
    means = np.array([rng.choice(vals, size=len(vals), replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)


def save_fig(fig, name):
    # constrained_layout is set at figure creation; bbox_inches keeps exported
    # PNG/PDF margins consistent and prevents clipped labels.
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / name.replace(".png", ".pdf"),
                bbox_inches="tight", facecolor="white")
    print(f"  saved {name}")


def add_bracket(ax, x1, x2, y, text, h=None):
    """Draw a significance bracket in data coordinates with readable spacing."""
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-6)
    h = 0.025 * span if h is None else h
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=0.9, color="#343A40", clip_on=False, zorder=5)
    ax.text((x1 + x2) / 2, y + h + 0.012 * span, text,
            ha="center", va="bottom", fontsize=8, color="#24292F",
            clip_on=False, zorder=6)


def finish_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="-", alpha=0.7)
    ax.tick_params(axis="both", length=3, color="#68717D")
    ax.margins(x=0.06)


# fig 1: learning curves
def fig1_learning_curves():
    it = pd.read_csv(TAB_DIR / "phase7_iteration_summary.csv")
    print("fig1: iteration columns", list(it.columns))

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)

    for cond in ["adaptive", "random", "prevalence"]:
        sub = it[it["condition"] == cond]
        g = sub.groupby("iteration")["hypervolume"]
        x = g.mean().index.values
        y = g.mean().values
        lo = np.array([bootstrap_ci(sub[sub["iteration"] == i]["hypervolume"].values)[0] for i in x])
        hi = np.array([bootstrap_ci(sub[sub["iteration"] == i]["hypervolume"].values)[1] for i in x])
        ax.plot(x, y, marker="o", ms=3, lw=1.5, color=COLORS[cond], label=cond)
        ax.fill_between(x, lo, hi, color=COLORS[cond], alpha=0.15, lw=0)

    # fixed has no outer loop, plot final training hv as horizontal band
    fixed_hv = []
    for seed in range(10):
        p = Path(f"results/tables/phase6_baselines/fixed_rep{seed}/final.json")
        if p.exists():
            d = json.load(open(p))
            fixed_hv.append(d.get("best_run_hv", np.nan))
    fixed_hv = np.array([v for v in fixed_hv if not np.isnan(v)])
    if len(fixed_hv) > 0:
        m = fixed_hv.mean()
        lo, hi = bootstrap_ci(fixed_hv)
        ax.axhspan(lo, hi, color=COLORS["fixed"], alpha=0.08)
        ax.axhline(m, color=COLORS["fixed"], ls="--", lw=1.2,
                   label="fixed (no growth)")

    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("Training hypervolume (HV)")
    ax.set_title("Learning curves", pad=12)
    ax.legend(frameon=False, loc="best", handlelength=2.2)
    finish_axis(ax)
    save_fig(fig, "fig1_learning_curves.png")
    plt.close(fig)


# fig 2: heldout cvar box + strip
def fig2_heldout_cvar():
    df = pd.read_csv(TAB_DIR / "phase7_heldout_summary.csv")
    stats = pd.read_csv(TAB_DIR / "phase7_stats.csv")
    stats = stats[stats["metric"] == "heldout_cvar"]

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    order = ["adaptive", "fixed", "random", "prevalence"]
    pal = [COLORS[c] for c in order]

    sns.boxplot(data=df, x="condition", y="heldout_cvar", order=order,
                palette=pal, width=0.45, showfliers=False,
                medianprops=dict(color="k", lw=1.5), ax=ax)
    sns.stripplot(data=df, x="condition", y="heldout_cvar", order=order,
                  palette=pal, size=4, alpha=0.8, jitter=0.12, ax=ax)

    ymin = df["heldout_cvar"].min()
    ymax = df["heldout_cvar"].max()
    span = max(ymax - ymin, 0.05)
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.42 * span)
    for i, bl in enumerate(["fixed", "random", "prevalence"]):
        match = stats[stats["baseline"] == bl]
        if match.empty:
            continue
        p = match.iloc[0]["p_bonferroni"]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        add_bracket(ax, 0, i + 1, ymax + 0.06 * span + i * 0.10 * span, stars)

    ax.set_xlabel("")
    ax.set_ylabel("Held-out CVaR pIC50 (alpha=0.2)")
    ax.set_title("Held-out CVaR by condition", pad=12)
    finish_axis(ax)
    save_fig(fig, "fig2_heldout_cvar_box.png")
    plt.close(fig)


# fig 3: pareto front scatter heldout, seed 0 adaptive vs fixed
def fig3_pareto_scatter():
    try:
        from src.surrogate.predict import SurrogateOracle
        from src.optimize.template import load_template
        from src.optimize.pareto import evaluate_pareto_on_virus_set

        print("fig3: loading oracle for heldout pareto scatter...")
        oracle = SurrogateOracle()
        template = load_template("data/processed/cdr_template.json")
        test_v = pd.read_csv("data/processed/test_virus_ids.csv")["virus_id"].tolist()

        fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
        for cond in ["adaptive", "fixed"]:
            p = Path(f"results/tables/phase6_baselines/{cond}_rep0/final_pareto.json")
            d = json.load(open(p))
            X = np.array(d["X"], dtype=float)
            F, n_av = evaluate_pareto_on_virus_set(X, template, test_v, oracle)
            pot = -F[:, 0]
            br = -F[:, 1]
            ax.scatter(pot, br, s=40, label=f"{cond} (seed 0)",
                       color=COLORS[cond], edgecolor="k", lw=0.5, zorder=3)

        ax.set_xlabel("Held-out potency (mean pIC50)")
        ax.set_ylabel("Held-out breadth (CVaR pIC50)")
        ax.set_title("Held-out Pareto fronts · seed 0", pad=12)
        ax.legend(frameon=False, loc="best", handlelength=2.2)
        finish_axis(ax)
        save_fig(fig, "fig3_pareto_heldout.png")
        plt.close(fig)
    except Exception as e:
        print(f"fig3 skipped (oracle not available): {e}")


# fig 4: breadth fraction and oracle efficiency bars
def fig4_breadth_oracle():
    df = pd.read_csv(TAB_DIR / "phase7_heldout_summary.csv")
    order = ["adaptive", "fixed", "random", "prevalence"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), constrained_layout=True)

    # left: breadth at 3 thresholds
    ax = axes[0]
    x = np.arange(len(order))
    width = 0.25
    thresholds = ["breadth_9.03", "breadth_9.2", "breadth_9.4"]
    for i, t in enumerate(thresholds):
        means = [df[df["condition"] == c][t].mean() for c in order]
        errs = [bootstrap_ci(df[df["condition"] == c][t].values) for c in order]
        yerr = [[m - e[0] for m, e in zip(means, errs)],
                [e[1] - m for m, e in zip(means, errs)]]
        ax.bar(x + i * width, means, width, yerr=yerr, capsize=2,
               label=t.replace("breadth_", "pIC50 > "),
               color=["#56B4E9", "#009E73", "#F0E442"][i], edgecolor="k", lw=0.4)
    ax.set_xticks(x + width)
    ax.set_xticklabels(order, rotation=0, ha="center")
    ax.set_xlim(-0.25, len(order) - 0.05)
    ax.set_ylabel("Held-out breadth fraction")
    ax.set_title("Breadth at three thresholds", pad=12)
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=1)
    finish_axis(ax)

    # right: oracle pairs
    ax = axes[1]
    means = [df[df["condition"] == c]["oracle_pairs"].mean() for c in order]
    errs = [bootstrap_ci(df[df["condition"] == c]["oracle_pairs"].values) for c in order]
    yerr = [[m - e[0] for m, e in zip(means, errs)],
            [e[1] - m for m, e in zip(means, errs)]]
    ax.bar(x, means, yerr=yerr, capsize=2,
           color=[COLORS[c] for c in order], edgecolor="k", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=0, ha="center")
    ax.set_ylabel("Oracle pairs per run")
    ax.set_title("Oracle efficiency", pad=12)
    finish_axis(ax)

    save_fig(fig, "fig4_breadth_oracle_bars.png")
    plt.close(fig)


# fig 5: ablation bar chart
def fig5_ablations():
    vs = pd.read_csv(TAB_DIR / "phase6_ablations" / "vs_main.csv")
    vs = vs[vs["metric"] == "heldout_cvar"].copy()
    agg = pd.read_csv(TAB_DIR / "phase6_ablations" / "summary_aggregated.csv")
    # map condition -> std
    std_map = dict(zip(agg["condition"], agg["heldout_cvar_sd"]))

    main_mean = vs["main_mean"].iloc[0]
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    labels = ["full adaptive"] + vs["ablation"].tolist()
    means = [main_mean] + vs["ablation_mean"].tolist()
    stds = [np.nan] + [std_map.get(a, np.nan) for a in vs["ablation"].tolist()]
    colors = [COLORS["adaptive"]] + ["#999999"] * len(vs)

    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, edgecolor="k", lw=0.4,
                  yerr=stds, capsize=2)
    ax.axhline(main_mean, color=COLORS["adaptive"], ls="--", lw=1.2,
               alpha=0.8, label="Full adaptive mean")
    top = max(np.nanmax(np.asarray(means) + np.nan_to_num(stds, nan=0)), main_mean)
    bottom = min(np.nanmin(means), main_mean)
    span = max(top - bottom, 0.05)
    ax.set_ylim(bottom - 0.12 * span, top + 0.25 * span)

    for i, row in vs.iterrows():
        p = row["p"]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        offset = (std_map.get(row["ablation"], 0) or 0) + 0.035 * span
        ax.text(i + 1, row["ablation_mean"] + offset, stars,
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Held-out CVaR pIC50 (alpha=0.2)")
    ax.set_title("Ablation performance", pad=12)
    finish_axis(ax)
    save_fig(fig, "fig5_ablation_cvar.png")
    plt.close(fig)


# fig 6: calibration scatter + binned bars
def fig6_calibration():
    cal_path = TAB_DIR / "phase7_calibration.csv"
    if not cal_path.exists():
        print("fig6: calibration csv missing, computing with oracle...")
        from src.surrogate.predict import SurrogateOracle
        oracle = SurrogateOracle()
        test_both = pd.read_csv("data/processed/test_pairs_both_heldout.csv")
        X_list, y_list = [], []
        for _, row in test_both.iterrows():
            ab = row["antibody_id"]; v = row["virus_id"]
            if ab in oracle.heavy_emb and ab in oracle.light_emb and v in oracle.virus_emb:
                X_list.append(np.concatenate([oracle.heavy_emb[ab],
                                              oracle.light_emb[ab],
                                              oracle.virus_emb[v]]))
                y_list.append(row["pIC50"])
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        preds = np.stack([m.predict(X) for m in oracle.models], axis=0)
        y_mean = preds.mean(axis=0)
        y_std = preds.std(axis=0)
        abs_err = np.abs(y - y_mean)
        cal = pd.DataFrame({"y_true": y, "y_mean": y_mean,
                            "y_std": y_std, "abs_err": abs_err})
        cal.to_csv(cal_path, index=False)
    else:
        cal = pd.read_csv(cal_path)

    from scipy.stats import pearsonr
    r = pearsonr(cal["y_std"], cal["abs_err"])[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.scatter(cal["y_std"], cal["abs_err"], s=9, alpha=0.28, color="#0072B2", edgecolors="none")
    z = np.polyfit(cal["y_std"], cal["abs_err"], 1)
    xs = np.linspace(cal["y_std"].min(), cal["y_std"].max(), 50)
    ax.plot(xs, np.polyval(z, xs), color="#D55E00", lw=1.2)
    ax.set_xlabel("Ensemble std")
    ax.set_ylabel("|error|")
    ax.set_title(f"Calibration scatter\nr = {r:.2f}", pad=10)
    finish_axis(ax)

    ax = axes[1]
    bins = pd.qcut(cal["y_std"], q=5, labels=False)
    means = cal.groupby(bins)["abs_err"].mean()
    ax.bar(range(1, 6), means.values, color="#56B4E9", edgecolor="k", lw=0.4)
    ax.set_xlabel("Std quintile")
    ax.set_ylabel("Mean |error|")
    ax.set_title("Error by uncertainty quintile", pad=10)
    finish_axis(ax)

    save_fig(fig, "fig6_calibration.png")
    plt.close(fig)


# fig 7: dms validation scatter (gate)
def fig7_dms_validation():
    raw = pd.read_csv(TAB_DIR / "phase7_surrogate_gate_raw.csv")
    gate = pd.read_csv(TAB_DIR / "phase7_surrogate_gate.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    for i, src in enumerate(["TRO11_3BNC117", "BF520_3BNC117"]):
        ax = axes[i]
        sub = raw[raw["dms_source"] == src]
        ax.scatter(sub["mut_effect"], sub["pred_escape"], s=12,
                   alpha=0.7, color="#0072B2", edgecolor="k", lw=0.2)
        lims = [min(sub["mut_effect"].min(), sub["pred_escape"].min()) - 0.2,
                max(sub["mut_effect"].max(), sub["pred_escape"].max()) + 0.2]
        ax.plot(lims, lims, ls="--", color="k", lw=0.8)
        r = gate[gate["dms_source"] == src]["pearson_r"].iloc[0]
        rho = gate[gate["dms_source"] == src]["spearman_rho"].iloc[0]
        ax.set_title(f"{src.replace('_', ' ')}\nr = {r:.2f}  ·  ρ = {rho:.2f}", pad=10)
        ax.set_xlabel("Measured mut effect")
        ax.set_ylabel("Predicted escape score")
        finish_axis(ax)

    save_fig(fig, "fig7_dms_validation_scatter.png")
    plt.close(fig)


# fig 8: predicted escape coverage box + strip + brackets
def fig8_escape_coverage():
    df = pd.read_csv(TAB_DIR / "phase7_dms_validation.csv")
    stats = pd.read_csv(TAB_DIR / "phase7_dms_stats.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True, constrained_layout=True)
    order = ["adaptive", "fixed", "random", "prevalence"]
    pal = [COLORS[c] for c in order]

    for i, src in enumerate(["TRO11_3BNC117", "BF520_3BNC117"]):
        ax = axes[i]
        sub = df[df["dms_source"] == src]
        sns.boxplot(data=sub, x="condition", y="mean_predicted_escape_coverage",
                    order=order, palette=pal, width=0.45,
                    showfliers=False, medianprops=dict(color="k", lw=1.2), ax=ax)
        sns.stripplot(data=sub, x="condition", y="mean_predicted_escape_coverage",
                      order=order, palette=pal, size=4, alpha=0.8,
                      jitter=0.12, ax=ax)

        ymin = sub["mean_predicted_escape_coverage"].min()
        ymax = sub["mean_predicted_escape_coverage"].max()
        span = max(ymax - ymin, 0.05)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.42 * span)
        st = stats[stats["dms_source"] == src]
        for j, bl in enumerate(["fixed", "random", "prevalence"]):
            match = st[st["baseline"] == bl]
            if match.empty:
                continue
            p = match.iloc[0]["p_bonferroni"]
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            add_bracket(ax, 0, j + 1, ymax + 0.06 * span + j * 0.10 * span, stars)

        ax.set_title(src.replace("_", " "))
        ax.set_xlabel("")
        if i == 0:
            ax.set_ylabel("Predicted escape coverage")
        finish_axis(ax)

    save_fig(fig, "fig8_escape_coverage_box.png")
    plt.close(fig)


def main():
    print("building figures...")
    fig1_learning_curves()
    fig2_heldout_cvar()
    fig3_pareto_scatter()
    fig4_breadth_oracle()
    fig5_ablations()
    fig6_calibration()
    fig7_dms_validation()
    fig8_escape_coverage()
    print("\n7.5 done.")


if __name__ == "__main__":
    main()