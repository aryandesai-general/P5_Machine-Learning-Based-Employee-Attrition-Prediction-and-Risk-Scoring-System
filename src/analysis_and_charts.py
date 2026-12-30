import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data_pipeline import (
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    SCORED_DATA_PATH,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#111111",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.6,
        "savefig.dpi": 300,
    }
)

DARK = "#111827"
MID = "#4b5563"
LIGHT = "#9ca3af"
PALE = "#d1d5db"
SLATE = "#1f2937"


def make_fig1_attrition_overview(eda: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.25), gridspec_kw={"width_ratios": [1.35, 1.0]})

    roles = sorted(eda["by_job_role"], key=lambda r: r["attrition_rate"])
    y_pos = np.arange(len(roles))
    rates = [r["attrition_rate"] * 100 for r in roles]
    err_lo = [(r["attrition_rate"] - r["ci_low"]) * 100 for r in roles]
    err_hi = [(r["ci_high"] - r["attrition_rate"]) * 100 for r in roles]
    labels = [f"{r['JobRole']} (n={r['count']})" for r in roles]

    ax = axes[0]
    ax.barh(y_pos, rates, color=[DARK if v >= 20 else MID if v >= 14 else PALE for v in rates], height=0.66)
    ax.errorbar(rates, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.2)
    ax.axvline(eda["audit"]["attrition_rate"] * 100, color="#6b7280", linestyle=":", linewidth=0.95, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("Observed attrition rate (%) with Wilson 95% CI")
    ax.set_title("Attrition Rate by Job Role")
    ax.grid(axis="x", linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 56)
    for y, v, hi in zip(y_pos, rates, err_hi):
        ax.text(v + hi + 1.0, y, f"{v:.1f}%", va="center", fontsize=6.6, color="#111111",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4))

    ax2 = axes[1]
    travel_order = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    travel_labels = ["Non-Travel", "Rarely", "Frequently"]
    x = np.arange(len(travel_order))
    width = 0.35
    ot_map = {(r["OverTime"], r["BusinessTravel"]): r["attrition_rate"] * 100 for r in eda["overtime_travel"]}
    no_vals = [ot_map.get(("No", t), 0) for t in travel_order]
    yes_vals = [ot_map.get(("Yes", t), 0) for t in travel_order]

    b1 = ax2.bar(x - width / 2, no_vals, width, label="OverTime: No", color=PALE, edgecolor=MID, linewidth=0.5)
    b2 = ax2.bar(x + width / 2, yes_vals, width, label="OverTime: Yes", color=DARK)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(travel_labels, fontsize=7.8)
    ax2.set_ylabel("Observed attrition rate (%)")
    ax2.set_title("Overtime × Business Travel")
    ax2.set_ylim(0, max(yes_vals) + 12)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax2.grid(axis="y", linestyle="-", alpha=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "fig1_attrition_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_model_comparison(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.15))
    models_to_plot = [
        ("Logistic Regression (Baseline)", DARK, "-", 1.7, "LR (Baseline)"),
        ("Random Forest (Class Weight)", MID, "--", 1.3, "RF (Weighted)"),
        ("Gradient Boosting", "#6b7280", "-.", 1.3, "Gradient Boosting"),
        ("HistGradient Boosting", "#9ca3af", ":", 1.4, "HistGB (Weighted)"),
    ]
    comp_map = {r["model"]: r for r in metrics["model_comparison"]}

    ax_roc, ax_pr = axes
    for name, color, ls, lw, short in models_to_plot:
        if name not in metrics["roc_curves"]:
            continue
        yt = np.array(metrics["roc_curves"][name]["y_test"])
        yp = np.array(metrics["roc_curves"][name]["probs"])
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        auc_v = comp_map[name]["test_roc_auc"]
        ap_v = comp_map[name]["test_pr_auc"]
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{short} ({auc_v:.3f})")
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{short} ({ap_v:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="#d1d5db", linewidth=0.9, linestyle="-")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("Holdout ROC Curves (n = 294)")
    ax_roc.legend(frameon=False, fontsize=6.9, loc="lower right")
    ax_roc.grid(True, alpha=0.7)

    prevalence = np.mean(metrics["calibration_comparison"]["y_test"])
    ax_pr.axhline(prevalence, color="#d1d5db", linewidth=0.9, linestyle="-", label=f"Prevalence ({prevalence:.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Holdout Precision–Recall Curves")
    ax_pr.legend(frameon=False, fontsize=6.9, loc="upper right")
    ax_pr.grid(True, alpha=0.7)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIGURES_DIR / "fig2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_calibration_thresholds(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.05))
    cal = metrics["calibration_comparison"]
    yt = np.array(cal["y_test"])
    uncal = np.array(cal["uncalibrated_probs"])
    calib = np.array(cal["calibrated_probs"])

    ax1 = axes[0]
    frac_u, mean_u = calibration_curve(yt, uncal, n_bins=6, strategy="quantile")
    frac_c, mean_c = calibration_curve(yt, calib, n_bins=6, strategy="quantile")
    ax1.plot([0, 1], [0, 1], color="#d1d5db", linestyle="--", linewidth=0.9, label="Perfect calibration")
    ax1.plot(mean_u, frac_u, marker="s", markersize=4.2, color=LIGHT, linewidth=1.3, linestyle="--",
             label=f"Uncalibrated (Brier {metrics['selected_model']['uncalibrated_test_brier']:.3f})")
    ax1.plot(mean_c, frac_c, marker="o", markersize=4.5, color=DARK, linewidth=1.5,
             label=f"Sigmoid-cal. (Brier {metrics['selected_model']['calibrated_test_brier']:.3f})")
    ax1.set_xlim(-0.02, 0.85)
    ax1.set_ylim(-0.02, 0.85)
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Observed attrition fraction")
    ax1.set_title("Calibration Reliability (Holdout)")
    ax1.legend(frameon=False, fontsize=6.9, loc="upper left")
    ax1.grid(True, alpha=0.7)

    ax2 = axes[1]
    tiers = metrics["tier_validation"]
    x = np.arange(len(tiers))
    labels = [f"{t['tier']}\n(n={t['count']})" for t in tiers]
    actual = [t["empirical_attrition_rate"] * 100 for t in tiers]
    pred = [t["mean_predicted_prob"] * 100 for t in tiers]
    lo = [(t["empirical_attrition_rate"] - t["ci_low"]) * 100 for t in tiers]
    hi = [(t["ci_high"] - t["empirical_attrition_rate"]) * 100 for t in tiers]
    w = 0.35

    ax2.bar(x - w / 2, pred, w, color=PALE, edgecolor=MID, linewidth=0.5, label="Mean predicted risk")
    ax2.bar(x + w / 2, actual, w, color=DARK, label="Observed attrition (95% CI)")
    ax2.errorbar(x + w / 2, actual, yerr=[lo, hi], fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.5)
    for i, (pv, av, hv) in enumerate(zip(pred, actual, hi)):
        ax2.text(i - w / 2, pv + 1.5, f"{pv:.1f}%", ha="center", va="bottom", fontsize=6.5, color=MID)
        ax2.text(i + w / 2, av + hv + 1.5, f"{av:.1f}%", ha="center", va="bottom", fontsize=6.5, color=DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylabel("Rate / Probability (%)")
    ax2.set_title("Out-of-Fold Risk Tier Validation")
    ax2.set_ylim(0, max(actual) + 22)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper left")
    ax2.grid(axis="y", alpha=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIGURES_DIR / "fig3_calibration_thresholds.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_ablation_stability(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    abl = metrics["ablation_summary"]
    short_names = ["Raw\n(30 cols)", "Raw + Eng.\n(35 cols)", "No Rates\n(32 cols)", "Compact\n(14 cols)"]
    x = np.arange(len(abl))
    roc_med = [r["roc_auc_median"] for r in abl]
    pr_med = [r["pr_auc_median"] for r in abl]

    ax1 = axes[0]
    w = 0.35
    b1 = ax1.bar(x - w / 2, roc_med, w, color=DARK, label="Median ROC-AUC")
    b2 = ax1.bar(x + w / 2, pr_med, w, color=LIGHT, label="Median PR-AUC")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=6.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=7.3)
    ax1.set_ylim(0.45, 1.01)
    ax1.set_ylabel("Median score (30 splits)")
    ax1.set_title("Feature-Set Ablation Performance")
    ax1.legend(frameon=False, fontsize=6.8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.00))
    ax1.grid(axis="y", alpha=0.7)
    ax1.set_axisbelow(True)

    ax2 = axes[1]
    data = [metrics["ablation_seeds"][r["spec"]] for r in abl]
    bp = ax2.boxplot(
        data,
        patch_artist=True,
        widths=0.45,
        medianprops={"color": "#111111", "linewidth": 1.3},
        whiskerprops={"color": MID, "linewidth": 0.9},
        capprops={"color": MID, "linewidth": 0.9},
        flierprops={"marker": "o", "markersize": 2.8, "markeredgecolor": MID, "markerfacecolor": "none"},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(PALE)
        patch.set_edgecolor(DARK)
        patch.set_linewidth(0.8)
    ax2.set_xticks(np.arange(1, len(short_names) + 1))
    ax2.set_xticklabels(short_names, fontsize=7.3)
    ax2.set_ylabel("ROC-AUC across 30 stratified splits")
    ax2.set_title("30-Seed Resampling Stability")
    ax2.grid(axis="y", alpha=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIGURES_DIR / "fig4_feature_ablation_stability.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_drivers_heatmap(metrics: dict, scored_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.35), gridspec_kw={"width_ratios": [1.05, 1.15]})

    imp = metrics["permutation_importance"][:12][::-1]
    y = np.arange(len(imp))
    means = [r["mean"] for r in imp]
    stds = [r["std"] for r in imp]
    names = [r["feature"] for r in imp]

    ax1 = axes[0]
    ax1.barh(y, means, color=SLATE, height=0.66)
    ax1.errorbar(means, y, xerr=stds, fmt="none", ecolor="#6b7280", elinewidth=0.9, capsize=2)
    ax1.axvline(0, color="#111111", linewidth=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=7.1)
    ax1.set_xlabel("Mean drop in holdout ROC-AUC (± SD)")
    ax1.set_title("Top-12 Permutation Importance")
    ax1.grid(axis="x", alpha=0.7)
    ax1.set_axisbelow(True)

    ax2 = axes[1]
    pivot = (
        scored_df.groupby(["JobRole", "Department"], observed=False)["AttritionProbability"]
        .mean()
        .unstack()
        * 100.0
    )
    role_order = scored_df.groupby("JobRole")["AttritionProbability"].mean().sort_values(ascending=True).index
    pivot = pivot.reindex(role_order)
    vals = pivot.to_numpy(dtype=float)

    masked = np.ma.masked_invalid(vals)
    cmap = matplotlib.colormaps["Greys"].copy()
    cmap.set_bad(color="#f9fafb")
    im = ax2.imshow(masked, cmap=cmap, aspect="auto", vmin=0, vmax=45)

    ax2.set_xticks(np.arange(len(pivot.columns)))
    ax2.set_xticklabels(["HR", "R&D", "Sales"], fontsize=7.8)
    ax2.set_yticks(np.arange(len(pivot.index)))
    ax2.set_yticklabels(pivot.index, fontsize=7.0)
    ax2.set_title("Mean Predicted Risk (%) by Role × Dept")
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_color("#d1d5db")
    ax2.spines["right"].set_color("#d1d5db")

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not np.isnan(vals[i, j]):
                txt_color = "white" if vals[i, j] >= 25 else "#111111"
                ax2.text(j, i, f"{vals[i, j]:.1f}%", ha="center", va="center", fontsize=6.6, color=txt_color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label("Mean risk (%)", fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "fig5_feature_drivers_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    scored_df = pd.read_csv(SCORED_DATA_PATH)

    make_fig1_attrition_overview(eda)
    make_fig2_model_comparison(metrics)
    make_fig3_calibration_thresholds(metrics)
    make_fig4_ablation_stability(metrics)
    make_fig5_drivers_heatmap(metrics, scored_df)
    print("Generated 5 figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()
