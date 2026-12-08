import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.dpi"] = 300

def main(data_root: Path):
    loco_dir = data_root / "ComBat_Residual_LOCO_Experiment"
    out_dir = data_root / "Paper_Results_And_Figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean Supplementary Table S1
    s1_path = loco_dir / "02_residual_technical_effect_summary.csv"
    if s1_path.exists():
        s1 = pd.read_csv(s1_path)
        s1["phase"] = s1["phase"].replace({"phase0000": "Phase 0", "phase0001": "Phase 1", "phase0002": "Phase 2"})
        s1["factor"] = s1["factor"].replace({
            "dataset": "Dataset", "field_strength": "Field strength", "manufacturer": "Manufacturer",
            "num_phases": "Number of phases", "scanner_model": "Scanner model", "slice_thickness": "Slice thickness"
        })
        s1["processing"] = s1["processing"].replace({"ComBat_full_training_descriptive_QC": "ComBat"})
        for c in s1.columns:
            if "median" in c.lower() or "q90" in c.lower():
                s1[c] = s1[c].map(lambda v: f"{float(v):.5f}" if float(v) < 0.001 else f"{float(v):.4f}")
            elif "fdr" in c.lower():
                s1[c] = s1[c].map(lambda x: f"{float(x)*100:.1f}%")
        s1 = s1.rename(columns={"phase": "DCE Phase", "factor": "Technical Factor", "processing": "Harmonization", "features": "Features (n)"})
        s1.columns = ["Median η²" if "median" in c.lower() else ("90th Percentile η²" if "q90" in c.lower() else ("FDR-Significant (%)" if "fdr" in c.lower() else c)) for c in s1.columns]
        s1.to_csv(out_dir / "Supplementary_Table_S1_Clean.csv", index=False)

    # 2. Clean Supplementary Table S2 & Plot Figure 4
    s2_path = loco_dir / "05_LOCO_paired_AUC_comparison.csv"
    df_p = pd.read_csv(s2_path)
    s2 = df_p.copy()
    s2["model"] = s2["model"].replace({"M2_Clinical_Phase0001": "M2 (Clin + Phase 1)", "M3_Clinical_Multiphase": "M3 (Clin + Multiphase)"})
    s2["algorithm"] = s2["algorithm"].replace({"ElasticNet_LR": "ElasticNet LR", "ExtraTrees": "Extra Trees", "RandomForest": "Random Forest", "SVM_Linear": "SVM-Linear", "SVM_RBF": "SVM-RBF"})
    for c in ["ComBat", "Raw", "AUC_difference_ComBat_minus_Raw"]:
        s2[c] = s2[c].map(lambda x: f"{float(x):.3f}")
    s2 = s2.rename(columns={"held_out_cohort": "Held-Out Cohort", "model": "Model", "algorithm": "Algorithm",
                            "ComBat": "ComBat AUC", "Raw": "Raw AUC", "AUC_difference_ComBat_minus_Raw": "ΔAUC (ComBat − Raw)"})
    s2.to_csv(out_dir / "Supplementary_Table_S2_Clean.csv", index=False)

    # Plot Figure 4
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))
    factors = ["Manufacturer", "Field strength", "Number of phases", "Dataset", "Scanner model", "Slice thickness"]
    raw_vals = [0.0169, 0.0336, 0.0682, 0.0726, 0.1138, 0.1246]
    cb_vals  = [0.00012, 0.00003, 0.0625, 0.0673, 0.0884, 0.0889]
    y_pos = np.arange(len(factors))
    w = 0.36
    axes[0].barh(y_pos - w / 2, raw_vals, height=w, label="Raw Features", color="#4C72B0", alpha=0.9)
    axes[0].barh(y_pos + w / 2, cb_vals, height=w, label="After ComBat", color="#DD8452", alpha=0.9)
    for i, (rv, cv) in enumerate(zip(raw_vals, cb_vals)):
        axes[0].text(rv + 0.002, y_pos[i] - w / 2, f"{rv:.4f}", va="center", fontsize=8, color="#2c4875")
        axes[0].text(cv + 0.002, y_pos[i] + w / 2, f"{cv:.5f}" if cv < 0.001 else f"{cv:.4f}", va="center", fontsize=8, color="#a85626")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(factors)
    axes[0].set_xlim(0, 0.148)
    axes[0].set_xlabel("Median Effect Size (Eta-squared)")
    axes[0].set_title("A. Residual Technical Effects Before vs. After ComBat")
    axes[0].legend(frameon=False, loc="lower right")

    df_p["group"] = df_p["held_out_cohort"].astype(str) + " - " + df_p["model"].str.replace("Clinical_", "", regex=False)
    order_groups = [f"{coh} - {m}" for coh in ["DUKE", "ISPY1", "ISPY2", "NACT"] for m in ["M2_Phase0001", "M3_Multiphase"] if f"{coh} - {m}" in df_p["group"].values]
    grp_means = df_p.groupby("group")["AUC_difference_ComBat_minus_Raw"].mean().reindex(order_groups)
    y_idx = np.arange(len(order_groups))
    bar_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in grp_means.values]
    axes[1].barh(y_idx, grp_means.values, height=0.56, color=bar_colors, alpha=0.30, edgecolor=bar_colors, lw=1.2)
    algo_markers = {"ElasticNet_LR": "o", "ExtraTrees": "s", "RandomForest": "^", "SVM_Linear": "D", "SVM_RBF": "v"}
    for algo, mkr in algo_markers.items():
        sub = df_p[df_p["algorithm"] == algo]
        ys = [order_groups.index(g) for g in sub["group"] if g in order_groups]
        xs = [sub.loc[sub["group"] == g, "AUC_difference_ComBat_minus_Raw"].values[0] for g in sub["group"] if g in order_groups]
        axes[1].scatter(xs, ys, marker=mkr, s=40, label=algo.replace("_", " "), zorder=5, alpha=0.9)
    axes[1].axvline(0, color="black", lw=1.0, ls="--")
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(order_groups)
    axes[1].invert_yaxis()
    axes[1].set_xlim(-0.32, 0.08)
    axes[1].set_xlabel("Paired LOCO Delta AUC (ComBat - Raw)")
    axes[1].set_title("B. LOCO AUC Shift Across 40 Pairs (33/40 Negative)")
    axes[1].legend(fontsize=8, frameon=False, loc="lower left", ncol=2)

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_dir / "Figure4_ComBat_LOCO_Audit.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"Figure 4 and Supplementary Tables S1-S2 saved to {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    args = parser.parse_args()
    main(args.data_root)
