import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"

def main(data_root: Path):
    out_dir = data_root / "Paper_Results_And_Figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.5, 11.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, fc="#F8FAFC", ec="#334155", lw=1.4,
                 title_color="#0F172A", text_color="#1E293B", title_size=10,
                 body_size=8.6, ls="-", header_only=False, align="center"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
        cx = x + w / 2.0
        if header_only:
            ax.text(cx, y + h / 2.0, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
            return
        top_y = y + h - 1.6
        ax.text(cx, top_y, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        if lines:
            step = (h - 3.8) / max(len(lines), 1)
            for idx, line in enumerate(lines):
                ax.text(cx if align == "center" else (x + 1.4), top_y - 2.3 - idx * step, line,
                        ha=align, va="top", fontsize=body_size, color=text_color, zorder=3)

    def draw_arrow(x1, y1, x2, y2, color="#334155", lw=1.5, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.8",
                                     color=color, linewidth=lw, linestyle=ls, zorder=4))

    draw_box(20, 89.5, 60, 8.5, "MAMA-MIA Multi-Center Pre-Treatment Breast DCE-MRI Cohort",
             ["N = 1,506 cases across 4 TCIA collections (DUKE, ISPY1, ISPY2, NACT)",
              "Image-mask geometry consistency check: 4,518 / 4,518 volumes passed (expert tumor masks)"],
             fc="#EEF2FF", ec="#3730A3", lw=1.6, title_size=10.5, body_size=8.8)

    draw_box(10, 74.5, 45, 10.5, "Official Training Split (n = 1,200)",
             ["Exclude cases lacking pCR outcome (n = 15)",
              "Labeled Training Cohort: n = 1,185 (347 with pCR, 29.3%)",
              "DUKE: 189 (18.0%) | ISPY1: 100 (35.0%) | ISPY2: 849 (31.8%) | NACT: 47 (17.0%)"],
             fc="#F0F9FF", ec="#0369A1", lw=1.5, title_size=10, body_size=8.4)

    draw_box(61, 75.5, 34, 8.5, "Official Held-Out Test Split (n = 306)",
             ["Excluded from primary benchmarking", "(queried during early exploratory runs)"],
             fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="--", title_color="#475569", text_color="#64748B", title_size=9.5, body_size=8.4)

    draw_arrow(41, 89.5, 32.5, 85.0, color="#0369A1")
    draw_arrow(62, 89.5, 78.0, 84.0, color="#94A3B8", ls="--")

    draw_box(3, 64.5, 45, 4.8, "Tier 1: Full-Cohort Standard Audit (n = 1,185)", [], fc="#1E40AF", ec="#1E3A8A", title_color="#FFFFFF", title_size=10.2, header_only=True)
    draw_box(52, 64.5, 45, 4.8, "Tier 2: Corrective Sub-Cohort Analysis (n = 304 → 218)", [], fc="#0F766E", ec="#115E59", title_color="#FFFFFF", title_size=10.2, header_only=True)

    draw_arrow(27, 74.5, 25.5, 69.3, color="#1E40AF")
    draw_arrow(45, 74.5, 74.5, 69.3, color="#0F766E")
    ax.text(63.5, 72.7, "Balanced subsampling\n(≤ 80 cases / cohort)", ha="center", va="center", fontsize=8.0, color="#0F766E", fontweight="bold")

    draw_box(3, 49.5, 45, 11.8, "1. Standard Preprocessing & Feature Extraction",
             ["• Resample to 0.7 × 0.7 × 2.0 mm³ (B-spline MRI; nearest-neighbor mask)",
              "• Whole-image Z-score (scale 100); bin width = 25; Original + LoG (σ = 1–5 mm) + Wavelet",
              "• Extract 3,920 3D features: Phase 0 (1,302), Phase 1 (1,316), Phase 2 (1,302)"],
             fc="#EFF6FF", ec="#3B82F6", align="left", body_size=8.2)
    draw_box(52, 49.5, 45, 11.8, "1. Cohort-Balanced Sampling & Bias Correction",
             ["• Consecutive sampling: 80 DUKE, 80 ISPY1, 80 ISPY2, 64 NACT (total n = 304)",
              "• Supervised labeled training subset: n = 218 (54 with pCR, 24.8%)",
              "• Resample 0.7 × 0.7 × 2.0 mm³; Otsu foreground mask + N4 bias-field correction"],
             fc="#F0FDFA", ec="#14B8A6", align="left", body_size=8.2)

    draw_arrow(25.5, 64.5, 25.5, 61.3, color="#1E40AF")
    draw_arrow(74.5, 64.5, 74.5, 61.3, color="#0F766E")

    draw_box(3, 34.0, 45, 12.2, "2. Technical Variance & Timing Asynchrony Audits",
             ["• Variance audit (η², BH-FDR) across 6 scanner & protocol factors",
              "• Acquisition timestamp parsing (n = 1,158): Pre-to-Phase 1 intervals (130 s vs. 406 s)",
              "• Fold-wise imputation, Spearman |r| > 0.90 pruning, & ANOVA top k = 30 selection"],
             fc="#EFF6FF", ec="#3B82F6", align="left", body_size=8.2)
    draw_box(52, 34.0, 45, 12.2, "2. Timing-Anchored Kinetics & Peritumoral TME",
             ["• Anchor $T_{\\mathrm{early}}$ (~150 s) & $T_{\\mathrm{late}}$ via real timestamps; compute $S_{\\mathrm{early}}$, $PE_{\\mathrm{early}}$, $SER$",
              "• Breast-foreground Z-score (intensity) & physical bins (0.10 / 0.15 for $PE$ / $SER$)",
              "• Extract intratumoral + 3-mm peritumoral shell features (8,942 dims; ≥ 952 voxels)"],
             fc="#F0FDFA", ec="#14B8A6", align="left", body_size=8.2)

    draw_arrow(25.5, 49.5, 25.5, 46.2, color="#1E40AF")
    draw_arrow(74.5, 49.5, 74.5, 46.2, color="#0F766E")

    draw_box(3, 16.5, 45, 14.0, "3. Nested CV & LOCO Harmonization Validation",
             ["• 5-fold Nested CV (EN & XGB, Platt calibrated): M1 (Clinical), M2 (+Phase 1), M3 (+3 Phases)",
              "• Harmonization: Raw vs. Batch-Only ComBat vs. Covariate-Protected ComBat",
              "• 4-cohort LOCO (batch = vendor × field strength): 5 classifiers × 4 cohorts × M2/M3",
              "• 40 paired LOCO comparisons evaluated via 5,000 stratified paired bootstraps"],
             fc="#EFF6FF", ec="#3B82F6", align="left", body_size=8.1)
    draw_box(52, 16.5, 45, 14.0, "3. Feature Ablations & Subtype-Stratified Modeling",
             ["• Pooled ablations: Original (758), Orig+LoG (2,990), All (8,942), & 18 a priori features",
              "• Univariate subtype direction audit (HER2-pure positive vs. TNBC inverse $PE_{\\mathrm{early}}$)",
              "• Subtype-stratified 5-fold CV: TNBC (n = 62), HER2+ (n = 49), Luminal (n = 92)",
              "• Subtype-stratified blending & XGB interaction vs. global clinical baseline"],
             fc="#F0FDFA", ec="#14B8A6", align="left", body_size=8.1)

    draw_arrow(25.5, 34.0, 25.5, 30.5, color="#1E40AF")
    draw_arrow(74.5, 34.0, 74.5, 30.5, color="#0F766E")

    draw_box(10, 2.0, 80, 10.5, "Unified Statistical Evaluation & Reporting Framework (TRIPOD+AI)",
             ["Discrimination: Out-of-fold ROC-AUC (1,000-bootstrap 95% CI), PR-AUC, Balanced Accuracy  |  Two-sided DeLong test vs. M1",
              "Calibration & Clinical Utility: Brier score, quantile calibration curves, & Decision Curve Analysis (DCA)  |  Subgroup fairness"],
             fc="#FEFCE8", ec="#A16207", lw=1.5, title_color="#713F12", body_size=8.6)
    draw_arrow(25.5, 16.5, 32.0, 12.5, color="#334155")
    draw_arrow(74.5, 16.5, 68.0, 12.5, color="#334155")

    plt.tight_layout(pad=0.3)
    plt.savefig(out_dir / "Figure1_Study_Workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.savefig(out_dir / "Figure1_Study_Workflow.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    args = parser.parse_args()
    main(args.data_root)
