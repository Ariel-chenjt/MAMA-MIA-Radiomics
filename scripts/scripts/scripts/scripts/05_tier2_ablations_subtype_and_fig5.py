import argparse
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.dpi"] = 300

PRIOR_PHYS_FEATS = [
    "intra_Tearly_original_shape_VoxelVolume", "intra_Tearly_original_shape_Sphericity",
    "intra_Tearly_original_shape_Maximum3DDiameter", "intra_PE_original_firstorder_Mean",
    "intra_PE_original_firstorder_90Percentile", "intra_PE_original_firstorder_Entropy",
    "intra_PE_original_glcm_Contrast", "intra_PE_original_glszm_ZoneEntropy",
    "intra_SER_original_firstorder_Mean", "intra_SER_original_firstorder_Skewness",
    "intra_SER_original_glcm_Contrast", "peri3mm_PE_original_firstorder_Mean",
    "peri3mm_PE_original_firstorder_90Percentile", "peri3mm_PE_original_firstorder_Entropy",
    "peri3mm_SER_original_firstorder_Mean", "peri3mm_SER_original_firstorder_Skewness",
    "intra_T0_original_firstorder_Skewness", "intra_T0_original_glcm_Contrast",
]

def map_bio_group(st):
    if pd.isna(st):
        return "Other"
    s = str(st).lower()
    if "triple" in s or "tnbc" in s:
        return "TNBC"
    if "her2" in s:
        return "HER2+"
    if "luminal" in s:
        return "Luminal"
    return "Other"

def load_tier2(data_root: Path):
    clin = pd.read_excel(data_root / "Clinical" / "clinical_and_imaging_info.xlsx", sheet_name="dataset_info")
    for col in clin.select_dtypes(include="object").columns:
        clin[col] = clin[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
    sp_path = next(p for p in [data_root / "Clinical" / "train_test_splits.csv", data_root / "train_test_splits.csv"] if p.exists())
    sp_df = pd.read_csv(sp_path)
    tr_ids = set(sp_df["train_split"].dropna().astype(str).str.strip()) if "train_split" in sp_df.columns else set(sp_df[sp_df["split"] == "train"]["patient_id"])
    clin["split"] = np.where(clin["patient_id"].isin(tr_ids), "train", "other")
    rad = pd.read_csv(data_root / "Radiomics_Kinetic_Peritumoral" / "radiomics_kinetic_features.csv")
    rad_cols = [c for c in rad.columns if c != "patient_id"]
    df = clin.merge(rad, on="patient_id", how="inner")
    if "dataset" not in df.columns and "cohort" in df.columns:
        df["dataset"] = df["cohort"]
    if "menopause" not in df.columns and "menopausal_status" in df.columns:
        df["menopause"] = df["menopausal_status"]
    if "multifocal_cancer" not in df.columns and "multifocal" in df.columns:
        df["multifocal_cancer"] = df["multifocal"]
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
    tr = df[(df["split"] == "train") & (df["pcr"].notna())].copy().reset_index(drop=True)
    tr["bio_group"] = tr["tumor_subtype"].apply(map_bio_group)
    return tr, rad_cols

def fit_predict_rad(X_tr_df, y_tr, X_val_df, cols, model_type="lr", k_best=15):
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(X_tr_df[cols]))
    X_val = sc.transform(imp.transform(X_val_df[cols]))
    valid = np.std(X_tr, axis=0) > 1e-8
    X_tr, X_val = X_tr[:, valid], X_val[:, valid]
    sel = SelectKBest(f_classif, k=min(k_best, X_tr.shape[1]))
    X_tr_s, X_val_s = sel.fit_transform(X_tr, y_tr), sel.transform(X_val)
    if model_type == "lr":
        base = LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", max_iter=1000, random_state=2026)
    else:
        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        base = XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7,
                             min_child_weight=10, reg_lambda=10.0, scale_pos_weight=spw, random_state=2026, eval_metric="logloss")
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(X_tr_s, y_tr)
    return cal.predict_proba(X_val_s)[:, 1]

def run_pooled_ablation(tr, cols, label, model_type="lr", k_best=15):
    y = tr["pcr"].astype(int).values
    strat_key = tr["dataset"].astype(str) + "_" + tr["pcr"].astype(int).astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    clin_cat = [c for c in ["tumor_subtype", "hr", "her2", "menopause", "multifocal_cancer"] if c in tr.columns]
    clin_num = [c for c in ["age"] if c in tr.columns]
    oof_c, oof_r, oof_f = np.zeros(len(tr)), np.zeros(len(tr)), np.zeros(len(tr))

    for tr_idx, val_idx in skf.split(tr, strat_key):
        tr_s, val_s, y_tr = tr.iloc[tr_idx], tr.iloc[val_idx], y[tr_idx]
        c_ni, c_ci, ohe, sc = SimpleImputer(strategy="median"), SimpleImputer(strategy="constant", fill_value="Missing"), OneHotEncoder(handle_unknown="ignore", sparse_output=False), StandardScaler()
        Xc_tr = np.hstack([sc.fit_transform(c_ni.fit_transform(tr_s[clin_num])), ohe.fit_transform(c_ci.fit_transform(tr_s[clin_cat].astype(str)))])
        Xc_val = np.hstack([sc.transform(c_ni.transform(val_s[clin_num])), ohe.transform(c_ci.transform(val_s[clin_cat].astype(str)))])
        mc = CalibratedClassifierCV(LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000), method="sigmoid", cv=3).fit(Xc_tr, y_tr)
        p_cv = mc.predict_proba(Xc_val)[:, 1]
        oof_c[val_idx] = p_cv

        p_rv = fit_predict_rad(tr_s, y_tr, val_s, cols, model_type=model_type, k_best=k_best)
        oof_r[val_idx] = p_rv

        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=2026)
        pc_in, pr_in = np.zeros(len(y_tr)), np.zeros(len(y_tr))
        for itr, ival in inner_skf.split(tr_s, strat_key.iloc[tr_idx]):
            mci = CalibratedClassifierCV(LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000), method="sigmoid", cv=3).fit(Xc_tr[itr], y_tr[itr])
            pc_in[ival] = mci.predict_proba(Xc_tr[ival])[:, 1]
            pr_in[ival] = fit_predict_rad(tr_s.iloc[itr], y_tr[itr], tr_s.iloc[ival], cols, model_type=model_type, k_best=k_best)
        meta = LogisticRegression(C=0.5).fit(np.column_stack([pc_in, pr_in]), y_tr)
        oof_f[val_idx] = meta.predict_proba(np.column_stack([p_cv, p_rv]))[:, 1]
    return {"Experiment": label, "Clinical AUC": f"{roc_auc_score(y, oof_c):.3f}", "Radiomics AUC": f"{roc_auc_score(y, oof_r):.3f}", "Combined AUC": f"{roc_auc_score(y, oof_f):.3f}"}

def eval_subcohort_cv(sub_df, feat_cols, clin_num, clin_cat, use_select_k=None, C=0.15):
    y = sub_df["pcr"].astype(int).values
    skf = StratifiedKFold(n_splits=min(5, int(y.sum()), int((1 - y).sum())), shuffle=True, random_state=2026)
    oof_c, oof_r, oof_comb = np.zeros(len(sub_df)), np.zeros(len(sub_df)), np.zeros(len(sub_df))
    for tr_idx, val_idx in skf.split(sub_df, y):
        tr_s, val_s, y_tr = sub_df.iloc[tr_idx], sub_df.iloc[val_idx], y[tr_idx]
        imp_n, sc_n = SimpleImputer(strategy="median"), StandardScaler()
        imp_c, ohe = SimpleImputer(strategy="constant", fill_value="Missing"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        Xc_tr = np.hstack([sc_n.fit_transform(imp_n.fit_transform(tr_s[clin_num])), ohe.fit_transform(imp_c.fit_transform(tr_s[clin_cat].astype(str)))])
        Xc_val = np.hstack([sc_n.transform(imp_n.transform(val_s[clin_num])), ohe.transform(imp_c.transform(val_s[clin_cat].astype(str)))])
        oof_c[val_idx] = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(Xc_tr, y_tr).predict_proba(Xc_val)[:, 1]

        imp_r, sc_r = SimpleImputer(strategy="median"), StandardScaler()
        Xr_tr, Xr_val = sc_r.fit_transform(imp_r.fit_transform(tr_s[feat_cols])), sc_r.transform(imp_r.transform(val_s[feat_cols]))
        if use_select_k is not None:
            valid = np.std(Xr_tr, axis=0) > 1e-8
            Xr_tr, Xr_val = Xr_tr[:, valid], Xr_val[:, valid]
            sel = SelectKBest(f_classif, k=min(use_select_k, Xr_tr.shape[1]))
            Xr_tr, Xr_val = sel.fit_transform(Xr_tr, y_tr), sel.transform(Xr_val)
        oof_r[val_idx] = LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=1000).fit(Xr_tr, y_tr).predict_proba(Xr_val)[:, 1]
        oof_comb[val_idx] = LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=1000).fit(np.hstack([Xc_tr, Xr_tr]), y_tr).predict_proba(np.hstack([Xc_val, Xr_val]))[:, 1]
    return roc_auc_score(y, oof_c), roc_auc_score(y, oof_r), roc_auc_score(y, oof_comb)

def main(data_root: Path):
    out_dir = data_root / "Paper_Results_And_Figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, rad_cols = load_tier2(data_root)
    prior_cols = [c for c in PRIOR_PHYS_FEATS if c in tr.columns]
    orig_cols = [c for c in rad_cols if "_original_" in c]
    orig_pe_ser = [c for c in orig_cols if any(k in c for k in ["_PE_", "_SER_", "_Tearly_shape"])]
    no_wav_cols = [c for c in rad_cols if "_wavelet-" not in c]

    t3_rows = [
        run_pooled_ablation(tr, orig_pe_ser, "Pooled Ablation: Original PE/SER/Shape (LR, 372 dims)", "lr", 10),
        run_pooled_ablation(tr, orig_cols, "Pooled Ablation: All Original (XGB d2, 758 dims)", "xgb", 15),
        run_pooled_ablation(tr, no_wav_cols, "Pooled Ablation: Original + LoG, No Wavelet (LR, 2,990 dims)", "lr", 15),
        run_pooled_ablation(tr, rad_cols, "Pooled Ablation: All Features (LR, 8,942 dims)", "lr", 15),
    ]

    clin_cat = [c for c in ["tumor_subtype", "hr", "her2", "menopause", "multifocal_cancer"] if c in tr.columns]
    clin_num = [c for c in ["age"] if c in tr.columns]
    for bg, disp in [("TNBC", "TNBC (n = 62)"), ("HER2+", "HER2-positive (n = 49)"), ("Luminal", "Luminal (n = 92)")]:
        sub = tr[tr["bio_group"] == bg].copy().reset_index(drop=True)
        rp = eval_subcohort_cv(sub, prior_cols, clin_num, clin_cat, use_select_k=None, C=0.15)
        ro = eval_subcohort_cv(sub, orig_cols, clin_num, clin_cat, use_select_k=8, C=0.15)
        t3_rows.append({"Experiment": f"Subtype-Specific: {disp}, Prior 18 / Original top 8",
                        "Clinical AUC": f"{rp[0]:.3f}", "Radiomics AUC": f"{rp[1]:.3f} / {ro[1]:.3f}", "Combined AUC": f"{rp[2]:.3f} / {ro[2]:.3f}"})

    # Subtype-stratified blend
    y = tr["pcr"].astype(int).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    oof_m1, oof_blend = np.zeros(len(tr)), np.zeros(len(tr))
    for tr_idx, val_idx in skf.split(tr, tr["bio_group"].astype(str) + "_" + tr["pcr"].astype(int).astype(str)):
        tr_s, val_s, y_tr = tr.iloc[tr_idx], tr.iloc[val_idx], y[tr_idx]
        in_n, sc_n, in_c, ohe = SimpleImputer(strategy="median"), StandardScaler(), SimpleImputer(strategy="constant", fill_value="Missing"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        Xc_tr = np.hstack([sc_n.fit_transform(in_n.fit_transform(tr_s[clin_num])), ohe.fit_transform(in_c.fit_transform(tr_s[clin_cat].astype(str)))])
        Xc_val = np.hstack([sc_n.transform(in_n.transform(val_s[clin_num])), ohe.transform(in_c.transform(val_s[clin_cat].astype(str)))])
        p_m1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(Xc_tr, y_tr).predict_proba(Xc_val)[:, 1]
        oof_m1[val_idx] = p_m1
        p_rsub = np.full(len(val_s), 0.5)
        for bg in ["TNBC", "HER2+", "Luminal"]:
            tm, vm = (tr_s["bio_group"].values == bg), (val_s["bio_group"].values == bg)
            if tm.sum() >= 15 and y_tr[tm].sum() >= 3 and vm.sum() > 0:
                ir, sr = SimpleImputer(strategy="median"), StandardScaler()
                mb = LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", max_iter=1000).fit(sr.fit_transform(ir.fit_transform(tr_s.loc[tm, prior_cols])), y_tr[tm])
                p_rsub[vm] = mb.predict_proba(sr.transform(ir.transform(val_s.loc[vm, prior_cols])))[:, 1]
        oof_blend[val_idx] = 0.65 * p_m1 + 0.35 * p_rsub
    t3_rows.append({"Experiment": "Pooled Interaction: Subtype-Stratified Blend (n = 218)", "Clinical AUC": f"{roc_auc_score(y, oof_m1):.3f}", "Radiomics AUC": "-", "Combined AUC": f"{roc_auc_score(y, oof_blend):.3f}"})
    pd.DataFrame(t3_rows).to_csv(out_dir / "Table3_Tier2_Ablations_And_Subtypes.csv", index=False)

    # Plot Figure 5
    label_map = {"her2_pure": "HER2-pure", "her2_enriched": "HER2-enriched", "luminal": "Luminal", "luminal_a": "Luminal A", "triple_negative": "TNBC"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    sub_names, aucs_raw, raw_vals_text = [], [], []
    for st in ["her2_pure", "her2_enriched", "luminal", "luminal_a", "triple_negative"]:
        sub = tr[tr["tumor_subtype"] == st]
        if len(sub) >= 15 and sub["pcr"].nunique() == 2:
            a = roc_auc_score(sub["pcr"].astype(int), sub["intra_PE_original_firstorder_Mean"].fillna(0))
            sub_names.append(f"{label_map[st]}\n(n={len(sub)})")
            aucs_raw.append(a - 0.5)
            raw_vals_text.append(a)
    cols_bar = ["#2ca02c" if v >= 0 else "#d62728" for v in aucs_raw]
    axes[0].bar(np.arange(len(sub_names)), aucs_raw, width=0.58, color=cols_bar, alpha=0.85)
    for idx, (val, raw_a) in enumerate(zip(aucs_raw, raw_vals_text)):
        axes[0].text(idx, val + 0.008 if val >= 0 else val - 0.014, f"AUC={raw_a:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_xticks(np.arange(len(sub_names)))
    axes[0].set_xticklabels(sub_names, fontsize=9)
    axes[0].set_ylim(-0.19, 0.13)
    axes[0].set_ylabel("Directional AUC Offset (AUC_raw - 0.50)")
    axes[0].set_title("A. Subtype Direction Antagonism (Intratumoral PE Mean)")

    sf_path = data_root / "Kinetic_LateFusion_Experiment" / "subgroup_fairness_Physics_Raw.csv"
    if sf_path.exists():
        sf = pd.read_csv(sf_path)
        sf_plot = sf[sf["group_by"].isin(["dataset", "tumor_subtype"])].copy()
        sf_plot["disp"] = sf_plot["subgroup"].replace(label_map) + " (n=" + sf_plot["n"].astype(str) + ")"
        axes[1].barh(sf_plot["disp"], sf_plot["auc"], color="#4C72B0", alpha=0.88)
        for idx, row_s in enumerate(sf_plot.itertuples()):
            axes[1].text(row_s.auc + 0.01, idx, f"{row_s.auc:.3f}", va="center", fontsize=8.5)
        axes[1].axvline(0.5, ls="--", color="gray")
        axes[1].set_xlim(0, 0.76)
        axes[1].set_xlabel("Subgroup OOF AUC")
        axes[1].set_title("B. Tier-2 Subgroup Performance (n = 218)")

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_dir / "Figure5_Subtype_Antagonism_And_Tier2.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"Table 3 and Figure 5 saved to {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    args = parser.parse_args()
    main(args.data_root)
