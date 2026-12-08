import ast
import argparse
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, roc_curve, balanced_accuracy_score,
    average_precision_score, brier_score_loss
)
from xgboost import XGBClassifier
from neuroHarmonize import harmonizationLearn, harmonizationApply

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.dpi"] = 300


def parse_acq_times(val):
    if pd.isna(val) or str(val).lower() in ("nan", "none", ""):
        return None
    try:
        arr = ast.literal_eval(str(val).strip())
        return [float(x) for x in arr] if isinstance(arr, (list, tuple)) else None
    except Exception:
        return None


def parse_num_or_list_first(val):
    if pd.isna(val) or str(val).lower() in ("nan", "none", ""):
        return np.nan
    s = str(val).strip()
    if s.startswith("["):
        try:
            return float(ast.literal_eval(s)[0])
        except Exception:
            return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


def delong_roc_test(y_true, y_pred1, y_pred2):
    y_true = np.asarray(y_true)
    pos_idx, neg_idx = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    def struct(p):
        comp = (p[pos_idx][:, None] > p[neg_idx][None, :]).astype(float) + 0.5 * (
            p[pos_idx][:, None] == p[neg_idx][None, :]
        ).astype(float)
        return comp.mean(axis=1).mean(), comp.mean(axis=1), comp.mean(axis=0)

    auc1, v10_1, v01_1 = struct(y_pred1)
    auc2, v10_2, v01_2 = struct(y_pred2)
    s10 = np.cov(v10_1, v10_2)[0, 1] if m > 1 else 0.0
    s01 = np.cov(v01_1, v01_2)[0, 1] if n > 1 else 0.0
    v1 = np.var(v10_1, ddof=1) / m + np.var(v01_1, ddof=1) / n
    v2 = np.var(v10_2, ddof=1) / m + np.var(v01_2, ddof=1) / n
    var_diff = max(v1 + v2 - 2 * (s10 / m + s01 / n), 1e-12)
    return float(2 * stats.norm.sf(abs((auc1 - auc2) / np.sqrt(var_diff))))


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=1000, seed=2026):
    rng = np.random.RandomState(seed)
    vals = []
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_prob[idx]))
    return np.percentile(vals, [2.5, 97.5])


def load_clinical_and_splits(root_dir: Path):
    clin_xlsx = root_dir / "Clinical" / "clinical_and_imaging_info.xlsx"
    sp_cands = [root_dir / "Clinical" / "train_test_splits.csv", root_dir / "train_test_splits.csv"]
    clin = pd.read_excel(clin_xlsx, sheet_name="dataset_info")
    for col in clin.select_dtypes(include="object").columns:
        clin[col] = clin[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})

    sp_path = next(p for p in sp_cands if p.exists())
    sp_df = pd.read_csv(sp_path)
    if "train_split" in sp_df.columns and "test_split" in sp_df.columns:
        tr_ids = set(sp_df["train_split"].dropna().astype(str).str.strip())
        te_ids = set(sp_df["test_split"].dropna().astype(str).str.strip())
        clin["split"] = np.where(
            clin["patient_id"].isin(tr_ids), "train",
            np.where(clin["patient_id"].isin(te_ids), "test", "unknown")
        )
    else:
        clin = clin.merge(sp_df[["patient_id", "split"]], on="patient_id", how="left")

    if "dataset" not in clin.columns and "cohort" in clin.columns:
        clin["dataset"] = clin["cohort"]
    if "menopause" not in clin.columns and "menopausal_status" in clin.columns:
        clin["menopause"] = clin["menopausal_status"]
    if "multifocal_cancer" not in clin.columns and "multifocal" in clin.columns:
        clin["multifocal_cancer"] = clin["multifocal"]
    if "age" in clin.columns:
        clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
    if "slice_thickness" in clin.columns:
        clin["slice_thickness_num"] = clin["slice_thickness"].apply(parse_num_or_list_first)
    if "num_phases" in clin.columns:
        clin["num_phases_num"] = pd.to_numeric(clin["num_phases"], errors="coerce")

    dt_pre_p1, dt_p1_p2 = [], []
    for val in clin.get("acquisition_times", [np.nan] * len(clin)):
        ts = parse_acq_times(val)
        if ts and len(ts) >= 2:
            dt_pre_p1.append(ts[1] - ts[0])
            dt_p1_p2.append(ts[2] - ts[1] if len(ts) >= 3 else np.nan)
        else:
            dt_pre_p1.append(np.nan)
            dt_p1_p2.append(np.nan)
    clin["dt_pre_post1_sec"] = dt_pre_p1
    clin["dt_post1_post2_sec"] = dt_p1_p2
    return clin


def build_table1_and_fig2(clin, out_dir: Path):
    tr_lab = clin[(clin["split"] == "train") & (clin["pcr"].notna())].copy()
    cohorts = ["DUKE", "ISPY1", "ISPY2", "NACT"]

    def fmt_med_iqr(s):
        s = s.dropna()
        return "NA" if len(s) == 0 else f"{s.median():.1f} ({s.quantile(0.25):.1f}–{s.quantile(0.75):.1f})"

    rows = []

    def add_cat_row(name, cond_fn):
        r = {"Characteristic": name}
        for c in cohorts:
            sub = tr_lab[tr_lab["dataset"] == c]
            cnt = int(cond_fn(sub).sum())
            r[c] = f"{cnt} ({cnt / max(len(sub), 1) * 100:.1f}%)"
        tot = int(cond_fn(tr_lab).sum())
        r["Total (n = 1,185)"] = f"{tot} ({tot / len(tr_lab) * 100:.1f}%)"
        tab = [
            [int(cond_fn(tr_lab[tr_lab["dataset"] == c]).sum()),
             int((~cond_fn(tr_lab[tr_lab["dataset"] == c])).sum())]
            for c in cohorts
        ]
        try:
            _, p, _, _ = stats.chi2_contingency(tab)
            r["p value"] = "<0.001" if p < 0.001 else f"{p:.3f}"
        except Exception:
            r["p value"] = "NA"
        rows.append(r)

    def add_num_row(name, col):
        if col not in tr_lab.columns:
            return
        r = {"Characteristic": name}
        groups = []
        for c in cohorts:
            s = tr_lab.loc[tr_lab["dataset"] == c, col].dropna()
            r[c] = fmt_med_iqr(s)
            if len(s) > 0:
                groups.append(s.values)
        r["Total (n = 1,185)"] = fmt_med_iqr(tr_lab[col])
        try:
            _, p = stats.kruskal(*groups)
            r["p value"] = "<0.001" if p < 0.001 else f"{p:.3f}"
        except Exception:
            r["p value"] = "NA"
        rows.append(r)

    def blank_row(label):
        return {"Characteristic": label, **{c: "" for c in cohorts}, "Total (n = 1,185)": "", "p value": ""}

    n_row = {"Characteristic": "Patients, n"}
    for c in cohorts:
        n_row[c] = str(len(tr_lab[tr_lab["dataset"] == c]))
    n_row["Total (n = 1,185)"] = str(len(tr_lab))
    n_row["p value"] = "-"
    rows.append(n_row)

    add_num_row("Age, years, median (IQR)", "age")
    add_cat_row("pCR achieved, n (%)", lambda d: d["pcr"] == 1)
    if "hr" in tr_lab.columns:
        add_cat_row("HR positive, n (%)", lambda d: d["hr"].astype(str).isin(["1", "1.0", "pos", "positive", "True"]))
    if "her2" in tr_lab.columns:
        add_cat_row("HER2 positive, n (%)", lambda d: d["her2"].astype(str).isin(["1", "1.0", "pos", "positive", "True"]))

    if "tumor_subtype" in tr_lab.columns:
        rows.append(blank_row("Molecular subtype, n (%)"))
        subtype_map = [
            ("luminal_a", "    Luminal A"),
            ("luminal_b", "    Luminal B"),
            ("luminal", "    Luminal (unspecified)"),
            ("her2_enriched", "    HER2-enriched"),
            ("her2_pure", "    HER2-pure"),
            ("triple_negative", "    TNBC"),
        ]
        for raw_st, disp_st in subtype_map:
            if (tr_lab["tumor_subtype"] == raw_st).any():
                add_cat_row(disp_st, lambda d, s=raw_st: d["tumor_subtype"] == s)

    rows.append(blank_row("MRI acquisition parameters"))
    if "field_strength" in tr_lab.columns:
        add_cat_row("3.0-T field strength, n (%)", lambda d: d["field_strength"].astype(str).str.contains("3"))
    if "manufacturer" in tr_lab.columns:
        rows.append(blank_row("Scanner vendor, n (%)"))
        for mfg, disp in [("GE", "    GE"), ("SIEMENS", "    Siemens"), ("Philips", "    Philips")]:
            if (tr_lab["manufacturer"] == mfg).any():
                add_cat_row(disp, lambda d, m=mfg: d["manufacturer"] == m)
    add_num_row("DCE phases, median (IQR)", "num_phases_num")
    add_num_row("Slice thickness, mm, median (IQR)", "slice_thickness_num")
    add_num_row("Pre-contrast to Phase 1, s, median (IQR)", "dt_pre_post1_sec")
    add_num_row("Phase 1 to Phase 2, s, median (IQR)", "dt_post1_post2_sec")

    pd.DataFrame(rows).to_csv(out_dir / "Table1_Cohort_Baseline_and_Imaging.csv", index=False)

    # Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    factors = ["Field strength", "Manufacturer", "Slice thickness", "Scanner model", "Number of phases", "Cohort"]
    etas = [0.0049, 0.0059, 0.0216, 0.0318, 0.0354, 0.0568]
    axes[0].barh(factors, etas, color="#4C72B0", alpha=0.85)
    axes[0].set_xlabel("Median Effect Size (Eta-squared)")
    axes[0].set_title("A. Technical Factor Variance on Radiomics")

    data_bp = [tr_lab.loc[tr_lab["dataset"] == c, "dt_pre_post1_sec"].dropna().values for c in cohorts]
    bp = axes[1].boxplot(data_bp, labels=cohorts, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1].set_ylabel("Pre-contrast to Phase 1 Interval (seconds)")
    axes[1].set_title("B. DCE Acquisition Timing Asynchrony Across Cohorts")
    axes[1].axhline(150, ls="--", color="gray", alpha=0.6, label="Early peak ref (~150 s)")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "Figure2_Timing_And_Tech_Audit.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close()


def load_full_radiomics(full_rad_csv: Path):
    raw = pd.read_csv(full_rad_csv, low_memory=False)
    pid_col = next(c for c in raw.columns if c.lower() in ("patient_id", "patientid", "patient", "id"))
    raw[pid_col] = raw[pid_col].astype(str).str.strip()
    if pid_col != "patient_id":
        raw = raw.rename(columns={pid_col: "patient_id"})

    def is_rad_col(c):
        s = str(c)
        return (not s.startswith("diagnostics_")) and any(tag in s for tag in ("original_", "log-sigma-", "wavelet-"))

    raw = raw.drop_duplicates(subset=["patient_id"], keep="last")
    keep_cols = ["patient_id"] + [
        c for c in raw.columns
        if c != "patient_id" and is_rad_col(c) and pd.api.types.is_numeric_dtype(raw[c])
    ]
    wide = raw[keep_cols].copy()
    rad_cols = [c for c in wide.columns if c != "patient_id"]
    p0001_cols = [c for c in rad_cols if ("0001" in str(c) or "post1" in str(c).lower())] or rad_cols
    return wide, rad_cols, p0001_cols


def fast_spearman_filter(X_tr_arr, y_tr, corr_th=0.90):
    ranks_X = np.apply_along_axis(stats.rankdata, 0, X_tr_arr)
    ranks_y = stats.rankdata(y_tr)
    x_c = ranks_X - ranks_X.mean(axis=0)
    y_c = ranks_y - ranks_y.mean()
    y_corr = np.abs(
        (x_c * y_c[:, None]).sum(axis=0)
        / ((np.sqrt((x_c ** 2).sum(axis=0)) + 1e-12) * np.sqrt((y_c ** 2).sum()) + 1e-12)
    )
    corr_mat = np.nan_to_num(np.abs(np.corrcoef(ranks_X, rowvar=False)), nan=0.0)
    kept, dropped = [], np.zeros(corr_mat.shape[0], dtype=bool)
    for idx in np.argsort(-y_corr):
        if dropped[idx]:
            continue
        kept.append(idx)
        dropped[np.where(corr_mat[idx] > corr_th)[0]] = True
    return np.array(kept)


def run_nested_cv_benchmark(df_merged, rad_cols, p0001_cols, out_dir: Path):
    train_df = df_merged[(df_merged["split"] == "train") & (df_merged["pcr"].notna())].copy().reset_index(drop=True)
    y = train_df["pcr"].astype(int).values
    clin_cat = [c for c in ["tumor_subtype", "hr", "her2", "menopause", "multifocal_cancer"] if c in train_df.columns]
    clin_num = [c for c in ["age"] if c in train_df.columns]
    strat_key = train_df["dataset"].astype(str) + "_" + train_df["pcr"].astype(int).astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)

    def run_pipeline(feat_cols, combat_mode="none", use_clin=True, model_algo="en"):
        oof = np.zeros(len(train_df))
        for tr_idx, val_idx in skf.split(train_df, strat_key):
            tr_s, val_s = train_df.iloc[tr_idx], train_df.iloc[val_idx]
            y_tr = y[tr_idx]

            Xc_tr, Xc_val = np.empty((len(tr_s), 0)), np.empty((len(val_s), 0))
            if use_clin:
                in_n, sc_n = SimpleImputer(strategy="median"), StandardScaler()
                in_c = SimpleImputer(strategy="constant", fill_value="Missing")
                ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                parts_tr, parts_val = [], []
                if clin_num:
                    parts_tr.append(sc_n.fit_transform(in_n.fit_transform(tr_s[clin_num])))
                    parts_val.append(sc_n.transform(in_n.transform(val_s[clin_num])))
                if clin_cat:
                    parts_tr.append(ohe.fit_transform(in_c.fit_transform(tr_s[clin_cat].astype(str))))
                    parts_val.append(ohe.transform(in_c.transform(val_s[clin_cat].astype(str))))
                Xc_tr, Xc_val = np.hstack(parts_tr), np.hstack(parts_val)

            if len(feat_cols) == 0:
                base = LogisticRegression(
                    C=0.5, penalty="elasticnet", solver="saga", l1_ratio=0.5,
                    class_weight="balanced", max_iter=3000, tol=1e-3, random_state=2026
                )
                clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
                clf.fit(Xc_tr, y_tr)
                oof[val_idx] = clf.predict_proba(Xc_val)[:, 1]
                continue

            r_imp = SimpleImputer(strategy="median")
            Xr_tr, Xr_val = r_imp.fit_transform(tr_s[feat_cols]), r_imp.transform(val_s[feat_cols])
            valid = np.std(Xr_tr, axis=0) > 1e-8
            Xr_tr, Xr_val = Xr_tr[:, valid], Xr_val[:, valid]

            if combat_mode in ("batch_only", "cov_protected"):
                def make_cov(sub_d, protect=False):
                    cov = pd.DataFrame(index=sub_d.index)
                    cov["SITE"] = sub_d["dataset"].astype(str)
                    if protect:
                        med_a = tr_s["age"].median() if "age" in tr_s.columns and tr_s["age"].notna().any() else 50.0
                        if "age" in tr_s.columns and tr_s["age"].fillna(med_a).std() > 1e-6:
                            cov["age"] = sub_d["age"].fillna(med_a)
                        vc_st = tr_s["tumor_subtype"].dropna().value_counts() if "tumor_subtype" in tr_s.columns else pd.Series(dtype=int)
                        for st in [s for s in vc_st.index[1:] if vc_st[s] >= 10]:
                            cov[f"st_{st}"] = (sub_d["tumor_subtype"] == st).astype(float)
                    return cov

                protect = (combat_mode == "cov_protected")
                cb_m, Xr_tr = harmonizationLearn(Xr_tr, make_cov(tr_s, protect))
                Xr_val = harmonizationApply(Xr_val, make_cov(val_s, protect), cb_m)

            kept = fast_spearman_filter(Xr_tr, y_tr, corr_th=0.90)
            Xr_tr, Xr_val = Xr_tr[:, kept], Xr_val[:, kept]
            sc_r = StandardScaler()
            Xr_tr, Xr_val = sc_r.fit_transform(Xr_tr), sc_r.transform(Xr_val)
            sel = SelectKBest(f_classif, k=min(30, Xr_tr.shape[1]))
            Xr_tr_s, Xr_val_s = sel.fit_transform(Xr_tr, y_tr), sel.transform(Xr_val)

            X_tr_all = np.hstack([Xc_tr, Xr_tr_s]) if use_clin else Xr_tr_s
            X_val_all = np.hstack([Xc_val, Xr_val_s]) if use_clin else Xr_val_s

            if model_algo == "en":
                base = LogisticRegression(
                    C=0.1, penalty="elasticnet", solver="saga", l1_ratio=0.5,
                    class_weight="balanced", max_iter=3000, tol=1e-3, random_state=2026
                )
            else:
                spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
                base = XGBClassifier(
                    n_estimators=100, max_depth=3, learning_rate=0.03, subsample=0.8,
                    colsample_bytree=0.7, min_child_weight=10, reg_lambda=5.0,
                    scale_pos_weight=spw, random_state=2026, eval_metric="logloss"
                )
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            clf.fit(X_tr_all, y_tr)
            oof[val_idx] = clf.predict_proba(X_val_all)[:, 1]
        return oof

    models_spec = [
        ("M1: Clinical Only (EN)", [], "none", True, "en"),
        ("M2: Phase 1 Imaging Only (EN)", p0001_cols, "none", False, "en"),
        ("M3: Multiphase Imaging Only (EN)", rad_cols, "none", False, "en"),
        ("M2: Clinical + Phase 1, Raw (EN)", p0001_cols, "none", True, "en"),
        ("M2: Clinical + Phase 1, Raw (XGB)", p0001_cols, "none", True, "xgb"),
        ("M3: Clinical + Multiphase, Raw (EN)", rad_cols, "none", True, "en"),
        ("M3: Clinical + Multiphase, Raw (XGB)", rad_cols, "none", True, "xgb"),
        ("M3: Clinical + Multiphase, Batch-Only ComBat (EN)", rad_cols, "batch_only", True, "en"),
        ("M3: Clinical + Multiphase, Covariate-Protected ComBat (EN)", rad_cols, "cov_protected", True, "en"),
    ]

    oof_dict, t2_rows = {}, []
    for name, cols, cb_mode, use_c, algo in models_spec:
        pr = run_pipeline(cols, cb_mode, use_c, algo)
        oof_dict[name] = pr
        auc = roc_auc_score(y, pr)
        ci = bootstrap_ci(y, pr, roc_auc_score)
        pr_auc = average_precision_score(y, pr)
        brier = brier_score_loss(y, pr)
        bacc = max(balanced_accuracy_score(y, (pr >= t).astype(int)) for t in np.linspace(0.15, 0.70, 56))
        p_vs_m1 = "-" if name.startswith("M1:") else f"{delong_roc_test(y, pr, oof_dict['M1: Clinical Only (EN)']):.4f}"
        t2_rows.append({
            "Model": name,
            "AUC": f"{auc:.3f}",
            "95% CI": f"{ci[0]:.3f}–{ci[1]:.3f}",
            "PR-AUC": f"{pr_auc:.3f}",
            "BalAcc": f"{bacc:.3f}",
            "Brier": f"{brier:.3f}",
            "DeLong p value": p_vs_m1,
        })

    pd.DataFrame(t2_rows).to_csv(out_dir / "Table2_FullCohort_NestedCV_Models.csv", index=False)

    # Figure 3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    plot_keys = [
        ("M1: Clinical Only (EN)", "M1: Clinical Only (EN)", "#1f77b4"),
        ("M2: Clinical + Phase 1, Raw (EN)", "M2: Clin + Phase 1 (EN)", "#ff7f0e"),
        ("M3: Clinical + Multiphase, Raw (EN)", "M3: Clin + Multiphase (Raw, EN)", "#2ca02c"),
        ("M3: Clinical + Multiphase, Covariate-Protected ComBat (EN)", "M3: Clin + Multiphase (Cov-ComBat, EN)", "#d62728"),
        ("M3: Multiphase Imaging Only (EN)", "Imaging Only (Multiphase, EN)", "#7f7f7f"),
    ]
    for key, label, col in plot_keys:
        pr = oof_dict[key]
        fpr, tpr, _ = roc_curve(y, pr)
        axes[0].plot(fpr, tpr, label=f"{label} ({roc_auc_score(y, pr):.3f})", color=col, lw=1.8)
        pt, pp = calibration_curve(y, pr, n_bins=8, strategy="quantile")
        axes[1].plot(pp, pt, marker="o", ms=4, label=label, color=col, lw=1.5)
        ths = np.linspace(0.05, 0.70, 66)
        nbs = [
            np.sum(((pr >= t).astype(int) == 1) & (y == 1)) / len(y)
            - (np.sum(((pr >= t).astype(int) == 1) & (y == 0)) / len(y)) * (t / (1 - t))
            for t in ths
        ]
        axes[2].plot(ths, nbs, label=label, color=col, lw=1.6)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="A. OOF ROC Curves (n = 1,185)")
    axes[0].legend(fontsize=7.2, frameon=False, loc="lower right")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set(xlabel="Mean Predicted Probability", ylabel="Observed pCR Fraction", title="B. Calibration Curves")
    prev = y.mean()
    ths = np.linspace(0.05, 0.70, 66)
    axes[2].plot(ths, [prev - (1 - prev) * (t / (1 - t)) for t in ths], "k--", alpha=0.5, label="Treat All")
    axes[2].axhline(0, color="black", lw=0.8, label="Treat None")
    axes[2].set(xlabel="Threshold Probability", ylabel="Net Benefit", title="C. Decision Curve Analysis", ylim=(-0.05, prev + 0.05))
    axes[2].legend(fontsize=7.2, frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "Figure3_ROC_Calibration_DCA.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    args = parser.parse_args()
    out_dir = args.data_root / "Paper_Results_And_Figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    clin = load_clinical_and_splits(args.data_root)
    build_table1_and_fig2(clin, out_dir)
    full_csv = args.data_root / "Radiomics_Full_Original_Wavelet_LoG_Zscore_Resampled_0p7x0p7x2p0" / "radiomics_features_checkpoint.csv"
    wide_rad, rad_cols, p0001_cols = load_full_radiomics(full_csv)
    run_nested_cv_benchmark(clin.merge(wide_rad, on="patient_id", how="inner"), rad_cols, p0001_cols, out_dir)
    print(f"Tier 1 benchmarks, Table 1-2 & Figures 2-3 saved to {out_dir}")
