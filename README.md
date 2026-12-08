# Limits of Pre-Treatment Breast MRI Radiomics for Predicting pCR: Multi-Center Audit

Official analysis code accompanying the manuscript:  
**"Limits of Pre-Treatment Breast MRI Radiomics for Predicting pCR: Multi-Center Audit"** (*submitted to Insights into Imaging*).

## Repository Overview

This repository provides a reproducible two-tier methodological audit pipeline on the multi-center **MAMA-MIA** breast DCE-MRI cohort (*N* = 1,506 cases across DUKE, ISPY1, ISPY2, and NACT):

- **Tier 1 (Full-Cohort Benchmark, *n* = 1,185 labeled training cases):**
  - Clinical & imaging parameter baseline summary (**Table 1**) and technical variance ($\eta^2$) / `acquisition_times` asynchrony audit (**Figure 2**).
  - 5-fold stratified nested cross-validation comparing Clinical-only (`M1`), Imaging-only (`M2/M3 RadOnly`), and combined models using ElasticNet logistic regression (`EN`, `l1_ratio=0.5`) and `XGBoost` with Platt scaling, DeLong tests, calibration curves, and Decision Curve Analysis (**Table 2**, **Figure 3**).
  - Evaluation of Raw, Batch-Only ComBat, and Covariate-Protected ComBat harmonization alongside 4-cohort Leave-One-Cohort-Out (LOCO) validation across 5 classifiers (**Figure 4**, **Supplementary Tables S1–S2**).
- **Tier 2 (Corrective Kinetic, Peritumoral & Subtype Sub-Cohort, *n* = 304 / 218 labeled):**
  - Cohort-balanced consecutive subsampling ($\le 80$ cases/cohort), Otsu breast foreground masking, N4 bias-field correction, 150 s timing-anchored phase selection, physical kinetic mapping ($S_{\text{early}}$, $PE_{\text{early}}$, $SER$), and 3-mm peritumoral shell extraction.
  - Feature-space ablations, subtype directional antagonism (`HER2-pure` vs. `TNBC`), and subtype-stratified CV (**Table 3**, **Figure 5**).

## Dataset Access

The raw DCE-MRI scans, expert primary tumor segmentations, and harmonized clinical metadata are publicly available via the MAMA-MIA Synapse repository (`syn60868042`) and The Cancer Imaging Archive (TCIA).

Expected local directory layout under `--data-root` (e.g., `/path/to/MAMA_MIA`):
```text
MAMA_MIA/
├── Images/<patient_id>/*.nii.gz
├── Segmentations/expert/<patient_id>.nii.gz
├── Clinical/
│   ├── clinical_and_imaging_info.xlsx
│   └── train_test_splits.csv
├── Radiomics_Full_Original_Wavelet_LoG_Zscore_Resampled_0p7x0p7x2p0/
│   └── radiomics_features_checkpoint.csv      # Tier 1 PyRadiomics matrix (3,920 features)
└── ComBat_Residual_LOCO_Experiment/
    ├── 02_residual_technical_effect_summary.csv
    └── 05_LOCO_paired_AUC_comparison.csv
