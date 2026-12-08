import ast
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm

TARGET_SPACING = (0.7, 0.7, 2.0)
PERITUMORAL_MM = 3.0
EARLY_TARGET_SEC = 150.0

def resample_image(img, target_spacing=TARGET_SPACING, is_mask=False, ref_img=None):
    resampler = sitk.ResampleImageFilter()
    if ref_img is not None:
        resampler.SetReferenceImage(ref_img)
    else:
        orig_spacing, orig_size = img.GetSpacing(), img.GetSize()
        new_size = [int(round(orig_size[i] * orig_spacing[i] / target_spacing[i])) for i in range(3)]
        resampler.SetOutputSpacing(target_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(img.GetDirection())
        resampler.SetOutputOrigin(img.GetOrigin())
        resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkBSpline)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(img)

def get_breast_foreground_mask(pre_img, breast_mask_path=None):
    if breast_mask_path is not None and breast_mask_path.exists():
        bmask = sitk.ReadImage(str(breast_mask_path), sitk.sitkUInt8)
        return sitk.Cast(resample_image(bmask, ref_img=pre_img, is_mask=True) > 0, sitk.sitkUInt8)
    otsu = sitk.OtsuThreshold(pre_img, 0, 1)
    return sitk.Cast(sitk.BinaryMorphologicalClosing(otsu, (3, 3, 1)), sitk.sitkUInt8)

def run_n4_correction(img, mask):
    img_f32, mask_u8 = sitk.Cast(img, sitk.sitkFloat32), sitk.Cast(mask, sitk.sitkUInt8)
    img_s, mask_s = sitk.Shrink(img_f32, (2, 2, 1)), sitk.Shrink(mask_u8, (2, 2, 1))
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([40, 40, 20, 10])
    corrector.Execute(img_s, mask_s)
    return img_f32 / sitk.Exp(corrector.GetLogBiasFieldAsImage(img_f32))

def parse_acq_times(val):
    if pd.isna(val) or str(val).lower() in ("nan", "none", ""):
        return None
    try:
        return [float(x) for x in ast.literal_eval(str(val).strip())]
    except Exception:
        return None

def select_temporal_phases(patient_dir, acq_times):
    phase_files = sorted(patient_dir.glob("*.nii.gz"))
    if len(phase_files) < 2:
        return None
    t0_path = phase_files[0]
    if not acq_times or len(acq_times) < len(phase_files):
        return {"T0": t0_path, "T_early": phase_files[1], "T_late": phase_files[-1], "dt_early": np.nan, "fallback": True}
    best_idx = min(range(1, len(phase_files)), key=lambda i: abs(acq_times[i] - EARLY_TARGET_SEC))
    return {"T0": t0_path, "T_early": phase_files[best_idx], "T_late": phase_files[-1],
            "dt_early": max(acq_times[best_idx] - acq_times[0], 1.0), "fallback": False}

def main(data_root: Path, per_cohort_limit: int):
    img_dir = data_root / "Images"
    expert_mask_dir = data_root / "Segmentations" / "expert"
    breast_mask_dir = data_root / "Segmentations" / "whole_breast"
    clin_xlsx = data_root / "Clinical" / "clinical_and_imaging_info.xlsx"
    out_img_dir = data_root / "Processed_Kinetics_0p7x0p7x2p0"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(clin_xlsx, sheet_name="dataset_info")
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    if per_cohort_limit is not None:
        col_grp = next((c for c in ["dataset", "cohort", "Dataset", "Cohort"] if c in df.columns), None)
        df = df.groupby(col_grp, group_keys=False).head(per_cohort_limit) if col_grp else df.head(per_cohort_limit * 4)

    audit_records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Tier 2 Kinetic Maps"):
        pid = row["patient_id"]
        p_out = out_img_dir / pid
        if (p_out / "SER.nii.gz").exists() and (p_out / "mask_peritumoral_3mm.nii.gz").exists():
            audit_records.append({"patient_id": pid, "status": "SKIPPED_EXISTS"})
            continue
        p_img_dir, mask_path = img_dir / pid, expert_mask_dir / f"{pid}.nii.gz"
        if not p_img_dir.exists() or not mask_path.exists():
            audit_records.append({"patient_id": pid, "status": "MISSING_FILES"})
            continue
        phase_info = select_temporal_phases(p_img_dir, parse_acq_times(row.get("acquisition_times")))
        if phase_info is None:
            audit_records.append({"patient_id": pid, "status": "INSUFFICIENT_PHASES"})
            continue
        try:
            t0_res = resample_image(sitk.ReadImage(str(phase_info["T0"]), sitk.sitkFloat32), TARGET_SPACING, is_mask=False)
            te_res = resample_image(sitk.ReadImage(str(phase_info["T_early"]), sitk.sitkFloat32), ref_img=t0_res, is_mask=False)
            tl_res = resample_image(sitk.ReadImage(str(phase_info["T_late"]), sitk.sitkFloat32), ref_img=t0_res, is_mask=False)
            tumor_mask = sitk.Cast(resample_image(sitk.ReadImage(str(mask_path), sitk.sitkUInt8), ref_img=t0_res, is_mask=True) > 0, sitk.sitkUInt8)
            bmask_path = (breast_mask_dir / f"{pid}.nii.gz") if breast_mask_dir.exists() else None
            breast_mask = sitk.Cast((get_breast_foreground_mask(t0_res, bmask_path) > 0) | (tumor_mask > 0), sitk.sitkUInt8)

            t0_n4, te_n4, tl_n4 = run_n4_correction(t0_res, breast_mask), run_n4_correction(te_res, breast_mask), run_n4_correction(tl_res, breast_mask)
            arr_t0, arr_te, arr_tl = sitk.GetArrayFromImage(t0_n4), sitk.GetArrayFromImage(te_n4), sitk.GetArrayFromImage(tl_n4)
            floor_val = max(np.percentile(arr_t0[sitk.GetArrayFromImage(breast_mask) > 0], 5), 1e-3)
            s_early = arr_te - arr_t0
            pe_early = np.clip(s_early / np.maximum(arr_t0, floor_val), -1.0, 10.0)
            denom_late = arr_tl - arr_t0
            ser = np.clip(np.where(np.abs(denom_late) > floor_val * 0.1, s_early / (denom_late + 1e-5), 0.0), -2.0, 5.0)

            radius_vox = [max(1, int(round(PERITUMORAL_MM / sp))) for sp in TARGET_SPACING]
            peritumoral = sitk.Cast((sitk.BinaryDilate(tumor_mask, radius_vox) > 0) & (tumor_mask == 0) & (breast_mask > 0), sitk.sitkUInt8)

            p_out.mkdir(exist_ok=True)
            def save_like(arr, name):
                im = sitk.GetImageFromArray(arr.astype(np.float32))
                im.CopyInformation(t0_res)
                sitk.WriteImage(im, str(p_out / f"{name}.nii.gz"))
            sitk.WriteImage(t0_n4, str(p_out / "T0_n4.nii.gz"))
            sitk.WriteImage(te_n4, str(p_out / "Tearly_n4.nii.gz"))
            save_like(s_early, "S_early")
            save_like(pe_early, "PE_early")
            save_like(ser, "SER")
            sitk.WriteImage(tumor_mask, str(p_out / "mask_tumor.nii.gz"))
            sitk.WriteImage(peritumoral, str(p_out / "mask_peritumoral_3mm.nii.gz"))
            sitk.WriteImage(breast_mask, str(p_out / "mask_breast.nii.gz"))
            audit_records.append({"patient_id": pid, "status": "PASS", "dt_early_sec": phase_info["dt_early"],
                                  "fallback_phase": phase_info["fallback"], "peri_voxels": int(np.sum(sitk.GetArrayFromImage(peritumoral)))})
        except Exception as e:
            audit_records.append({"patient_id": pid, "status": f"ERROR: {e}"})
    pd.DataFrame(audit_records).to_csv(out_img_dir / "preprocessing_audit.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    parser.add_argument("--per-cohort-limit", type=int, default=80)
    args = parser.parse_args()
    main(args.data_root, args.per_cohort_limit)
