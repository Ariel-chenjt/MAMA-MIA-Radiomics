import json
import logging
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm
from radiomics import featureextractor

logging.getLogger("radiomics").setLevel(logging.ERROR)

def make_extractor(bw):
    ext = featureextractor.RadiomicsFeatureExtractor(
        binWidth=bw, normalize=False, force2D=False,
        interpolator="sitkBSpline", resampledPixelSpacing=None, preCrop=True, padDistance=10
    )
    ext.disableAllFeatures()
    for fcls in ["firstorder", "glcm", "glrlm", "glszm", "ngtdm", "gldm"]:
        ext.enableFeatureClassByName(fcls)
    ext.enableImageTypeByName("Original")
    ext.enableImageTypeByName("LoG", customArgs={"sigma": [1.0, 2.0, 3.0]})
    ext.enableImageTypeByName("Wavelet", customArgs={"wavelet": "coif1", "level": 1})
    return ext

def zscore_inside_breast(img_sitk, breast_mask_sitk):
    arr = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
    vals = arr[sitk.GetArrayFromImage(breast_mask_sitk) > 0]
    mu, sd = float(np.mean(vals)), max(float(np.std(vals)), 1e-5)
    out = sitk.GetImageFromArray(np.clip((arr - mu) / sd * 100.0, -300.0, 300.0))
    out.CopyInformation(img_sitk)
    return out

def run_extract(extractor, img, mask, prefix, keep_shape=False):
    extractor.enableFeatureClassByName("shape", enabled=keep_shape)
    return {f"{prefix}_{k}": float(v) for k, v in extractor.execute(img, mask, label=1).items() if not k.startswith("diagnostics_")}

def main(data_root: Path):
    proc_dir = data_root / "Processed_Kinetics_0p7x0p7x2p0"
    out_dir = data_root / "Radiomics_Kinetic_Peritumoral"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file, out_csv = out_dir / "radiomics_kinetic_ckpt.jsonl", out_dir / "radiomics_kinetic_features.csv"

    ext_normed, ext_pe, ext_ser = make_extractor(15), make_extractor(0.10), make_extractor(0.15)
    done_pids = {json.loads(line)["patient_id"] for line in open(ckpt_file, encoding="utf-8") if line.strip()} if ckpt_file.exists() else set()

    with open(ckpt_file, "a", encoding="utf-8") as f_ckpt:
        for p_dir in tqdm(sorted([d for d in proc_dir.iterdir() if d.is_dir()]), desc="Tier 2 PyRadiomics"):
            pid = p_dir.name
            if pid in done_pids or not (p_dir / "SER.nii.gz").exists():
                continue
            try:
                m_tumor = sitk.ReadImage(str(p_dir / "mask_tumor.nii.gz"), sitk.sitkUInt8)
                m_peri = sitk.ReadImage(str(p_dir / "mask_peritumoral_3mm.nii.gz"), sitk.sitkUInt8)
                m_breast = sitk.ReadImage(str(p_dir / "mask_breast.nii.gz"), sitk.sitkUInt8)
                t0_z = zscore_inside_breast(sitk.ReadImage(str(p_dir / "T0_n4.nii.gz")), m_breast)
                te_z = zscore_inside_breast(sitk.ReadImage(str(p_dir / "Tearly_n4.nii.gz")), m_breast)
                se_z = zscore_inside_breast(sitk.ReadImage(str(p_dir / "S_early.nii.gz")), m_breast)
                pe_img, ser_img = sitk.ReadImage(str(p_dir / "PE_early.nii.gz")), sitk.ReadImage(str(p_dir / "SER.nii.gz"))

                row = {"patient_id": pid}
                row.update(run_extract(ext_normed, te_z, m_tumor, "intra_Tearly", keep_shape=True))
                row.update(run_extract(ext_normed, t0_z, m_tumor, "intra_T0", keep_shape=False))
                row.update(run_extract(ext_normed, se_z, m_tumor, "intra_Searly", keep_shape=False))
                row.update(run_extract(ext_pe, pe_img, m_tumor, "intra_PE", keep_shape=False))
                row.update(run_extract(ext_ser, ser_img, m_tumor, "intra_SER", keep_shape=False))
                if np.sum(sitk.GetArrayFromImage(m_peri)) >= 30:
                    row.update(run_extract(ext_normed, se_z, m_peri, "peri3mm_Searly", keep_shape=False))
                    row.update(run_extract(ext_pe, pe_img, m_peri, "peri3mm_PE", keep_shape=False))
                    row.update(run_extract(ext_ser, ser_img, m_peri, "peri3mm_SER", keep_shape=False))
                f_ckpt.write(json.dumps(row) + "\n")
                f_ckpt.flush()
            except Exception as e:
                print(f"[WARN] {pid} failed: {e}")

    rows = [json.loads(line) for line in open(ckpt_file, encoding="utf-8") if line.strip()]
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Extracted {len(rows)} patients to {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"I:\MAMA_MIA"))
    args = parser.parse_args()
    main(args.data_root)
