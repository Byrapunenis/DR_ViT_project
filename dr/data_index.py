"""Build image-index CSVs for APTOS 2019, IDRiD grading (Part B) and IDRiD lesion masks (Part A).

    python -m dr.data_index --config base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config

LESION_CODES = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates",
                "SE": "4. Soft Exudates", "OD": "5. Optic Disc"}


def build_aptos_index(aptos_root: Path) -> pd.DataFrame:
    df = pd.read_csv(aptos_root / "train.csv")
    df = df.rename(columns={"id_code": "image_id", "diagnosis": "grade"})
    df["path"] = [str(aptos_root / "train_images" / f"{i}.png") for i in df.image_id]
    missing = [p for p in df.path if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} APTOS images missing, e.g. {missing[0]}")
    return df[["image_id", "grade", "path"]]


def _read_idrid_labels(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Image name"])
    return pd.DataFrame({"name": df["Image name"].astype(str).str.strip(),
                         "grade": df["Retinopathy grade"].astype(int)})


def build_idrid_index(root: Path, layout: dict) -> pd.DataFrame:
    rows = []
    for split, img_key, lab_key in [("train", "grading_train_images", "grading_train_labels"),
                                    ("test", "grading_test_images", "grading_test_labels")]:
        labels = _read_idrid_labels(root / layout[lab_key])
        img_dir = root / layout[img_key]
        for name, grade in zip(labels.name, labels.grade):
            cands = list(img_dir.glob(f"{name}.*"))
            if not cands:
                raise FileNotFoundError(f"IDRiD image {name} not found in {img_dir}")
            # official train and test images share names (IDRiD_001 ...), so prefix the split
            rows.append({"image_id": f"{split}/{name}", "grade": grade,
                         "official_split": split, "path": str(cands[0])})
    df = pd.DataFrame(rows)
    assert len(df) == 516, f"expected 516 IDRiD grading images, found {len(df)}"
    return df


def build_idrid_seg_index(root: Path, layout: dict) -> pd.DataFrame:
    rows = []
    for img_rel, mask_rel in zip(layout["seg_images"], layout["seg_masks"]):
        img_dir, mask_dir = root / img_rel, root / mask_rel
        for img in sorted(img_dir.glob("IDRiD_*.jpg")):
            row = {"image_id": img.stem, "path": str(img)}
            for code, sub in LESION_CODES.items():
                m = list((mask_dir / sub).glob(f"{img.stem}_{code}.*"))
                row[f"mask_{code}"] = str(m[0]) if m else ""
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.aptos_root=/path")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(cfg["paths"]["index_dir"])
    out.mkdir(parents=True, exist_ok=True)

    aptos = build_aptos_index(Path(cfg["paths"]["aptos_root"]))
    aptos.to_csv(out / "aptos.csv", index=False)
    print(f"APTOS: {len(aptos)} images\n{aptos.grade.value_counts().sort_index().to_string()}")

    idrid_root = Path(cfg["paths"]["idrid_root"])
    idrid = build_idrid_index(idrid_root, cfg["idrid_layout"])
    idrid.to_csv(out / "idrid.csv", index=False)
    print(f"IDRiD grading: {len(idrid)} images "
          f"({(idrid.official_split == 'train').sum()} train / {(idrid.official_split == 'test').sum()} test)")

    seg = build_idrid_seg_index(idrid_root, cfg["idrid_layout"])
    seg.to_csv(out / "idrid_seg.csv", index=False)
    print(f"IDRiD segmentation: {len(seg)} images with lesion masks")


if __name__ == "__main__":
    main()
