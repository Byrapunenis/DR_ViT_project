"""Shared preprocessing: crop to the circular retina, Graham normalisation, resize.

Each model reads a cached variant (size x graham on/off):
    python -m dr.preprocess --config base --size 384 --graham      # EffNet-B3, ResNet-50, baselines
    python -m dr.preprocess --config base --size 384 --no-graham   # ablation
    python -m dr.preprocess --config base --size 224 --graham      # ViT-B/16, DeiT-S
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import load_config
from .utils import safe_id

GRAHAM_BACKGROUND = 128  # grey level outside the retina after Graham normalisation


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@dataclass
class CropParams:
    """Bounding box of the retina, plus the zero-padding that makes it square."""
    y0: int
    y1: int
    x0: int
    x1: int
    pad_top: int
    pad_left: int
    side: int

    def apply(self, arr: np.ndarray, size: int, interpolation=cv2.INTER_AREA) -> np.ndarray:
        crop = arr[self.y0:self.y1, self.x0:self.x1]
        canvas = np.zeros((self.side, self.side) + arr.shape[2:], dtype=arr.dtype)
        h, w = crop.shape[:2]
        canvas[self.pad_top:self.pad_top + h, self.pad_left:self.pad_left + w] = crop
        return cv2.resize(canvas, (size, size), interpolation=interpolation)


def retina_crop_params(img: np.ndarray, tol: int = 7) -> CropParams:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 0.01 * mask.size:  # nearly black image: keep everything
        y0, y1, x0, x1 = 0, img.shape[0], 0, img.shape[1]
    else:
        rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    h, w = y1 - y0, x1 - x0
    side = max(h, w)  # retinas clipped at top/bottom are padded back to a square
    return CropParams(int(y0), int(y1), int(x0), int(x1), (side - h) // 2, (side - w) // 2, int(side))


def retina_circle(size: int, circle_frac: float = 0.90) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), int(round(size / 2 * circle_frac)), 1, -1)
    return m.astype(bool)


def graham_normalize(img: np.ndarray, sigma_frac: float = 1 / 30, circle_frac: float = 0.90) -> np.ndarray:
    """Graham (2015): 4*img - 4*GaussianBlur(img, radius/30) + 128, clipped to 90% of the radius."""
    size = img.shape[0]
    radius = size / 2
    blur = cv2.GaussianBlur(img, (0, 0), sigma_frac * radius)
    out = cv2.addWeighted(img, 4, blur, -4, GRAHAM_BACKGROUND)  # saturating uint8 arithmetic
    circle = retina_circle(size, circle_frac)
    out[~circle] = GRAHAM_BACKGROUND
    return out


def preprocess_image(img: np.ndarray, size: int, graham: bool, pcfg: dict) -> tuple[np.ndarray, CropParams]:
    params = retina_crop_params(img, pcfg.get("crop_tolerance", 7))
    out = params.apply(img, size, cv2.INTER_AREA)
    if graham:
        out = graham_normalize(out, pcfg.get("graham_sigma_frac", 1 / 30), pcfg.get("graham_circle_frac", 0.9))
    return out, params


def cache_dir_for(cfg: dict, dataset: str, size: int, graham: bool) -> Path:
    return Path(cfg["paths"]["cache_dir"]) / dataset / f"{size}_{'graham' if graham else 'raw'}"


def cached_path(cfg: dict, dataset: str, size: int, graham: bool, image_id: str) -> Path:
    return cache_dir_for(cfg, dataset, size, graham) / f"{safe_id(image_id)}.png"


def _process_one(job, size, graham, pcfg):
    src, dst = job
    if Path(dst).exists():
        return
    out, _ = preprocess_image(read_rgb(src), size, graham, pcfg)
    cv2.imwrite(str(dst), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.aptos_root=/path")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--graham", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--datasets", nargs="+", default=["aptos", "idrid"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    for ds in args.datasets:
        index = pd.read_csv(Path(cfg["paths"]["index_dir"]) / f"{ds}.csv")
        out_dir = cache_dir_for(cfg, ds, args.size, args.graham)
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(p, str(cached_path(cfg, ds, args.size, args.graham, i))) for i, p in zip(index.image_id, index.path)]
        fn = partial(_process_one, size=args.size, graham=args.graham, pcfg=cfg["preprocess"])
        with Pool(args.workers) as pool:
            list(tqdm(pool.imap_unordered(fn, jobs, chunksize=8), total=len(jobs), desc=f"{ds} {out_dir.name}"))


if __name__ == "__main__":
    main()
