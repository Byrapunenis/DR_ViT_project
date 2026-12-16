"""Near-duplicate detection (perceptual hash) and the single shared APTOS split.

Near-duplicates are KEPT but grouped, so all copies land in the same subset
(train / val / test = 70 / 15 / 15, stratified by grade).

    python -m dr.splits --config base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from .config import load_config


def phash_uint64(path: str) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        h = imagehash.phash(im.convert("RGB"))  # 8x8 = 64 bits
    return int(str(h), 16)


def hamming_matrix_rows(hashes: np.ndarray, start: int, stop: int) -> np.ndarray:
    x = np.bitwise_xor(hashes[start:stop, None], hashes[None, :])
    bits = np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1)
    return bits.sum(-1)


def group_near_duplicates(hashes: np.ndarray, max_dist: int, chunk: int = 256) -> np.ndarray:
    """Union-find over all pairs with Hamming distance <= max_dist. Returns a group id per image."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, n, chunk):
        d = hamming_matrix_rows(hashes, s, min(s + chunk, n))
        for a, b in zip(*np.where(d <= max_dist)):
            i, j = s + a, b
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    _, group = np.unique(roots, return_inverse=True)
    return group


def stratified_group_split(labels: np.ndarray, groups: np.ndarray, fractions, seed: int) -> np.ndarray:
    """70/15/15 via StratifiedGroupKFold with 20 folds: 3 folds test, 3 folds val, 14 train."""
    n_folds = 20
    n_test = round(fractions[2] * n_folds)
    n_val = round(fractions[1] * n_folds)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split = np.empty(len(labels), dtype=object)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        split[idx] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.aptos_root=/path")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    scfg = cfg["split"]
    assert scfg["duplicate_policy"] == "group"

    df = pd.read_csv(Path(cfg["paths"]["index_dir"]) / "aptos.csv")
    hashes = np.array([phash_uint64(p) for p in tqdm(df.path, desc="phash")], dtype=np.uint64)
    df["phash"] = [f"{h:016x}" for h in hashes]
    df["group"] = group_near_duplicates(hashes, scfg["phash_max_distance"])
    df["split"] = stratified_group_split(df.grade.values, df.group.values, scfg["fractions"], scfg["seed"])

    # sanity: no duplicate group crosses subsets
    assert (df.groupby("group").split.nunique() == 1).all()

    out = Path(cfg["paths"]["splits_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["image_id", "grade", "group", "phash", "split"]].to_csv(out, index=False)

    sizes = df.groupby("group").size()
    dup = df[df.group.isin(sizes[sizes > 1].index)]
    conflicts = dup.groupby("group").grade.nunique().gt(1).sum()
    print(f"{len(df)} images, {(sizes > 1).sum()} near-duplicate groups covering {len(dup)} images "
          f"({conflicts} groups with disagreeing grades)")
    print(pd.crosstab(df.grade, df.split, margins=True).to_string())


if __name__ == "__main__":
    main()
