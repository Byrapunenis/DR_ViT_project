"""Datasets, augmentation and loaders shared by all fine-tuned models."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from .hardware import auto_workers, worker_init
from .preprocess import GRAHAM_BACKGROUND, cached_path


class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, paths: list[str], transform):
        self.df = df.reset_index(drop=True)
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = self.transform(torch.from_numpy(img).permute(2, 0, 1).contiguous())
        return x, torch.tensor(float(self.df.grade[i])), i


def build_transforms(cfg: dict, mean, std, train: bool):
    """Train: rotations, flips, scaling, brightness/contrast (+ RandAugment for the ViT)."""
    fill = GRAHAM_BACKGROUND if cfg["data"]["graham"] else 0
    tail = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean=list(mean), std=list(std))]
    if not train:
        return T.Compose([T.ToImage()] + tail)
    ops = [T.ToImage()]
    if cfg["data"].get("randaugment"):
        ops.append(T.RandAugment(num_ops=2, magnitude=9, fill=fill))
    ops += [
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomAffine(degrees=180, scale=(0.9, 1.1), fill=fill),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    return T.Compose(ops + tail)


def load_split_frames(cfg: dict) -> dict[str, pd.DataFrame]:
    """Returns the evaluation/training sets used throughout both projects."""
    splits = pd.read_csv(cfg["paths"]["splits_csv"])
    idrid = pd.read_csv(Path(cfg["paths"]["index_dir"]) / "idrid.csv")
    return {
        "aptos_train": splits[splits.split == "train"].reset_index(drop=True),
        "aptos_val": splits[splits.split == "val"].reset_index(drop=True),
        "aptos_test": splits[splits.split == "test"].reset_index(drop=True),
        "idrid_all": idrid.reset_index(drop=True),                                        # all 516, unseen
        "idrid_official_test": idrid[idrid.official_split == "test"].reset_index(drop=True),  # 103
    }


def make_dataset(cfg: dict, name: str, df: pd.DataFrame, mean, std, train: bool) -> FundusDataset:
    ds_name = "aptos" if name.startswith("aptos") else "idrid"
    size, graham = cfg["data"]["image_size"], cfg["data"]["graham"]
    paths = [str(cached_path(cfg, ds_name, size, graham, i)) for i in df.image_id]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cached images missing (run dr.preprocess --size {size} "
                                f"{'--graham' if graham else '--no-graham'}), e.g. {missing[0]}")
    return FundusDataset(df, paths, build_transforms(cfg, mean, std, train))


def inv_sqrt_freq_sampler(labels: np.ndarray, seed: int) -> WeightedRandomSampler:
    """Each image is drawn with probability proportional to 1 / sqrt(frequency of its grade)."""
    counts = np.bincount(labels, minlength=5).astype(float)
    w = 1.0 / np.sqrt(counts[labels])
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels),
                                 replacement=True, generator=g)


def make_loader(ds: FundusDataset, cfg: dict, train: bool, seed: int = 0) -> DataLoader:
    tcfg = cfg["train"]
    sampler = None
    if train and tcfg["sampler"] == "inv_sqrt_freq":
        sampler = inv_sqrt_freq_sampler(ds.df.grade.values.astype(int), seed)
    workers = auto_workers(tcfg["num_workers"], train)
    # evaluation needs no gradients, so it uses bigger batches (results are identical)
    bs = tcfg["batch_size"] if train else tcfg["batch_size"] * tcfg.get("eval_batch_multiplier", 4)
    extra = {"persistent_workers": True, "prefetch_factor": 4, "worker_init_fn": worker_init} if workers > 0 else {}
    return DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=(train and sampler is None),
                      num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=train, **extra)
