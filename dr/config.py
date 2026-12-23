"""All settings for both projects, in Python.

BASE is the shared protocol (identical for every model). Each entry in EXPERIMENTS changes only
what its proposal makes model-specific (architecture, input size, optimiser), and may inherit
from another experiment via "_base_".

    from dr.config import load_config
    cfg = load_config("vit_b16", ["train.num_workers=0"])     # command-line style overrides
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

DATA_ROOT = "C:/Users/saket/Documents/DR_ViT_project/data"  # local copy; override on IU with --set paths.*

BASE = {
    "name": "base",
    "paths": {
        "aptos_root": f"{DATA_ROOT}/aptos",            # train.csv + train_images/
        "idrid_root": f"{DATA_ROOT}/idrid",            # "A. Segmentation", "B. Disease Grading"
        "index_dir": f"{DATA_ROOT}/derived/index",     # image index CSVs (dr.data_index)
        "cache_dir": f"{DATA_ROOT}/derived/cache",     # preprocessed images (dr.preprocess)
        "splits_csv": "splits/aptos_splits.csv",      # committed to git: the ONE split both projects use
        "out_dir": "runs",
        "results_dir": "results",
    },
    # official IDRiD zip layout, relative to idrid_root
    "idrid_layout": {
        "grading_train_images": "B. Disease Grading/1. Original Images/a. Training Set",
        "grading_test_images": "B. Disease Grading/1. Original Images/b. Testing Set",
        "grading_train_labels": "B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
        "grading_test_labels": "B. Disease Grading/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv",
        "seg_images": ["A. Segmentation/1. Original Images/a. Training Set",
                       "A. Segmentation/1. Original Images/b. Testing Set"],
        "seg_masks": ["A. Segmentation/2. All Segmentation Groundtruths/a. Training Set",
                      "A. Segmentation/2. All Segmentation Groundtruths/b. Testing Set"],
    },
    "split": {
        "seed": 2019,
        "fractions": [0.70, 0.15, 0.15],   # train / val / test, stratified by grade
        "phash_max_distance": 1,           # near-duplicate = pHash Hamming distance <= 1 (larger values chain
                                           # unrelated images: <=4 -> one group of 187, <=6 -> 1,589)
        "duplicate_policy": "group",       # DECIDED: keep all 3,662 images; groups never cross subsets
    },
    "preprocess": {
        "crop_tolerance": 7,               # grey level separating retina from black border
        "graham_sigma_frac": 1 / 30,       # Gaussian sigma = radius / 30 (Graham 2015)
        "graham_circle_frac": 0.90,        # keep inner 90% of the radius (Graham 2015)
    },
    "train": {
        "epochs": 30,                      # DECIDED: shared epoch budget
        "batch_size": 16,
        "warmup_epochs": 1,
        "patience": 5,                     # early stopping on validation QWK
        "grad_clip": 1.0,                  # max global gradient norm
        "sampler": "inv_sqrt_freq",        # DECIDED: P(image) ~ 1/sqrt(grade frequency), all models
        "num_workers": "auto",             # auto = 6 train / 3 eval loader processes (see dr/hardware.py)
        "amp": True,                       # mixed precision
        "amp_dtype": "float16",            # fp16 measured fastest on the RTX 4070 (bf16: 20% slower for EffNet)
        "channels_last": False,            # NHWC layout: no gain with fp16 on the 4070 (7x slower in one case)
        "compile": False,                  # torch.compile (needs Triton; not installed on Windows)
        "eval_batch_multiplier": 4,        # val/test batches = 4 x 16 (no gradients needed)
        "seeds": [0, 1, 2],
    },
    "eval": {
        "num_grades": 5,
        "referable_min_grade": 2,          # referable DR = grades 2-4 vs 0-1
        "bootstrap_resamples": 2000,
        "ci_level": 0.95,
        "bootstrap_sets": ["idrid_all", "idrid_official_test"],
    },
    "compare": {                           # paired same-seed comparisons (model A minus model B)
        "pairs": [
            ["vit_b16", "effnet_b3"],              # transformer vs CNN (both projects)
            ["effnet_b3", "resnet50"],             # newer vs older CNN architecture
            ["effnet_b3", "effnet_b3_no_graham"],  # effect of Graham normalisation
            ["effnet_b3", "effnet_b3_softmax"],    # effect of the ordinal output
        ],
    },
    "explain": {
        "eval_size": 512,                  # common grid for Grad-CAM / rollout vs lesion masks
        "top_fraction": 0.05,              # "strongest activation" = top 5% of retina pixels
        "patch_size": 16,                  # patch grid for the patch-level AUC (on the 512 grid)
        "lesion_types": ["MA", "HE", "EX", "SE"],  # optic disc (OD) is not a lesion
        "n_worst_idrid": 20,               # poorly graded IDRiD images to visualise
    },
}

EXPERIMENTS = {
    # ---- Mathew: EfficientNet-B3, ImageNet-1k, ordinal regression output
    "effnet_b3": {
        "model": {"arch": "efficientnet_b3.ra2_in1k", "head": "regression", "drop_path_rate": None},
        "data": {"image_size": 384, "graham": True, "randaugment": False},
        "optim": {"lr_backbone": 1e-4, "lr_head": 1e-3, "weight_decay": 0.01},
    },
    # comparison: ResNet-50 with the identical pipeline
    "resnet50": {"_base_": "effnet_b3", "model": {"arch": "resnet50.tv_in1k"}},
    # ablation 1: no Graham colour normalisation (crop + resize only)
    "effnet_b3_no_graham": {"_base_": "effnet_b3", "data": {"graham": False}},
    # ablation 2: standard 5-way softmax classifier (cross-entropy, argmax)
    "effnet_b3_softmax": {"_base_": "effnet_b3", "model": {"head": "softmax"}},

    # ---- Saketh: ViT-B/16, ImageNet-21k, same head / loss / sampler as EfficientNet-B3
    "vit_b16": {
        "model": {"arch": "vit_base_patch16_224.augreg_in21k", "head": "regression", "drop_path_rate": 0.1},
        "data": {"image_size": 224, "graham": True, "randaugment": True},
        "optim": {"lr_backbone": 3e-5, "lr_head": 3e-5, "weight_decay": 0.05},  # single peak LR 3e-5
    },
    # fallback, only if ViT-B/16 overfits substantially
    "deit_s": {"_base_": "vit_b16", "model": {"arch": "deit_small_patch16_224.fb_in1k"}},

    # ---- shared classical baselines: frozen ResNet-50 -> PCA(128) -> LR / linear SVM / kNN
    "baselines": {
        "model": {"arch": "resnet50.tv_in1k"},
        "data": {"image_size": 384, "graham": True},
        "baselines": {
            "pca_dim": 128,
            "logreg_C": [0.001, 0.01, 0.1, 1.0, 10.0],
            "svm_C": [0.0001, 0.001, 0.01, 0.1, 1.0],
            "knn_k": [3, 5, 7, 11, 15, 21, 31],
        },
    },
}

FINE_TUNED = ["effnet_b3", "resnet50", "effnet_b3_no_graham", "effnet_b3_softmax", "vit_b16"]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(name: str) -> dict:
    if name == "base":
        return copy.deepcopy(BASE)
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown config '{name}'; choose from base, {', '.join(EXPERIMENTS)}")
    exp = dict(EXPERIMENTS[name])
    parent = _resolve(exp.pop("_base_", "base"))
    cfg = _deep_merge(parent, exp)
    cfg["name"] = name
    return cfg


def _parse_value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        low = text.lower()
        return {"true": True, "false": False, "none": None, "null": None}.get(low, text)


def load_config(name_or_path: str, overrides: list[str] | None = None) -> dict:
    """`name_or_path` is an experiment name ("vit_b16") or a saved run's config.json.
    `overrides` are strings like "train.epochs=1" or "paths.aptos_root=/data/aptos"."""
    if str(name_or_path).endswith(".json"):
        with open(name_or_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = _resolve(str(name_or_path))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
