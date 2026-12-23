"""Inference helpers shared by training, evaluation and the explainability scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .hardware import amp_dtype
from .models import build_model, outputs_to_scores
from .thresholds import apply_thresholds
from .utils import load_json


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, loader, dev, head: str, amp: bool = True, channels_last: bool = False) -> dict:
    model.eval()
    scores, probs, ys, idxs = [], [], [], []
    for x, y, idx in loader:
        x = x.to(dev, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype(dev), enabled=amp and dev.type == "cuda"):
            out = model(x)
        s, p = outputs_to_scores(out, head)
        scores.append(s.cpu())
        if p is not None:
            probs.append(p.cpu())
        ys.append(y)
        idxs.append(idx)
    order = torch.cat(idxs).argsort()
    res = {"y": torch.cat(ys)[order].numpy().astype(int), "score": torch.cat(scores)[order].numpy()}
    res["probs"] = torch.cat(probs)[order].numpy() if probs else None
    return res


def to_grades(pred: dict, head: str, thresholds) -> np.ndarray:
    if head == "regression":
        return apply_thresholds(pred["score"], thresholds)
    return pred["probs"].argmax(1)


def referable_score(pred: dict, head: str, min_grade: int = 2) -> np.ndarray:
    """Continuous score for the referable-DR AUC: severity estimate (regression) or P(grade >= 2)."""
    if head == "regression":
        return pred["score"]
    return pred["probs"][:, min_grade:].sum(1)


def load_run(run_dir: str | Path, dev=None):
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.json")
    model = build_model(cfg, pretrained=False)
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.to(dev or device()).eval()
    thresholds = load_json(run_dir / "thresholds.json")["thresholds"]
    return model, cfg, thresholds
