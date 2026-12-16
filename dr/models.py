"""Model factory. Every fine-tuned model ends in either
  * regression: one linear unit -> continuous severity score (smooth L1), or
  * softmax:    five logits (cross-entropy) - EfficientNet-B3 ablation only.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

NUM_GRADES = 5


def build_model(cfg: dict, pretrained: bool | None = None) -> nn.Module:
    mcfg = cfg["model"]
    if pretrained is None:
        pretrained = mcfg.get("pretrained", True)  # false only for offline smoke tests
    kwargs = {"num_classes": 1 if mcfg["head"] == "regression" else NUM_GRADES}
    if mcfg.get("drop_path_rate") is not None:
        kwargs["drop_path_rate"] = mcfg["drop_path_rate"]
    if cfg["data"]["image_size"] != 224 and _is_vit(mcfg["arch"]):
        kwargs["img_size"] = cfg["data"]["image_size"]
    return timm.create_model(mcfg["arch"], pretrained=pretrained, **kwargs)


def _is_vit(arch: str) -> bool:
    return arch.startswith(("vit_", "deit_"))


def is_transformer(model: nn.Module) -> bool:
    return hasattr(model, "blocks") and hasattr(model, "cls_token")


def norm_stats(model: nn.Module) -> tuple[tuple, tuple]:
    dc = timm.data.resolve_model_data_config(model)
    return tuple(dc["mean"]), tuple(dc["std"])


def param_groups(model: nn.Module, cfg: dict) -> list[dict]:
    """Two learning rates (pretrained layers / new output layer); no weight decay on biases and norms."""
    ocfg = cfg["optim"]
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups = {(h, d): [] for h in (False, True) for d in (True, False)}  # backbone groups first
    for p in model.parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        decay = p.ndim > 1
        groups[(is_head, decay)].append(p)
    out = []
    for (is_head, decay), params in groups.items():
        if params:
            out.append({"params": params,
                        "lr": ocfg["lr_head"] if is_head else ocfg["lr_backbone"],
                        "weight_decay": ocfg["weight_decay"] if decay else 0.0})
    return out


def loss_fn(cfg: dict):
    if cfg["model"]["head"] == "regression":
        sl1 = nn.SmoothL1Loss()
        return lambda out, y: sl1(out.squeeze(1), y)
    ce = nn.CrossEntropyLoss()
    return lambda out, y: ce(out, y.long())


def outputs_to_scores(out: torch.Tensor, head: str):
    """Returns (score, probs). score is the continuous severity estimate (regression output, or the
    expected grade under the softmax); probs is None for regression."""
    out = out.float()
    if head == "regression":
        return out[:, 0], None
    probs = out.softmax(1)
    return probs @ torch.arange(NUM_GRADES, device=out.device, dtype=probs.dtype), probs
