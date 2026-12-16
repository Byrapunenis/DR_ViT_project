"""Explainability for both projects.

  * CNNs (EfficientNet-B3, ResNet-50): Grad-CAM from the final convolutional block.
  * ViTs (ViT-B/16, DeiT-S): attention rollout over all transformer layers (14x14 map).

Shared lesion-overlap metric (same definition for both methods so they can be compared):
  maps are upsampled to a common 512x512 grid; the "strongest activation" is the top 5% of
  retina pixels; we report the share of those pixels inside the union of annotated lesions
  (MA, HE, EX, SE; optic disc excluded), next to the chance level (lesion area / retina area),
  plus mass on lesions, enrichment over chance, patch-level AUC and a pointing-game hit.
Lesion masks come from IDRiD Part A (81 images); poorly graded images come from IDRiD Part B.

    python -m dr.explain --run runs/effnet_b3/seed0
    python -m dr.explain --run runs/vit_b16/seed0
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .data import build_transforms
from .engine import device, load_run
from .models import is_transformer, norm_stats
from .preprocess import preprocess_image, read_rgb, retina_circle, retina_crop_params
from .utils import save_json, safe_id


# ----------------------------------------------------------------------------- Grad-CAM
def final_conv_layer(model):
    if hasattr(model, "bn2") and hasattr(model, "conv_head"):  # timm EfficientNet: conv_head -> bn2(+act)
        return model.bn2
    if hasattr(model, "layer4"):  # ResNet
        return model.layer4
    raise ValueError("no final convolutional block found for Grad-CAM")


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, head: str) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        # target: the severity score (regression) or the predicted class logit (softmax ablation)
        target = out[:, 0] if head == "regression" else out.gather(1, out.argmax(1, keepdim=True))[:, 0]
        target.sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))[0]
        return cam.detach().float().cpu().numpy()


# ----------------------------------------------------------------------------- attention rollout
class AttentionRollout:
    """Abnar & Zuidema (2020): average heads, add identity, re-normalise rows, multiply over layers."""

    def __init__(self, model):
        self.model, self.attns = model, []
        for blk in model.blocks:
            blk.attn.fused_attn = False  # make timm materialise the attention matrix
            blk.attn.attn_drop.register_forward_hook(lambda _m, inp, _o: self.attns.append(inp[0].detach()))

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, head: str = "regression") -> np.ndarray:
        self.attns = []
        self.model(x)
        if len(self.attns) != len(self.model.blocks):
            raise RuntimeError("attention hooks did not fire; check the timm version (needs non-fused attention)")
        n = self.attns[0].shape[-1]
        eye = torch.eye(n, device=x.device)
        rollout = eye.clone()
        for a in self.attns:
            a = a[0].float().mean(0) + eye
            a = a / a.sum(-1, keepdim=True)
            rollout = a @ rollout
        p = self.model.num_prefix_tokens
        cls_to_patch = rollout[0, p:]
        g = int(round(cls_to_patch.numel() ** 0.5))
        return cls_to_patch.reshape(g, g).cpu().numpy()


# ----------------------------------------------------------------------------- shared metric
OVERLAP_COLS = ["top_share_in_lesion", "chance_share", "mass_on_lesion", "enrichment", "patch_auc", "pointing_hit"]

def patch_auc(heat: np.ndarray, lesion: np.ndarray, retina: np.ndarray, patch: int) -> float:
    """Split the grid into patch x patch cells inside the retina; a cell is positive if it contains any
    lesion pixel and its score is the mean map value. Returns the ROC AUC of score vs positive."""
    g = heat.shape[0] // patch
    crop = slice(0, g * patch)
    def cells(a, fn):
        return fn(a[crop, crop].reshape(g, patch, g, patch), axis=(1, 3)).ravel()
    inside = cells(retina.astype(float), np.mean) > 0.5
    pos = cells(lesion, np.any)[inside]
    score = cells(heat, np.mean)[inside]
    if pos.min() == pos.max():
        return float("nan")
    return float(roc_auc_score(pos, score))


def lesion_overlap(heat: np.ndarray, lesion: np.ndarray, retina: np.ndarray, top_fraction: float,
                   patch: int = 16) -> dict:
    """All maps are min-max normalised on the common grid. Metrics (retina pixels only):
      top_share_in_lesion  share of the top-`top_fraction` pixels that lie on a lesion
      chance_share         lesion area / retina area (what a uniform map would score)
      mass_on_lesion       share of the total map mass (sum of values) that lies on lesions
      enrichment           mass_on_lesion / chance_share (1 = no better than uniform)
      patch_auc            ROC AUC of patch-mean map value for lesion vs lesion-free patches
      pointing_hit         the maximum of the map lies on a lesion
    """
    h = heat[retina]
    l = lesion[retina]
    k = max(1, int(round(top_fraction * h.size)))
    top = np.argsort(h)[-k:]
    chance = float(l.mean())
    mass = float(h[l].sum() / max(h.sum(), 1e-12))
    return {
        "top_share_in_lesion": float(l[top].mean()),
        "chance_share": chance,
        "mass_on_lesion": mass,
        "enrichment": mass / chance if chance > 0 else float("nan"),
        "patch_auc": patch_auc(heat, lesion, retina, patch),
        "pointing_hit": bool(l[np.argmax(h)]),
    }


def to_grid(m: np.ndarray, size: int) -> np.ndarray:
    m = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    m = m - m.min()
    return m / max(m.max(), 1e-12)


def overlay(raw_rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (alpha * cmap + (1 - alpha) * raw_rgb).astype(np.uint8)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    dev = device()
    model, cfg, _ = load_run(run, dev)
    head = cfg["model"]["head"]
    ecfg, pcfg = cfg["explain"], cfg["preprocess"]
    size, graham, grid = cfg["data"]["image_size"], cfg["data"]["graham"], ecfg["eval_size"]
    tf = build_transforms(cfg, *norm_stats(model), train=False)
    explainer = AttentionRollout(model) if is_transformer(model) else GradCAM(model, final_conv_layer(model))
    method = "attention_rollout" if is_transformer(model) else "grad_cam"
    retina = retina_circle(grid, pcfg["graham_circle_frac"])
    out_dir = run / "explain"
    (out_dir / "lesions").mkdir(parents=True, exist_ok=True)
    (out_dir / "worst_idrid").mkdir(parents=True, exist_ok=True)

    def heatmap(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inp, params = preprocess_image(raw, size, graham, pcfg)
        x = tf(torch.from_numpy(inp).permute(2, 0, 1).contiguous()).unsqueeze(0).to(dev)
        return to_grid(explainer(x, head), grid), params

    # 1) lesion overlap on IDRiD Part A images with pixel-level masks
    seg = pd.read_csv(Path(cfg["paths"]["index_dir"]) / "idrid_seg.csv", dtype=str, keep_default_na=False)
    def load(r):  # full-resolution JPEG + TIFF decoding runs in threads (OpenCV releases the GIL)
        masks = {c: cv2.imread(getattr(r, f"mask_{c}"), cv2.IMREAD_GRAYSCALE)
                 for c in ecfg["lesion_types"] if getattr(r, f"mask_{c}")}
        return r, read_rgb(r.path), masks

    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(seg.itertuples())
        loaded = (item for i in range(0, len(records), 6) for item in pool.map(load, records[i:i + 6]))
        for r, raw, masks in loaded:
            heat, params = heatmap(raw)
            union = np.zeros((grid, grid), bool)
            row = {"image_id": r.image_id}
            for code, m in masks.items():
                m = params.apply((m > 0).astype(np.float32), grid, cv2.INTER_AREA) > 0
                union |= m
                row[f"top_share_{code}"] = lesion_overlap(heat, m, retina, ecfg["top_fraction"])["top_share_in_lesion"]
            row.update(lesion_overlap(heat, union, retina, ecfg["top_fraction"], ecfg["patch_size"]))
            rows.append(row)
            raw_grid = params.apply(raw, grid)
            cv2.imwrite(str(out_dir / "lesions" / f"{r.image_id}.png"), cv2.cvtColor(overlay(raw_grid, heat), cv2.COLOR_RGB2BGR))
    lo = pd.DataFrame(rows)
    lo.to_csv(out_dir / "lesion_overlap.csv", index=False)
    summary = {"method": method, "model": cfg["name"], "seed": cfg.get("seed"), "n_images": len(lo),
               "top_fraction": ecfg["top_fraction"], "eval_size": grid}
    for c in OVERLAP_COLS:
        summary[c] = float(lo[c].mean())
    save_json(summary, out_dir / "lesion_overlap_summary.json")
    print(f"{method}: top-{ecfg['top_fraction']:.0%} share in lesions {summary['top_share_in_lesion']:.3f} "
          f"(chance {summary['chance_share']:.3f}), pointing game {summary['pointing_hit']:.3f}")

    # 2) maps for the IDRiD grading images the model grades worst (needs dr.evaluate first)
    preds_csv = run / "preds_idrid_all.csv"
    if preds_csv.exists():
        p = pd.read_csv(preds_csv)
        idx = pd.read_csv(Path(cfg["paths"]["index_dir"]) / "idrid.csv").set_index("image_id")
        p["abs_err"] = (p.pred - p.grade).abs()
        p["score_err"] = (p.score - p.grade).abs()
        worst = p.sort_values(["abs_err", "score_err"], ascending=False).head(ecfg["n_worst_idrid"])
        for r in worst.itertuples():
            raw = read_rgb(idx.loc[r.image_id, "path"])
            heat, params = heatmap(raw)
            name = f"{safe_id(r.image_id)}_true{r.grade}_pred{r.pred}.png"
            cv2.imwrite(str(out_dir / "worst_idrid" / name),
                        cv2.cvtColor(overlay(params.apply(raw, grid), heat), cv2.COLOR_RGB2BGR))
        worst.to_csv(out_dir / "worst_idrid.csv", index=False)
    else:
        print("preds_idrid_all.csv not found: run dr.evaluate first to visualise poorly graded IDRiD images")


if __name__ == "__main__":
    main()
