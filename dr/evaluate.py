"""Evaluate a trained run on APTOS test and on IDRiD (no retraining, no threshold tuning on IDRiD).

    python -m dr.evaluate --run runs/vit_b16/seed0

Writes metrics.json and per-image predictions (preds_<set>.csv) into the run directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import load_split_frames, make_dataset, make_loader
from .engine import device, load_run, predict, referable_score, to_grades
from .metrics import bootstrap_ci, compute_metrics, roc_referable
from .models import norm_stats
from .utils import save_json

EVAL_SETS = ["aptos_val", "aptos_test", "idrid_all", "idrid_official_test"]


def evaluate_predictions(cfg: dict, frames: dict, preds: dict, seed: int = 0,
                         roc_dir: Path | None = None, roc_prefix: str = "") -> dict:
    """preds[set] = (y_true, y_pred, referable_score). Shared by fine-tuned models and baselines.
    If roc_dir is given, the referable-DR ROC curve of each set is written to <roc_dir>/<prefix>roc_<set>.csv."""
    ecfg = cfg["eval"]
    results = {}
    for name, (y, yhat, ref) in preds.items():
        roc = roc_referable(y, ref, ecfg["referable_min_grade"])
        if roc_dir is not None and roc is not None:
            pd.DataFrame({"fpr": roc[0], "tpr": roc[1], "threshold": roc[2]}).to_csv(
                Path(roc_dir) / f"{roc_prefix}roc_{name}.csv", index=False)
        m = compute_metrics(y, yhat, ref, ecfg["num_grades"], ecfg["referable_min_grade"])
        if name in ecfg["bootstrap_sets"]:
            m["ci95"] = bootstrap_ci(y, yhat, ref, ecfg["bootstrap_resamples"], ecfg["ci_level"],
                                     ecfg["num_grades"], ecfg["referable_min_grade"], seed)
        results[name] = m
    # generalisation gap = QWK on APTOS test - QWK on IDRiD
    results["gap_qwk"] = results["aptos_test"]["qwk"] - results["idrid_all"]["qwk"]
    results["gap_qwk_official_test"] = results["aptos_test"]["qwk"] - results["idrid_official_test"]["qwk"]
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--num-workers", type=int, default=None)
    args = ap.parse_args()
    run = Path(args.run)
    dev = device()
    model, cfg, thresholds = load_run(run, dev)
    # ~1,700 small cached images: decoding them in the main process is faster than starting
    # loader workers 4 times (Windows re-imports torch in every worker, ~12 s per loader)
    cfg["train"]["num_workers"] = 0 if args.num_workers is None else args.num_workers
    head = cfg["model"]["head"]
    mean, std = norm_stats(model)
    frames = load_split_frames(cfg)

    preds = {}
    for name in EVAL_SETS:
        loader = make_loader(make_dataset(cfg, name, frames[name], mean, std, False), cfg, False)
        p = predict(model, loader, dev, head, cfg["train"]["amp"])
        yhat = to_grades(p, head, thresholds)
        ref = referable_score(p, head, cfg["eval"]["referable_min_grade"])
        preds[name] = (p["y"], yhat, ref)
        df = pd.DataFrame({"image_id": frames[name].image_id, "grade": p["y"], "pred": yhat,
                           "score": p["score"], "referable_score": ref})
        if p["probs"] is not None:
            for c in range(p["probs"].shape[1]):
                df[f"p{c}"] = p["probs"][:, c]
        df.to_csv(run / f"preds_{name}.csv", index=False)

    results = evaluate_predictions(cfg, frames, preds, seed=cfg.get("seed", 0), roc_dir=run)
    results.update({"model": cfg["name"], "seed": cfg.get("seed"), "thresholds": thresholds})
    save_json(results, run / "metrics.json")
    print(f"{cfg['name']} seed {cfg.get('seed')}: APTOS test QWK {results['aptos_test']['qwk']:.4f} | "
          f"IDRiD QWK {results['idrid_all']['qwk']:.4f} | gap {results['gap_qwk']:.4f}")


if __name__ == "__main__":
    main()
