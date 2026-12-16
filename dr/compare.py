"""Paired same-seed model comparisons.

For each pair (A, B) and each seed k, both models' predictions on the SAME images are compared:
  * delta = metric(A, seed k) - metric(B, seed k) for QWK / accuracy / referable AUC, and for the gap
  * paired bootstrap 95% CI of delta: one set of resampled images is applied to both models
Across seeds we report the mean and std of delta and how many seeds favour A.

    python -m dr.compare --config base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .metrics import auc_referable, qwk

SETS = ["aptos_test", "idrid_all", "idrid_official_test"]
METRICS = {
    "qwk": lambda d, i: qwk(d.grade.values[i], d.pred.values[i]),
    "accuracy": lambda d, i: float((d.grade.values[i] == d.pred.values[i]).mean()),
    "auc_referable": lambda d, i: auc_referable(d.grade.values[i], d.referable_score.values[i]),
}


def load_preds(runs: Path, model: str, seed: int, set_name: str) -> pd.DataFrame | None:
    f = runs / model / f"seed{seed}" / f"preds_{set_name}.csv"
    return pd.read_csv(f).sort_values("image_id").reset_index(drop=True) if f.exists() else None


def paired_delta(a: pd.DataFrame, b: pd.DataFrame, n_resamples: int, level: float, seed: int) -> dict:
    assert (a.image_id.values == b.image_id.values).all() and (a.grade.values == b.grade.values).all()
    n = len(a)
    full = np.arange(n)
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, n, n) for _ in range(n_resamples)]
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for m, fn in METRICS.items():
        out[f"delta_{m}"] = fn(a, full) - fn(b, full)
        d = np.array([fn(a, i) - fn(b, i) for i in boots], float)
        out[f"delta_{m}_ci_lo"], out[f"delta_{m}_ci_hi"] = np.nanpercentile(d, lo), np.nanpercentile(d, hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ecfg = cfg["eval"]
    runs = Path(cfg["paths"]["out_dir"])
    rows = []
    for a_name, b_name in cfg["compare"]["pairs"]:
        for seed in cfg["train"]["seeds"]:
            preds = {s: (load_preds(runs, a_name, seed, s), load_preds(runs, b_name, seed, s)) for s in SETS}
            if any(p is None for pair in preds.values() for p in pair):
                print(f"skip {a_name} vs {b_name} seed {seed}: predictions missing (run dr.evaluate)")
                continue
            for s, (a, b) in preds.items():
                r = {"model_a": a_name, "model_b": b_name, "seed": seed, "set": s}
                r.update(paired_delta(a, b, ecfg["bootstrap_resamples"], ecfg["ci_level"], seed))
                rows.append(r)
            # gap difference: (QWK_aptos - QWK_idrid)_A - (...)_B
            ga = qwk(preds["aptos_test"][0].grade, preds["aptos_test"][0].pred) - qwk(preds["idrid_all"][0].grade, preds["idrid_all"][0].pred)
            gb = qwk(preds["aptos_test"][1].grade, preds["aptos_test"][1].pred) - qwk(preds["idrid_all"][1].grade, preds["idrid_all"][1].pred)
            rows.append({"model_a": a_name, "model_b": b_name, "seed": seed, "set": "gap", "delta_gap_qwk": ga - gb})
    if not rows:
        raise SystemExit("no comparable runs found")
    per_seed = pd.DataFrame(rows)
    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "paired_comparisons_per_seed.csv", index=False)

    deltas = [c for c in per_seed.columns if c.startswith("delta_") and "_ci_" not in c]
    agg = per_seed.groupby(["model_a", "model_b", "set"])[deltas].agg(["mean", "std", "count"])
    wins = per_seed.groupby(["model_a", "model_b", "set"])[deltas].agg(lambda v: int((v > 0).sum()))
    wins.columns = [f"{c}_seeds_a_better" for c in wins.columns]
    agg.columns = ["_".join(c) for c in agg.columns]
    summary = agg.join(wins)
    summary.to_csv(out / "paired_comparisons_summary.csv")
    print(summary.filter(like="delta_qwk").round(4).to_string())


if __name__ == "__main__":
    main()
