"""Collect metrics.json from every run into the shared results tables (mean +/- std over seeds).

    python -m dr.aggregate --config base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .utils import load_json

SETS = ["aptos_test", "idrid_all", "idrid_official_test"]
METRICS = ["qwk", "accuracy", "auc_referable"]


def flatten(m: dict) -> dict:
    row = {"model": m["model"], "seed": m.get("seed")}
    for s in SETS:
        for k in METRICS:
            row[f"{s}/{k}"] = m[s][k]
        for c, r in enumerate(m[s]["per_class_recall"]):
            row[f"{s}/recall_{c}"] = r
        for k, (lo, hi) in m[s].get("ci95", {}).items():
            row[f"{s}/{k}_ci_lo"], row[f"{s}/{k}_ci_hi"] = lo, hi
    row["gap_qwk"] = m["gap_qwk"]
    row["gap_qwk_official_test"] = m["gap_qwk_official_test"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.aptos_root=/path")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    runs = Path(cfg["paths"]["out_dir"])
    files = sorted(runs.glob("*/seed*/metrics.json")) + sorted((runs / "baselines").glob("*_metrics.json"))
    if not files:
        raise SystemExit(f"no metrics found under {runs}")
    per_run = pd.DataFrame([flatten(load_json(f)) for f in files])
    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / "per_run.csv", index=False)

    cols = [c for c in per_run.columns if c not in ("model", "seed") and "_ci_" not in c]
    g = per_run.groupby("model")[cols]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    summary.to_csv(out / "summary.csv")

    headline = ["aptos_test/qwk", "idrid_all/qwk", "gap_qwk", "idrid_official_test/qwk",
                "aptos_test/accuracy", "idrid_all/accuracy", "aptos_test/auc_referable", "idrid_all/auc_referable"]
    lines = ["| model | n | " + " | ".join(headline) + " |", "|" + "---|" * (len(headline) + 2)]
    for model, r in summary.iterrows():
        cells = []
        for h in headline:
            mu, sd = r[f"{h}_mean"], r[f"{h}_std"]
            cells.append(f"{mu:.3f}" if np.isnan(sd) else f"{mu:.3f} ± {sd:.3f}")
        lines.append(f"| {model} | {int(r['n_seeds'])} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    expl = sorted(runs.glob("*/seed*/explain/lesion_overlap_summary.json"))
    if expl:
        e = pd.DataFrame([load_json(f) for f in expl])
        e.to_csv(out / "lesion_overlap_per_run.csv", index=False)
        e.groupby(["model", "method"])[["top_share_in_lesion", "chance_share", "mass_on_lesion", "enrichment", "patch_auc", "pointing_hit"]] \
            .agg(["mean", "std"]).to_csv(out / "lesion_overlap_summary.csv")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
