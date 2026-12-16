"""Paper figures from finished runs: referable-DR ROC curves, confusion matrices, training curves.

    python -m dr.figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import load_config  # noqa: E402
from .utils import load_json  # noqa: E402

SET_TITLES = {"aptos_test": "APTOS test", "idrid_all": "IDRiD (all 516, unseen)",
              "idrid_official_test": "IDRiD official test (103)"}


def model_runs(runs: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for m in sorted(runs.glob("*/seed*/metrics.json")):
        out.setdefault(m.parent.parent.name, []).append(m.parent)
    return out


def roc_figure(runs: Path, set_name: str, out: Path) -> None:
    """Mean ROC over seeds (TPR interpolated on a common FPR grid), shaded +/- 1 std."""
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5, 5))
    for model, dirs in model_runs(runs).items():
        tprs, aucs = [], []
        for d in dirs:
            f = d / f"roc_{set_name}.csv"
            if not f.exists():
                continue
            r = pd.read_csv(f)
            tprs.append(np.interp(grid, r.fpr, r.tpr))
            aucs.append(load_json(d / "metrics.json")[set_name]["auc_referable"])
        if not tprs:
            continue
        ddof = 1 if len(tprs) > 1 else 0  # sample std, same as the results tables
        mu, sd = np.mean(tprs, 0), np.std(tprs, 0, ddof=ddof)
        line, = ax.plot(grid, mu, label=f"{model} (AUC {np.mean(aucs):.3f} ± {np.std(aucs, ddof=ddof):.3f})")
        ax.fill_between(grid, mu - sd, mu + sd, color=line.get_color(), alpha=0.15)
    base = runs / "baselines"
    for f in sorted(base.glob(f"*_roc_{set_name}.csv")):
        r = pd.read_csv(f)
        fam = f.name.split("_roc_")[0]
        auc = load_json(base / f"{fam}_metrics.json")[set_name]["auc_referable"]
        ax.plot(r.fpr, r.tpr, ls="--", lw=1, label=f"baseline {fam} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"Referable DR (grades 2-4): {SET_TITLES[set_name]}", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"roc_{set_name}.png", dpi=200)
    plt.close(fig)


def confusion_figure(runs: Path, model: str, dirs: list[Path], out: Path) -> None:
    """Confusion matrices summed over seeds, row-normalised (= per-class recall on the diagonal)."""
    sets = ["aptos_test", "idrid_all"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, s in zip(axes, sets):
        cm = sum(np.array(load_json(d / "metrics.json")[s]["confusion_matrix"]) for d in dirs)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set(xticks=range(5), yticks=range(5), xlabel="Predicted grade", ylabel="True grade",
               title=f"{model}: {SET_TITLES[s]}")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{model}.png", dpi=200)
    plt.close(fig)


def history_figure(model: str, dirs: list[Path], out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for d in dirs:
        h = pd.read_csv(d / "history.csv")
        a1.plot(h.epoch, h.train_loss, label=d.name)
        a2.plot(h.epoch, h.val_qwk, label=d.name)
    a1.set(xlabel="epoch", ylabel="training loss", title=f"{model}: training loss")
    a2.set(xlabel="epoch", ylabel="validation QWK", title=f"{model}: validation QWK")
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"history_{model}.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base", help="experiment name from dr/config.py")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    runs = Path(cfg["paths"]["out_dir"])
    out = Path(cfg["paths"]["results_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for s in SET_TITLES:
        roc_figure(runs, s, out)
    for model, dirs in model_runs(runs).items():
        confusion_figure(runs, model, dirs, out)
        history_figure(model, dirs, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
