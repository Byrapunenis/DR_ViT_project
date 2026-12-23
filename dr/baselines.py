"""Classical baselines: frozen ImageNet ResNet-50 features -> StandardScaler -> PCA(128) ->
multinomial logistic regression / linear SVM / k-nearest neighbours.
Hyper-parameters are chosen by APTOS validation QWK; evaluation uses the shared protocol.

    python -m dr.baselines --config baselines
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from .config import load_config
from .data import load_split_frames, make_dataset, make_loader
from .engine import device
from .evaluate import EVAL_SETS, evaluate_predictions
from .metrics import qwk
from .models import norm_stats
from .utils import save_json, seed_everything


@torch.no_grad()
def extract_features(model, loader, dev) -> np.ndarray:
    feats, idxs = [], []
    for x, _, idx in loader:
        feats.append(model(x.to(dev)).float().cpu())
        idxs.append(idx)
    return torch.cat(feats)[torch.cat(idxs).argsort()].numpy()


def candidates(bcfg: dict, seed: int):
    for c in bcfg["logreg_C"]:
        yield "logreg", {"C": c}, LogisticRegression(C=c, max_iter=5000)
    for c in bcfg["svm_C"]:
        # Linear SVM via liblinear (LinearSVC): same model family as SVC(kernel="linear") but solves in
        # seconds; libsvm took 30+ min without converging at C=0.1 on these overlapping classes.
        # Probabilities (for the referable AUC) by Platt scaling with 5-fold CV, as SVC(probability=True) does.
        svm = LinearSVC(C=c, max_iter=20000, random_state=seed)
        yield "linear_svm", {"C": c}, CalibratedClassifierCV(svm, method="sigmoid", cv=5)
    for k in bcfg["knn_k"]:
        yield "knn", {"k": k}, KNeighborsClassifier(n_neighbors=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baselines")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed = cfg["split"]["seed"]
    seed_everything(seed)
    dev = device()
    out = Path(cfg["paths"]["out_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    backbone = timm.create_model(cfg["model"]["arch"], pretrained=cfg["model"].get("pretrained", True), num_classes=0).to(dev).eval()  # 2048-d
    mean, std = norm_stats(backbone)
    frames = load_split_frames(cfg)
    feats = {}
    for name in ["aptos_train"] + EVAL_SETS:
        cache = out / f"features_{name}.npy"
        if cache.exists():
            feats[name] = np.load(cache)
        else:
            loader = make_loader(make_dataset(cfg, name, frames[name], mean, std, False), cfg, False)
            feats[name] = extract_features(backbone, loader, dev)
            np.save(cache, feats[name])
    labels = {k: frames[k].grade.values.astype(int) for k in feats}

    bcfg = cfg["baselines"]
    best = {}
    rows = []
    for family, params, clf in candidates(bcfg, seed):
        pipe = make_pipeline(StandardScaler(), PCA(n_components=bcfg["pca_dim"], random_state=seed), clf)
        print(f"[{time.strftime('%H:%M:%S')}] fitting {family} {params} ...", flush=True)
        t0 = time.time()
        pipe.fit(feats["aptos_train"], labels["aptos_train"])
        v = qwk(labels["aptos_val"], pipe.predict(feats["aptos_val"]))
        rows.append({"family": family, **params, "val_qwk": v, "fit_seconds": time.time() - t0})
        print(f"\n[{time.strftime('%H:%M:%S')}] {family} {params}: val QWK {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if family not in best or v > best[family][0]:
            best[family] = (v, params, pipe)
    pd.DataFrame(rows).to_csv(out / "hparam_search.csv", index=False)

    min_grade = cfg["eval"]["referable_min_grade"]
    for family, (v, params, pipe) in best.items():
        preds = {}
        for name in EVAL_SETS:
            proba = pipe.predict_proba(feats[name])
            proba_full = np.zeros((len(proba), 5))
            proba_full[:, pipe.classes_] = proba
            yhat = pipe.predict(feats[name])
            preds[name] = (labels[name], yhat, proba_full[:, min_grade:].sum(1))
            pd.DataFrame({"image_id": frames[name].image_id, "grade": labels[name], "pred": yhat,
                          "referable_score": preds[name][2]}).to_csv(out / f"{family}_preds_{name}.csv", index=False)
        res = evaluate_predictions(cfg, frames, preds, seed=seed, roc_dir=out, roc_prefix=f"{family}_")
        res.update({"model": f"baseline_{family}", "seed": None, "hparams": params, "val_qwk_select": v})
        save_json(res, out / f"{family}_metrics.json")
        print(f"{family}: APTOS test QWK {res['aptos_test']['qwk']:.4f} | IDRiD QWK {res['idrid_all']['qwk']:.4f}")


if __name__ == "__main__":
    main()
