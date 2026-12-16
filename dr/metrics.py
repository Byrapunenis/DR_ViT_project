"""The shared evaluation protocol (identical for every model in both projects).

Primary:   quadratic weighted kappa (QWK), kappa = 1 - sum(w*O) / sum(w*E), w_ij = (i-j)^2/(K-1)^2
Secondary: accuracy, per-class recall, confusion matrix, AUC for referable DR (grades 2-4 vs 0-1)
Robustness: generalisation gap = QWK(APTOS test) - QWK(IDRiD)
Uncertainty: mean +/- std over 3 seeds; bootstrap 95% CIs on IDRiD
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

K_DEFAULT = 5


def confusion(y_true, y_pred, k: int = K_DEFAULT) -> np.ndarray:
    flat = np.asarray(y_true, np.int64) * k + np.asarray(y_pred, np.int64)
    return np.bincount(flat, minlength=k * k).reshape(k, k)  # rows = true grade, columns = predicted


def qwk(y_true, y_pred, k: int = K_DEFAULT) -> float:
    o = confusion(y_true, y_pred, k).astype(float)
    n = o.sum()
    if n == 0:
        return float("nan")
    e = np.outer(o.sum(1), o.sum(0)) / n
    i, j = np.indices((k, k))
    w = (i - j) ** 2 / (k - 1) ** 2
    denom = (w * e).sum()
    if denom == 0:  # only one grade present in both truth and prediction
        return float("nan")
    return float(1.0 - (w * o).sum() / denom)


def per_class_recall(y_true, y_pred, k: int = K_DEFAULT) -> list[float]:
    o = confusion(y_true, y_pred, k)
    support = o.sum(1)
    return [float(o[c, c] / support[c]) if support[c] else float("nan") for c in range(k)]


def auc_referable(y_true, referable_score, min_grade: int = 2) -> float:
    y = (np.asarray(y_true) >= min_grade).astype(int)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, referable_score))


def roc_referable(y_true, referable_score, min_grade: int = 2):
    """ROC curve for referable DR: returns (fpr, tpr, thresholds), or None if one class only."""
    y = (np.asarray(y_true) >= min_grade).astype(int)
    if y.min() == y.max():
        return None
    return roc_curve(y, referable_score)


def compute_metrics(y_true, y_pred, referable_score, k: int = K_DEFAULT, min_grade: int = 2) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return {
        "n": int(len(y_true)),
        "qwk": qwk(y_true, y_pred, k),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class_recall": per_class_recall(y_true, y_pred, k),
        "auc_referable": auc_referable(y_true, referable_score, min_grade),
        "confusion_matrix": confusion(y_true, y_pred, k).tolist(),
    }


def bootstrap_ci(y_true, y_pred, referable_score, n_resamples: int = 2000, level: float = 0.95,
                 k: int = K_DEFAULT, min_grade: int = 2, seed: int = 0) -> dict:
    """Percentile bootstrap over images for QWK, accuracy and referable AUC."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    score = np.asarray(referable_score, float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = {"qwk": [], "accuracy": [], "auc_referable": []}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        stats["qwk"].append(qwk(y_true[idx], y_pred[idx], k))
        stats["accuracy"].append((y_true[idx] == y_pred[idx]).mean())
        stats["auc_referable"].append(auc_referable(y_true[idx], score[idx], min_grade))
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {m: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for m, v in stats.items()}
