"""Checks on the shared protocol that need no GPU or dataset:  python -m pytest -q"""
import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from dr.metrics import auc_referable, bootstrap_ci, compute_metrics, qwk
from dr.splits import group_near_duplicates, stratified_group_split
from dr.thresholds import DEFAULT_THRESHOLDS, apply_thresholds, optimize_thresholds


def test_qwk_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, p = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
        assert qwk(y, p) == pytest.approx(cohen_kappa_score(y, p, weights="quadratic"), abs=1e-10)


def test_qwk_perfect_and_degenerate():
    y = np.array([0, 1, 2, 3, 4])
    assert qwk(y, y) == pytest.approx(1.0)
    assert np.isnan(qwk(np.zeros(5, int), np.zeros(5, int)))


def test_ordinal_penalty():
    y = np.array([0] * 50 + [1] * 50)
    off_by_one = y.copy(); off_by_one[0] = 1
    off_by_four = y.copy(); off_by_four[0] = 4
    assert qwk(y, off_by_one) > qwk(y, off_by_four)


def test_thresholds_monotone_and_improve():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 500)
    score = 0.7 * y + 0.4 + rng.normal(0, 0.4, 500)  # miscalibrated score
    t = optimize_thresholds(score, y)
    assert all(a < b for a, b in zip(t, t[1:]))
    assert qwk(y, apply_thresholds(score, t)) >= qwk(y, apply_thresholds(score, DEFAULT_THRESHOLDS))


def test_apply_thresholds_edges():
    assert list(apply_thresholds([-1, 0.5, 1.49, 3.5, 9], DEFAULT_THRESHOLDS)) == [0, 1, 1, 4, 4]


def test_referable_auc_and_metrics():
    y = np.array([0, 1, 2, 3, 4])
    assert auc_referable(y, y.astype(float)) == 1.0
    m = compute_metrics(y, y, y.astype(float))
    assert m["accuracy"] == 1.0 and m["per_class_recall"] == [1.0] * 5
    ci = bootstrap_ci(np.repeat(y, 20), np.repeat(y, 20), np.repeat(y, 20).astype(float), n_resamples=50)
    assert ci["qwk"] == [1.0, 1.0]


def test_duplicate_groups_never_cross_split():
    rng = np.random.default_rng(2)
    base = rng.integers(0, 2**63, 400, dtype=np.int64).astype(np.uint64)
    hashes = np.concatenate([base, base[:60] ^ np.uint64(1)])  # 60 near-copies (1 bit apart)
    groups = group_near_duplicates(hashes, max_dist=4)
    assert len(np.unique(groups)) == 400
    labels = rng.integers(0, 5, len(hashes))
    labels[400:] = labels[:60]
    split = stratified_group_split(labels, groups, [0.7, 0.15, 0.15], seed=0)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1
    frac = {s: np.mean(split == s) for s in ("train", "val", "test")}
    assert abs(frac["train"] - 0.70) < 0.05 and abs(frac["test"] - 0.15) < 0.05
