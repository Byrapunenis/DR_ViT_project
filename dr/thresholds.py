"""Convert a continuous severity score into grades 0-4 with four thresholds tuned to maximise
validation QWK. Thresholds are tuned on APTOS validation ONLY and never on IDRiD."""
from __future__ import annotations

import numpy as np

from .metrics import qwk

DEFAULT_THRESHOLDS = [0.5, 1.5, 2.5, 3.5]


def apply_thresholds(score, thresholds) -> np.ndarray:
    return np.digitize(np.asarray(score, float), np.asarray(thresholds, float))


def optimize_thresholds(score, y_true, init=DEFAULT_THRESHOLDS, step: float = 0.01,
                        max_passes: int = 20, k: int = 5) -> list[float]:
    """Coordinate ascent: each threshold is grid-searched between its neighbours until no change.
    Deterministic and keeps t0 < t1 < t2 < t3."""
    score, y_true = np.asarray(score, float), np.asarray(y_true, int)
    t = list(map(float, init))
    lo_bound, hi_bound = min(score.min(), t[0]) - 1.0, max(score.max(), t[-1]) + 1.0

    def objective(th):
        v = qwk(y_true, apply_thresholds(score, th), k)
        return -np.inf if np.isnan(v) else v

    best = objective(t)
    for _ in range(max_passes):
        changed = False
        for i in range(len(t)):
            lo = t[i - 1] + step if i > 0 else lo_bound
            hi = t[i + 1] - step if i < len(t) - 1 else hi_bound
            for c in np.arange(lo, hi + 1e-9, step):
                cand = t.copy()
                cand[i] = float(c)
                v = objective(cand)
                if v > best + 1e-12:
                    best, t, changed = v, cand, True
        if not changed:
            break
    return [round(x, 4) for x in t]
