"""Bootstrap utilities for propagation analysis."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def bootstrap_mean_ci(
    x: np.ndarray, *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) where (lo, hi) is the (1-alpha) percentile CI of the mean."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(x.mean()), lo, hi


def paired_bootstrap_delta_ci(
    x: np.ndarray, y: np.ndarray, *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (delta, lo, hi) for delta = mean(x - y), paired by position."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError(f"Paired bootstrap requires same length: {len(x)} vs {len(y)}")
    diff = x - y
    return bootstrap_mean_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
