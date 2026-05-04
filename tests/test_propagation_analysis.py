import numpy as np

from src.countermem.bootstrap_utils import bootstrap_mean_ci, paired_bootstrap_delta_ci


def test_bootstrap_mean_ci_recovers_known_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.1, size=200)
    mean, lo, hi = bootstrap_mean_ci(x, n_boot=1000, alpha=0.05, seed=1)
    assert abs(mean - 0.5) < 0.05
    assert lo < mean < hi
    assert hi - lo < 0.05  # tight CI for n=200


def test_paired_bootstrap_delta_recovers_known_difference():
    rng = np.random.default_rng(0)
    x = rng.normal(0.6, 0.1, size=100)
    y = rng.normal(0.4, 0.1, size=100)
    delta, lo, hi = paired_bootstrap_delta_ci(x, y, n_boot=1000, alpha=0.05, seed=1)
    assert abs(delta - 0.2) < 0.05
    assert lo > 0  # CI strictly above zero


def test_bootstrap_mean_ci_empty_returns_nan():
    mean, lo, hi = bootstrap_mean_ci(np.array([]), n_boot=10, seed=0)
    assert np.isnan(mean)
    assert np.isnan(lo)
    assert np.isnan(hi)


def test_paired_bootstrap_raises_on_length_mismatch():
    import pytest
    with pytest.raises(ValueError):
        paired_bootstrap_delta_ci(np.array([1.0, 2.0]), np.array([1.0]))
