"""Tests for the conformal prediction module.

The key property to verify: on exchangeable data, empirical coverage on a
fresh test set must reach the 1 - alpha target (up to sampling noise).
"""

import numpy as np
import pytest

from bike_demand.conformal import (
    Intervals,
    adaptive_conformal,
    conformal_quantile,
    conformalized_quantile_regression,
    cqr_scores,
    split_conformal,
)

ALPHA = 0.1


@pytest.fixture
def noisy_regression():
    """Heteroscedastic data: noise grows with x, so widths should matter."""
    rng = np.random.default_rng(7)
    n = 4000
    x = rng.uniform(0, 10, n)
    y = 3 * x + rng.normal(0, 0.5 + 0.5 * x)
    pred = 3 * x  # an oracle point model, wrong only through the noise
    half = n // 2
    return (y[:half], pred[:half]), (y[half:], pred[half:])


def test_split_conformal_reaches_target_coverage(noisy_regression):
    (y_calib, pred_calib), (y_test, pred_test) = noisy_regression
    intervals = split_conformal(y_calib, pred_calib, pred_test, ALPHA)
    assert intervals.coverage(y_test) >= 1 - ALPHA - 0.02


def test_cqr_reaches_target_coverage_with_adaptive_width(noisy_regression):
    (y_calib, pred_calib), (y_test, pred_test) = noisy_regression
    # Crude quantile "models": symmetric offsets around the point prediction.
    intervals = conformalized_quantile_regression(
        y_calib, pred_calib - 1, pred_calib + 1, pred_test - 1, pred_test + 1, ALPHA
    )
    assert intervals.coverage(y_test) >= 1 - ALPHA - 0.02


def test_aci_restores_coverage_under_distribution_shift():
    """Static conformal fails when the test distribution drifts; ACI adapts."""
    rng = np.random.default_rng(3)
    n_calib, n_test = 1000, 3000
    y_calib = rng.normal(0, 1, n_calib)
    # Test distribution drifts upward: exchangeability is broken.
    y_test = rng.normal(0, 1, n_test) + np.linspace(0, 4, n_test)
    lo_c, hi_c = np.full(n_calib, -1.6), np.full(n_calib, 1.6)
    lo_t, hi_t = np.full(n_test, -1.6), np.full(n_test, 1.6)

    static = conformalized_quantile_regression(y_calib, lo_c, hi_c, lo_t, hi_t, ALPHA)
    adaptive = adaptive_conformal(
        y_test, lo_t, hi_t, cqr_scores(y_calib, lo_c, hi_c), ALPHA, gamma=0.02
    )
    assert static.coverage(y_test) < 0.85  # static undercovers under drift
    assert adaptive.coverage(y_test) >= 1 - ALPHA - 0.02


def test_conformal_quantile_uses_finite_sample_correction():
    scores = np.arange(1.0, 11.0)  # n = 10
    # ceil((10 + 1) * 0.9) / 10 = 0.999... -> must pick the 10th score, not the 9th.
    assert conformal_quantile(scores, alpha=0.1) == 10.0


def test_conformal_quantile_rejects_tiny_calibration_sets():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, 2.0]), alpha=0.1)


def test_intervals_metrics_and_clipping():
    intervals = Intervals(lower=np.array([-2.0, 1.0]), upper=np.array([2.0, 3.0]))
    clipped = intervals.clip_nonnegative()
    assert clipped.lower.min() == 0.0
    assert clipped.coverage(np.array([1.0, 10.0])) == 0.5
    assert clipped.mean_width() == pytest.approx((2.0 + 2.0) / 2)
