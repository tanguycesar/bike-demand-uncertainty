"""Split conformal prediction: distribution-free prediction intervals.

Given any point (or quantile) regressor, conformal prediction turns its
outputs into intervals with a finite-sample coverage guarantee:

    P(y in interval) >= 1 - alpha

under the sole assumption of exchangeability between calibration and test
points. No Gaussian residuals, no asymptotics.

References:
- Angelopoulos & Bates (2023), "Conformal Prediction: A Gentle Introduction".
- Romano, Patterson & Candès (2019), "Conformalized Quantile Regression".
- Gibbs & Candès (2021), "Adaptive Conformal Inference Under Distribution
  Shift".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of calibration scores.

    The ceil((n + 1)(1 - alpha)) / n correction (instead of a plain quantile)
    is what makes the coverage guarantee hold for finite n.
    """
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        raise ValueError(
            f"Not enough calibration points (n={n}) for alpha={alpha}."
        )
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class Intervals:
    lower: np.ndarray
    upper: np.ndarray

    def clip_nonnegative(self) -> Intervals:
        """Counts cannot be negative; clipping can only improve coverage."""
        return Intervals(np.clip(self.lower, 0, None), self.upper)

    def coverage(self, y_true: np.ndarray) -> float:
        """Fraction of true values falling inside the interval."""
        return float(np.mean((y_true >= self.lower) & (y_true <= self.upper)))

    def mean_width(self) -> float:
        return float(np.mean(self.upper - self.lower))


def split_conformal(
    y_calib: np.ndarray,
    pred_calib: np.ndarray,
    pred_test: np.ndarray,
    alpha: float = 0.1,
) -> Intervals:
    """Constant-width intervals from absolute residuals on the calibration set.

    Simple and valid, but the width is the same everywhere: it cannot adapt
    to hours that are intrinsically harder to predict.
    """
    scores = np.abs(y_calib - pred_calib)
    q = conformal_quantile(scores, alpha)
    return Intervals(pred_test - q, pred_test + q)


def cqr_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """CQR nonconformity score: by how much y escapes the quantile interval.

    Negative when y falls inside [lo, hi], so conformalization can also
    shrink intervals if the quantile model is too conservative.
    """
    return np.maximum(lo - y, y - hi)


def conformalized_quantile_regression(
    y_calib: np.ndarray,
    lo_calib: np.ndarray,
    hi_calib: np.ndarray,
    lo_test: np.ndarray,
    hi_test: np.ndarray,
    alpha: float = 0.1,
) -> Intervals:
    """CQR (Romano et al., 2019): adaptive-width intervals.

    Starts from a pair of quantile regressors (e.g. 5% and 95%) and
    conformalizes them: the score measures by how much each calibration point
    escapes its interval, and the intervals are inflated (or shrunk, if the
    quantile model was too conservative) by the corrected quantile of those
    scores. Width now varies with the input.
    """
    scores = cqr_scores(y_calib, lo_calib, hi_calib)
    q = conformal_quantile(scores, alpha)
    return Intervals(lo_test - q, hi_test + q)


def adaptive_conformal(
    y_test: np.ndarray,
    lo_test: np.ndarray,
    hi_test: np.ndarray,
    calib_scores: np.ndarray,
    alpha: float = 0.1,
    gamma: float = 0.02,
) -> Intervals:
    """Adaptive Conformal Inference (Gibbs & Candès, 2021) on CQR scores.

    Static conformal methods assume calibration and test points are
    exchangeable — false for time series with seasonality or trend, which is
    why they undercover on this dataset. ACI processes the test period
    online: after each hour the true demand is revealed (as it would be in
    production), the miscoverage level alpha_t is nudged by a control-loop
    update

        alpha_{t+1} = alpha_t + gamma * (alpha - err_t)

    and the observed score joins the calibration pool. Too many misses make
    the intervals widen; too few make them shrink. Long-run coverage
    converges to 1 - alpha regardless of distribution shift.

    Labels are only ever used *after* the prediction for their own hour is
    made, so there is no leakage.
    """
    scores = list(calib_scores)
    alpha_t = alpha
    lower = np.empty(len(y_test))
    upper = np.empty(len(y_test))
    for t, (y, lo, hi) in enumerate(zip(y_test, lo_test, hi_test, strict=True)):
        n = len(scores)
        level = np.clip(np.ceil((n + 1) * (1 - alpha_t)) / n, 0.0, 1.0)
        q = float(np.quantile(scores, level, method="higher"))
        lower[t], upper[t] = lo - q, hi + q
        err = float(not lower[t] <= y <= upper[t])
        alpha_t += gamma * (alpha - err)
        scores.append(float(cqr_scores(np.array([y]), np.array([lo]), np.array([hi]))[0]))
    return Intervals(lower, upper)
