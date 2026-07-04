"""End-to-end pipeline: data -> models -> conformal intervals -> figures.

Run from the repository root:

    python -m bike_demand.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import conformal, data, plots
from .features import build_features, temporal_split

SEED = 42
ALPHA = 0.10  # target: 90% prediction intervals
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"


class HourlyMeanBaseline:
    """Predict the training mean demand for each (hour, working day) pair.

    Any model worth deploying must beat this two-line heuristic.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HourlyMeanBaseline:
        self.means_ = y.groupby([X["hr"], X["workingday"]]).mean()
        self.global_mean_ = y.mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([X["hr"], X["workingday"]])
        return self.means_.reindex(keys).fillna(self.global_mean_).to_numpy()


def point_models() -> dict[str, object]:
    return {
        "Baseline (hourly mean)": HourlyMeanBaseline(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, random_state=SEED
        ),
    }


def evaluate_point(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    df = data.load()
    train, calib, test = temporal_split(df)
    X_train, y_train = build_features(train)
    X_calib, y_calib = build_features(calib)
    X_test, y_test = build_features(test)
    print(f"Train: {len(train)} h | Calibration: {len(calib)} h | Test: {len(test)} h")

    # --- 1. Point forecasting: compare models on the held-out test period ---
    metrics: dict[str, dict[str, float]] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, model in point_models().items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, None)
        predictions[name] = pred
        metrics[name] = evaluate_point(y_test.to_numpy(), pred)
        print(f"{name:24s} " + "  ".join(f"{k}={v:.2f}" for k, v in metrics[name].items()))

    best_name = min(metrics, key=lambda m: metrics[m]["MAE"])
    best_model = point_models()[best_name]
    best_model.fit(X_train, y_train)
    print(f"Best point model: {best_name}")

    # --- 2. Uncertainty: conformal intervals calibrated on a disjoint block ---
    pred_calib = np.clip(best_model.predict(X_calib), 0, None)
    pred_test = predictions[best_name]
    naive = conformal.split_conformal(
        y_calib.to_numpy(), pred_calib, pred_test, ALPHA
    ).clip_nonnegative()

    quantile_models = {
        q: HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
            random_state=SEED,
        ).fit(X_train, y_train)
        for q in (ALPHA / 2, 1 - ALPHA / 2)
    }
    lo, hi = sorted(quantile_models)
    lo_calib, hi_calib = (quantile_models[q].predict(X_calib) for q in (lo, hi))
    lo_test, hi_test = (quantile_models[q].predict(X_test) for q in (lo, hi))
    cqr = conformal.conformalized_quantile_regression(
        y_calib.to_numpy(), lo_calib, hi_calib, lo_test, hi_test, ALPHA
    ).clip_nonnegative()

    # Static conformal undercovers here (seasonal shift between calibration
    # and test): ACI adapts the miscoverage level online to compensate.
    aci = conformal.adaptive_conformal(
        y_test.to_numpy(),
        lo_test,
        hi_test,
        conformal.cqr_scores(y_calib.to_numpy(), lo_calib, hi_calib),
        ALPHA,
    ).clip_nonnegative()

    interval_metrics = {}
    for name, intervals in [("Split conformal", naive), ("CQR", cqr), ("ACI-CQR", aci)]:
        interval_metrics[name] = {
            "coverage": intervals.coverage(y_test.to_numpy()),
            "mean_width": intervals.mean_width(),
        }
        print(
            f"{name:16s} coverage={interval_metrics[name]['coverage']:.3f} "
            f"(target {1 - ALPHA:.0%})  mean width={interval_metrics[name]['mean_width']:.1f}"
        )

    # --- 3. Interpretability: which features drive the predictions? ---
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=10, random_state=SEED, n_jobs=-1
    )
    importances = pd.Series(perm.importances_mean, index=X_test.columns)
    importances = importances.sort_values(ascending=True)

    # --- 4. Figures + metrics for the README ---
    plots.plot_hourly_profile(df)
    plots.plot_test_window(
        y_test,
        pred_test,
        aci,
        start="2012-10-08",
        title="Point forecast with 90% adaptive conformal interval (ACI-CQR)",
    )
    plots.plot_interval_comparison(interval_metrics, ALPHA)
    plots.plot_width_by_hour(y_test, aci)
    plots.plot_importance(importances)

    REPORTS_DIR.mkdir(exist_ok=True)
    payload = {
        "alpha": ALPHA,
        "split": {"train": len(train), "calibration": len(calib), "test": len(test)},
        "point_models": metrics,
        "best_model": best_name,
        "intervals": interval_metrics,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"Figures -> {plots.FIGURES_DIR}")
    print(f"Metrics -> {REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
