"""Figures saved to reports/figures/ and embedded in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .conformal import Intervals

FIGURES_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

COLORS = {"line": "#4054d8", "band": "#8fa2ff", "actual": "#1a1a2e"}


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hourly_profile(df: pd.DataFrame) -> Path:
    """Mean demand by hour, split by working day vs weekend/holiday."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for working, label, color in [
        (1, "Working day", COLORS["line"]),
        (0, "Weekend / holiday", "#d84054"),
    ]:
        profile = df[df["workingday"] == working].groupby("hr")["cnt"].mean()
        ax.plot(profile.index, profile.values, marker="o", ms=4, label=label, color=color)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean rentals per hour")
    ax.set_title("Two commute peaks on working days, one afternoon plateau otherwise")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "hourly_profile.png")


def plot_test_window(
    y_test: pd.Series,
    pred_test: np.ndarray,
    intervals: Intervals,
    start: str,
    days: int = 7,
    name: str = "predictions_week.png",
    title: str = "Point forecast with 90% conformal interval (CQR)",
) -> Path:
    """One test week: actual demand, point forecast and conformal band."""
    window = y_test.loc[start:].iloc[: days * 24]
    idx = y_test.index.get_indexer(window.index)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(
        window.index,
        intervals.lower[idx],
        intervals.upper[idx],
        color=COLORS["band"],
        alpha=0.35,
        label="90% prediction interval",
    )
    ax.plot(window.index, pred_test[idx], color=COLORS["line"], lw=1.5, label="Prediction")
    ax.plot(window.index, window.values, color=COLORS["actual"], lw=1.0, alpha=0.8, label="Actual")
    ax.set_ylabel("Rentals per hour")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _save(fig, name)


def plot_interval_comparison(results: dict[str, dict[str, float]], alpha: float) -> Path:
    """Coverage and mean width for each interval method."""
    methods = list(results)
    coverages = [results[m]["coverage"] for m in methods]
    widths = [results[m]["mean_width"] for m in methods]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(methods, coverages, color=COLORS["line"], width=0.5)
    ax1.axhline(1 - alpha, color="#d84054", ls="--", label=f"Target {1 - alpha:.0%}")
    ax1.set_ylim(0.7, 1.0)
    ax1.set_title("Empirical coverage on test set")
    ax1.legend()
    ax2.bar(methods, widths, color="#8fa2ff", width=0.5)
    ax2.set_title("Mean interval width (rentals/hour)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    return _save(fig, "interval_comparison.png")


def plot_importance(importances: pd.Series) -> Path:
    """Permutation importance of the best model (drop in R2 when shuffled)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importances.index, importances.values, color=COLORS["line"])
    ax.set_xlabel("Mean drop in R2 when the feature is shuffled")
    ax.set_title("Permutation importance on the test set")
    ax.grid(alpha=0.3, axis="x")
    return _save(fig, "feature_importance.png")


def plot_width_by_hour(y_test: pd.Series, intervals: Intervals) -> Path:
    """CQR width per hour of day: uncertainty follows the demand peaks."""
    widths = pd.Series(intervals.upper - intervals.lower, index=y_test.index)
    by_hour = widths.groupby(widths.index.hour).mean()
    demand = y_test.groupby(y_test.index.hour).mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(by_hour.index, by_hour.values, color=COLORS["band"], label="Mean interval width")
    ax2 = ax.twinx()
    ax2.plot(demand.index, demand.values, color="#d84054", marker="o", ms=4, label="Mean demand")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Interval width (rentals/hour)")
    ax2.set_ylabel("Mean rentals per hour")
    ax.set_title("Adaptive intervals widen exactly where demand is volatile")
    ax.set_xticks(range(0, 24, 2))
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "width_by_hour.png")
