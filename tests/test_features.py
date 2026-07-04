"""Tests for feature engineering and the temporal split."""

import numpy as np
import pandas as pd
import pytest

from bike_demand.features import (
    BASE_FEATURES,
    add_cyclical_features,
    build_features,
    temporal_split,
)


@pytest.fixture
def hourly_df() -> pd.DataFrame:
    """Two years of synthetic hourly data with the raw dataset's columns."""
    index = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(index=index)
    df["hr"] = index.hour
    df["mnth"] = index.month
    df["weekday"] = index.dayofweek
    df["yr"] = (index.year == 2012).astype(int)
    for col in ["season", "holiday", "workingday", "weathersit"]:
        df[col] = rng.integers(0, 2, len(index))
    for col in ["temp", "atemp", "hum", "windspeed"]:
        df[col] = rng.random(len(index))
    df["cnt"] = rng.integers(0, 500, len(index))
    return df


def test_cyclical_encoding_wraps_around(hourly_df):
    encoded = add_cyclical_features(hourly_df)
    hour_23 = encoded.loc[encoded["hr"] == 23, ["hr_sin", "hr_cos"]].iloc[0]
    hour_0 = encoded.loc[encoded["hr"] == 0, ["hr_sin", "hr_cos"]].iloc[0]
    # 23h and 0h must be neighbours on the circle, not opposite extremes.
    distance = np.hypot(hour_23["hr_sin"] - hour_0["hr_sin"], hour_23["hr_cos"] - hour_0["hr_cos"])
    assert distance < 0.3


def test_cyclical_features_stay_on_unit_circle(hourly_df):
    encoded = add_cyclical_features(hourly_df)
    for col in ["hr", "mnth", "weekday"]:
        radius = encoded[f"{col}_sin"] ** 2 + encoded[f"{col}_cos"] ** 2
        assert np.allclose(radius, 1.0)


def test_build_features_excludes_target_and_leaky_columns(hourly_df):
    X, y = build_features(hourly_df)
    assert "cnt" not in X.columns
    assert "casual" not in X.columns and "registered" not in X.columns
    assert len(X) == len(y) == len(hourly_df)
    assert set(BASE_FEATURES).issubset(X.columns)


def test_temporal_split_is_chronological_and_disjoint(hourly_df):
    train, calib, test = temporal_split(hourly_df)
    assert train.index.max() < calib.index.min()
    assert calib.index.max() < test.index.min()
    assert len(train) + len(calib) + len(test) == len(hourly_df)
