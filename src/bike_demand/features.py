"""Feature engineering and leakage-free temporal splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "cnt"

# Only exogenous features (calendar + weather): the model can forecast any
# future hour without needing past demand values.
BASE_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

CYCLICAL = {"hr": 24, "mnth": 12, "weekday": 7}


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode periodic columns on the unit circle so that hour 23 is close to hour 0.

    A raw integer encoding puts 23h and 0h at opposite ends of the scale even
    though demand behaves almost identically at those hours.
    """
    df = df.copy()
    for col, period in CYCLICAL.items():
        angle = 2 * np.pi * df[col] / period
        df[f"{col}_sin"] = np.sin(angle)
        df[f"{col}_cos"] = np.cos(angle)
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the feature matrix X and target y."""
    df = add_cyclical_features(df)
    feature_cols = BASE_FEATURES + [
        f"{col}_{fn}" for col in CYCLICAL for fn in ("sin", "cos")
    ]
    return df[feature_cols], df[TARGET]


def temporal_split(
    df: pd.DataFrame,
    train_end: str = "2012-06-30",
    calib_end: str = "2012-09-30",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically into train / calibration / test.

    A random split would let the model see hours from the same day it is
    evaluated on, inflating scores. The calibration block, disjoint from
    training, is reserved for conformal prediction. End dates are inclusive
    of their whole day.
    """
    train_cut = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    calib_cut = pd.Timestamp(calib_end) + pd.Timedelta(days=1)
    train = df[df.index < train_cut]
    calib = df[(df.index >= train_cut) & (df.index < calib_cut)]
    test = df[df.index >= calib_cut]
    return train, calib, test
