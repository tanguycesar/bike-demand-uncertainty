"""Loading utilities for the UCI Bike Sharing dataset.

Dataset: Fanaee-T & Gama (2013), hourly bike rental counts in Washington D.C.
(2011-2012) joined with weather and calendar information.
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# `casual` and `registered` sum exactly to the target `cnt`: keeping them
# would leak the answer into the features.
LEAKY_COLUMNS = ["casual", "registered"]


def download(raw_dir: Path = RAW_DIR) -> Path:
    """Download and extract the dataset if hour.csv is not already present."""
    csv_path = raw_dir / "hour.csv"
    if csv_path.exists():
        return csv_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extract("hour.csv", raw_dir)
    return csv_path


def load(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return the hourly dataset indexed by timestamp, sorted chronologically."""
    csv_path = download(raw_dir)
    df = pd.read_csv(csv_path, parse_dates=["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("timestamp").sort_index()
    return df.drop(columns=["instant", "dteday"] + LEAKY_COLUMNS)
