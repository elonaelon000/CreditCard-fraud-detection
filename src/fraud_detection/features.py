"""Leakage-safe, interpretable numeric features from anonymized transactions."""
import numpy as np
import pandas as pd

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
MODEL_COLUMNS = [*PCA_COLUMNS, "log_amount", "time_sin", "time_cos"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform features without fitting statistics on held-out rows.

    'Time' is elapsed seconds, not wall-clock time: cyclical position is a
    proxy, and its real-world meaning is limited by the dataset's two days.
    """
    seconds_in_day = 24 * 60 * 60
    phase = 2 * np.pi * (df["Time"].to_numpy() % seconds_in_day) / seconds_in_day
    features = df[PCA_COLUMNS].copy()
    features["log_amount"] = np.log1p(df["Amount"].to_numpy())
    features["time_sin"] = np.sin(phase)
    features["time_cos"] = np.cos(phase)
    return features.loc[:, MODEL_COLUMNS]
