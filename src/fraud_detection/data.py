"""Read and validate the anonymized ULB credit-card dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, "Class"]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Return clean transaction rows and an audit of data-quality decisions.

    Full-row duplicates are removed *before* any train/validation/test split
    so identical transactions cannot straddle evaluation partitions.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and put it in data/raw/creditcard.csv."
        )
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.columns.duplicated().any():
        raise ValueError("Repeated column names in CSV")
    df = df.loc[:, REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df[REQUIRED_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains NaN or infinite values. Examine before training.")
    if not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only binary values 0 and 1.")
    if (df["Amount"] < 0).any():
        raise ValueError("Transaction amounts must be non-negative.")
    if (df["Time"] < 0).any():
        raise ValueError("Transaction elapsed time must be non-negative.")
    initial_rows = len(df)
    df = df.drop_duplicates().sort_values("Time", kind="mergesort").reset_index(drop=True)
    if len(df) < 30 or df["Class"].nunique() != 2:
        raise ValueError("Need at least 30 transactions and both target classes.")
    audit = {
        "raw_rows": int(initial_rows),
        "deduplicated_rows": int(len(df)),
        "exact_duplicates_removed": int(initial_rows - len(df)),
        "fraud_count": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
    }
    return df, audit


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Earliest 60% train, next 20% validate, final 20% test.

    Input must already be in Time order. Never use test outcomes for choosing
    a model, a threshold, or preprocessing parameters.
    """
    n = len(df)
    first = int(n * 0.60)
    second = int(n * 0.80)
    train = df.iloc[:first].copy()
    val = df.iloc[first:second].copy()
    test = df.iloc[second:].copy()
    for name, part in (("train", train), ("validation", val), ("test", test)):
        if part["Class"].nunique() != 2:
            raise ValueError(f"{name} split has only one class. Cannot evaluate it.")
    if not (train["Time"].max() <= val["Time"].min() <= test["Time"].min()):
        raise ValueError("Chronological split invariant failed")
    return train, val, test
