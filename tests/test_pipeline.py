import json
import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import load_dataset, chronological_split
from fraud_detection.features import make_features, MODEL_COLUMNS
from fraud_detection.experiment import best_f1_threshold, run_experiment, score_model


def test_loader_removes_exact_duplicates_and_sorts(tmp_path, tiny_dataset):
    duplicate = pd.concat([tiny_dataset.iloc[::-1], tiny_dataset.iloc[[5]]], ignore_index=True)
    csv = tmp_path / "creditcard.csv"
    duplicate.to_csv(csv, index=False)
    cleaned, audit = load_dataset(csv)
    assert len(cleaned) == len(tiny_dataset)
    assert audit["exact_duplicates_removed"] == 1
    assert cleaned["Time"].is_monotonic_increasing


def test_missing_columns_are_rejected(tmp_path, tiny_dataset):
    csv = tmp_path / "invalid.csv"
    tiny_dataset.drop(columns=["V7"]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(csv)


def test_nan_and_infinity_rejected(tmp_path, tiny_dataset):
    for value in [float("nan"), float("inf")]:
        df = tiny_dataset.copy()
        df.loc[2, "V3"] = value
        csv = tmp_path / "bad.csv"
        df.to_csv(csv, index=False)
        with pytest.raises(ValueError, match="NaN or infinite"):
            load_dataset(csv)


def test_splits_and_feature_engineering(tiny_dataset):
    train, val, test = chronological_split(tiny_dataset)
    assert [len(train), len(val), len(test)] == [270, 90, 90]
    assert train["Time"].max() <= val["Time"].min() <= test["Time"].min()
    features = make_features(train)
    assert list(features.columns) == MODEL_COLUMNS
    assert np.isfinite(features.to_numpy()).all()


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold, f1 = best_f1_threshold(y, scores)
    stats = score_model(y, scores, threshold)
    assert f1 == pytest.approx(1.0)
    assert stats["tp"] == 2 and stats["fp"] == 0
    assert stats["average_precision_pr_auc"] == pytest.approx(1.0)


def test_end_to_end_smoke_on_synthetic_fixture(tmp_path, tiny_dataset):
    data = tmp_path / "synthetic_only_for_tests.csv"
    tiny_dataset.to_csv(data, index=False)
    out = tmp_path / "artifacts"
    result = run_experiment(data, out)
    assert result["chosen_model"] in {"logistic_regression", "random_forest"}
    assert result["split_sizes"]["test"] == 90
    for name in ["metrics.json", "class_balance.png", "validation_pr_curves.png",
                 "test_confusion_matrix.png", "test_predictions.csv", "selected_model.joblib"]:
        assert (out / name).exists(), name
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["test_metrics"]["tp"] + metrics["test_metrics"]["fn"] == 7
