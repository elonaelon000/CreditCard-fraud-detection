"""Synthetic fixtures test code behavior; NEVER represent ULB experiment results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def tiny_dataset():
    rng = np.random.default_rng(2026)
    n = 450
    fraud = (np.arange(n) % 13 == 0).astype(int)
    result = pd.DataFrame({"Time": np.arange(n) * 300.0, "Amount": rng.uniform(0, 120, n)})
    for i in range(1, 29):
        result[f"V{i}"] = rng.normal(size=n) + ((fraud * 2.2) if i == 1 else 0)
    result["Class"] = fraud
    return result
