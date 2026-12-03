import numpy as np
import pandas as pd
import pytest

from credit import config


@pytest.fixture()
def toy():
    """Small SYNTHETIC frame with the real schema, used only to unit-test code paths."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({config.ID_COLUMN: np.arange(n), "LIMIT_BAL": rng.choice([20_000, 50_000, 120_000, 300_000], n),
                       "SEX": rng.choice([1, 2], n), "EDUCATION": rng.choice([0, 1, 2, 3, 5], n),
                       "MARRIAGE": rng.choice([0, 1, 2, 3], n), "AGE": rng.integers(21, 70, n)})
    for c in config.PAY_STATUS:
        df[c] = rng.choice([-2, -1, 0, 1, 2], n, p=[.1, .2, .5, .1, .1])
    for c in config.BILL_AMT:
        df[c] = rng.integers(-500, 90_000, n)
    for c in config.PAY_AMT:
        df[c] = rng.integers(0, 20_000, n)
    logit = -1.5 + 1.0 * df["PAY_1"].clip(lower=0)
    df[config.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture()
def real_record():
    return {"LIMIT_BAL": 80_000, "EDUCATION": 2, "PAY_1": 2, "PAY_2": 2, "PAY_3": 1, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            **{f"BILL_AMT{i}": 50_000 for i in range(1, 7)}, **{f"PAY_AMT{i}": 1_000 for i in range(1, 7)}}
