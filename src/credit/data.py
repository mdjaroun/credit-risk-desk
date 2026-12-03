"""Loading, validating and cleaning the credit card default dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


class DataValidationError(ValueError):
    """Raised when the dataset does not look like the expected one."""


RENAMES = {"PAY_0": "PAY_1", "default payment next month": config.TARGET}
EXPECTED_COLUMNS = (
    [config.ID_COLUMN, "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + config.PAY_STATUS + config.BILL_AMT + config.PAY_AMT + [config.TARGET]
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path: Path = config.DATA_RAW, verify_checksum: bool = True) -> pd.DataFrame:
    """Read the CSV and rename the two awkward columns (PAY_0 -> PAY_1, target -> default)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` (or scripts/prepare_data.py)."
        )
    if verify_checksum and sha256_of(path) != config.DATASET_CSV_SHA256:
        raise DataValidationError(f"Checksum mismatch for {path}: the file was modified.")
    return pd.read_csv(path).rename(columns=RENAMES)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the schema and fix the undocumented category codes.

    Decisions (all recorded in reports/eda_summary.json):
    * EDUCATION 0, 5, 6 are undocumented codes -> merged into 4 ("Other").
    * MARRIAGE 0 is undocumented -> merged into 3 ("Other").
    * Negative statement amounts are kept: they are credit balances.
    * Rows that repeat every value except ID are different customers and are kept.
    """
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    out = df[EXPECTED_COLUMNS].copy()
    if out[config.ID_COLUMN].duplicated().any():
        raise DataValidationError("Duplicated customer IDs")
    if out.isna().any().any():
        raise DataValidationError("Unexpected missing values")
    if not set(out[config.TARGET].unique()) <= {0, 1}:
        raise DataValidationError("Target must be 0/1")
    if (out["LIMIT_BAL"] <= 0).any():
        raise DataValidationError("LIMIT_BAL must be positive")
    out["EDUCATION"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3]), 4)
    out["MARRIAGE"] = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2]), 3)
    return out.reset_index(drop=True)


def load_clean(path: Path = config.DATA_RAW) -> pd.DataFrame:
    return clean(load_raw(path))


def split(df: pd.DataFrame):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test (audit columns kept in X)."""
    y = df[config.TARGET]
    X = df.drop(columns=[config.TARGET])
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
