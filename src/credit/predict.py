"""Loading the saved model and scoring one applicant."""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from . import config, explain, scoring


class InputError(ValueError):
    """Raised when an applicant record is incomplete or out of range."""


RANGES = {"LIMIT_BAL": (1_000, 2_000_000), "EDUCATION": (1, 4)}
for _c in config.PAY_STATUS:
    RANGES[_c] = (-2, 8)


def validate_customer(record: dict) -> pd.DataFrame:
    """Return a one-row frame in model column order, or raise InputError with a clear message."""
    missing = [c for c in config.RAW_FEATURES if c not in record]
    if missing:
        raise InputError(f"Missing fields: {', '.join(missing)}")
    row = pd.DataFrame([{c: record[c] for c in config.RAW_FEATURES}])
    try:
        row = row.astype(float)
    except (TypeError, ValueError) as exc:
        raise InputError("All fields must be numeric") from exc
    if row.isna().any().any():
        raise InputError("Fields must not be empty")
    for col, (lo, hi) in RANGES.items():
        v = float(row[col].iloc[0])
        if not lo <= v <= hi:
            raise InputError(f"{col} must be between {lo} and {hi} (got {v:g})")
    for col in config.PAY_AMT:
        if float(row[col].iloc[0]) < 0:
            raise InputError(f"{col} cannot be negative")
    return row


@lru_cache(maxsize=1)
def load_artifacts():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `PYTHONPATH=src python -m credit.train` first.")
    model = joblib.load(config.MODEL_PATH)
    metadata = json.loads(config.METADATA_PATH.read_text())
    return model, metadata


def background_frame(metadata: dict) -> pd.DataFrame:
    return pd.DataFrame(metadata["background"])[config.RAW_FEATURES]


def score_customer(model, record: dict, background: pd.DataFrame | None = None) -> dict:
    """PD, score, action and (when a background is given) the main factors for one applicant."""
    row = validate_customer(record)
    p = float(model.predict_proba(row)[0, 1])
    result = {
        "pd": p, "score": int(scoring.pd_to_score([p])[0]), "action": str(scoring.decide([p])[0]),
        "population_default_rate": config.EXPECTED_DEFAULTS / config.EXPECTED_ROWS,
    }
    if background is not None:
        eff = explain.local_explanation(model, row, background)
        result["effects"] = eff
        result["reasons"] = explain.reason_codes(eff)
    return result
