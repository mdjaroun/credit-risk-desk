"""Feature engineering and the preprocessing pipeline (fitted on training data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def signed_log(x: pd.Series | np.ndarray):
    """log1p on the magnitude, sign kept: tames heavy-tailed amounts, handles credit balances."""
    return np.sign(x) * np.log1p(np.abs(x))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer: raw columns in, model features out.

    Statement amounts are aligned with the payments that settle them: PAY_AMT{k} is paid against
    BILL_AMT{k+1}, the statement of the previous month.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in config.RAW_FEATURES if c not in X.columns]
        if missing:
            raise KeyError(f"Missing input columns: {missing}")
        d = X[config.RAW_FEATURES].copy()
        limit = d["LIMIT_BAL"].astype(float)
        bills = d[config.BILL_AMT].astype(float)
        pays = d[config.PAY_AMT].astype(float)
        status = d[config.PAY_STATUS]

        out = pd.DataFrame(index=d.index)
        out["limit_log"] = np.log(limit)
        out["EDUCATION"] = d["EDUCATION"].astype(int).astype(str)
        for c in config.PAY_STATUS:
            out[c] = status[c].astype(float)
        for c in config.BILL_AMT + config.PAY_AMT:
            out[c + "_slog"] = signed_log(d[c].astype(float))

        out["util_latest"] = (bills["BILL_AMT1"] / limit).clip(-1, 3)
        out["util_mean"] = (bills.mean(axis=1) / limit).clip(-1, 3)
        out["max_delay"] = status.max(axis=1)
        out["n_months_late"] = (status > 0).sum(axis=1)
        out["delay_recent3"] = status[["PAY_1", "PAY_2", "PAY_3"]].clip(lower=0).sum(axis=1)
        out["delay_trend"] = status["PAY_1"] - status["PAY_6"]
        paid = pays[["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5"]].sum(axis=1)
        due = bills[["BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]].clip(lower=0).sum(axis=1)
        out["repay_ratio"] = (paid / due.where(due > 0)).fillna(1.0).clip(0, 2)
        out["paid_to_limit"] = (pays.sum(axis=1) / limit).clip(0, 3)
        out["bill_growth"] = ((bills["BILL_AMT1"] - bills["BILL_AMT6"]) / limit).clip(-2, 2)
        out["zero_payments"] = (pays == 0).sum(axis=1)
        return out


def numeric_columns(fe_output: pd.DataFrame) -> list[str]:
    return [c for c in fe_output.columns if c != "EDUCATION"]


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features and one-hot encode EDUCATION. Column names come from FeatureEngineer."""
    probe = FeatureEngineer().transform(
        pd.DataFrame({c: [1.0] for c in config.RAW_FEATURES}).assign(EDUCATION=1)
    )
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_columns(probe)),
            ("cat", OneHotEncoder(handle_unknown="ignore", categories=[["1", "2", "3", "4"]]), ["EDUCATION"]),
        ],
        verbose_feature_names_out=False,
    )
