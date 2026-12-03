"""Model interpretation: grouped permutation importance and per-customer explanations.

Engineered features are built from raw columns, so explanations are expressed on raw column
groups (for example "payment status of the last three months"), which is what an analyst reads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

GROUPS: dict[str, list[str]] = {
    "Repayment status, last month (PAY_1)": ["PAY_1"],
    "Repayment status, 2 months ago (PAY_2)": ["PAY_2"],
    "Repayment status, 3 months ago (PAY_3)": ["PAY_3"],
    "Repayment status, months 4 to 6": ["PAY_4", "PAY_5", "PAY_6"],
    "Credit limit": ["LIMIT_BAL"],
    "Education": ["EDUCATION"],
    "Statement amounts (6 months)": config.BILL_AMT,
    "Payments made (6 months)": config.PAY_AMT,
}


def background_sample(X: pd.DataFrame, n: int = 200, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    return X[config.RAW_FEATURES].sample(n=min(n, len(X)), random_state=seed).reset_index(drop=True)


def permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 5, max_rows: int = 6000,
                           seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Drop in ROC-AUC when a group of raw columns is shuffled together."""
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        idx = rng.choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], np.asarray(y)[idx]
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for name, cols in GROUPS.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": name, "auc_drop": float(np.mean(drops)), "std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def local_explanation(model, row: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Effect of each column group on this customer's PD versus the reference population.

    effect = PD(customer) - mean PD(customer with the group replaced by background values).
    Positive effects raise the probability of default.
    """
    row = row[config.RAW_FEATURES].reset_index(drop=True).iloc[[0]]
    p0 = float(model.predict_proba(row)[0, 1])
    rows = []
    for name, cols in GROUPS.items():
        rep = pd.concat([row] * len(background), ignore_index=True)
        rep[cols] = background[cols].to_numpy()
        effect = p0 - float(model.predict_proba(rep)[:, 1].mean())
        value = ", ".join(f"{row[c].iloc[0]:,.0f}" for c in cols) if len(cols) <= 3 else "see statement"
        rows.append({"feature": name, "value": value, "effect": effect})
    out = pd.DataFrame(rows)
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def reason_codes(effects: pd.DataFrame, top: int = 3) -> list[str]:
    """Main factors that push the PD up, in plain words (adverse-action style)."""
    up = effects[effects["effect"] > 0.005].head(top)
    return [f"{r.feature} (+{r.effect * 100:.1f} points of PD)" for r in up.itertuples()]
