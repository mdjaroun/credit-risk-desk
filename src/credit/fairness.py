"""Audit of outcomes by group. Protected attributes are never model inputs; they are used here only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config, scoring


def audit(frame: pd.DataFrame, group_col: str, pd_col: str = "pd", y_col: str = config.TARGET,
          min_group: int = 100) -> pd.DataFrame:
    """Per-group default rate, mean predicted PD, AUC and the shares approved / reviewed / declined."""
    rows = []
    for value, g in frame.groupby(group_col, observed=True):
        if len(g) < min_group:
            continue
        action = scoring.decide(g[pd_col])
        y = g[y_col].to_numpy()
        declined = action == "decline"
        rows.append({
            "group": str(value), "customers": len(g), "default_rate": float(y.mean()),
            "mean_pd": float(g[pd_col].mean()),
            "auc": float(roc_auc_score(y, g[pd_col])) if 0 < y.sum() < len(y) else float("nan"),
            "approve_rate": float((action == "approve").mean()),
            "review_rate": float((action == "review").mean()),
            "decline_rate": float(declined.mean()),
            "decline_of_defaulters": float(declined[y == 1].mean()) if (y == 1).any() else float("nan"),
            "decline_of_good": float(declined[y == 0].mean()) if (y == 0).any() else float("nan"),
        })
    return pd.DataFrame(rows)


def gaps(table: pd.DataFrame) -> dict[str, float]:
    """Largest difference between groups for the main audit quantities."""
    def spread(col):
        s = table[col].dropna()
        return float(s.max() - s.min()) if len(s) else float("nan")
    return {k: spread(k) for k in ["approve_rate", "decline_rate", "decline_of_defaulters", "decline_of_good", "auc"]}
