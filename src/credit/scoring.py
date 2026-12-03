"""Score scale and decision policy built on a calibrated probability of default (PD)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def pd_to_score(pd_values) -> np.ndarray:
    """Points-to-double-odds scaling. score = base + pdo/ln2 * (ln(odds) - ln(base_odds))."""
    p = np.clip(np.asarray(pd_values, dtype=float), 1e-6, 1 - 1e-6)
    factor = config.SCORE_PDO / np.log(2)
    score = config.SCORE_BASE + factor * (np.log((1 - p) / p) - np.log(config.SCORE_BASE_ODDS))
    return np.clip(np.rint(score), config.SCORE_MIN, config.SCORE_MAX).astype(int)


def score_to_pd(score) -> np.ndarray:
    factor = config.SCORE_PDO / np.log(2)
    log_odds = (np.asarray(score, dtype=float) - config.SCORE_BASE) / factor + np.log(config.SCORE_BASE_ODDS)
    return 1.0 / (1.0 + np.exp(log_odds))


def decide(pd_values, approve_below: float = config.APPROVE_BELOW, decline_from: float = config.DECLINE_FROM) -> np.ndarray:
    """Three-way policy: approve (low PD), manual review (middle), decline (high PD)."""
    p = np.asarray(pd_values, dtype=float)
    return np.where(p < approve_below, "approve", np.where(p >= decline_from, "decline", "review"))


def policy_thresholds_in_score() -> dict[str, int]:
    """Score equivalents of the two PD cut-offs."""
    return {
        "approve_from_score": int(pd_to_score([config.APPROVE_BELOW])[0]),
        "decline_below_score": int(pd_to_score([config.DECLINE_FROM])[0]),
    }


def expected_cost(y_true, actions) -> float:
    """Total cost in margin units: defaults of approved + lost good customers + reviews."""
    y = np.asarray(y_true)
    a = np.asarray(actions)
    return float(
        config.COST_DEFAULT * ((a == "approve") & (y == 1)).sum()
        + config.COST_LOST_GOOD * ((a == "decline") & (y == 0)).sum()
        + config.COST_REVIEW * (a == "review").sum()
    )


def policy_report(y_true, pd_values) -> pd.DataFrame:
    """Customers, observed default rate and share per action."""
    y = np.asarray(y_true)
    a = decide(pd_values)
    rows = []
    for action in ["approve", "review", "decline"]:
        m = a == action
        rows.append({
            "action": action, "customers": int(m.sum()), "share": float(m.mean()),
            "defaults": int(y[m].sum()), "default_rate": float(y[m].mean()) if m.any() else float("nan"),
        })
    return pd.DataFrame(rows)


def cost_comparison(y_true, pd_values) -> dict[str, float]:
    """Expected cost of the model policy against two naive policies (same illustrative costs)."""
    y = np.asarray(y_true)
    n = len(y)
    return {
        "model_policy": expected_cost(y, decide(pd_values)),
        "approve_everyone": expected_cost(y, np.array(["approve"] * n)),
        "review_everyone": expected_cost(y, np.array(["review"] * n)),
        "decline_everyone": expected_cost(y, np.array(["decline"] * n)),
    }
