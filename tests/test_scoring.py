import numpy as np
import pytest

from credit import config, monitoring, scoring


def test_score_is_monotonic_decreasing_in_pd():
    s = scoring.pd_to_score(np.linspace(0.01, 0.99, 50))
    assert (np.diff(s) <= 0).all()


def test_score_base_point():
    p = 1 / (1 + config.SCORE_BASE_ODDS)
    assert scoring.pd_to_score([p])[0] == config.SCORE_BASE


def test_pdo_doubles_odds():
    p1 = 1 / (1 + config.SCORE_BASE_ODDS)
    s2 = config.SCORE_BASE + config.SCORE_PDO
    p2 = float(scoring.score_to_pd([s2])[0])
    assert (1 - p2) / p2 == pytest.approx(2 * (1 - p1) / p1, rel=1e-6)


def test_score_stays_in_range():
    s = scoring.pd_to_score([0.0, 1.0, 1e-9])
    assert s.min() >= config.SCORE_MIN and s.max() <= config.SCORE_MAX


def test_decide_cutoffs():
    a = scoring.decide([0.01, config.APPROVE_BELOW, 0.3, config.DECLINE_FROM, 0.99])
    assert list(a) == ["approve", "review", "review", "decline", "decline"]


def test_policy_matches_cost_minimisation():
    for p in np.linspace(0.01, 0.99, 99):
        if min(abs(p - config.APPROVE_BELOW), abs(p - config.DECLINE_FROM)) < 1e-9:
            continue  # exact cut-offs are ties between two actions
        costs = {"approve": p * config.COST_DEFAULT, "review": config.COST_REVIEW, "decline": (1 - p) * config.COST_LOST_GOOD}
        assert scoring.decide([p])[0] == min(costs, key=costs.get)


def test_expected_cost_counts():
    y = [1, 0, 1, 0]
    a = ["approve", "decline", "review", "approve"]
    assert scoring.expected_cost(y, a) == config.COST_DEFAULT + config.COST_LOST_GOOD + config.COST_REVIEW


def test_policy_report_shares_sum_to_one():
    rng = np.random.default_rng(1)
    r = scoring.policy_report(rng.integers(0, 2, 200), rng.random(200))
    assert r["share"].sum() == pytest.approx(1.0) and r["customers"].sum() == 200


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert monitoring.psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert monitoring.psi(x, x + 1.0) > 0.25
