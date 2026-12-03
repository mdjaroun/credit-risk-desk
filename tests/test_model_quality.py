"""Regression guards on the committed model (real test split, deterministic)."""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit import config, data, predict, scoring

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not trained")


@pytest.fixture(scope="module")
def evaluation():
    model, _ = predict.load_artifacts()
    _, X_test, _, y_test = data.split(data.load_clean())
    return y_test.to_numpy(), model.predict_proba(X_test)[:, 1], X_test


def test_auc_is_in_expected_range(evaluation):
    y, p, _ = evaluation
    assert roc_auc_score(y, p) > 0.76


def test_calibration_mean_matches_default_rate(evaluation):
    y, p, _ = evaluation
    assert abs(p.mean() - y.mean()) < 0.01


def test_policy_actions_are_ordered_by_observed_default_rate(evaluation):
    y, p, _ = evaluation
    r = scoring.policy_report(y, p).set_index("action")["default_rate"]
    assert r["approve"] < r["review"] < r["decline"]


def test_test_predictions_file_is_consistent(evaluation):
    y, p, X = evaluation
    saved = pd.read_csv(config.REPORTS_DIR / "test_predictions.csv")
    assert len(saved) == len(y)
    assert (saved[config.ID_COLUMN].to_numpy() == X[config.ID_COLUMN].to_numpy()).all()
    assert abs(saved["pd"].to_numpy() - p).max() < 1e-9
