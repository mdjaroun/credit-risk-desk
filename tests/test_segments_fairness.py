import numpy as np
import pytest

from credit import config, data, fairness, segments


def test_default_by_feature_counts(toy):
    s = segments.add_bands(data.clean(toy))
    t = segments.default_by_feature(s, "Sex")
    assert t["customers"].sum() == len(toy)
    assert (t["default_rate"] == t["defaults"] / t["customers"]).all()


def test_unknown_feature_raises(toy):
    with pytest.raises(KeyError):
        segments.default_by_feature(toy, "nope")


def test_top_segments_min_size(toy):
    s = segments.add_bands(data.clean(toy))
    out = segments.top_segments(s, ("Delay", "LimitBand"), min_customers=20)
    assert (out["customers"] >= 20).all()


def test_exposure_share(toy):
    e = segments.exposure_summary(toy)
    assert 0 <= e["share_of_limit"] <= 1


def test_fairness_audit_columns_and_gaps(toy):
    s = segments.add_bands(data.clean(toy))
    s["pd"] = np.random.default_rng(0).random(len(s))
    t = fairness.audit(s, "Sex", min_group=10)
    assert {"group", "approve_rate", "decline_rate", "auc"} <= set(t.columns)
    assert (t[["approve_rate", "review_rate", "decline_rate"]].sum(axis=1).round(6) == 1).all()
    g = fairness.gaps(t)
    assert g["decline_rate"] >= 0


def test_audit_skips_small_groups(toy):
    s = segments.add_bands(data.clean(toy))
    s["pd"] = 0.5
    assert fairness.audit(s, "Sex", min_group=10_000).empty
