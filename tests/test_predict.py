import pytest

from credit import config, predict

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not trained")


def test_validate_rejects_missing_field(real_record):
    real_record.pop("PAY_3")
    with pytest.raises(predict.InputError):
        predict.validate_customer(real_record)


@pytest.mark.parametrize("field,value", [("LIMIT_BAL", 0), ("EDUCATION", 9), ("PAY_1", 20), ("PAY_AMT2", -5)])
def test_validate_rejects_out_of_range(real_record, field, value):
    real_record[field] = value
    with pytest.raises(predict.InputError):
        predict.validate_customer(real_record)


def test_validate_rejects_non_numeric(real_record):
    real_record["LIMIT_BAL"] = "abc"
    with pytest.raises(predict.InputError):
        predict.validate_customer(real_record)


def test_score_customer_output(real_record):
    model, meta = predict.load_artifacts()
    res = predict.score_customer(model, real_record, predict.background_frame(meta))
    assert 0 < res["pd"] < 1 and config.SCORE_MIN <= res["score"] <= config.SCORE_MAX
    assert res["action"] in config.ACTION_LABELS
    assert set(res["effects"]["feature"]) == set(__import__("credit.explain", fromlist=["x"]).GROUPS)


def test_risky_profile_scores_worse_than_safe_profile(real_record):
    model, _ = predict.load_artifacts()
    safe = {**real_record, **{f"PAY_{i}": 0 for i in range(1, 7)}, **{f"PAY_AMT{i}": 40_000 for i in range(1, 7)}}
    risky = {**real_record, **{f"PAY_{i}": 3 for i in range(1, 4)}}
    assert predict.score_customer(model, risky)["pd"] > predict.score_customer(model, safe)["pd"]


def test_protected_attributes_do_not_change_prediction(real_record):
    model, _ = predict.load_artifacts()
    a = predict.score_customer(model, real_record)["pd"]
    b = predict.score_customer(model, {**real_record, "SEX": 1, "AGE": 70, "MARRIAGE": 3})["pd"]
    assert a == b


def test_saved_metadata_matches_config():
    _, meta = predict.load_artifacts()
    assert meta["raw_features"] == config.RAW_FEATURES
    assert set(meta["protected_attributes_excluded"]) == set(config.PROTECTED)
    assert meta["approve_below"] == config.APPROVE_BELOW
