import numpy as np
import pytest

from credit import config, data, features


def test_engineer_output_has_no_nan_and_no_protected_columns(toy):
    X = data.clean(toy).drop(columns=config.TARGET)
    out = features.FeatureEngineer().fit_transform(X)
    assert not out.isna().any().any()
    for col in config.PROTECTED:
        assert col not in out.columns


def test_engineer_does_not_depend_on_protected_inputs(toy):
    X = data.clean(toy).drop(columns=config.TARGET)
    a = features.FeatureEngineer().transform(X)
    b = features.FeatureEngineer().transform(X.assign(SEX=1, AGE=30, MARRIAGE=1))
    assert a.equals(b)


def test_engineer_requires_all_columns(toy):
    X = data.clean(toy).drop(columns=config.TARGET).drop(columns=["BILL_AMT2"])
    with pytest.raises(KeyError):
        features.FeatureEngineer().transform(X)


def test_signed_log_keeps_sign_and_zero():
    out = features.signed_log(np.array([-100.0, 0.0, 100.0]))
    assert out[0] < 0 and out[1] == 0 and out[2] > 0 and out[0] == -out[2]


def test_known_values():
    import pandas as pd
    row = {"LIMIT_BAL": 100_000, "EDUCATION": 2, **{f"PAY_{i}": 0 for i in range(1, 7)},
           **{f"BILL_AMT{i}": 50_000 for i in range(1, 7)}, **{f"PAY_AMT{i}": 0 for i in range(1, 7)}}
    row.update({"PAY_1": 2, "PAY_2": 1})
    out = features.FeatureEngineer().transform(pd.DataFrame([row])).iloc[0]
    assert out["util_latest"] == pytest.approx(0.5)
    assert out["max_delay"] == 2 and out["n_months_late"] == 2 and out["delay_recent3"] == 3
    assert out["repay_ratio"] == 0 and out["zero_payments"] == 6


def test_preprocessor_fits_and_is_numeric(toy):
    X = data.clean(toy).drop(columns=config.TARGET)
    pre = features.build_preprocessor()
    Z = pre.fit_transform(features.FeatureEngineer().transform(X))
    assert Z.shape[0] == len(X) and np.isfinite(Z).all()
