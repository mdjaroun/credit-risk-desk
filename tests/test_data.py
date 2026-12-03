import pytest

from credit import config, data


def test_clean_recodes_undocumented_codes(toy):
    out = data.clean(toy)
    assert set(out["EDUCATION"]) <= {1, 2, 3, 4}
    assert set(out["MARRIAGE"]) <= {1, 2, 3}


def test_clean_rejects_missing_column(toy):
    with pytest.raises(data.DataValidationError):
        data.clean(toy.drop(columns=["PAY_AMT3"]))


def test_clean_rejects_duplicate_ids(toy):
    toy.loc[1, config.ID_COLUMN] = toy.loc[0, config.ID_COLUMN]
    with pytest.raises(data.DataValidationError):
        data.clean(toy)


def test_clean_rejects_missing_values(toy):
    toy.loc[3, "AGE"] = None
    with pytest.raises(data.DataValidationError):
        data.clean(toy)


def test_clean_rejects_bad_target(toy):
    toy.loc[0, config.TARGET] = 2
    with pytest.raises(data.DataValidationError):
        data.clean(toy)


def test_split_is_stratified_and_reproducible(toy):
    a = data.split(data.clean(toy))
    b = data.split(data.clean(toy))
    assert abs(a[2].mean() - a[3].mean()) < 0.02
    assert list(a[0][config.ID_COLUMN]) == list(b[0][config.ID_COLUMN])
    assert len(a[0]) + len(a[1]) == len(toy)


def test_real_dataset_matches_published_figures():
    df = data.load_clean()
    assert len(df) == config.EXPECTED_ROWS
    assert int(df[config.TARGET].sum()) == config.EXPECTED_DEFAULTS


def test_checksum_failure_is_reported(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(data.DataValidationError):
        data.load_raw(bad)


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "nope.csv")
