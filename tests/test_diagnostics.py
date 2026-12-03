"""Checks the final holdout stays isolated from exploratory diagnostics."""
import numpy as np
import pandas as pd
import pytest

from tarangatrace.models import train_and_evaluate, validation_diagnostics


def fixture():
    rows = []
    rng = np.random.default_rng(27)
    classes = ("DOWN", "FLAT", "UP")
    for day in pd.bdate_range("2025-01-02", periods=12):
        for minute, timestamp in enumerate(pd.date_range(
            f"{day.date()} 09:16", periods=25, freq="min", tz="Asia/Kolkata"
        )):
            rows.append({
                "symbol": "RELIANCE", "timestamp": timestamp, "session": str(day.date()),
                "close": 100.0, "ret_1": rng.normal(0, 0.001),
                "x": float(minute % 3) + rng.normal(0, 0.05),
                "y_1": classes[minute % 3] if minute < 24 else None,
                "target_time_1": timestamp + pd.Timedelta(minutes=1) if minute < 24 else pd.NaT,
            })
    return pd.DataFrame(rows)


def test_diagnostics_are_reproducible_and_final_holdout_isolated():
    data = fixture()
    original = validation_diagnostics(data, ["ret_1", "x"], 1, permutations=3)
    assert original["status"] == "computed"
    assert original["scope"] == "TRAIN_AND_VALIDATION_ONLY"
    assert original["permutations"] == 3
    assert len(original["negative_control"]["validation_log_loss_by_permutation"]) == 3
    assert "momentum" in original["ablations"]
    assert original["ablations"]["momentum"]["validation_rows"] == original["validation_rows"]
    assert set(original["final_test_dates_excluded"]).isdisjoint(
        original["train_dates"] + original["validation_dates"])
    altered = data.copy()
    mask = altered.session.isin(original["final_test_dates_excluded"])
    altered.loc[mask, "x"] = 10000
    altered.loc[mask, "y_1"] = "DOWN"
    assert validation_diagnostics(altered, ["ret_1", "x"], 1, permutations=3) == original
    selected = train_and_evaluate(data, ["ret_1", "x"], horizon=1, bootstrap_samples=0)
    after = train_and_evaluate(altered, ["ret_1", "x"], horizon=1, bootstrap_samples=0)
    assert selected.model.fingerprint == after.model.fingerprint


def test_diagnostics_reject_future_features_and_invalid_permutation_count():
    data = fixture()
    with pytest.raises(ValueError, match="Future or target"):
        validation_diagnostics(data, ["y_1"], 1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        validation_diagnostics(data, ["ret_1", "x"], 1, permutations=True)


def test_relative_volatility_experiment_uses_only_development_dates():
    data = fixture()
    data["volatility_10"] = data.ret_1.abs()
    features = ["ret_1", "volatility_10"]
    options = {"permutations": 0, "holdout_sessions": 2, "embargo_sessions": 0}
    original = validation_diagnostics(data, features, 1, **options)
    experiment = original["relative_volatility_experiment"]
    assert experiment["status"] == "computed"
    assert experiment["validation_rows"] == original["validation_rows"]
    assert experiment["training_rows"] == original["train_rows"] - 5 * 24
    data.loc[data.session.isin(original["final_test_dates_excluded"]), "volatility_10"] = 999
    assert validation_diagnostics(data, features, 1, **options) == original
