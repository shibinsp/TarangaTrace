import numpy as np
import pandas as pd
import pytest

from tarangatrace.features import FEATURE_COLUMNS, add_targets, build_features
from tarangatrace.ingestion import generate_bars
from tarangatrace.models import train_and_evaluate
from tarangatrace.validation import validate_bars


@pytest.mark.parametrize("future,expected", [(199.9, "FLAT"), (200.1, "FLAT"),
                                             (199.899999, "DOWN"), (200.100001, "UP")])
def test_inclusive_five_bp_boundary(future, expected):
    frame = pd.DataFrame({"symbol": "TEST", "session": "2025-01-02",
                          "timestamp": pd.date_range("2025-01-02 09:16", periods=2, freq="min"),
                          "close": [200.0, future]})
    assert add_targets(frame, (1,)).y_1.iloc[0] == expected


def test_bar_pipeline_detects_planted_next_minute_signal():
    raw = generate_bars(15, ("FIXTURE",), seed=81)
    # Today's volume determines the next minute's move in this artificial market.
    rng = np.random.default_rng(81)
    state = rng.choice([-1, 0, 1], len(raw))
    raw["volume"] = 5000 + 4000 * state
    step = np.r_[0, state[:-1]] * .001
    raw["close"] = 100 * np.exp(step.cumsum())
    raw["open"] = raw.close / np.exp(step)
    raw["high"] = raw[["open", "close"]].max(axis=1) * 1.0001
    raw["low"] = raw[["open", "close"]].min(axis=1) * .9999
    data = add_targets(build_features(validate_bars(raw).frame))
    experiment = train_and_evaluate(data, FEATURE_COLUMNS, 1, data_mode="SYNTHETIC")
    metrics = experiment.report["selected_test"]
    assert metrics["log_loss"] < experiment.report["test"]["frequency"]["log_loss"]
    assert metrics["accuracy"] > .85
    assert {"UP", "DOWN"} <= set(experiment.predictions.direction)


def test_persistence_and_regimes_agree_at_flat_boundary():
    from tarangatrace.models.engine import FittedModel
    from tarangatrace.models.regimes import evaluate_regimes

    prices = np.array([199.9, 200.1, 199.899999, 200.100001])
    changes = prices / 200 - 1
    expected = ["FLAT", "FLAT", "DOWN", "UP"]
    model = FittedModel(("ret_1",), 1, 42, .55, 5, np.ones(3)/3, None, "persistence", "fixture")
    p = model.probabilities(pd.DataFrame({"ret_1": changes}))
    assert np.array(["DOWN", "FLAT", "UP"])[p.argmax(axis=1)].tolist() == expected
    frame = pd.DataFrame({"symbol": "TEST", "timestamp": range(4), "session": "fixture",
                          "ret_5": changes, "volatility_10": .001, "feature_ready": True})
    predictions = frame[["symbol", "timestamp", "session"]].assign(actual_direction=expected)
    predictions[["p_down", "p_flat", "p_up"]] = p
    groups = evaluate_regimes(frame, frame, predictions, .55)["groups"]
    assert [groups[k]["observations"] for k in ("falling", "sideways", "rising")] == [1, 2, 1]
