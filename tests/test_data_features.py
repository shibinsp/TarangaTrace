"""Independent checks for data contracts, causal features and training-only patterns."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from tarangatrace.config import EngineConfig
from tarangatrace.decoder.behavior import decode_behavior
from tarangatrace.features.bars import FEATURE_COLUMNS, add_targets, build_features
from tarangatrace.ingestion.csv_source import (
    ingest_csv,
    read_calendar,
    read_provenance,
    sha256_file,
)
from tarangatrace.ingestion.synthetic import generate_bars
from tarangatrace.patterns.clusters import PATTERN_FEATURES, PatternEngine
from tarangatrace.validation.bars import DataValidationError, validate_bars


def _bars(count=375, *, day="2025-01-02", symbol="RELIANCE", base=100.0):
    close = base + np.arange(count, dtype=float)
    return pd.DataFrame({
        "timestamp": pd.date_range(f"{day} 09:16", periods=count, freq="min", tz="Asia/Kolkata"),
        "symbol": symbol, "open": close - 1, "high": close + 2,
        "low": close - 2, "close": close, "volume": 100 + 10 * np.arange(count),
    })


def _validated(frame, *, complete=False):
    return validate_bars(frame, require_full_sessions=complete).frame


def _provenance(**overrides):
    return {
        "data_mode": "BAR", "source": "local test fixture",
        "authorization": "test-generated observations only", "authorized_for_research": True,
        "timestamp_convention": "bar_end", "corporate_actions": "not applicable: fixture",
        **overrides,
    }


def test_manual_features_and_warmup_use_only_available_history():
    raw = _bars(26)
    features = build_features(_validated(raw))
    row = features.iloc[20]
    assert row.ret_1 == pytest.approx(120 / 119 - 1)
    assert row.ret_5 == pytest.approx(120 / 115 - 1)
    assert row.acceleration == pytest.approx((120 / 119 - 1) - (119 / 118 - 1))
    returns = np.array([(100 + i) / (99 + i) - 1 for i in range(11, 21)])
    assert row.volatility_10 == pytest.approx(returns.std(ddof=1))
    assert row.volume_ratio == pytest.approx(300 / 195)
    assert row.range_ratio == pytest.approx(4 / 120)
    assert row.body_ratio == pytest.approx(1 / 4)
    assert row.upper_wick_ratio == pytest.approx(2 / 4)
    assert row.lower_wick_ratio == pytest.approx(1 / 4)
    for span in (10, 20):
        estimate = 100.0
        for price in range(101, 121):
            estimate = (2 / (span + 1)) * price + (1 - 2 / (span + 1)) * estimate
        assert row[f"ema_{span}"] == pytest.approx(estimate)
        assert row[f"ema_{span}_distance"] == pytest.approx(120 / estimate - 1)
    expected_vwap = np.dot(np.arange(100, 121), np.arange(100, 301, 10)) / np.arange(100, 301, 10).sum()
    assert row.bar_vwap == pytest.approx(expected_vwap)
    assert row.support_20 == 98
    assert row.resistance_20 == 121
    assert row.breakout_strength == pytest.approx(120 / 121 - 1)
    assert row.breakdown_strength == pytest.approx(120 / 98 - 1)
    assert features.iloc[0].time_sin == pytest.approx(np.sin(2 * np.pi / 375))
    assert not features.iloc[:20].feature_ready.any()
    assert features.iloc[20:].feature_ready.all()


def test_future_price_and_volume_changes_do_not_change_earlier_features_or_behavior():
    raw = _bars(50)
    future_changed = raw.copy(deep=True)
    future_changed.loc[31:, ["open", "high", "low", "close"]] *= 7
    future_changed.loc[31:, "volume"] *= 9
    before = decode_behavior(build_features(_validated(raw)))
    after = decode_behavior(build_features(_validated(future_changed)))
    assert_frame_equal(before.iloc[:31], after.iloc[:31])
    assert not before.iloc[40:][FEATURE_COLUMNS].equals(after.iloc[40:][FEATURE_COLUMNS])


def test_support_resistance_and_volume_references_exclude_current_observation():
    raw = _bars(26)
    baseline = build_features(_validated(raw))
    raw.loc[20, "high"] = 500
    raw.loc[20, "low"] = 50
    raw.loc[20, "volume"] *= 10
    changed = build_features(_validated(raw))
    assert changed.loc[20, "support_20"] == baseline.loc[20, "support_20"]
    assert changed.loc[20, "resistance_20"] == baseline.loc[20, "resistance_20"]
    assert changed.loc[20, "volume_ratio"] == pytest.approx(10 * baseline.loc[20, "volume_ratio"])


def test_zero_volume_and_zero_range_do_not_create_infinite_features():
    raw = _bars(26)
    raw.loc[:, ["open", "high", "low", "close"]] = 100.0
    raw.loc[:, "volume"] = 0
    features = build_features(_validated(raw))
    assert features[["body_ratio", "upper_wick_ratio", "lower_wick_ratio"]].eq(0).all().all()
    assert features.bar_vwap.isna().all()
    assert features.volume_ratio.isna().all()
    assert not features.feature_ready.any()
    assert not np.isinf(features[FEATURE_COLUMNS].to_numpy()).any()


def test_gaps_reset_features_and_prevent_targets_crossing_missing_minutes():
    raw = _bars(45).drop(index=10).reset_index(drop=True)
    features = add_targets(build_features(_validated(raw)))
    before_gap = features[features.timestamp < pd.Timestamp("2025-01-02 09:26", tz="Asia/Kolkata")]
    after_gap = features[features.timestamp > pd.Timestamp("2025-01-02 09:26", tz="Asia/Kolkata")]
    assert before_gap.tail(1).y_1.isna().all()
    assert before_gap.tail(5).y_5.isna().all()
    assert after_gap.iloc[0].ret_1 != after_gap.iloc[0].ret_1  # NaN, no return across gap
    assert not after_gap.head(20).feature_ready.any()
    assert after_gap.iloc[20].feature_ready
    valid = features.target_time_5.notna()
    assert (features.loc[valid, "target_time_5"] - features.loc[valid, "timestamp"]).eq(pd.Timedelta(minutes=5)).all()


def test_sessions_and_symbols_have_independent_history_and_targets():
    frame = pd.concat([
        _bars(26), _bars(26, day="2025-01-03", base=10000),
        _bars(26, symbol="INFY", base=500),
    ], ignore_index=True)
    features = add_targets(build_features(_validated(frame)))
    for (_, _), group in features.groupby(["symbol", "session"]):
        assert pd.isna(group.iloc[0].ret_1)
        assert not group.head(20).feature_ready.any()
        assert group.tail(1).y_1.isna().all()
        assert group.tail(5).y_5.isna().all()
        typical = group.iloc[0][["high", "low", "close"]].mean()
        assert group.iloc[0].bar_vwap == pytest.approx(typical)


def test_label_directions_and_known_future_returns():
    raw = _bars(6)
    prices = np.array([100.0, 100.1, 100.0, 100.0, 100.01, 100.3])
    raw["close"] = prices
    raw["open"] = prices
    raw["high"] = prices + 1
    raw["low"] = prices - 1
    targets = add_targets(build_features(_validated(raw)))
    assert targets.y_1.iloc[:5].tolist() == ["UP", "DOWN", "FLAT", "FLAT", "UP"]
    assert targets.y_5.iloc[0] == "UP"
    assert targets.future_return_5.iloc[0] == pytest.approx(0.003)
    assert targets.y_5.iloc[1:].isna().all()


@pytest.mark.parametrize("kwargs", [
    {"threshold_bps": 0}, {"threshold_bps": -1}, {"threshold_bps": np.nan},
    {"threshold_bps": np.inf}, {"horizons": (0,)}, {"horizons": (1.5,)}, {"horizons": (True,)},
])
def test_invalid_target_controls_fail(kwargs):
    with pytest.raises(ValueError):
        add_targets(build_features(_validated(_bars(26))), **kwargs)


def test_decoder_rules_are_explicit_and_do_not_override_warmup():
    frame = pd.DataFrame({
        "volume_ratio": [3, 3, 3, 1, 1, 1], "ema_10_distance": [0.1, 0.1, -0.1, 0.1, -0.1, 0],
        "volatility_10": [0.01] * 6, "body_ratio": [0.5] * 6,
        "feature_ready": [False, True, True, True, True, True],
        "breakout_strength": [0.1, 0.1, -0.1, -0.1, -0.1, -0.1],
        "breakdown_strength": [0.1, 0.1, -0.1, 0.1, 0.1, 0.1],
        "ret_5": [0.1, 0.1, -0.1, 0.1, -0.1, 0],
    })
    original = frame.copy(deep=True)
    result = decode_behavior(frame)
    assert result.behavior.tolist() == ["WARMUP", "HIGH_VOLUME_BREAKOUT", "HIGH_VOLUME_BREAKDOWN",
                                        "UPWARD_MOMENTUM", "DOWNWARD_MOMENTUM", "MIXED"]
    assert result.iloc[1].candle_pressure_proxy == pytest.approx(1.5)
    assert result.iloc[1].trend_strength == pytest.approx(10)
    assert_frame_equal(frame, original)


def test_complete_session_calendar_and_timezone_normalization_preserve_input():
    raw = _bars()
    raw["timestamp"] = raw.timestamp.dt.tz_convert("UTC")
    before = raw.copy(deep=True)
    result = validate_bars(raw, symbols=["RELIANCE"], approved_sessions=["2025-01-02"])
    assert result.report["status"] == "VALID"
    assert result.report["calendar_verified"] is True
    assert result.report["corporate_actions_verified"] is False
    assert result.frame.timestamp.iloc[0].strftime("%H:%M") == "09:16"
    assert result.frame.timestamp.iloc[-1].strftime("%H:%M") == "15:30"
    assert_frame_equal(raw, before)


@pytest.mark.parametrize("case, expected", [
    ("naive", "timezone-aware"), ("missing_column", "Missing required"), ("duplicate", "Duplicate"),
    ("missing_bar", "Incomplete"), ("unsorted", "ordered"), ("nonnumeric", "nonnumeric"),
    ("nonfinite", "Non-finite"), ("negative_price", "positive"), ("negative_volume", "nonnegative integer"),
    ("fractional_volume", "nonnegative integer"), ("inconsistent_ohlc", "OHLC"),
    ("before_open", "Outside normal"), ("after_close", "Outside normal"),
    ("subminute", "whole minutes"), ("empty_symbol", "nonempty"),
])
def test_invalid_bar_inputs_fail_closed(case, expected):
    frame = _bars()
    if case == "naive":
        frame["timestamp"] = frame.timestamp.dt.tz_localize(None)
    elif case == "missing_column":
        frame = frame.drop(columns="volume")
    elif case == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif case == "missing_bar":
        frame = frame.drop(index=100)
    elif case == "unsorted":
        frame = frame.iloc[::-1]
    elif case == "nonnumeric":
        frame["close"] = frame.close.astype(object)
        frame.loc[10, "close"] = "unknown"
    elif case == "nonfinite":
        frame.loc[10, "close"] = np.inf
    elif case == "negative_price":
        frame.loc[10, "low"] = -1
    elif case == "negative_volume":
        frame.loc[10, "volume"] = -1
    elif case == "fractional_volume":
        frame["volume"] = frame.volume.astype(float)
        frame.loc[10, "volume"] = 0.5
    elif case == "inconsistent_ohlc":
        frame.loc[10, "high"] = frame.loc[10, "close"] - 1
    elif case == "before_open":
        frame.loc[0, "timestamp"] -= pd.Timedelta(minutes=1)
    elif case == "after_close":
        frame.loc[len(frame) - 1, "timestamp"] += pd.Timedelta(minutes=1)
    elif case == "subminute":
        frame.loc[10, "timestamp"] += pd.Timedelta(seconds=1)
    elif case == "empty_symbol":
        frame.loc[10, "symbol"] = " "
    with pytest.raises(DataValidationError, match=expected) as caught:
        validate_bars(frame)
    assert caught.value.report["status"] == "INVALID"


def test_missing_whole_session_is_detected_using_approved_calendar():
    with pytest.raises(DataValidationError, match="Incomplete") as caught:
        validate_bars(_bars(), approved_sessions=["2025-01-02", "2025-01-03"])
    assert {"symbol": "RELIANCE", "session": "2025-01-03", "bars": 0, "expected": 375} in caught.value.report["incomplete_sessions"]


def test_missing_symbol_is_rejected_and_unapproved_dates_are_rejected():
    with pytest.raises(DataValidationError, match="Expected symbols"):
        validate_bars(_bars(), symbols=("RELIANCE", "INFY"))
    with pytest.raises(DataValidationError, match="Unapproved session"):
        validate_bars(_bars(), approved_sessions=["2025-01-03"])


def test_stale_repeated_bar_cannot_be_inserted_under_same_timestamp():
    frame = _bars()
    repeated = pd.concat([frame.iloc[:11], frame.iloc[[10]], frame.iloc[11:]], ignore_index=True)
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_bars(repeated)
    # Old timestamps are legitimate historical observations, not live freshness evidence.
    assert validate_bars(frame).report["calendar_verified"] is False


def test_raw_ingestion_preserves_bytes_hash_and_per_run_provenance(tmp_path):
    source = tmp_path / "provider.csv"
    _bars(2).to_csv(source, index=False, lineterminator="\r\n")
    original = source.read_bytes()
    provenance = _provenance()
    frame, manifest = ingest_csv(source, tmp_path / "raw", provenance)
    raw = Path(manifest["raw_path"])
    assert raw.read_bytes() == original == source.read_bytes()
    expected_hash = hashlib.sha256(original).hexdigest()
    assert manifest["sha256"] == sha256_file(raw) == expected_hash
    assert raw.name == expected_hash + ".csv"
    assert raw.stat().st_mode & 0o222 == 0
    assert manifest["bytes"] == len(original)
    assert manifest["provenance"] == provenance
    provenance["source"] = "changed caller metadata"
    assert manifest["provenance"]["source"] == "local test fixture"
    assert len(frame) == 2
    _, second = ingest_csv(source, tmp_path / "raw", _provenance(source="second provenance"))
    assert second["raw_path"] == manifest["raw_path"]
    assert second["provenance"]["source"] == "second provenance"
    assert len(list((tmp_path / "raw").iterdir())) == 1


def test_raw_copy_tampering_is_detected(tmp_path):
    source = tmp_path / "provider.csv"
    _bars(2).to_csv(source, index=False)
    _, manifest = ingest_csv(source, tmp_path / "raw", _provenance())
    raw = Path(manifest["raw_path"])
    raw.chmod(0o644)
    raw.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="modified"):
        ingest_csv(source, tmp_path / "raw", _provenance())


@pytest.mark.parametrize("overrides", [
    {"data_mode": "EVENT"}, {"data_mode": "QUOTE"}, {"source": " "},
    {"authorization": ""}, {"timestamp_convention": "bar_start"},
    {"corporate_actions": None}, {"authorized_for_research": False}, {"authorized_for_research": "true"},
])
def test_invalid_provenance_prevents_raw_ingestion(tmp_path, overrides):
    source = tmp_path / "bars.csv"
    _bars(2).to_csv(source, index=False)
    with pytest.raises(ValueError):
        ingest_csv(source, tmp_path / "raw", _provenance(**overrides))
    assert not (tmp_path / "raw").exists()


def test_calendar_and_provenance_file_reading(tmp_path):
    calendar = tmp_path / "calendar.csv"
    calendar.write_text("session\n2025-01-02\n2025-01-03\n")
    assert read_calendar(calendar) == ["2025-01-02", "2025-01-03"]
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(_provenance()))
    assert read_provenance(provenance) == _provenance()


@pytest.mark.parametrize("content", ["date\n2025-01-02\n", "session\n2025-01-02\n2025-01-02\n", "session\n", "session,extra\n2025-01-02,x\n"])
def test_invalid_calendar_shape_and_duplicates_fail(tmp_path, content):
    calendar = tmp_path / "calendar.csv"
    calendar.write_text(content)
    with pytest.raises(ValueError):
        read_calendar(calendar)


def test_synthetic_data_is_reproducible_and_satisfies_bar_contract():
    first = generate_bars(sessions=2, symbols=("RELIANCE", "INFY"), seed=7)
    second = generate_bars(sessions=2, symbols=("RELIANCE", "INFY"), seed=7)
    assert_frame_equal(first, second)
    assert not first.equals(generate_bars(sessions=2, symbols=("RELIANCE", "INFY"), seed=8))
    result = validate_bars(first)
    assert len(result.frame) == 2 * 2 * 375
    assert result.report["calendar_verified"] is False


def test_pattern_scaler_and_centers_do_not_learn_from_unseen_observations():
    rng = np.random.default_rng(123)
    train = pd.DataFrame(rng.normal(size=(100, len(PATTERN_FEATURES))), columns=PATTERN_FEATURES)
    train.loc[0, "ret_5"] = np.nan
    original = train.copy(deep=True)
    engine = PatternEngine(seed=19).fit(train)
    scaler = engine.pipeline.named_steps["standardscaler"]
    kmeans = engine.pipeline.named_steps["kmeans"]
    expected = train.dropna()
    np.testing.assert_allclose(scaler.mean_, expected.mean().to_numpy())
    np.testing.assert_allclose(scaler.var_, expected.var(ddof=0).to_numpy())
    frozen_mean, frozen_centers = scaler.mean_.copy(), kmeans.cluster_centers_.copy()
    existing_labels = engine.predict(train)
    test = train.fillna(0) * 100000 + 900000
    test_labels = engine.predict(test)
    assert test_labels.str.startswith("STATE_").all()
    assert existing_labels.iloc[0] == "UNAVAILABLE"
    np.testing.assert_array_equal(scaler.mean_, frozen_mean)
    np.testing.assert_array_equal(kmeans.cluster_centers_, frozen_centers)
    assert_series_equal(engine.predict(train), existing_labels)
    assert_frame_equal(train, original)
    replica = PatternEngine(seed=19).fit(train)
    assert_series_equal(replica.predict(train), existing_labels)


def test_pattern_unfitted_insufficient_data_and_all_missing_prediction():
    frame = pd.DataFrame(np.zeros((3, len(PATTERN_FEATURES))), columns=PATTERN_FEATURES)
    with pytest.raises(ValueError, match="Fit patterns"):
        PatternEngine().predict(frame)
    with pytest.raises(ValueError, match="Insufficient"):
        PatternEngine().fit(frame)
    train = pd.DataFrame(np.arange(60).reshape(10, 6), columns=PATTERN_FEATURES)
    fitted = PatternEngine().fit(train)
    assert fitted.predict(frame * np.nan).eq("UNAVAILABLE").all()


def test_config_roundtrip_and_registered_defaults(tmp_path):
    config = EngineConfig()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    loaded = EngineConfig.load(path)
    assert loaded == config
    assert loaded.horizons == (1, 5)
    assert loaded.cost_bps_per_side == (5, 10, 20)
    assert loaded.timestamp_convention == "bar_end"


@pytest.mark.parametrize("kwargs", [
    {"symbols": ()}, {"symbols": ("INFY", "INFY")}, {"horizons": ()}, {"horizons": (2,)},
    {"movement_threshold_bps": 0}, {"movement_threshold_bps": np.inf},
    {"confidence_threshold": -0.1}, {"confidence_threshold": 1.1}, {"confidence_threshold": np.nan},
    {"embargo_sessions": -1}, {"minimum_research_sessions": 0}, {"bootstrap_samples": -1},
    {"cost_bps_per_side": ()}, {"cost_bps_per_side": (-1,)}, {"slippage_bps_per_side": np.inf},
    {"delay_bars": (1.5,)}, {"delay_bars": (-1,)}, {"delay_bars": (True,)},
    {"timezone": "UTC"}, {"timestamp_convention": "bar_start"},
])
def test_invalid_config_values_fail(kwargs):
    with pytest.raises(ValueError):
        EngineConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"embargo_sessions": 1.5}, {"minimum_research_sessions": 30.5},
    {"bootstrap_samples": 2.5}, {"horizons": (True,)}, {"symbols": ("",)},
])
def test_discrete_config_counts_and_identifiers_are_validated(kwargs):
    with pytest.raises(ValueError):
        EngineConfig(**kwargs)
