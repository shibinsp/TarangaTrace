import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tarangatrace.features.quotes import quote_features


def quotes():
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-05 09:15", periods=5, freq="s", tz="Asia/Kolkata"),
        "symbol": ["RELIANCE"] * 5,
        "bid": [100, 100, 101, 100, 100],
        "ask": [102, 102, 103, 102, 102],
        "bid_qty": [10, 14, 8, 9, 11],
        "ask_qty": [30, 20, 15, 12, 16],
    })


def test_manual_feature_values_and_snapshot_ofi():
    result = quote_features(quotes())
    assert result.iloc[0]["spread"] == 2
    assert result.iloc[0]["midprice"] == 101
    assert result.iloc[0]["queue_imbalance"] == pytest.approx(-0.5)
    assert result.iloc[0]["microprice"] == pytest.approx(100.5)
    # Equal prices: (14-10)-(20-30)=14.
    # Both rise: new bid size + old ask size = 8+20=28.
    # Both fall: -old bid size-new ask size = -8-12=-20.
    assert result["level1_ofi"].iloc[1:].tolist() == [14, 28, -20, -2]
    assert np.isnan(result.iloc[0]["level1_ofi"])
    assert result["ofi_valid"].tolist() == [False, True, True, True, True]
    assert str(result["timestamp"].dtype) == "datetime64[ns, UTC]"


def test_features_are_causal_and_input_is_unmodified():
    original = quotes()
    before = original.copy(deep=True)
    first = quote_features(original)
    changed = original.copy(deep=True)
    changed.loc[3:, ["bid", "ask"]] += 50
    changed.loc[3:, ["bid_qty", "ask_qty"]] *= 4
    second = quote_features(changed)
    assert_frame_equal(first.iloc[:3], second.iloc[:3])
    assert_frame_equal(original, before)
    assert_frame_equal(quote_features(original.iloc[:3]), first.iloc[:3])


def test_ofi_resets_across_local_session_dates_and_stale_gaps():
    frame = quotes()
    frame["timestamp"] = [
        "2026-01-05T15:29:59+05:30",
        "2026-01-06T09:15:00+05:30",
        "2026-01-06T09:15:01+05:30",
        "2026-01-06T09:21:00+05:30",
        "2026-01-06T09:21:01+05:30",
    ]
    result = quote_features(frame)
    assert result["ofi_valid"].tolist() == [False, False, True, False, True]
    assert result["level1_ofi"].isna().tolist() == [True, True, False, True, False]
    # Session change still resets even when the permitted gap is much larger.
    assert not quote_features(frame, max_gap="2d").iloc[1]["ofi_valid"]


def test_max_gap_is_inclusive_and_each_symbol_is_isolated():
    first = quotes().iloc[:2].copy()
    first.loc[first.index[1], "timestamp"] = first.iloc[0]["timestamp"] + pd.Timedelta(minutes=5)
    second = first.copy()
    second["symbol"] = "INFY"
    second[["bid_qty", "ask_qty"]] *= 2
    # Deliberately duplicate index labels and interleave instruments.
    frame = pd.concat([first.iloc[:1], second.iloc[:1], first.iloc[1:], second.iloc[1:]])
    result = quote_features(frame)
    assert result.index.tolist() == [0, 0, 1, 1]
    assert result["ofi_valid"].tolist() == [False, False, True, True]
    assert result["level1_ofi"].iloc[2:].tolist() == [14, 28]


@pytest.mark.parametrize("column,value", [
    ("timestamp", "2026-01-05 09:15:00"),
    ("timestamp", pd.NaT),
    ("timestamp", 123456789),
    ("timestamp", "bad-date"),
    ("symbol", ""),
    ("symbol", " INFY"),
    ("symbol", None),
    ("bid", 0),
    ("bid", -1),
    ("bid", 103),
    ("bid", "100"),
    ("bid", True),
    ("ask", np.nan),
    ("ask", np.inf),
    ("bid_qty", 0),
    ("ask_qty", -2),
])
def test_invalid_quotes_are_rejected_without_mutating_input(column, value):
    frame = quotes().astype({column: "object"})
    frame.at[0, column] = value
    before = frame.copy(deep=True)
    with pytest.raises((ValueError, TypeError)):
        quote_features(frame)
    assert_frame_equal(frame, before)


def test_duplicates_unordered_data_missing_columns_and_bad_settings_rejected():
    frame = quotes()
    with pytest.raises(ValueError, match="duplicates"):
        quote_features(pd.concat([frame.iloc[:1], frame.iloc[:1]]))
    with pytest.raises(ValueError, match="strictly increasing"):
        quote_features(frame.iloc[::-1])
    with pytest.raises(ValueError, match="missing quote columns"):
        quote_features(frame.drop(columns="ask"))
    with pytest.raises(ValueError, match="duplicate column"):
        quote_features(pd.concat([frame, frame[["ask"]]], axis=1))
    for gap in ("0s", "-1s", "bad", pd.NaT):
        with pytest.raises(ValueError):
            quote_features(frame, max_gap=gap)
    with pytest.raises(ValueError):
        quote_features(frame, timezone="Invalid/Zone")


def test_empty_quotes_have_valid_output_schema():
    result = quote_features(quotes().iloc[:0])
    assert len(result) == 0
    assert {"spread", "midprice", "queue_imbalance", "microprice", "level1_ofi", "ofi_valid"} <= set(result.columns)


def test_locked_quote_is_valid_and_balanced_queue_has_midpoint_microprice():
    frame = quotes().iloc[:1].copy()
    frame["ask"] = frame["bid"]
    frame["ask_qty"] = frame["bid_qty"]
    result = quote_features(frame).iloc[0]
    assert result["spread"] == 0
    assert result["queue_imbalance"] == 0
    assert result["microprice"] == result["midprice"] == 100
