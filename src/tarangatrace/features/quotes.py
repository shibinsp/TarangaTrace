"""Causal level-one features from actual quote snapshots.

Snapshot OFI is the change between two observed quotes, not complete event
flow. Sampling can hide intervening events. Quotes cannot identify individual
order arrivals, cancellations, aggressors, or institutional participants, and
this module does not estimate those unavailable fields.
"""

from __future__ import annotations

from numbers import Real
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REQUIRED_QUOTE_COLUMNS = ("timestamp", "symbol", "bid", "ask", "bid_qty", "ask_qty")


def quote_features(
    frame: pd.DataFrame,
    *,
    max_gap: str | pd.Timedelta = "5min",
    timezone: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """Validate quotes and return a copy with contemporaneous L1 features.

    Input must have timezone-aware timestamps, positive finite numeric prices
    and sizes, bid <= ask, and strictly increasing timestamps per symbol.
    Symbols may interleave; duplicate observations are rejected, never silently
    sorted or dropped. Output timestamps are normalized to UTC.

    OFI follows bid contribution minus ask contribution:
    I(bid_t>=bid_prev)*bid_qty_t - I(bid_t<=bid_prev)*bid_qty_prev
    - I(ask_t<=ask_prev)*ask_qty_t + I(ask_t>=ask_prev)*ask_qty_prev.
    The first observation per symbol, local calendar date change, or a gap
    greater than max_gap yields NaN OFI and ofi_valid=False. Five minutes is a
    configurable quality assumption, not an exchange rule. Session detection
    here uses local dates only; it is not a holiday calendar or auction filter.
    Feed-specific intraday interruptions must be split before calling this
    function. No forward filling or future observations are used.

    Microprice = (ask*bid_qty + bid*ask_qty)/(bid_qty+ask_qty).
    Queue imbalance = (bid_qty-ask_qty)/(bid_qty+ask_qty).
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("duplicate column names are not supported")
    missing = sorted(set(REQUIRED_QUOTE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"missing quote columns: {', '.join(missing)}")
    try:
        local_zone = ZoneInfo(timezone)
        gap_limit = pd.Timedelta(max_gap)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("invalid timezone or max_gap") from exc
    if pd.isna(gap_limit) or gap_limit <= pd.Timedelta(0):
        raise ValueError("max_gap must be a positive duration")

    result = frame.copy(deep=True)
    # Validate rowwise before conversion; numeric epochs and naive wall times
    # would otherwise acquire an arbitrary or silently assumed interpretation.
    normalized: list[pd.Timestamp] = []
    for value in result["timestamp"]:
        if isinstance(value, (Real, bool)):
            raise TypeError("timestamps must be explicit timezone-aware values")
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid timestamp") from exc
        if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError("timestamps must be non-null and timezone-aware")
        normalized.append(stamp.tz_convert("UTC"))
    result["timestamp"] = pd.array(normalized, dtype="datetime64[ns, UTC]")
    if not all(
        isinstance(symbol, str) and bool(symbol) and symbol == symbol.strip()
        for symbol in result["symbol"]
    ):
        raise ValueError("symbols must be nonempty strings without outer whitespace")

    for column in ("bid", "ask", "bid_qty", "ask_qty"):
        values = result[column]
        if not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in values):
            raise ValueError(f"{column} must contain numeric values, not strings or booleans")
        numeric = values.to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric <= 0).any():
            raise ValueError(f"{column} must contain positive finite values")
        result[column] = numeric
    if (result["bid"] > result["ask"]).any():
        raise ValueError("crossed quotes (bid > ask) are invalid")

    # Positional work index handles callers' duplicated/nonconsecutive labels.
    work = result.reset_index(drop=True)
    grouped = work.groupby("symbol", sort=False)
    previous_time = grouped["timestamp"].shift(1)
    gap = work["timestamp"] - previous_time
    if (gap <= pd.Timedelta(0)).any():
        raise ValueError("timestamps must be strictly increasing per symbol; duplicates are invalid")
    local_date = work["timestamp"].dt.tz_convert(local_zone).dt.date
    previous_date = local_date.groupby(work["symbol"], sort=False).shift(1)
    valid = previous_time.notna() & local_date.eq(previous_date) & gap.le(gap_limit)

    bid, ask = work["bid"], work["ask"]
    bid_qty, ask_qty = work["bid_qty"], work["ask_qty"]
    previous = grouped[["bid", "ask", "bid_qty", "ask_qty"]].shift(1)
    ofi = (
        bid.ge(previous["bid"]) * bid_qty
        - bid.le(previous["bid"]) * previous["bid_qty"]
        - ask.le(previous["ask"]) * ask_qty
        + ask.ge(previous["ask"]) * previous["ask_qty"]
    ).where(valid)
    # Algebraically equivalent scaled weights avoid overflow in price*quantity.
    size_scale = np.maximum(bid_qty, ask_qty)
    bid_scaled, ask_scaled = bid_qty / size_scale, ask_qty / size_scale
    bid_weight = bid_scaled / (bid_scaled + ask_scaled)
    result["spread"] = (ask - bid).to_numpy()
    result["midprice"] = (bid / 2 + ask / 2).to_numpy()
    result["queue_imbalance"] = (2 * bid_weight - 1).to_numpy()
    result["microprice"] = (ask * bid_weight + bid * (1 - bid_weight)).to_numpy()
    result["level1_ofi"] = ofi.to_numpy()
    result["ofi_valid"] = valid.to_numpy()
    result["quote_gap_seconds"] = gap.dt.total_seconds().to_numpy()
    if not np.isfinite(result[["spread", "midprice", "queue_imbalance", "microprice"]].to_numpy()).all():
        raise ValueError("quote values overflow feature calculations")
    if not np.isfinite(result.loc[result["ofi_valid"], "level1_ofi"]).all():
        raise ValueError("quote quantities overflow OFI calculations")
    return result
