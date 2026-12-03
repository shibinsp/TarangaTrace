"""Causal candle features. Each contiguous intraday segment is independent."""
import numpy as np
import pandas as pd

from ..movement import movement_sign

FEATURE_COLUMNS = [
    "ret_1", "ret_5", "acceleration", "volatility_10", "volume_ratio", "range_ratio",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "ema_10_distance",
    "ema_20_distance", "bar_vwap_distance", "breakout_strength", "breakdown_strength",
    "time_sin", "time_cos",
]


def _segments(frame):
    # Requiring a session column ensures callers used the validator first.
    df = frame.sort_values(["symbol", "timestamp"]).copy().reset_index(drop=True)
    delta = df.groupby("symbol").timestamp.diff()
    starts = (df.symbol.ne(df.symbol.shift()) | df.session.ne(df.session.shift()) |
              delta.ne(pd.Timedelta(minutes=1)))
    df["_segment"] = starts.cumsum()
    return df


def build_features(bars):
    df = _segments(bars)
    pieces = []
    for _, segment in df.groupby("_segment", sort=False):
        x = segment.copy()
        close, volume = x.close, x.volume
        x["ret_1"] = close.pct_change(fill_method=None)
        x["ret_5"] = close.pct_change(5, fill_method=None)
        x["acceleration"] = x.ret_1.diff()
        x["volatility_10"] = x.ret_1.rolling(10, min_periods=10).std(ddof=1)
        prior_volume = volume.shift(1).rolling(20, min_periods=20).mean()
        x["volume_ratio"] = volume / prior_volume.replace(0, np.nan)
        span = x.high - x.low
        x["range_ratio"] = span / close
        # A no-range candle has zero body/wicks. No epsilon distortion.
        x["body_ratio"] = ((close - x.open) / span.replace(0, np.nan)).fillna(0)
        x["upper_wick_ratio"] = ((x.high - x[["open", "close"]].max(axis=1)) /
                                  span.replace(0, np.nan)).fillna(0)
        x["lower_wick_ratio"] = ((x[["open", "close"]].min(axis=1) - x.low) /
                                  span.replace(0, np.nan)).fillna(0)
        x["ema_10"] = close.ewm(span=10, adjust=False, min_periods=10).mean()
        x["ema_20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
        x["ema_10_distance"] = close / x.ema_10 - 1
        x["ema_20_distance"] = close / x.ema_20 - 1
        # Typical-price candle approximation, not exact exchange trade VWAP.
        typical = (x.high + x.low + close) / 3
        x["bar_vwap"] = (typical * volume).cumsum() / volume.cumsum().replace(0, np.nan)
        x["bar_vwap_distance"] = close / x.bar_vwap - 1
        x["support_20"] = x.low.shift().rolling(20, min_periods=20).min()
        x["resistance_20"] = x.high.shift().rolling(20, min_periods=20).max()
        x["breakout_strength"] = close / x.resistance_20 - 1
        x["breakdown_strength"] = close / x.support_20 - 1
        minute = x.timestamp.dt.hour * 60 + x.timestamp.dt.minute - 555
        x["time_sin"] = np.sin(2 * np.pi * minute / 375)
        x["time_cos"] = np.cos(2 * np.pi * minute / 375)
        x["feature_ready"] = np.isfinite(x[FEATURE_COLUMNS]).all(axis=1)
        pieces.append(x)
    if not pieces:
        raise ValueError("Cannot build features from an empty dataset")
    return pd.concat(pieces).drop(columns="_segment").reset_index(drop=True)


def add_targets(features, horizons=(1, 5), threshold_bps=5.0):
    """Future targets are separate from model inputs and never span gaps or sessions."""
    if not np.isfinite(threshold_bps) or threshold_bps <= 0:
        raise ValueError("threshold_bps must be finite and positive")
    df = _segments(features)
    group = df.groupby("_segment", sort=False)
    for horizon in horizons:
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Horizons must be positive integer minutes")
        future = group.close.shift(-horizon)
        target_time = group.timestamp.shift(-horizon)
        valid = target_time.sub(df.timestamp).eq(pd.Timedelta(minutes=horizon))
        change = (future / df.close - 1).where(valid)
        label = pd.Series(pd.NA, index=df.index, dtype="string")
        label.loc[valid] = "FLAT"
        sign = movement_sign(change, threshold_bps)
        label.loc[valid & (sign > 0)] = "UP"
        label.loc[valid & (sign < 0)] = "DOWN"
        df[f"y_{horizon}"] = label
        df[f"future_return_{horizon}"] = change
        df[f"target_time_{horizon}"] = target_time.where(valid)
    return df.drop(columns="_segment")
