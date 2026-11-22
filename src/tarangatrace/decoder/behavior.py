"""Transparent descriptions of candle observations, never institutional attribution."""
import numpy as np


def decode_behavior(features):
    x = features.copy()
    x["volume_abnormality"] = x.volume_ratio > 2
    x["trend_strength"] = x.ema_10_distance.abs() / x.volatility_10.replace(0, np.nan)
    x["candle_pressure_proxy"] = x.body_ratio * x.volume_ratio
    x["behavior"] = np.select(
        [~x.feature_ready, (x.breakout_strength > 0) & x.volume_abnormality,
         (x.breakdown_strength < 0) & x.volume_abnormality,
         (x.ret_5 > 0) & (x.ema_10_distance > 0),
         (x.ret_5 < 0) & (x.ema_10_distance < 0)],
        ["WARMUP", "HIGH_VOLUME_BREAKOUT", "HIGH_VOLUME_BREAKDOWN",
         "UPWARD_MOMENTUM", "DOWNWARD_MOMENTUM"], default="MIXED",
    )
    return x
