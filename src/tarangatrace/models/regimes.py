"""Describe held-out forecasts by conditions observable at forecast time."""
import numpy as np

from .evaluation import metric_summary


def evaluate_regimes(training, features, predictions, confidence_threshold):
    keys = ["symbol", "timestamp"]
    view = predictions.merge(features[keys + ["ret_5", "volatility_10"]], on=keys,
                             how="left", validate="one_to_one")
    if not np.isfinite(view[["ret_5", "volatility_10"]]).all().all():
        raise ValueError("Every forecast needs observed momentum and volatility")
    reference = training.loc[training.feature_ready, "volatility_10"].dropna()
    if reference.empty:
        raise ValueError("Training volatility unavailable")
    cutoff = float(reference.quantile(0.9))
    trend = np.select([view.ret_5 > 0.0005, view.ret_5 < -0.0005],
                      ["rising", "falling"], default="sideways")
    masks = {name: trend == name for name in ("rising", "falling", "sideways")}
    masks["high_volatility"] = view.volatility_10 > cutoff
    groups = {}
    for name, mask in masks.items():
        rows = view.loc[mask]
        groups[name] = {
            "sessions": rows.session.nunique(),
            **metric_summary(rows.actual_direction, rows[["p_down", "p_flat", "p_up"]],
                             confidence_threshold),
        }
    return {"groups": groups, "training_volatility_p90": cutoff,
            "definition": "Trend uses the trailing five-minute return with a ±5 bp sideways band. "
                          "High volatility overlaps trend groups and exceeds the pooled training "
                          "90th percentile of trailing ten-minute volatility."}
