"""Freshness-aware forecasting boundary for a future research/paper service."""
import pandas as pd


def predict_snapshot(model, features, *, as_of, max_age_seconds=90):
    """Caller must supply the decision clock explicitly; historical replay uses its own clock.

    No market subscription or live trading is performed. Warmup/quality failures
    retain neutral placeholder probabilities and an explicit abstention reason.
    """
    now = pd.Timestamp(as_of)
    if pd.isna(now) or now.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be nonnegative")
    x = features.copy()
    stamps = pd.to_datetime(x.timestamp, utc=True)
    age = (now.tz_convert("UTC") - stamps).dt.total_seconds()
    x["is_stale"] = age.gt(max_age_seconds) | age.lt(0) | age.isna()
    if "is_stale" in features:
        x["is_stale"] |= features.is_stale.fillna(True)
    result = model.predict(x)
    local = stamps.dt.tz_convert("Asia/Kolkata")
    session_end = local.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    end = local + pd.Timedelta(minutes=model.horizon)
    outside = ((local.dt.hour * 60 + local.dt.minute < 556) |
               (end > session_end)).to_numpy()
    result.loc[outside, "direction"] = "ABSTAIN"
    result.loc[outside, "abstention_reason"] = "forecast_crosses_regular_session"
    result["decision_clock"] = now.isoformat()
    return result
