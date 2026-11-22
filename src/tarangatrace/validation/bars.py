"""Fail closed; do not repair, forward-fill or infer exchange observations."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ("timestamp", "symbol", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


class DataValidationError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("; ".join(report["errors"]))


@dataclass
class ValidatedBars:
    frame: pd.DataFrame
    report: dict


def validate_bars(frame, *, symbols=None, approved_sessions=None, require_full_sessions=True):
    """Validate one-minute END-stamped regular sessions (09:16–15:30 IST).

    approved_sessions is an explicit date list, not an inferred holiday calendar.
    No auction/closing-session/special-session support is implied. Gaps are fatal
    by default. A caller may inspect sparse research data explicitly, but causal
    features still reset at every gap and targets never span one.
    """
    df = frame.copy(deep=True)
    report = {"status": "INVALID", "rows": len(df), "errors": [], "warnings": [],
              "timestamp_convention": "bar_end", "timezone": "Asia/Kolkata"}

    def fail(message):
        report["errors"].append(message)

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        fail(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        fail("Dataset is empty")
    if report["errors"]:
        raise DataValidationError(report)
    try:
        stamps = [pd.Timestamp(value) for value in df.timestamp]
        if any(pd.isna(t) or t.tzinfo is None for t in stamps):
            raise ValueError("timezone-aware timestamps required")
        df["timestamp"] = pd.to_datetime(stamps, utc=True).tz_convert("Asia/Kolkata")
    except (ValueError, TypeError, OverflowError) as exc:
        fail(f"Invalid timestamps: {exc}")
        raise DataValidationError(report) from exc
    if df.symbol.isna().any() or not df.symbol.map(
        lambda value: isinstance(value, str) and bool(value.strip()) and value == value.strip()
    ).all():
        fail("Symbols must be nonempty, unpadded strings")
    if symbols is not None and set(df.symbol) != set(symbols):
        fail(f"Expected symbols {sorted(symbols)}; received {sorted(map(str, set(df.symbol)))}")
    for col in (*PRICE_COLUMNS, "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(df[col]).all():
            fail(f"Non-finite or nonnumeric {col}")
    if (df[list(PRICE_COLUMNS)] <= 0).any().any():
        fail("Prices must be positive")
    if (df.volume < 0).any() or ((df.volume % 1) != 0).any():
        fail("Volume must be a nonnegative integer number of shares")
    bad_ohlc = ((df.high < df[["open", "close", "low"]].max(axis=1)) |
                (df.low > df[["open", "close", "high"]].min(axis=1)))
    if bad_ohlc.any():
        fail(f"OHLC price inconsistency in {int(bad_ohlc.sum())} rows")
    duplicates = df.duplicated(["symbol", "timestamp"])
    if duplicates.any():
        fail(f"Duplicate symbol/timestamps: {int(duplicates.sum())}")
    if not all(g.timestamp.is_monotonic_increasing for _, g in df.groupby("symbol")):
        fail("Timestamps must already be ordered within each symbol")
    minutes = df.timestamp.dt.hour * 60 + df.timestamp.dt.minute
    if ((minutes < 556) | (minutes > 930)).any():
        fail("Outside normal one-minute bar-end session 09:16–15:30 Asia/Kolkata")
    if (df.timestamp != df.timestamp.dt.floor("min")).any():
        fail("One-minute bar timestamps must align to whole minutes")
    df["session"] = df.timestamp.dt.strftime("%Y-%m-%d")
    present = set(df.session)
    approved = None if approved_sessions is None else set(map(str, approved_sessions))
    if approved is not None:
        for day in approved:
            try:
                if pd.Timestamp(day).strftime("%Y-%m-%d") != day:
                    raise ValueError(day)
            except (ValueError, TypeError) as exc:
                raise ValueError("Calendar dates must be ISO YYYY-MM-DD") from exc
        if not present <= approved:
            fail(f"Unapproved session dates: {sorted(present - approved)}")
    else:
        report["warnings"].append("Exchange holiday/calendar membership has NOT been verified")
        if (df.timestamp.dt.dayofweek >= 5).any():
            fail("Weekend observations require an explicitly approved special-session calendar")
    expected_dates = approved if approved is not None else present
    counts = df.groupby(["symbol", "session"]).size()
    missing_bars = []
    for symbol in sorted(set(df.symbol.dropna().astype(str))):
        for day in sorted(expected_dates):
            count = int(counts.get((symbol, day), 0))
            if count != 375:
                missing_bars.append({"symbol": symbol, "session": day, "bars": count,
                                     "expected": 375})
    report["incomplete_sessions"] = missing_bars
    if missing_bars:
        message = f"Incomplete symbol/sessions: {len(missing_bars)} (expected 375 bars each)"
        if require_full_sessions:
            fail(message)
        else:
            report["warnings"].append(message)
    report["sessions"] = sorted(present)
    report["symbols"] = sorted(map(str, set(df.symbol)))
    report["calendar_verified"] = approved is not None
    report["corporate_actions_verified"] = False
    if report["errors"]:
        raise DataValidationError(report)
    report["status"] = "VALID" if not report["warnings"] else "WARNING"
    return ValidatedBars(df.sort_values(["symbol", "timestamp"]).reset_index(drop=True), report)
