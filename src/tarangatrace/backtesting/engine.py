"""Next-bar, nonoverlapping, fixed-notional BAR research execution simulator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tarangatrace.risk import portfolio_risk

LEDGER_COLUMNS = ["symbol", "session", "signal_timestamp", "entry_timestamp", "entry_bar_end",
                  "exit_timestamp", "horizon_minutes", "direction", "entry_price", "exit_price",
                  "gross_return", "cost_return", "slippage_return", "net_return", "capital_weight",
                  "portfolio_gross_pnl", "portfolio_net_pnl", "delay_bars"]


@dataclass
class BacktestResult:
    ledger: pd.DataFrame
    skipped: pd.DataFrame
    summary: dict
    equity_curve: pd.DataFrame


def affordable_shares(allocation, balance, entry_price, one_side):
    """Reserve round-trip costs without reinvesting gains."""
    available = max(0, min(allocation, balance))
    return int(available / (entry_price * (1 + 2 * one_side)))


def run_backtest(bars: pd.DataFrame, predictions: pd.DataFrame, horizon: int,
                 *, cost_bps_per_side: float = 5.0, slippage_bps_per_side: float = 0.0,
                 delay_bars: int = 0, initial_cash: float | None = None) -> BacktestResult:
    """Enter at open of the next exact minute bar, exit after ``horizon`` bars.

    Bars are timestamped at their END in Asia/Kolkata. A zero-delay entry open is
    the boundary immediately after the signal close; this optimistic bar-level
    proxy does not establish a realizable live fill. Fixed initial capital is split
    equally across the symbols in ``bars``. Each symbol can use its allocation for
    one position at a time; returns are not independently compounded or reinvested.
    Costs and slippage are explicit basis-point deductions on entry notional, per
    side; supplied scenarios are assumptions, not a brokerage/tax fee schedule.
    """
    if initial_cash is not None and (not np.isfinite(initial_cash) or initial_cash <= 0):
        raise ValueError("Starting cash must be positive and finite.")
    if horizon not in (1, 5):
        raise ValueError("Supported horizons are 1 and 5 minutes.")
    if isinstance(delay_bars, bool) or int(delay_bars) != delay_bars or delay_bars < 0:
        raise ValueError("delay_bars must be a nonnegative integer.")
    if not np.isfinite([cost_bps_per_side, slippage_bps_per_side]).all() or min(cost_bps_per_side, slippage_bps_per_side) < 0:
        raise ValueError("Costs and slippage must be finite and nonnegative.")
    missing = {"symbol", "timestamp", "session", "open", "high", "low", "close"} - set(bars.columns)
    if missing:
        raise ValueError(f"Missing bar columns: {sorted(missing)}")
    missing = {"symbol", "timestamp", "direction"} - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    data = bars.copy()
    signals = predictions.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    signals["timestamp"] = pd.to_datetime(signals["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    if data["timestamp"].isna().any() or signals["timestamp"].isna().any():
        raise ValueError("Timestamps must not be missing.")
    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate bar timestamps make execution ambiguous.")
    if not data["session"].astype(str).eq(data["timestamp"].dt.strftime("%Y-%m-%d")).all():
        raise ValueError("Bar session dates must match Asia/Kolkata timestamps.")
    data = data.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    signals = signals.sort_values(["timestamp", "symbol"], kind="stable")
    grouped = {symbol: group.reset_index(drop=True) for symbol, group in data.groupby("symbol", sort=True)}
    locations = {symbol: {stamp: index for index, stamp in enumerate(group["timestamp"])}
                 for symbol, group in grouped.items()}
    capital_weight = 1 / len(grouped) if grouped else 0
    minute = pd.Timedelta(minutes=1)
    one_side = (cost_bps_per_side + slippage_bps_per_side) / 10000
    if initial_cash is not None:
        allocation = initial_cash * capital_weight
        balances = dict.fromkeys(grouped, allocation)
    records, skipped = [], []
    occupied_until = {}
    seen = set()
    for signal in signals.to_dict("records"):
        symbol, stamp, direction = signal["symbol"], signal["timestamp"], signal["direction"]
        info = {"symbol": symbol, "timestamp": stamp, "direction": direction}

        def skip(reason, info=info):
            skipped.append({**info, "reason": reason})

        if (symbol, stamp) in seen:
            skip("duplicate_signal")
            continue
        seen.add((symbol, stamp))
        if direction not in ("UP", "DOWN"):
            skip("no_directional_signal" if direction in ("FLAT", "ABSTAIN") else "invalid_direction")
            continue
        if signal.get("data_quality_status", "VALID") not in ("VALID", "OK") or signal.get("is_stale", False):
            skip("invalid_or_stale_signal")
            continue
        if "horizon_minutes" in signal and signal["horizon_minutes"] != horizon:
            skip("horizon_mismatch")
            continue
        if symbol not in locations or stamp not in locations[symbol]:
            skip("signal_bar_unavailable")
            continue
        group = grouped[symbol]
        origin = locations[symbol][stamp]
        entry = origin + 1 + int(delay_bars)
        end = entry + horizon - 1
        if end >= len(group):
            skip("future_bars_unavailable")
            continue
        window = group.iloc[origin:end + 1]
        if window["session"].nunique() != 1:
            skip("session_boundary")
            continue
        expected = pd.date_range(stamp, periods=len(window), freq="min")
        if not np.array_equal(window["timestamp"].to_numpy(), expected.to_numpy()):
            skip("missing_or_stale_bar")
            continue
        clock_minutes = window["timestamp"].dt.hour * 60 + window["timestamp"].dt.minute
        if not clock_minutes.between(9 * 60 + 16, 15 * 60 + 30).all():
            skip("outside_regular_session")
            continue
        prices = window[["open", "high", "low", "close"]].to_numpy(dtype=float)
        consistent = (np.isfinite(prices).all() and (prices > 0).all()
                      and (window["low"] <= window[["open", "close"]].min(axis=1)).all()
                      and (window["high"] >= window[["open", "close"]].max(axis=1)).all())
        if not consistent:
            skip("invalid_execution_bar")
            continue
        if "data_quality_status" in window and not window["data_quality_status"].isin(["VALID", "OK"]).all():
            skip("invalid_execution_bar")
            continue
        if "is_stale" in window and window["is_stale"].fillna(True).astype(bool).any():
            skip("missing_or_stale_bar")
            continue
        entry_timestamp = group.iloc[entry]["timestamp"] - minute
        exit_timestamp = group.iloc[end]["timestamp"]
        if symbol in occupied_until and entry_timestamp < occupied_until[symbol]:
            skip("overlapping_position")
            continue
        entry_price = float(group.iloc[entry]["open"])
        exit_price = float(group.iloc[end]["close"])
        weight = capital_weight
        if initial_cash is not None:
            # The prior position has closed by this entry. Keep gains in cash and
            # reduce purchasing power after losses, reserving both sides' costs.
            quantity = affordable_shares(allocation, balances[symbol], entry_price, one_side)
            if quantity < 1:
                skip("insufficient_cash")
                continue
            weight = quantity * entry_price / initial_cash
        sign = 1 if direction == "UP" else -1
        gross = sign * (exit_price / entry_price - 1)
        net = gross - 2 * one_side
        records.append({"symbol": symbol, "session": str(group.iloc[entry]["session"]),
                        "signal_timestamp": stamp, "entry_timestamp": entry_timestamp,
                        "entry_bar_end": group.iloc[entry]["timestamp"], "exit_timestamp": exit_timestamp,
                        "horizon_minutes": horizon, "direction": direction,
                        "entry_price": entry_price, "exit_price": exit_price,
                        "gross_return": gross, "cost_return": 2 * cost_bps_per_side / 10000,
                        "slippage_return": 2 * slippage_bps_per_side / 10000, "net_return": net,
                        "capital_weight": weight, "portfolio_gross_pnl": weight * gross,
                        "portfolio_net_pnl": weight * net, "delay_bars": int(delay_bars)})
        if initial_cash is not None:
            balances[symbol] += weight * net * initial_cash
            records[-1]["quantity"] = quantity
        occupied_until[symbol] = exit_timestamp
    ledger = pd.DataFrame(records, columns=LEDGER_COLUMNS + (["quantity"] if initial_cash is not None else []))
    skip_frame = pd.DataFrame(skipped, columns=["symbol", "timestamp", "direction", "reason"])
    # Evaluate only dates represented by incoming forecasts, preventing earlier train
    # dates from diluting exposure or changing annualized risk calculations.
    forecast_sessions = set(signals["timestamp"].dt.strftime("%Y-%m-%d"))
    calendar = data.loc[data["session"].astype(str).isin(forecast_sessions), ["timestamp", "session"]]
    calendar = calendar.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    equity = calendar.copy()
    equity["equity"] = 1.0
    equity["exposure"] = 0.0
    cumulative = np.zeros(len(calendar) + 1)
    mtm = np.zeros(len(calendar))
    exposure = np.zeros(len(calendar))
    index = {stamp: i for i, stamp in enumerate(calendar["timestamp"])}
    for trade in records:
        group = grouped[trade["symbol"]]
        active = group.loc[group["timestamp"].between(trade["entry_bar_end"], trade["exit_timestamp"])]
        positions = np.array([index[stamp] for stamp in active["timestamp"]])
        sign = 1 if trade["direction"] == "UP" else -1
        pnl = trade["capital_weight"] * (sign * (active["close"].to_numpy() / trade["entry_price"] - 1) - one_side)
        pnl[-1] -= trade["capital_weight"] * one_side
        mtm[positions] += pnl
        exposure[positions] += trade["capital_weight"]
        cumulative[positions[-1] + 1] += trade["portfolio_net_pnl"]
    equity["equity"] = 1 + mtm + np.cumsum(cumulative)[:-1]
    equity["exposure"] = exposure
    pnl_column = "net_return" if initial_cash is None else "portfolio_net_pnl"
    profits = ledger.loc[ledger[pnl_column] > 0, pnl_column].sum()
    losses = -ledger.loc[ledger[pnl_column] < 0, pnl_column].sum()
    summary = {
        "horizon_minutes": horizon, "signals": len(signals), "number_of_trades": len(ledger),
        "skipped_signals": len(skip_frame),
        "skip_reasons": {str(k): int(v) for k, v in skip_frame["reason"].value_counts().items()},
        "cost_bps_per_side": float(cost_bps_per_side), "slippage_bps_per_side": float(slippage_bps_per_side),
        "delay_bars": int(delay_bars), "capital_weight_per_symbol": capital_weight,
        "gross_pnl_on_initial_capital": float(ledger["portfolio_gross_pnl"].sum()),
        "net_pnl_on_initial_capital": float(ledger["portfolio_net_pnl"].sum()),
        "win_rate": float((ledger["net_return"] > 0).mean()) if len(ledger) else None,
        "profit_factor": float(profits / losses) if losses > 0 else None,
        "profit_factor_status": "computed" if losses > 0 else "undefined: no losing trades",
        "average_trade_gross_return": float(ledger["gross_return"].mean()) if len(ledger) else None,
        "average_trade_net_return": float(ledger["net_return"].mean()) if len(ledger) else None,
        "capital_policy": "Fixed initial capital equally reserved across input symbols, one position per symbol, no reinvestment",
        "execution_policy": "End-stamped one-minute bars; next exact bar open plus delay; exit after horizon bars at close",
        "cost_policy": "Assumed cost and slippage deductions per side on fixed entry notional",
        "limitations": ["Candle prices are execution proxies, not verified executable fills or queue positions.",
                        "No spread, market impact, borrow availability, margin or exchange-specific fee schedule is modeled.",
                        "Drawdown samples one-minute closes; intrabar losses may be greater.",
                        "Same-boundary closing and opening assumes zero processing latency when delay_bars=0.",
                        "Synthetic backtests cannot establish market profitability."],
        **portfolio_risk(equity, ledger),
    }
    if initial_cash is not None:
        summary["capital_policy"] = "Equal per-stock budgets, whole shares, gains held as cash, no leverage at entry"
        summary["cost_policy"] = "Per-side cost and slippage on actual entry notional"
    return BacktestResult(ledger, skip_frame, summary, equity)
