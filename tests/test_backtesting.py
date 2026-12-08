import numpy as np
import pandas as pd
import pytest

from tarangatrace.backtesting import run_backtest


def bars(symbols=("RELIANCE",), count=12):
    rows = []
    for symbol in symbols:
        for index, stamp in enumerate(pd.date_range("2025-01-02 09:16", periods=count, freq="min", tz="Asia/Kolkata")):
            value = 100 + index
            rows.append({"symbol": symbol, "timestamp": stamp, "session": "2025-01-02",
                         "open": value, "high": value + 1, "low": value - 1, "close": value + 0.5})
    return pd.DataFrame(rows)


def signals(frame, indices, direction="UP"):
    result = frame.iloc[indices][["symbol", "timestamp"]].copy()
    result["direction"] = direction
    return result


def test_next_bar_execution_and_manual_cost_calculation():
    frame = bars()
    result = run_backtest(frame, signals(frame, [0]), 1, cost_bps_per_side=5, slippage_bps_per_side=2)
    trade = result.ledger.iloc[0]
    assert trade["entry_price"] == 101
    assert trade["exit_price"] == 101.5
    assert trade["entry_timestamp"] == frame.iloc[0]["timestamp"]
    assert trade["entry_bar_end"] == frame.iloc[1]["timestamp"]
    assert trade["exit_timestamp"] == frame.iloc[1]["timestamp"]
    assert trade["gross_return"] == pytest.approx(101.5 / 101 - 1)
    assert trade["net_return"] == pytest.approx(101.5 / 101 - 1 - 0.0014)
    assert result.equity_curve.iloc[-1]["equity"] == pytest.approx(1 + trade["net_return"])


def test_no_overlap_horizon_and_delayed_entry():
    frame = bars()
    result = run_backtest(frame, signals(frame, list(range(7))), 5, cost_bps_per_side=0)
    assert len(result.ledger) == 2
    assert result.ledger["signal_timestamp"].tolist() == [frame.iloc[0]["timestamp"], frame.iloc[5]["timestamp"]]
    assert result.summary["skip_reasons"]["overlapping_position"] == 5
    delayed = run_backtest(frame, signals(frame, [0]), 5, delay_bars=2)
    assert delayed.ledger.iloc[0]["entry_price"] == frame.iloc[3]["open"]
    assert delayed.ledger.iloc[0]["exit_price"] == frame.iloc[7]["close"]


def test_missing_bar_and_session_crossing_are_skipped():
    frame = bars()
    pred = signals(frame, [0])
    missing = run_backtest(frame.drop(index=2), pred, 5)
    assert missing.skipped.iloc[0]["reason"] == "missing_or_stale_bar"
    changed = frame.copy()
    changed.loc[changed.index >= 3, "timestamp"] += pd.Timedelta(days=1)
    changed.loc[changed.index >= 3, "session"] = "2025-01-03"
    crossing = run_backtest(changed, pred, 5)
    assert crossing.skipped.iloc[0]["reason"] == "session_boundary"


def test_cost_sensitivity_and_short_return():
    frame = bars()
    pred = signals(frame, [0], "DOWN")
    low = run_backtest(frame, pred, 1, cost_bps_per_side=5)
    high = run_backtest(frame, pred, 1, cost_bps_per_side=20)
    assert low.ledger.iloc[0]["gross_return"] == pytest.approx(-(101.5 / 101 - 1))
    assert low.ledger.iloc[0]["net_return"] - high.ledger.iloc[0]["net_return"] == pytest.approx(0.003)


def test_equal_capital_does_not_sum_compounded_symbols():
    frame = bars(symbols=("RELIANCE", "INFY"))
    pred = signals(frame, [0, 12])
    result = run_backtest(frame, pred, 1, cost_bps_per_side=0)
    assert result.ledger["capital_weight"].eq(0.5).all()
    expected = 101.5 / 101 - 1
    assert result.summary["net_pnl_on_initial_capital"] == pytest.approx(expected)
    assert result.equity_curve.iloc[-1]["equity"] == pytest.approx(1 + expected)


def test_drawdown_includes_open_position_bar_close_losses():
    frame = bars()
    frame.loc[2, ["close", "low"]] = [90, 89]
    result = run_backtest(frame, signals(frame, [0]), 5, cost_bps_per_side=0)
    assert result.summary["net_pnl_on_initial_capital"] > 0
    assert result.summary["maximum_drawdown"] > 0.10


def test_invalid_duplicate_and_stale_inputs():
    frame = bars()
    with pytest.raises(ValueError, match="Duplicate"):
        run_backtest(pd.concat([frame, frame.iloc[:1]]), signals(frame, [0]), 1)
    bad = frame.copy()
    bad.loc[1, "close"] = np.nan
    assert run_backtest(bad, signals(frame, [0]), 1).skipped.iloc[0]["reason"] == "invalid_execution_bar"
    pred = signals(frame, [0])
    pred["data_quality_status"] = "INVALID_OR_STALE"
    assert run_backtest(frame, pred, 1).skipped.iloc[0]["reason"] == "invalid_or_stale_signal"


@pytest.mark.parametrize("stale", [True, None])
def test_stale_or_unknown_execution_bar_is_skipped(stale):
    frame = bars()
    frame["is_stale"] = pd.Series([False] * len(frame), dtype="boolean")
    frame.loc[1, "is_stale"] = stale
    result = run_backtest(frame, signals(frame, [0]), 1)
    assert result.ledger.empty
    assert result.skipped.iloc[0]["reason"] == "missing_or_stale_bar"


def test_no_signal_empty_ledger_and_exposure():
    frame = bars()
    result = run_backtest(frame, signals(frame, [0], "ABSTAIN"), 1)
    assert result.summary["number_of_trades"] == 0
    assert result.summary["maximum_drawdown"] == 0
    assert result.summary["session_sharpe_annualized"] is None
    assert result.summary["exposure"] == 0


def test_virtual_account_whole_shares_delayed_entry_and_cash_reconciliation():
    from tarangatrace.paper import replay_account

    frame = bars(count=15)
    orders = signals(frame, [0, 1, 5, 14])
    orders.loc[5, "direction"] = "DOWN"
    account = replay_account(frame, orders, 1000, 1)
    assert account["trades"] == 2
    assert account["skip_reasons"] == {"overlapping_position": 1, "future_bars_unavailable": 1}
    first, second = account["ledger"]
    assert first["quantity"] == 9 and first["entry_price"] == 102
    assert first["exit_price"] == 106.5
    assert second["quantity"] == 9 and second["gross_inr"] == pytest.approx(-40.5)
    assert account["gross_inr"] == pytest.approx(0)
    assert account["ending_cash_inr"] == pytest.approx(1000 - 9 * (102 + 107) * .0022)
    assert account["daily"][-1]["balance_inr"] == account["ending_cash_inr"]
    assert account["maximum_drawdown"] > 0


def test_virtual_account_reserves_costs_and_reduces_size_after_loss():
    from tarangatrace.paper import replay_account

    frame = bars(count=15)
    orders = signals(frame, [0, 5], "DOWN")
    account = replay_account(frame, orders, 102, 1)
    assert account["trades"] == 0 and account["ending_cash_inr"] == 102
    assert account["skip_reasons"] == {"insufficient_cash": 2}
    account = replay_account(frame, orders, 215, 1)
    assert [trade["quantity"] for trade in account["ledger"]] == [2, 1]
    with pytest.raises(ValueError, match="Starting cash"):
        replay_account(frame, orders, float("nan"), 1)


@pytest.mark.parametrize("direction, sign", [("UP", 1), ("DOWN", -1)])
def test_intraday_position_lifecycle_uses_only_completed_prices(direction, sign):
    from tarangatrace.paper import mark_account, replay_account

    frame = bars(count=12)
    orders = signals(frame, [0, 1], direction)
    pending = mark_account(frame.iloc[:2], orders, 1000, 1)
    assert len(pending["pending"]) == 1 and not pending["positions"]
    assert pending["equity_inr"] == 1000
    opened = mark_account(frame.iloc[:3], orders, 1000, 1)
    assert len(opened["positions"]) == 1 and not opened["pending"]
    assert opened["unrealized_inr"] == pytest.approx(9 * (sign * .5 - 102 * .0011))
    assert opened["realized_inr"] == 0
    closed = mark_account(frame.iloc[:7], orders, 1000, 1)
    assert not closed["positions"] and closed["closed_trades"] == 1
    assert closed["equity_inr"] == pytest.approx(replay_account(frame, orders, 1000, 1)["ending_cash_inr"])
