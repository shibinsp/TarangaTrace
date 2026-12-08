"""Forward five-minute forecasts for a trusted, completed local BAR run."""
import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from io import StringIO
from pathlib import Path
from time import sleep

import joblib
import numpy as np
import pandas as pd

from .artifacts import json_safe
from .backtesting import run_backtest
from .backtesting.engine import affordable_shares
from .config import EngineConfig
from .features import add_targets, build_features
from .ingestion import upstox
from .models import CLASS_ORDER, metric_summary, session_bootstrap
from .models.engine import MODEL_NAMES
from .models.evaluation import directional_metrics
from .validation import validate_bars


def _now():
    return pd.Timestamp.now(tz="Asia/Kolkata")


def _setup(run, calendar):
    report = json.loads((run / "report.json").read_text())
    status = json.loads((run / "status.json").read_text())
    if (status["status"] != "COMPLETED" or report["data_mode"] != "BAR"
            or report["artifact_audit"]["status"] != "PASS" or "5" not in report["horizons"]):
        raise ValueError("Use a completed, audited five-minute BAR run.")
    config = EngineConfig.load(run / "config.json")
    evaluation = report["horizons"]["5"]
    model = joblib.load(run / "model_5m.joblib")
    if model.data_mode != "BAR" or model.horizon != 5 or model.fingerprint != evaluation["model_version"]:
        raise ValueError("Frozen model differs from the historical run.")
    dates = sorted(calendar)
    if any(pd.Timestamp(day).strftime("%Y-%m-%d") != day for day in dates):
        raise ValueError("Calendar dates must be ISO YYYY-MM-DD.")
    if len(dates) != 60 or len(set(dates)) != 60 or dates[0] <= max(evaluation["split"]["date_assignment"]["test"]):
        raise ValueError("Supply 60 distinct approved sessions after the historical holdout.")
    return config, model, dates, evaluation


def _journal(run, dates, model):
    db = sqlite3.connect(run / "paper_5m.sqlite")
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS plan (id INTEGER PRIMARY KEY, dates TEXT, version TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS batches (stamp TEXT PRIMARY KEY, recorded TEXT, forecasts TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS marks (day TEXT PRIMARY KEY, stamp TEXT, prices TEXT)")
            plan = (json.dumps(dates), model.fingerprint)
            db.execute("INSERT OR IGNORE INTO plan VALUES (1, ?, ?)", plan)
            if db.execute("SELECT dates, version FROM plan WHERE id=1").fetchone() != plan:
                raise ValueError("The paper calendar and model are fixed at the first recording.")
        return db
    except Exception:
        db.close()
        raise


def record(run, csv, calendar):
    config, model, dates, _ = _setup(run, calendar)
    return _record(run, csv, config, model, dates, _now())


class FeedPending(ValueError):
    """A refreshed snapshot may resolve this error within the same minute."""


def _snapshot(csv, config, dates, now):
    day = now.strftime("%Y-%m-%d")
    if day not in dates:
        raise ValueError("Today is outside the approved paper calendar.")
    if csv is None:
        try:
            snapshot = upstox.intraday(config.symbols, now, upstox.read_token(Path.cwd()))
        except upstox.SnapshotUnavailable as exc:
            raise FeedPending(str(exc)) from exc
    try:
        if csv is not None:
            snapshot = pd.read_csv(csv)
        bars = validate_bars(snapshot, symbols=config.symbols, approved_sessions=[day],
                             require_full_sessions=False).frame
    except (FileNotFoundError, ValueError) as exc:
        raise FeedPending(str(exc)) from exc
    stamp = now.floor("min")
    expected = pd.date_range(stamp.replace(hour=9, minute=16), stamp, freq="min")

    for _, group in bars.groupby("symbol"):
        if not expected.equals(pd.DatetimeIndex(group.timestamp)):
            raise FeedPending("Provide every completed minute from 09:16 through the current minute.")
    return bars


def _store_prices(db, bars):
    stamp = bars.timestamp.max()
    prices = bars[["timestamp", "symbol", "open", "high", "low", "close"]].to_csv(index=False)
    db.execute("""INSERT INTO marks VALUES (?, ?, ?)
                  ON CONFLICT(day) DO UPDATE SET stamp=excluded.stamp, prices=excluded.prices
                  WHERE excluded.stamp > marks.stamp""", (stamp.date().isoformat(), stamp.isoformat(), prices))


def _record(run, csv, config, model, dates, now):
    stamp = now.floor("min")
    if stamp > now.replace(hour=15, minute=25, second=0, microsecond=0):
        raise ValueError("Five-minute target falls after session close.")
    bars = _snapshot(csv, config, dates, now)
    latest = build_features(bars).groupby("symbol").tail(1)
    if not latest.feature_ready.all():
        raise ValueError("Wait for the feature warm-up to complete.")
    forecasts = model.predict(latest)
    payload = forecasts[["symbol", "current_price", "predicted_direction", "direction",
                         "p_down", "p_flat", "p_up"]].to_json(orient="records", double_precision=15)
    with closing(_journal(run, dates, model)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        recorded = _now()
        if recorded.floor("min") != stamp:
            raise FeedPending("Minute changed during processing. Refresh the input.")
        db.execute("INSERT OR IGNORE INTO batches VALUES (?, ?, ?)",
                   (stamp.isoformat(), recorded.isoformat(), payload))
        saved, original = db.execute("SELECT recorded, forecasts FROM batches WHERE stamp=?",
                                     (stamp.isoformat(),)).fetchone()
        if original != payload:
            raise ValueError("A different forecast already exists for this minute.")
        _store_prices(db, bars)
    return {"timestamp": stamp.isoformat(), "recorded": saved, "forecasts": json.loads(original)}


def paper_calendar(run, version):
    """Read the calendar fixed by the first forecast without modifying the journal."""
    path = run / "paper_5m.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        plan = db.execute("SELECT dates, version FROM plan WHERE id=1").fetchone()
    if not plan or plan[1] != version:
        raise ValueError("Paper journal does not match this model.")
    return json.loads(plan[0])


def completed_sessions(dates):
    now = _now()
    return [day for day in dates if pd.Timestamp(f"{day} 15:30", tz=now.tz) <= now]


def session_progress(run, day, version):
    """Read committed minutes without creating a journal or loading a fitted model."""
    start = pd.Timestamp(f"{day} 09:36", tz="Asia/Kolkata")
    slots = pd.date_range(start, periods=350, freq="min")
    now = _now()
    saved = {}
    path = run / "paper_5m.sqlite"
    if path.exists():
        if day not in paper_calendar(run, version):
            raise ValueError("Date outside the recorded paper calendar.")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            saved = dict(db.execute("SELECT stamp, forecasts FROM batches WHERE stamp BETWEEN ? AND ?",
                                    (slots[0].isoformat(), slots[-1].isoformat())))
    missing = [slot.strftime("%H:%M") for slot in slots
               if slot < now.floor("min") and slot.isoformat() not in saved]
    latest = max(saved, default=None)
    return {"day": day, "recorded_minutes": len(saved), "missed_minutes": len(missing),
            "missing": missing, "latest": latest, "forecasts": json.loads(saved[latest]) if latest else []}


def watch(run, csv, calendar):
    """Follow one approved day, retrying late exports until the minute expires."""
    config, model, dates, _ = _setup(run, calendar)
    start = _now().normalize() + pd.Timedelta(hours=9, minutes=36)
    forecast_end = start + pd.Timedelta(minutes=350)
    end = forecast_end + pd.Timedelta(minutes=5)
    day = start.strftime("%Y-%m-%d")
    if day not in dates:
        raise ValueError("Today is outside the approved paper calendar.")
    logger = logging.getLogger("tarangatrace.paper")
    if (run / "paper_5m.sqlite").exists():
        with closing(_journal(run, dates, model)) as db:
            previous = db.execute("SELECT MAX(stamp) FROM batches").fetchone()[0]
        if previous and previous == _now().floor("min").isoformat():
            resume = pd.Timestamp(previous) + pd.Timedelta(minutes=1)
            sleep(max(0, (resume - _now()).total_seconds()))
    last_warning = None
    while True:
        now = _now()
        if now >= end:
            break
        if now < start:
            sleep(min(60, (start - now).total_seconds()))
            continue
        minute = now.floor("min")
        next_minute = minute + pd.Timedelta(minutes=1)
        try:
            if minute < forecast_end:
                _record(run, csv, config, model, dates, now)
            else:
                bars = _snapshot(csv, config, dates, now)
                with closing(_journal(run, dates, model)) as db, db:
                    _store_prices(db, bars)
        except FeedPending as exc:
            if last_warning != minute:
                logger.warning("Waiting for %s IST snapshot: %s", minute.strftime("%H:%M"), exc)
                last_warning = minute
            delay = 10 if csv is None else 3
        else:
            logger.info("Recorded %s at %s IST", "forecasts" if minute < forecast_end else "prices",
                        minute.strftime("%H:%M"))
            delay = 60
        sleep(max(0, min(delay, (next_minute - _now()).total_seconds())))
    return session_progress(run, day, model.fingerprint)


def _target_status(historical, forward, summary, config):
    if summary["missed"] or not summary["eligible"]:
        return "INCOMPLETE_RECORDING"
    if summary["completed_sessions"] < 60:
        return "IN_PROGRESS"
    if (config.holdout_sessions != 60 or config.movement_threshold_bps != 5
            or set(config.symbols) != set(EngineConfig().symbols)):
        return "OUTSIDE_RESEARCH_PLAN"
    for result in (historical, forward):
        intervals = result.get("intervals") or {}
        if (result.get("session_blocks") != 60 or result.get("samples", 0) < 2000
                or "accuracy_gain_over_best_baseline" not in intervals or "accuracy" not in intervals):
            return "INSUFFICIENT_EVIDENCE"
    for result in (historical, forward):
        intervals = result["intervals"]
        if intervals["accuracy"]["lower"] < 0.90 or intervals["accuracy_gain_over_best_baseline"]["lower"] <= 0:
            return "TARGET_MISSED"
    return "NUMERICAL_CRITERIA_MET"


def replay_account(bars, signals, capital, slippage_bps):
    """Value a fresh replay of committed forecasts, with no intermediate cash mutations."""
    result = run_backtest(bars, signals[["timestamp", "symbol", "direction"]], 5,
                          cost_bps_per_side=10, slippage_bps_per_side=slippage_bps,
                          delay_bars=1, initial_cash=capital)
    trades = result.ledger.copy()
    trades["notional_inr"] = trades.quantity * trades.entry_price
    trades["gross_inr"] = trades.portfolio_gross_pnl * capital
    trades["fees_inr"] = trades.notional_inr * trades.cost_return
    trades["slippage_inr"] = trades.notional_inr * trades.slippage_return
    trades["net_inr"] = trades.portfolio_net_pnl * capital
    daily = trades.groupby("session")["net_inr"].sum()
    balance = capital
    closes = []
    for day in sorted(bars.session.unique()):
        net = float(daily.get(day, 0))
        balance += net
        closes.append({"session": day, "net_inr": net, "balance_inr": balance})
    summary = result.summary
    return json_safe({
        "starting_cash_inr": capital, "ending_cash_inr": balance, "net_inr": balance - capital,
        "gross_inr": trades.gross_inr.sum(), "fees_inr": trades.fees_inr.sum(),
        "slippage_inr": trades.slippage_inr.sum(), "trades": len(trades),
        "win_rate": summary["win_rate"], "maximum_drawdown": summary["maximum_drawdown"],
        "cost_bps_per_side": summary["cost_bps_per_side"], "slippage_bps_per_side": slippage_bps,
        "delay_bars": summary["delay_bars"], "skip_reasons": summary["skip_reasons"],
        "daily": closes, "ledger": trades.to_dict("records"),
    })


def intraday_account(run, day, version, capital=100000.0):
    """Reconstruct the account through the last committed bar on the chosen day."""
    if day not in paper_calendar(run, version):
        raise ValueError("Date outside the recorded paper calendar.")
    config = EngineConfig.load(run / "config.json")
    path = run / "paper_5m.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='marks'").fetchone():
            return None
        snapshots = dict(db.execute("SELECT day, prices FROM marks WHERE day <= ? ORDER BY day", (day,)))
        if day not in snapshots:
            return None
        rows = []
        for stamp, recorded, payload in db.execute(
                "SELECT stamp, recorded, forecasts FROM batches WHERE stamp <= ? ORDER BY stamp",
                (day + "T15:30:00+05:30",)):
            if pd.Timestamp(recorded).floor("min") != pd.Timestamp(stamp):
                raise ValueError("Invalid paper forecast time.")
            if stamp[:10] not in snapshots:
                raise ValueError("Earlier recorded sessions lack price snapshots. Score completed sessions first.")
            rows.extend({"timestamp": pd.Timestamp(stamp), "symbol": row["symbol"],
                         "direction": row["direction"]} for row in json.loads(payload))
    frames = []
    for session, content in snapshots.items():
        frame = pd.read_csv(StringIO(content), float_precision="round_trip")
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True).dt.tz_convert("Asia/Kolkata")
        frame["session"] = session
        if session != day and frame.timestamp.max().strftime("%H:%M") != "15:30":
            raise ValueError("Earlier sessions need final bars. Score those sessions before continuing.")
        frames.append(frame)
    bars = pd.concat(frames, ignore_index=True)
    signals = pd.DataFrame(rows, columns=["timestamp", "symbol", "direction"])
    return mark_account(bars, signals, capital, config.slippage_bps_per_side)


def mark_account(bars, signals, capital, slippage_bps):
    """Use completed exits for realized cash and mark unfinished trades at the latest close."""
    as_of = bars.timestamp.max()
    account = replay_account(bars, signals, capital, slippage_bps)
    allocation = capital / bars.symbol.nunique()
    side_cost = (account["cost_bps_per_side"] + slippage_bps) / 10000
    minute = pd.Timedelta(minutes=1)
    positions = []
    pending = []
    close = as_of.normalize() + pd.Timedelta(hours=15, minutes=30)
    # Only the final six signal minutes can have an exit beyond the latest close.
    recent = signals.loc[signals.direction.isin(["UP", "DOWN"]) &
                         (signals.timestamp > as_of - 6 * minute) & (signals.timestamp <= as_of)]
    for symbol, group in recent.groupby("symbol"):
        closed = [trade for trade in account["ledger"] if trade["symbol"] == symbol]
        balance = allocation + sum(trade["net_inr"] for trade in closed)
        occupied = pd.Timestamp(closed[-1]["exit_timestamp"]) if closed else as_of.normalize()
        prices = bars[bars.symbol == symbol].set_index("timestamp")
        for signal in group.sort_values("timestamp").itertuples():
            entry = signal.timestamp + minute
            exit_time = entry + 5 * minute
            if entry < occupied or exit_time > close:
                continue
            if entry + minute > as_of:
                pending.append({"symbol": symbol, "direction": signal.direction, "entry": entry})
                break
            price = float(prices.at[entry + minute, "open"])
            shares = affordable_shares(allocation, balance, price, side_cost)
            if not shares:
                continue
            mark = float(prices.at[as_of, "close"])
            sign = 1 if signal.direction == "UP" else -1
            positions.append({"symbol": symbol, "direction": signal.direction, "quantity": shares,
                              "entry": entry, "scheduled_exit": exit_time, "entry_price": price,
                              "last_close": mark, "unrealized_inr": shares * (sign * (mark - price) - price * side_cost)})
            occupied = exit_time
    unrealized = sum(position["unrealized_inr"] for position in positions)
    return json_safe({"as_of": as_of, "realized_inr": account["net_inr"], "unrealized_inr": unrealized,
                      "equity_inr": account["ending_cash_inr"] + unrealized,
                      "positions": positions, "pending": pending, "closed_trades": account["trades"]})


def _save_account(run, dates, model, account, bars):
    # Repeated scoring of identical outcomes is idempotent. Different capital
    # settings or revised bars produce separate snapshots of the same journal.
    payload = json.dumps(account, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    with closing(_journal(run, dates, model)) as db, db:
        for _, session in bars.groupby("session"):
            _store_prices(db, session)
        db.execute("CREATE TABLE IF NOT EXISTS accounts (digest TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO accounts VALUES (?, ?)", (digest, payload))
    return {**account, "snapshot_id": digest}


def score(run, csv, calendar, *, capital=100000.0):
    config, model, dates, historical = _setup(run, calendar)
    completed = completed_sessions(dates)
    if not completed or not (run / "paper_5m.sqlite").exists():
        raise ValueError("Scoring requires recorded forecasts and a completed paper session.")
    if paper_calendar(run, model.fingerprint) != dates:
        raise ValueError("Scoring calendar differs from the recorded paper calendar.")
    bars = validate_bars(pd.read_csv(csv), symbols=config.symbols, approved_sessions=completed).frame
    features = add_targets(build_features(bars), (5,), model.movement_threshold_bps)
    eligible = features[features.feature_ready & features.y_5.notna()]
    rows = []
    with closing(_journal(run, dates, model)) as db:
        for stamp, recorded, payload in db.execute("SELECT stamp, recorded, forecasts FROM batches ORDER BY stamp"):
            ts = pd.Timestamp(stamp)
            if ts.strftime("%Y-%m-%d") not in completed:
                continue
            if pd.Timestamp(recorded).floor("min") != ts:
                raise ValueError("Invalid forecast recording time.")
            rows.extend(dict(row, timestamp=ts) for row in json.loads(payload))
    summary = {"model_version": model.fingerprint, "completed_sessions": len(completed),
               "first_session": completed[0], "last_session": completed[-1],
               "eligible": len(eligible), "recorded": len(rows), "missed": len(eligible) - len(rows)}
    summary["recording_coverage"] = len(rows) / len(eligible) if len(eligible) else None
    counts = eligible.groupby("session").size()
    summary["per_session"] = {
        day: {"eligible": int(counts.get(day, 0)), "recorded": 0,
              "missed": int(counts.get(day, 0)), "correct": 0, "accuracy": None}
        for day in completed
    }
    if not rows:
        empty = pd.DataFrame(columns=["timestamp", "symbol", "direction"])
        account = replay_account(bars, empty, capital, config.slippage_bps_per_side)
        summary["account"] = _save_account(run, dates, model, account, bars)
        return {**summary, "accuracy": None, "directional_calls": 0, "directional_hit_rate": None,
                "directional_signals": directional_metrics([], [], len(eligible)),
                "target_status": _target_status(historical["bootstrap"], {}, summary, config)}
    recorded = pd.DataFrame(rows)
    recorded["timestamp"] = recorded.timestamp.dt.tz_convert("Asia/Kolkata")
    matched = recorded.merge(eligible, on=["symbol", "timestamp"], validate="one_to_one")
    if len(matched) != len(rows) or not np.allclose(matched.current_price, matched.close, rtol=1e-12):
        raise ValueError("Recorded forecasts disagree with the completed bars.")
    probs = matched[["p_down", "p_flat", "p_up"]].to_numpy()
    replay = model.predict(matched)
    for column in ("direction", "predicted_direction"):
        if not np.array_equal(matched[column], replay[column]):
            raise ValueError("Recorded directions disagree with the frozen model replay.")
    if not np.allclose(probs, replay[["p_down", "p_flat", "p_up"]], atol=1e-12, rtol=1e-10):
        raise ValueError("Recorded probabilities disagree with the frozen model replay.")
    labels = matched.y_5.to_numpy()
    metrics = metric_summary(labels, probs, model.confidence_threshold)
    baselines = {name: model.probabilities(matched, name).argmax(axis=1)
                 for name in MODEL_NAMES if name != "logistic_regression"}
    intervals = session_bootstrap(labels, probs, matched.session, seed=config.seed,
                                  samples=config.bootstrap_samples, baseline_predictions=baselines)
    for day, subset in matched.groupby("session"):
        daily = summary["per_session"][day]
        correct = int(subset.predicted_direction.eq(subset.y_5).sum())
        daily.update(recorded=len(subset), missed=daily["eligible"] - len(subset),
                     correct=correct, accuracy=correct / len(subset))
    signals = directional_metrics(matched.direction, labels, len(eligible))
    summary["target_status"] = _target_status(historical["bootstrap"], intervals, summary, config)
    summary["historical_intervals"] = historical["bootstrap"].get("intervals")
    summary["per_symbol"] = {}
    for symbol in config.symbols:
        subset = matched[matched.symbol == symbol]
        hits = int(subset.predicted_direction.eq(subset.y_5).sum())
        summary["per_symbol"][symbol] = {
            "eligible": int(eligible.symbol.eq(symbol).sum()), "recorded": len(subset),
            "correct": hits, "accuracy": hits / len(subset) if len(subset) else None,
            "directional_calls": int(subset.direction.isin(["UP", "DOWN"]).sum()),
        }
    account = replay_account(bars, recorded, capital, config.slippage_bps_per_side)
    summary["account"] = _save_account(run, dates, model, account, bars)
    return {**summary, "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "baseline_accuracy": {name: float((np.array(CLASS_ORDER)[pred] == labels).mean())
                                  for name, pred in baselines.items()},
            "directional_signals": signals, "directional_calls": signals["calls"],
            "directional_hit_rate": signals["hit_rate"],
            "bootstrap": intervals}
