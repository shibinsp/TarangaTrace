"""Independent numerical checks of a locally generated run's saved artifacts.

Audit only trusted local runs: fitted joblib objects use Python pickle loading.
This is a software-integrity check, not independent market-data validation.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tarangatrace.ingestion.csv_source import sha256_file
from tarangatrace.models.evaluation import CLASS_ORDER


def _near(actual, expected, *, tolerance=1e-10):
    return bool(np.isclose(actual, expected, atol=tolerance, rtol=tolerance))


def audit_run(path):
    """Return PASS or FAIL with explicit checks; no report is silently repaired."""
    run = Path(path).resolve()
    checks = []
    failures = []

    def check(condition, description):
        checks.append(description)
        if not bool(condition):
            failures.append(description)

    try:
        report = json.loads((run / "report.json").read_text())
        config = json.loads((run / "config.json").read_text())
        manifest = json.loads((run / "manifest.json").read_text())
        raw = Path(manifest["raw_path"])
        check(raw.is_file(), "raw source exists")
        if raw.is_file():
            check(sha256_file(raw) == manifest["sha256"] == report["dataset_sha256"],
                  "raw source SHA-256 matches manifest and report")
        config_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        check(config_digest == report["config_sha256"], "configuration SHA-256 matches report")
        bars = pd.read_parquet(run / "bars.parquet")
        features = pd.read_parquet(run / "features.parquet")
        features["timestamp"] = pd.to_datetime(features.timestamp, utc=True)
        check(len(bars) == len(features) == report["rows"], "saved bar/feature row counts")
        for horizon, evaluation in report["horizons"].items():
            h = int(horizon)
            prefix = f"{h}m"
            saved = pd.read_csv(run / f"predictions_{prefix}.csv")
            frozen = json.loads((run / f"frozen_{prefix}.json").read_text())
            model = joblib.load(run / f"model_{prefix}.joblib")
            check(model.fingerprint == frozen["model_version"] == evaluation["model_version"],
                  f"{prefix} fitted model identity")
            check(model.selected_name == frozen["selected_model"] == evaluation["selected_model"],
                  f"{prefix} frozen validation selection")
            check(frozen["holdout_evaluated"] is False,
                  f"{prefix} freeze record precedes holdout evaluation")
            check(len(saved) == evaluation["selected_test"]["observations"],
                  f"{prefix} held-out row count")
            check(not saved.duplicated(["symbol", "timestamp"]).any(),
                  f"{prefix} unique prediction keys")
            saved["timestamp"] = pd.to_datetime(saved.timestamp, utc=True)
            target = f"target_time_{h}"
            label = f"y_{h}"
            joined = saved.merge(features, on=["symbol", "timestamp"], how="left",
                                 validate="one_to_one", suffixes=("", "_feature"))
            check(len(joined) == len(saved) and joined[label].notna().all(),
                  f"{prefix} predictions map to saved feature outcomes")
            if len(joined) != len(saved) or joined[label].isna().any():
                continue
            check(joined["actual_direction"].astype(str).eq(joined[label].astype(str)).all(),
                  f"{prefix} recorded outcomes match labeled bars")
            forecast_target = pd.to_datetime(joined["target_timestamp"], utc=True)
            feature_target = pd.to_datetime(joined[target], utc=True)
            check(forecast_target.eq(feature_target).all(),
                  f"{prefix} target timestamps match labels")
            check(forecast_target.sub(joined.timestamp).eq(pd.Timedelta(minutes=h)).all(),
                  f"{prefix} exact forecast horizon")
            allowed_test_dates = set(evaluation["split"]["date_assignment"]["test"])
            check(set(saved.session) <= allowed_test_dates,
                  f"{prefix} prediction dates confined to final holdout")
            p = saved[["p_down", "p_flat", "p_up"]].to_numpy(dtype=float)
            check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(axis=1), 1),
                  f"{prefix} probabilities are finite and normalized")
            replay = model.probabilities(joined)
            check(np.allclose(p, replay, atol=1e-10, rtol=1e-10),
                  f"{prefix} saved forecasts reproduce from frozen model")
            if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(axis=1), 1)):
                continue
            classes = np.array(CLASS_ORDER)
            truth = saved.actual_direction.to_numpy(dtype=str)
            truth_index = np.array([CLASS_ORDER.index(item) for item in truth])
            predicted = classes[p.argmax(axis=1)]
            check(np.array_equal(predicted, saved.predicted_direction.to_numpy(dtype=str)),
                  f"{prefix} most probable class matches stored direction")
            confidence = p.max(axis=1)
            threshold = evaluation["confidence_threshold"]
            expected_direction = np.where(confidence >= threshold, predicted, "ABSTAIN")
            check(np.array_equal(expected_direction, saved.direction.to_numpy(dtype=str)),
                  f"{prefix} abstention threshold matches stored signals")
            m = evaluation["selected_test"]
            check(_near((predicted == truth).mean(), m["accuracy"]),
                  f"{prefix} independently recalculated accuracy")
            check(_near(-np.log(np.clip(p[np.arange(len(p)), truth_index], 1e-15, 1)).mean(),
                        m["log_loss"]), f"{prefix} independently recalculated log loss")
            check(_near(np.square(p - np.eye(3)[truth_index]).sum(axis=1).mean(),
                        m["brier_multiclass"]),
                  f"{prefix} independently recalculated multiclass Brier")
            confusion = np.zeros((3, 3), dtype=int)
            np.add.at(confusion, (truth_index, p.argmax(axis=1)), 1)
            check(confusion.tolist() == m["confusion_matrix"],
                  f"{prefix} independently recalculated confusion matrix")
            check(_near((confidence >= threshold).mean(), m["coverage"]),
                  f"{prefix} independently recalculated prediction coverage")
        grouped = {symbol: group.sort_values("timestamp").reset_index(drop=True)
                   for symbol, group in bars.groupby("symbol")}
        for scenario in report["backtests"]:
            h = int(scenario["horizon_minutes"])
            cost = float(scenario["cost_bps_per_side"])
            slippage = float(scenario["slippage_bps_per_side"])
            delay = int(scenario["delay_bars"])
            name = f"backtest_{h}m_cost{cost:g}_delay{delay}"
            ledger = pd.read_csv(run / f"{name}_ledger.csv")
            equity = pd.read_csv(run / f"{name}_equity.csv")
            skipped = pd.read_csv(run / f"{name}_skipped.csv")
            check(len(ledger) == scenario["number_of_trades"] and
                  len(skipped) == scenario["skipped_signals"], f"{name} ledger/skip counts")
            if ledger.empty:
                check(_near(scenario["net_pnl_on_initial_capital"], 0),
                      f"{name} zero-trade profit")
                continue
            entry = ledger.entry_price.to_numpy(dtype=float)
            exit_price = ledger.exit_price.to_numpy(dtype=float)
            side = np.where(ledger.direction.eq("UP"), 1, -1)
            gross = side * (exit_price / entry - 1)
            net = gross - 2 * (cost + slippage) / 10000
            weight = ledger.capital_weight.to_numpy(dtype=float)
            check(np.allclose(gross, ledger.gross_return, atol=1e-10),
                  f"{name} independently recalculated gross returns")
            check(np.allclose(net, ledger.net_return, atol=1e-10),
                  f"{name} independently recalculated net returns")
            check(np.allclose(weight * net, ledger.portfolio_net_pnl, atol=1e-10),
                  f"{name} fixed-capital trade weights")
            check(_near((weight * net).sum(), scenario["net_pnl_on_initial_capital"]),
                  f"{name} independently recalculated portfolio profit")
            check(_near(equity.equity.iloc[-1], 1 + (weight * net).sum()),
                  f"{name} ending equity matches trade ledger")
            for symbol, trades in ledger.groupby("symbol"):
                source = grouped[symbol]
                locations = {stamp: i for i, stamp in enumerate(pd.to_datetime(source.timestamp, utc=True))}
                prior_exit = None
                for trade in trades.sort_values("signal_timestamp").itertuples():
                    signal_time = pd.Timestamp(trade.signal_timestamp).tz_convert("UTC")
                    entry_time = pd.Timestamp(trade.entry_bar_end).tz_convert("UTC")
                    exit_time = pd.Timestamp(trade.exit_timestamp).tz_convert("UTC")
                    signal_index = locations.get(signal_time)
                    if signal_index is None:
                        check(False, f"{name} signal exists in bars")
                        continue
                    entry_index = signal_index + 1 + delay
                    exit_index = entry_index + h - 1
                    valid_window = (exit_index < len(source) and
                                    pd.Timestamp(source.iloc[entry_index].timestamp).tz_convert("UTC") == entry_time and
                                    pd.Timestamp(source.iloc[exit_index].timestamp).tz_convert("UTC") == exit_time and
                                    source.iloc[signal_index:exit_index + 1].session.nunique() == 1)
                    check(valid_window, f"{name} {symbol} next-bar timing/session")
                    if valid_window:
                        check(_near(trade.entry_price, source.iloc[entry_index].open) and
                              _near(trade.exit_price, source.iloc[exit_index].close),
                              f"{name} {symbol} execution prices match source bars")
                    current_entry = pd.Timestamp(trade.entry_timestamp).tz_convert("UTC")
                    check(prior_exit is None or current_entry >= prior_exit,
                          f"{name} {symbol} positions do not overlap")
                    prior_exit = exit_time
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            RuntimeError, ImportError) as exc:
        failures.append(f"audit could not complete: {type(exc).__name__}: {exc}")
    return {"status": "PASS" if not failures else "FAIL", "checks_performed": len(checks),
            "failures": failures, "scope": "saved-artifact software integrity only"}
