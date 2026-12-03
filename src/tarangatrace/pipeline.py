"""Append-only reproducible engine runs; no network calls or live trading."""
import hashlib
import importlib.metadata
import json
import logging
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib

from . import __version__
from .artifacts import code_digest, write_json
from .backtesting import run_backtest
from .config import EngineConfig
from .decoder import decode_behavior
from .features import FEATURE_COLUMNS, add_targets, build_features
from .ingestion import generate_bars, ingest_csv
from .models import (
    chronological_split,
    train_and_evaluate,
    validation_diagnostics,
    walk_forward_evaluate,
)
from .models.regimes import evaluate_regimes
from .patterns import PatternEngine
from .validation import DataValidationError, audit_run, validate_bars

LOGGER = logging.getLogger(__name__)


def _hypotheses(mode):
    names = {
        "H01": "Price/volume predictive information", "H02": "Queue imbalance prediction",
        "H03": "Aggressive order-flow pressure", "H04": "Liquidity depletion",
        "H05": "Order-splitting signatures", "H06": "Volume/volatility reversals",
        "H07": "Similar states and future outcomes", "H08": "ML improvement over baselines",
        "H09": "Stock/regime generalization", "H10": "Survival after costs/delays",
    }
    return [{"id": key, "hypothesis": name,
             "status": "not testable with available data" if mode == "SYNTHETIC" or key in (
                 "H02", "H03", "H04", "H05") else "inconclusive",
             "reason": "Synthetic software fixture, not market evidence" if mode == "SYNTHETIC"
             else "Insufficient evidence for a research conclusion; see validation gates"}
            for key, name in names.items()]


def _run_summary(report):
    audit_result = report["artifact_audit"]
    lines = ["# TarangaTrace engine run", "", f"Status: **{report['research_status']}**",
             "", "This is a research engine run. It does not establish trading feasibility.", "",
             f"Data mode: {report['data_mode']}; rows: {report['rows']}; sessions: {report['sessions']}",
             f"Dataset SHA-256: `{report['dataset_sha256']}`", "",
             "| Horizon | Selected by validation | Test log loss | Test macro F1 | Signal coverage |",
             "| --- | --- | --- | --- | --- |"]
    for h, r in report["horizons"].items():
        m = r["selected_test"]
        # Use actual evaluation names without manufacturing missing measures.
        lines.append(f"| {h} min | {r['selected_model']} | {m.get('log_loss', 0):.4f} | "
                     f"{m.get('f1_macro', 0):.4f} | {m.get('coverage', 0):.1%} |")
    lines += ["", "Prediction files contain all eligible held-out observations, including explicit abstentions.",
              "Backtests use cost assumptions of 5/10/20 bps per side plus the configured slippage and delays.",
              "The report JSON and individual ledgers contain the actual results and skipped-signal reasons.",
              f"Saved-artifact audit: {audit_result['status']} ({audit_result['checks_performed']} checks).",
              "", "## Outstanding validation", ""]
    lines += [f"- {item}" for item in report["outstanding"]]
    return "\n".join(lines) + "\n"


def run_experiment(csv_path, *, provenance, approved_sessions, workspace=".", config=None):
    config = config or EngineConfig()
    if approved_sessions is None:
        raise ValueError("An explicit approved session calendar is required for an engine run")
    root = Path(workspace).resolve()
    config_hash = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = root / "reports" / "runs" / f"{stamp}_{config_hash[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config.to_dict())
    write_json(run_dir / "status.json", {"status": "RUNNING", "started_at": stamp})
    try:
        mode = provenance.get("data_mode")
        LOGGER.info("ingest", extra={"run_dir": str(run_dir), "data_mode": mode})
        bars, manifest = ingest_csv(csv_path, root / "data" / ("synthetic" if mode == "SYNTHETIC" else "raw"), provenance)
        write_json(run_dir / "manifest.json", manifest)
        verified = validate_bars(bars, symbols=config.symbols, approved_sessions=approved_sessions)
        write_json(run_dir / "data_quality.json", verified.report)
        features = decode_behavior(add_targets(build_features(verified.frame), config.horizons,
                                                config.movement_threshold_bps))
        features["data_quality_status"] = verified.report["status"]
        features.to_parquet(run_dir / "features.parquet", index=False)
        verified.frame.to_parquet(run_dir / "bars.parquet", index=False)
        report = {"engine_version": __version__, "code_sha256": code_digest(),
                  "config_sha256": config_hash, "dataset_sha256": manifest["sha256"],
                  "data_mode": mode, "rows": len(bars), "sessions": len(verified.report["sessions"]),
                  "research_status": "DEMONSTRATION_ONLY" if mode == "SYNTHETIC" else "EMPIRICAL_VALIDATION_INCOMPLETE",
                  "run_directory": str(run_dir), "horizons": {}, "backtests": [], "patterns": {},
                  "validation_diagnostics": {},
                  "hypotheses": _hypotheses(mode),
                  "outstanding": [
                      "Authorized real NSE data and independent corporate-action verification" if mode == "SYNTHETIC"
                      else "Independent corporate-action audit and provider-specific data review",
                      "Regime stability and independent real-data replication",
                      "Pattern uncertainty and multiple-testing correction; clusters are descriptive only",
                      "Probability calibration fitted on a separate validation subset if needed",
                      "Prospective paper trading and execution validation; live trading is excluded",
                  ],
                  "environment": {"python": platform.python_version(), **{
                      name: importlib.metadata.version(name) for name in (
                          "numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}}}
        if report["sessions"] < config.minimum_research_sessions:
            report["research_status"] = "DEMONSTRATION_ONLY"
            report["outstanding"].insert(0, "Fewer than the configured minimum shared historical sessions")
        for horizon in config.horizons:
            LOGGER.info("train_and_evaluate", extra={"horizon": horizon})
            split = chronological_split(features, horizon, embargo_sessions=config.embargo_sessions,
                                        holdout_sessions=config.holdout_sessions)
            pattern = PatternEngine(seed=config.seed).fit(split.train)
            prepared = features.copy()
            prepared["detected_pattern"] = pattern.predict(prepared)
            joblib.dump(pattern, run_dir / f"patterns_{horizon}m.joblib")
            diagnostic = validation_diagnostics(
                prepared, FEATURE_COLUMNS, horizon, seed=config.seed,
                embargo_sessions=config.embargo_sessions,
                holdout_sessions=config.holdout_sessions, permutations=config.diagnostic_permutations)
            report["validation_diagnostics"][str(horizon)] = diagnostic
            write_json(run_dir / f"validation_diagnostics_{horizon}m.json", diagnostic)

            def freeze(model, selection_report, *, _horizon=horizon, _split=split):
                # Persist the validation selection before any final-test predictions.
                joblib.dump(model, run_dir / f"model_{_horizon}m.joblib")
                write_json(run_dir / f"frozen_{_horizon}m.json", {
                    "model_version": model.fingerprint, "selected_model": model.selected_name,
                    "frozen_at": datetime.now(UTC).isoformat(),
                    "holdout_evaluated": False, "split": _split.metadata,
                    "selection": selection_report,
                })

            result = train_and_evaluate(prepared, FEATURE_COLUMNS, horizon=horizon,
                                        seed=config.seed, confidence_threshold=config.confidence_threshold,
                                        movement_threshold_bps=config.movement_threshold_bps,
                                        embargo_sessions=config.embargo_sessions,
                                        holdout_sessions=config.holdout_sessions, bootstrap_samples=config.bootstrap_samples, data_mode=mode,
                                        freeze_callback=freeze)
            report["walk_forward"] = report.get("walk_forward", {})
            report["walk_forward"][str(horizon)] = walk_forward_evaluate(
                prepared, FEATURE_COLUMNS, horizon=horizon, seed=config.seed,
                confidence_threshold=config.confidence_threshold,
                movement_threshold_bps=config.movement_threshold_bps,
                holdout_sessions=config.holdout_sessions, embargo_sessions=config.embargo_sessions, data_mode=mode)
            result.report["regimes"] = evaluate_regimes(
                split.train, prepared, result.predictions, config.confidence_threshold)
            result.predictions["prediction_context"] = "HISTORICAL_REPLAY"
            result.predictions.to_csv(run_dir / f"predictions_{horizon}m.csv", index=False)
            write_json(run_dir / f"evaluation_{horizon}m.json", result.report)
            report["horizons"][str(horizon)] = result.report
            report["patterns"][str(horizon)] = {
                "validation": pattern.summarize(split.validation, horizon),
                "test": pattern.summarize(split.test, horizon)}
            for delay in config.delay_bars:
                for cost in config.cost_bps_per_side:
                    backtest = run_backtest(verified.frame, result.predictions, horizon,
                                             cost_bps_per_side=cost,
                                             slippage_bps_per_side=config.slippage_bps_per_side,
                                             delay_bars=delay)
                    name = f"backtest_{horizon}m_cost{cost:g}_delay{delay}"
                    backtest.ledger.to_csv(run_dir / f"{name}_ledger.csv", index=False)
                    backtest.skipped.to_csv(run_dir / f"{name}_skipped.csv", index=False)
                    backtest.equity_curve.to_csv(run_dir / f"{name}_equity.csv", index=False)
                    report["backtests"].append(backtest.summary)
        write_json(run_dir / "report.json", report)
        audit = audit_run(run_dir)
        write_json(run_dir / "artifact_audit.json", audit)
        report["artifact_audit"] = audit
        write_json(run_dir / "report.json", report)
        if audit["status"] != "PASS":
            raise RuntimeError(f"Saved-artifact audit failed: {audit['failures']}")
        (run_dir / "SUMMARY.md").write_text(_run_summary(report))
        write_json(run_dir / "status.json", {"status": "COMPLETED", "research_status": report["research_status"]})
        return run_dir
    except Exception as exc:
        if isinstance(exc, DataValidationError):
            write_json(run_dir / "data_quality.json", exc.report)
        write_json(run_dir / "status.json", {"status": "FAILED", "error_type": type(exc).__name__,
                                             "error": str(exc)})
        raise


def run_demo(*, sessions=30, workspace=".", config=None):
    config = config or EngineConfig()
    root = Path(workspace).resolve()
    folder = root / "data" / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    bars = generate_bars(sessions=sessions, symbols=config.symbols, seed=config.seed)
    filename = f"fixture_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.csv"
    path = folder / filename
    bars.to_csv(path, index=False, float_format="%.12f")
    provenance = {"data_mode": "SYNTHETIC", "source": "TarangaTrace seeded Gaussian random walk",
                  "authorization": "Internally generated software test fixture",
                  "timestamp_convention": "bar_end", "corporate_actions": "None: artificial prices",
                  "calendar": "Synthetic business dates, NOT an official NSE holiday calendar",
                  "seed": config.seed, "generator_version": __version__}
    return run_experiment(path, provenance=provenance,
                          approved_sessions=bars.timestamp.dt.strftime("%Y-%m-%d").unique(),
                          workspace=root, config=config)
