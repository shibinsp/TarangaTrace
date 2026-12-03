"""Read-only local report explorer. Run from the repository root."""
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="TarangaTrace · Research Engine", layout="wide")
st.title("TarangaTrace")
st.caption("Indian Market Intelligence & Price Discovery · Engine prototype 0.1")
root = Path(os.environ.get("TARANGATRACE_WORKSPACE", Path(__file__).resolve().parents[1]))
runs = []
for path in sorted((root / "reports" / "runs").glob("*/report.json"), reverse=True):
    try:
        status = json.loads((path.parent / "status.json").read_text())
    except (OSError, json.JSONDecodeError):
        continue
    if status.get("status") == "COMPLETED":
        runs.append(path)
with st.sidebar.expander("Import an experiment"):
    with st.form("import_experiment"):
        st.caption("Upload one-minute OHLCV bars, the approved session dates and the source metadata.")
        bars_file = st.file_uploader("Bar-end OHLCV CSV", type="csv")
        dates_file = st.file_uploader("Session calendar CSV", type="csv")
        metadata_file = st.file_uploader("Provenance JSON", type="json")
        submitted = st.form_submit_button("Run experiment")
    if submitted:
        if any(item is None for item in (bars_file, dates_file, metadata_file)):
            st.error("Select all three files to run the experiment.")
        else:
            from tarangatrace.ingestion.csv_source import read_calendar
            from tarangatrace.pipeline import run_experiment

            try:
                metadata = json.loads(metadata_file.getvalue())
                if not isinstance(metadata, dict):
                    raise TypeError("Provenance must be a JSON object.")
                with tempfile.TemporaryDirectory() as folder:
                    calendar = Path(folder) / "calendar.csv"
                    calendar.write_bytes(dates_file.getvalue())
                    source = Path(folder) / "bars" / Path(bars_file.name).name
                    source.parent.mkdir()
                    source.write_bytes(bars_file.getvalue())
                    with st.spinner("Validating bars and running the experiment…"):
                        new_run = run_experiment(source, provenance=metadata,
                                                 approved_sessions=read_calendar(calendar),
                                                 workspace=root)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))
            else:
                st.session_state["experiment"] = new_run / "report.json"
                st.rerun()
if not runs:
    st.info("Create a sample experiment to explore forecasts and backtests for three stocks over 30 synthetic sessions.")
    if st.button("Create sample experiment", type="primary"):
        from tarangatrace.pipeline import run_demo

        try:
            with st.spinner("Generating bars, evaluating forecasts and checking results…"):
                run_demo(workspace=root)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Experiment could not finish. {exc}")
        else:
            st.rerun()
    st.stop()
selected = st.sidebar.selectbox("Saved experiment", runs, key="experiment", format_func=lambda p: p.parent.name)
report = json.loads(selected.read_text())
run_dir = selected.parent
if report["data_mode"] == "SYNTHETIC":
    st.warning("Paper-money backtest · This sample uses generated prices and dates.")
else:
    st.info("Paper-money backtest · Historical prices from the imported dataset.")
st.caption(f"Dataset SHA-256: {report['dataset_sha256']} · Engine {report['engine_version']}")
st.sidebar.write(f"Status: {report['research_status']}")
page = st.sidebar.radio("Inspect", ["Overview", "Candles", "Market decoder", "Patterns", "Predictions",
                                    "Prediction vs actual", "Market depth", "Model comparison",
                                    "Backtesting", "Hypotheses", "Data quality"])
bars = pd.read_parquet(run_dir / "bars.parquet")
if page in ("Candles", "Market decoder", "Predictions", "Prediction vs actual"):
    symbol = st.sidebar.selectbox("Stock", sorted(bars.symbol.unique()))
horizon = st.sidebar.selectbox("Horizon (minutes)", sorted(report["horizons"], key=int))
evaluation = report["horizons"][horizon]
st.sidebar.caption(f"Model: {evaluation['selected_model']}\n\nVersion: {evaluation['model_version']}")
if page in ("Candles", "Market decoder"):
    session = st.sidebar.selectbox("Session", sorted(bars.session.unique(), reverse=True))
    subset = bars.loc[(bars.symbol == symbol) & (bars.session == session)]
if page == "Overview":
    a, b, c = st.columns(3)
    a.metric("Shared sessions", report["sessions"])
    b.metric("Validated bars", f"{report['rows']:,}")
    c.metric("Forecast horizons", ", ".join(report["horizons"]) + " min")
    if (run_dir / "paper_5m.sqlite").exists() and "5" in report["horizons"]:
        from tarangatrace.paper import session_progress

        st.subheader("Forward paper recording · 5 minutes")
        day = st.date_input("Session date (IST)", value=pd.Timestamp.now(tz="Asia/Kolkata").date())
        st.button("Refresh recording status")
        try:
            progress = session_progress(run_dir, day.isoformat(), report["horizons"]["5"]["model_version"])
        except (ValueError, sqlite3.Error) as exc:
            st.info(str(exc))
        else:
            st.write(f"{progress['recorded_minutes']} of 350 minutes recorded · "
                     f"{progress['missed_minutes']} missed")
            if progress["missing"]:
                with st.expander("Missed minutes (IST)"):
                    st.write(", ".join(progress["missing"]))
            if progress["latest"]:
                st.caption(f"Latest completed bar · {progress['latest']}")
                st.dataframe(pd.DataFrame(progress["forecasts"]), hide_index=True)
    from tarangatrace.replay import replay_table

    metadata = json.loads((run_dir / "manifest.json").read_text())["provenance"]
    st.write(f"Price source · {metadata['source']}")
    st.caption(f"Dataset · {bars.session.min()} through {bars.session.max()}")
    test_dates = evaluation["split"]["date_assignment"]["test"]
    st.subheader(f"{horizon}-minute replay")
    st.caption(f"Held-out sessions · {test_dates[0]} through {test_dates[-1]}")
    scenario = next(b for b in report["backtests"] if str(b["horizon_minutes"]) == horizon)
    table = replay_table(run_dir, evaluation, scenario)
    st.dataframe(table, hide_index=True)
    st.caption(f"Lower log loss is better. The baseline uses training class frequencies. "
               f"P&L uses ₹100,000 across all stocks, {scenario['cost_bps_per_side']:g} bps cost "
               f"and {scenario['slippage_bps_per_side']:g} bps slippage per side, with "
               f"{scenario['delay_bars']} bars of delay.")
    st.download_button("Download replay comparison", table.to_csv(index=False),
                       file_name=f"{report['data_mode']}_comparison_{horizon}m.csv", mime="text/csv")
    if "artifact_audit" in report:
        st.caption(f"Saved-artifact audit: {report['artifact_audit']['status']} "
                   f"· {report['artifact_audit']['checks_performed']} checks")
    st.subheader("Research gates still open")
    for item in report["outstanding"]:
        st.write(f"• {item}")
elif page == "Candles":
    figure = go.Figure(go.Candlestick(x=subset.timestamp, open=subset.open, high=subset.high,
                                      low=subset.low, close=subset.close, name=report["data_mode"]))
    figure.update_layout(title=f"{symbol} · {session} · {report['data_mode']}", xaxis_rangeslider_visible=False,
                         yaxis_title="Price (INR; synthetic when indicated)")
    st.plotly_chart(figure, width="stretch")
elif page == "Market decoder":
    features = pd.read_parquet(run_dir / "features.parquet")
    view = features.loc[(features.symbol == symbol) & (features.session == session)]
    st.caption("Candle pressure is a descriptive proxy. It cannot identify aggressive order flow or institutional activity.")
    st.dataframe(view[["timestamp", "close", "behavior", "volume_ratio", "trend_strength", "candle_pressure_proxy", "feature_ready"]], hide_index=True)
elif page == "Patterns":
    pattern = report["patterns"][horizon]["test"]
    st.caption(pattern["method"])
    st.warning(pattern["inference"])
    st.dataframe(pd.DataFrame(pattern["patterns"]), hide_index=True)
elif page in ("Predictions", "Prediction vs actual"):
    predictions = pd.read_csv(run_dir / f"predictions_{horizon}m.csv")
    predictions = predictions.loc[predictions.symbol.eq(symbol)]
    dates = sorted(predictions.session.unique(), reverse=True)
    if dates:
        session = st.sidebar.selectbox("Session", dates)
        predictions = predictions.loc[predictions.session.eq(session)]
    st.caption("Historical held-out forecasts only. ABSTAIN means no signal was issued. Probabilities describe model output, not validated trading confidence.")
    if page == "Predictions":
        cols = ["timestamp", "horizon_minutes", "current_price", "p_up", "p_down", "p_flat",
                "direction", "abstention_reason", "detected_pattern", "model_version", "data_quality_status"]
    else:
        if len(predictions):
            correct = predictions.predicted_direction.eq(predictions.actual_direction).sum()
            flat = predictions.actual_direction.eq("FLAT").sum()
            calls = predictions.direction.isin(["UP", "DOWN"]).sum()
            st.write(f"Correct top-class forecasts: {correct}/{len(predictions)} · "
                     f"Always-FLAT benchmark: {flat}/{len(predictions)} · Directional calls: {calls}")
        cols = ["timestamp", "target_timestamp", "predicted_direction", "direction", "actual_direction"]
    st.dataframe(predictions[cols], hide_index=True)
    if dates:
        st.download_button("Download filtered forecasts", predictions.to_csv(index=False),
                           file_name=f"{report['data_mode']}_{symbol}_{session}_{horizon}m.csv",
                           mime="text/csv")
elif page == "Market depth":
    st.info("No licensed quote/depth dataset is loaded in this BAR run. The synthetic matching simulator and standalone quote analyzer are available in Python.")
elif page == "Model comparison":
    st.caption("All models use identical held-out rows. Selection used validation log loss before test evaluation.")
    columns = ["accuracy", "balanced_accuracy", "f1_macro", "log_loss",
               "brier_multiclass", "coverage", "abstention_rate"]
    frame = pd.DataFrame(evaluation["test"]).T
    st.dataframe(frame[[col for col in columns if col in frame]])
    signals = evaluation.get("directional_signals")
    if signals:
        st.subheader("Directional calls")
        st.write(f"{signals['calls']:,} of {signals['eligible']:,} eligible forecasts issued UP or DOWN "
                 f"({signals['coverage']:.1%} coverage).")
        if signals["calls"]:
            st.write(f"{signals['correct']:,} correct ({signals['hit_rate']:.1%} hit rate).")
        else:
            st.caption("No directional calls were issued. Hit rate is undefined.")
    intervals = evaluation["bootstrap"].get("intervals") or {}
    gain = intervals.get("accuracy_gain_over_best_baseline")
    if gain:
        accuracy = intervals["accuracy"]
        st.write(f"Held-out accuracy {evaluation['selected_test']['accuracy']:.2%} "
                 f"(95% session-bootstrap interval {accuracy['lower']:.2%} to {accuracy['upper']:.2%}).")
        st.write(f"Accuracy gain over the strongest baseline, 95% session-bootstrap interval: "
                 f"{100 * gain['lower']:.2f} to {100 * gain['upper']:.2f} percentage points.")
    st.json(evaluation["bootstrap"], expanded=False)
    st.json(evaluation["split"], expanded=False)
    if "regimes" in evaluation:
        regimes = evaluation["regimes"]
        st.subheader("Held-out forecasts by market condition")
        st.caption(regimes["definition"])
        table = pd.DataFrame.from_dict(regimes["groups"], orient="index")
        st.dataframe(table.reindex(columns=["sessions", "observations", "log_loss", "accuracy", "coverage"]))
    diagnostics = report.get("validation_diagnostics", {}).get(horizon)
    if diagnostics and diagnostics["status"] == "computed":
        st.subheader("Pre-holdout diagnostics")
        st.caption(diagnostics["interpretation"])
        experiment = diagnostics.get("relative_volatility_experiment", {})
        if experiment.get("status") == "computed":
            st.write(f"Time-of-day volatility experiment · {experiment['validation_rows']:,} validation bars")
            st.dataframe(pd.DataFrame({k: experiment[k] for k in ("reference", "candidate")}).T)
        st.dataframe(pd.DataFrame.from_dict(diagnostics["ablations"], orient="index"))
        st.write({"full_feature_validation_log_loss": diagnostics["full_feature_validation_log_loss"],
                  "randomized_label_median_log_loss": diagnostics["negative_control"]["median_validation_log_loss"],
                  "permutations": diagnostics["permutations"]})
elif page == "Backtesting":
    scenarios = [b for b in report["backtests"] if str(b["horizon_minutes"]) == horizon]
    st.caption("Fixed capital equally reserved per stock. Entry uses next bar open; costs, slippage and delay are assumptions. No live orders.")
    cols = ["cost_bps_per_side", "slippage_bps_per_side", "delay_bars", "number_of_trades",
            "net_pnl_on_initial_capital", "win_rate", "maximum_drawdown", "exposure"]
    frame = pd.DataFrame(scenarios)
    st.dataframe(frame[[c for c in cols if c in frame]], hide_index=True)
    scenario = st.selectbox(
        "Execution scenario (all stocks)", scenarios,
        format_func=lambda item: (f"{item['cost_bps_per_side']:g} bps cost per side · "
                                  f"{item['delay_bars']} bar delay"),
    )
    capital = st.number_input("Starting paper balance (₹)", min_value=1.0, value=100000.0,
                              step=1000.0, key="paper_capital")
    net_pnl = capital * scenario["net_pnl_on_initial_capital"]
    pnl_col, balance_col = st.columns(2)
    pnl_col.metric("Simulated profit / loss", f"₹{net_pnl:,.2f}")
    balance_col.metric("Ending paper balance", f"₹{capital + net_pnl:,.2f}")
    st.caption("Balances scale the selected historical simulation using fixed allocations and fractional holdings.")
    predictions = pd.read_csv(run_dir / f"predictions_{horizon}m.csv",
                              usecols=["direction", "abstention_reason"])
    counts = predictions.direction.value_counts().reindex(["UP", "DOWN", "FLAT", "ABSTAIN"], fill_value=0)
    st.subheader("Forecast decisions")
    for column, (direction, count) in zip(st.columns(4), counts.items()):
        column.metric(direction, f"{count:,}")
    st.write(f"{len(predictions):,} forecasts · {scenario['number_of_trades']:,} trades · "
             f"{scenario['skipped_signals']:,} skipped")
    if scenario["skip_reasons"]:
        reasons = pd.Series(scenario["skip_reasons"], name="Forecasts").rename_axis("Skip reason").reset_index()
        reasons["Skip reason"] = reasons["Skip reason"].str.replace("_", " ").str.capitalize()
        st.dataframe(reasons, hide_index=True)
    abstentions = predictions.loc[predictions.direction.eq("ABSTAIN"), "abstention_reason"].value_counts()
    if not abstentions.empty:
        st.caption("Abstentions by reason")
        reasons = abstentions.rename("Forecasts").rename_axis("Reason").reset_index()
        reasons["Reason"] = reasons["Reason"].str.replace("_", " ").str.capitalize()
        st.dataframe(reasons, hide_index=True)
    st.json(scenario, expanded=False)
elif page == "Hypotheses":
    st.dataframe(pd.DataFrame(report["hypotheses"]), hide_index=True)
else:
    st.json(json.loads((run_dir / "data_quality.json").read_text()), expanded=True)
    st.json(json.loads((run_dir / "manifest.json").read_text()), expanded=False)
    if "artifact_audit" in report:
        st.json(report["artifact_audit"], expanded=False)
