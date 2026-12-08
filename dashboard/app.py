"""Local experiment and paper forecast dashboard."""
import json
import os
import sqlite3
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tarangatrace import paper
from tarangatrace.config import EngineConfig
from tarangatrace.ingestion import upstox


def show_call_breakdown(signals):
    if signals.get("by_side") and signals["calls"]:
        table = pd.DataFrame.from_dict(signals["by_side"], orient="index").rename_axis("Direction")
        st.dataframe(table.style.format({"hit_rate": "{:.2%}"}, na_rep="—"))


def show_paper_scores(run_dir, version, workspace, project, capital):
    st.subheader("Forward accuracy · 5 minutes")
    try:
        calendar = paper.paper_calendar(run_dir, version)
        completed = paper.completed_sessions(calendar)
    except (ValueError, sqlite3.Error) as exc:
        st.error(str(exc))
        return
    if not completed:
        st.info("Scoring opens at 15:30 IST on the first scheduled session.")
        return
    st.caption(f"{len(completed)} of 60 sessions closed · {completed[0]} through {completed[-1]}")
    source = st.selectbox("Completed bars", ["Upload CSV", "Upstox"], key=f"source_{run_dir.name}")
    key = f"score_{run_dir.name}_{completed[-1]}_{source}"
    if source == "Upload CSV":
        upload = st.file_uploader("Bar-end CSV covering all closed paper sessions", type="csv",
                                  key=f"bars_{run_dir.name}")
        if upload is None:
            return
        key += upload.file_id
    else:
        try:
            upstox.read_token(project)
        except (ValueError, OSError) as exc:
            st.info(str(exc))
            return
    key += f"_{capital}"
    if st.button("Score recorded forecasts"):
        st.session_state.pop(key, None)
        try:
            with st.spinner("Checking recorded forecasts against completed bars…"):
                if source == "Upstox":
                    folder = upstox.fetch_history(
                        date.fromisoformat(completed[0]), date.fromisoformat(completed[-1]),
                        upstox.read_token(project), workspace=workspace, sessions=completed,
                        symbols=EngineConfig.load(run_dir / "config.json").symbols)
                    csv = folder / "bars.csv"
                else:
                    upload.seek(0)
                    csv = upload
                st.session_state[key] = paper.score(run_dir, csv, calendar, capital=capital)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
            st.error(str(exc))
    result = st.session_state.get(key)
    if not result:
        return
    st.write("90% target · " + result["target_status"].replace("_", " ").lower())
    st.write(f"{result['recorded']:,} of {result['eligible']:,} eligible forecasts recorded · "
             f"{result['missed']:,} missed")
    if result["target_status"] == "INCOMPLETE_RECORDING":
        st.warning("The 90% test requires complete recording. Accuracy covers only saved forecasts. "
                   "Missed forecasts from closed sessions cannot be recovered.")
    with st.expander("Daily recording coverage", expanded=bool(result["missed"])):
        daily = pd.DataFrame.from_dict(result["per_session"], orient="index").rename_axis("Session")
        st.dataframe(daily.style.format({"accuracy": "{:.2%}"}, na_rep="—"))
    if result["accuracy"] is not None:
        accuracy, baseline, calls = st.columns(3)
        accuracy.metric("Forward accuracy", f"{result['accuracy']:.2%}")
        baseline.metric("Best forward baseline", f"{max(result['baseline_accuracy'].values()):.2%}")
        hit_rate = result["directional_hit_rate"]
        calls.metric("Directional hit rate", "No calls" if hit_rate is None else f"{hit_rate:.2%}")
        signals = result["directional_signals"]
        st.caption(f"{signals['calls']:,} directional calls across {signals['eligible']:,} eligible bars "
                   f"({signals['coverage']:.2%} coverage).")
        show_call_breakdown(signals)
        st.dataframe(pd.DataFrame.from_dict(result["per_symbol"], orient="index").rename_axis("Stock")
                     .style.format({"accuracy": "{:.2%}"}, na_rep="—"))
        intervals = result["bootstrap"]["intervals"]
        if intervals:
            limits = intervals["accuracy"]
            st.caption(f"95% session-bootstrap accuracy interval · {limits['lower']:.2%} to {limits['upper']:.2%}")
        else:
            st.caption("Too few recorded sessions or bootstrap samples to estimate an interval.")
    account = result["account"]
    st.subheader("Virtual account · closed sessions")
    st.caption(f"Simulated whole shares · one-minute entry delay · five-minute holding period · "
               f"{account['cost_bps_per_side']:g} bps costs and {account['slippage_bps_per_side']:g} bps "
               "slippage per side. Only recorded signals can generate trades.")
    cash, pnl, drawdown = st.columns(3)
    cash.metric("Closing cash", f"₹{account['ending_cash_inr']:,.2f}")
    pnl.metric("Net P&L", f"₹{account['net_inr']:,.2f}")
    drawdown.metric("Maximum drawdown", f"{account['maximum_drawdown']:.2%}")
    st.write(f"{account['trades']:,} trades · Gross P&L ₹{account['gross_inr']:,.2f} · "
             f"Costs ₹{account['fees_inr']:,.2f} · Slippage ₹{account['slippage_inr']:,.2f}")
    daily_cash = pd.DataFrame(account["daily"]).set_index("session")
    if len(daily_cash) > 1:
        st.line_chart(daily_cash["balance_inr"], y_label="Closing cash (₹)")
    if account["trades"]:
        ledger = pd.DataFrame(account["ledger"])
        st.dataframe(ledger[["symbol", "direction", "quantity", "entry_timestamp", "exit_timestamp",
                             "entry_price", "exit_price", "net_inr"]], hide_index=True)
        st.download_button("Download virtual trade ledger", ledger.to_csv(index=False),
                           file_name=f"paper_trades_{completed[-1]}.csv", mime="text/csv")
    else:
        st.info("No simulated trades filled for the recorded forecasts.")
    if account["skip_reasons"]:
        with st.expander("Skipped signals"):
            st.dataframe(pd.Series(account["skip_reasons"], name="Count").rename_axis("Reason"))
    st.download_button("Download paper score", json.dumps(result, indent=2),
                       file_name=f"paper_5m_{completed[-1]}.json", mime="application/json")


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
with st.sidebar.expander("Five-minute accuracy test"):
    from tarangatrace.ingestion.csv_source import read_calendar
    from tarangatrace.pipeline import run_experiment

    project = Path(__file__).resolve().parents[1]
    preset = EngineConfig.load(project / "config/accuracy_research.json")
    calendar_path = project / "config/nse_cm_2026_feb_oct.csv"
    sessions = read_calendar(calendar_path)
    st.caption(f"{', '.join(preset.symbols)} · {len(sessions)} sessions · {sessions[0]} to {sessions[-1]}")
    st.write(f"The final {preset.holdout_sessions} sessions starting "
             f"{sessions[-preset.holdout_sessions]} are reserved for scoring.")
    st.download_button("Review session calendar", calendar_path.read_bytes(),
                       file_name=calendar_path.name, mime="text/csv")
    provider = st.selectbox("Historical data source", ["Upload CSV", "Upstox"])
    ready = False
    if provider == "Upstox":
        feed_name = "Upstox Historical Candle V3, NSE equities"
        try:
            upstox.read_token(project)
        except (ValueError, OSError):
            st.info("Set UPSTOX_ANALYTICS_TOKEN in the project .env file, then recheck.")
            st.button("Recheck Upstox configuration")
        else:
            ready = True
            st.caption("Local token configured. Access is checked when the download starts.")
    else:
        upload = st.file_uploader("One-minute bar-end CSV for all three stocks", type="csv")
        feed_name = st.text_input("Provider and feed name").strip()
        ready = bool(upload and feed_name)
    permission = st.text_input("Research and storage permission reference",
                               help="Use a non-secret reference. Keep credentials in .env.").strip()
    adjustments = st.text_input("Price and volume adjustment basis").strip()
    approved = st.checkbox("I reviewed these sessions and have permission to store and research the data.")
    if st.button("Run historical accuracy test", disabled=not (ready and permission and adjustments and approved)):
        metadata = {"data_mode": "BAR", "source": feed_name, "authorization": permission,
                    "authorized_for_research": True, "corporate_actions": adjustments,
                    "timestamp_convention": "bar_end",
                    "normalization": "Upstox candle starts shifted by one minute" if provider == "Upstox"
                                     else "User-supplied bar-end data"}
        try:
            with tempfile.TemporaryDirectory() as folder:
                if provider == "Upstox":
                    with st.spinner("Downloading and checking candles for all three stocks…"):
                        directory = upstox.fetch_history(
                            date.fromisoformat(sessions[0]), date.fromisoformat(sessions[-1]),
                            upstox.read_token(project), workspace=root, sessions=sessions)
                        source = directory / "bars.csv"
                else:
                    source = Path(folder) / "bars.csv"
                    source.write_bytes(upload.getvalue())
                with st.spinner("Training on earlier dates and scoring the reserved sessions…"):
                    new_run = run_experiment(source, provenance=metadata, approved_sessions=sessions,
                                             workspace=root, config=preset)
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
        else:
            st.session_state["experiment"] = new_run / "report.json"
            st.session_state["inspect_page"] = "Overview"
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
                                    "Backtesting", "Hypotheses", "Data quality"], key="inspect_page")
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
        st.subheader("Forward paper recording · 5 minutes")
        day = st.date_input("Session date (IST)", value=pd.Timestamp.now(tz="Asia/Kolkata").date())
        capital = st.number_input("Starting virtual cash (₹)", min_value=1.0, value=100000.0,
                                  step=1000.0, key=f"forward_capital_{run_dir.name}")
        st.button("Refresh recording status")
        try:
            progress = paper.session_progress(run_dir, day.isoformat(), report["horizons"]["5"]["model_version"])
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
            try:
                account = paper.intraday_account(run_dir, day.isoformat(), report["horizons"]["5"]["model_version"],
                                                 capital)
            except (ValueError, sqlite3.Error, OSError) as exc:
                st.warning(str(exc))
            else:
                if account:
                    st.subheader("Intraday virtual account")
                    st.caption(f"Through {account['as_of']} · {account['closed_trades']} closed trades · "
                               "Open P&L includes entry costs. Refresh to read the latest saved bar.")
                    equity, realized, open_pnl = st.columns(3)
                    equity.metric("Paper equity", f"₹{account['equity_inr']:,.2f}")
                    realized.metric("Realized P&L", f"₹{account['realized_inr']:,.2f}")
                    open_pnl.metric("Open P&L", f"₹{account['unrealized_inr']:,.2f}")
                    if account["positions"]:
                        st.dataframe(pd.DataFrame(account["positions"]), hide_index=True)
                    else:
                        st.caption("No open positions at this bar.")
                    if account["pending"]:
                        st.write("Waiting for the entry bar to close")
                        st.dataframe(pd.DataFrame(account["pending"]), hide_index=True)
        show_paper_scores(run_dir, report["horizons"]["5"]["model_version"], root, project, capital)
    from tarangatrace.replay import replay_table

    metadata = json.loads((run_dir / "manifest.json").read_text())["provenance"]
    st.write(f"Price source · {metadata['source']}")
    st.caption(f"Dataset · {bars.session.min()} through {bars.session.max()}")
    test_dates = evaluation["split"]["date_assignment"]["test"]
    if report["data_mode"] == "BAR" and horizon == "5" and len(test_dates) == 60:
        st.subheader("Historical accuracy test")
        selected_test = evaluation["selected_test"]
        best = max(m["accuracy"] for name, m in evaluation["test"].items() if name != "logistic_regression")
        accuracy, baseline, count = st.columns(3)
        accuracy.metric("Forecast accuracy", f"{selected_test['accuracy']:.2%}")
        baseline.metric("Best baseline", f"{best:.2%}")
        count.metric("Forecasts scored", f"{selected_test['observations']:,}")
        st.caption(f"Historical results only · {test_dates[0]} through {test_dates[-1]}. "
                   "See Model comparison for uncertainty and directional calls.")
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
        show_call_breakdown(signals)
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
