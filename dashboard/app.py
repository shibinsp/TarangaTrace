"""Read-only local report explorer. Run from the repository root."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="TarangaTrace · Research Engine", layout="wide")
st.title("TarangaTrace")
st.caption("Indian Market Intelligence & Price Discovery · Engine prototype 0.1")
root = Path(os.environ.get("TARANGATRACE_WORKSPACE", Path(__file__).resolve().parents[1]))
runs = sorted((root / "reports" / "runs").glob("*/report.json"), reverse=True)
if not runs:
    st.info("No completed experiment yet. Run: .venv/bin/python main.py demo")
    st.stop()
selected = st.sidebar.selectbox("Saved experiment", runs, format_func=lambda p: p.parent.name)
report = json.loads(selected.read_text())
run_dir = selected.parent
if report["data_mode"] == "SYNTHETIC":
    st.warning("SYNTHETIC SOFTWARE DEMONSTRATION · Artificial prices and dates. No evidence of market predictability or profitability.")
else:
    st.info("HISTORICAL RESEARCH · These results are incomplete empirical validation, not live forecasts.")
st.caption(f"Dataset SHA-256: {report['dataset_sha256']} · Engine {report['engine_version']}")
st.sidebar.write(f"Status: {report['research_status']}")
page = st.sidebar.radio("Inspect", ["Overview", "Candles", "Market decoder", "Patterns", "Predictions",
                                    "Prediction vs actual", "Market depth", "Model comparison",
                                    "Backtesting", "Hypotheses", "Data quality"])
bars = pd.read_parquet(run_dir / "bars.parquet")
symbol = st.sidebar.selectbox("Stock", sorted(bars.symbol.unique()))
horizon = st.sidebar.selectbox("Horizon (minutes)", sorted(report["horizons"], key=int))
evaluation = report["horizons"][horizon]
st.sidebar.caption(f"Model: {evaluation['selected_model']}\n\nVersion: {evaluation['model_version']}")
session = st.sidebar.selectbox("Session", sorted(bars.session.unique(), reverse=True))
subset = bars.loc[(bars.symbol == symbol) & (bars.session == session)]
if page == "Overview":
    a, b, c = st.columns(3)
    a.metric("Shared sessions", report["sessions"])
    b.metric("Validated bars", f"{report['rows']:,}")
    c.metric("Forecast horizons", ", ".join(report["horizons"]) + " min")
    st.write("Saved runs preserve input hashes, chronological splits, frozen models, forecasts and execution ledgers.")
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
    st.caption("Historical held-out forecasts only. ABSTAIN means no signal was issued. Probabilities describe model output, not validated trading confidence.")
    if page == "Predictions":
        cols = ["timestamp", "horizon_minutes", "current_price", "p_up", "p_down", "p_flat",
                "direction", "abstention_reason", "detected_pattern", "model_version", "data_quality_status"]
    else:
        cols = ["timestamp", "target_timestamp", "predicted_direction", "direction", "actual_direction"]
    st.dataframe(predictions[cols], hide_index=True)
elif page == "Market depth":
    st.info("No licensed quote/depth dataset is loaded in this BAR run. The synthetic matching simulator and standalone quote analyzer are available in Python.")
elif page == "Model comparison":
    st.caption("All models use identical held-out rows. Selection used validation log loss before test evaluation.")
    columns = ["accuracy", "balanced_accuracy", "f1_macro", "log_loss",
               "brier_multiclass", "coverage", "abstention_rate"]
    frame = pd.DataFrame(evaluation["test"]).T
    st.dataframe(frame[[col for col in columns if col in frame]])
    st.json(evaluation["bootstrap"], expanded=False)
    st.json(evaluation["split"], expanded=False)
    diagnostics = report.get("validation_diagnostics", {}).get(horizon)
    if diagnostics and diagnostics["status"] == "computed":
        st.subheader("Pre-holdout diagnostics")
        st.caption(diagnostics["interpretation"])
        st.dataframe(pd.DataFrame.from_dict(diagnostics["ablations"], orient="index"))
        st.write({"full_feature_validation_log_loss": diagnostics["full_feature_validation_log_loss"],
                  "randomized_label_median_log_loss": diagnostics["negative_control"]["median_validation_log_loss"],
                  "permutations": diagnostics["permutations"]})
elif page == "Backtesting":
    scenarios = [b for b in report["backtests"] if str(b["horizon_minutes"]) == horizon]
    st.caption("Fixed capital equally reserved per stock. Entry uses next bar open; costs, slippage and delay are assumptions. No live orders.")
    cols = ["cost_bps_per_side", "slippage_bps_per_side", "delay_bars", "number_of_trades",
            "net_pnl_on_initial_capital", "win_rate", "max_drawdown", "exposure"]
    frame = pd.DataFrame(scenarios)
    st.dataframe(frame[[c for c in cols if c in frame]], hide_index=True)
    st.json(scenarios[0], expanded=False)
elif page == "Hypotheses":
    st.dataframe(pd.DataFrame(report["hypotheses"]), hide_index=True)
else:
    st.json(json.loads((run_dir / "data_quality.json").read_text()), expanded=True)
    st.json(json.loads((run_dir / "manifest.json").read_text()), expanded=False)
    if "artifact_audit" in report:
        st.json(report["artifact_audit"], expanded=False)
