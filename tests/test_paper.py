"""Exercise the paper CLI with synthetic fixtures and a controlled clock."""
import json
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from tarangatrace import paper
from tarangatrace.cli import main
from tarangatrace.config import EngineConfig
from tarangatrace.ingestion import generate_bars, upstox
from tarangatrace.pipeline import run_experiment


@pytest.mark.parametrize("provider", ["csv", "upstox"])
def test_paper_record_and_score(tmp_path, monkeypatch, capsys, provider):
    # Force directional calls in one fixture to exercise account settlement.
    controls = {"confidence_threshold": 0.0, "movement_threshold_bps": 1.0} if provider == "upstox" else {}
    config = EngineConfig(symbols=("INFY", "RELIANCE"), horizons=(5,), diagnostic_permutations=0,
                          **controls,
                          bootstrap_samples=20, cost_bps_per_side=(5,), delay_bars=(0,))
    history = generate_bars(sessions=12, symbols=config.symbols)
    source = tmp_path / "bars.csv"
    history.to_csv(source, index=False)
    run = run_experiment(source, workspace=tmp_path, config=config,
                         approved_sessions=history.timestamp.dt.strftime("%Y-%m-%d").unique(),
                         provenance={"data_mode": "BAR", "source": "unit test fixture",
                                     "authorization": "test only", "authorized_for_research": True,
                                     "timestamp_convention": "bar_end", "corporate_actions": "none"})
    days = pd.bdate_range("2025-03-03", periods=60).strftime("%Y-%m-%d").tolist()
    calendar = tmp_path / "dates.csv"
    pd.DataFrame({"session": days}).to_csv(calendar, index=False)
    bars = generate_bars(sessions=1, symbols=config.symbols, start=days[0])
    clock = pd.Timestamp("2025-03-03 09:36:01", tz="Asia/Kolkata")
    monkeypatch.setattr(paper, "_now", lambda: clock)
    args = ["--run-dir", str(run), "--csv", str(source), "--calendar", str(calendar)]
    bars.to_csv(source, index=False)
    with pytest.raises(ValueError, match="completed minute"):
        paper.record(run, source, days)
    bars[bars.timestamp <= clock].to_csv(source, index=False)
    main(["paper-record", *args])
    saved = json.loads(capsys.readouterr().out)["result"]
    assert len(saved["forecasts"]) == 2
    assert paper.record(run, source, days) == saved
    with pytest.raises(ValueError, match="calendar and model"):
        paper.record(run, source, days[:-1] + ["2025-12-31"])
    clock += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="completed minute"):
        paper.record(run, source, days)
    with pytest.raises(ValueError, match="completed paper session"):
        paper.score(run, source, days)
    clock = clock.replace(hour=15, minute=24, second=55)
    waits = []

    def advance(seconds):
        nonlocal clock
        waits.append(seconds)
        clock += pd.Timedelta(seconds=seconds)
        if 25 <= clock.minute <= 30:
            bars[bars.timestamp <= clock].to_csv(source, index=False)

    monkeypatch.setattr(paper, "sleep", advance)
    if provider == "upstox":
        monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "fixture")
        calls = []

        def get(url, **kwargs):
            calls.append(url)
            assert kwargs["allow_redirects"] is False
            if len(calls) == 1:
                raise upstox.requests.Timeout()
            symbol = next(key for key, isin in upstox.INSTRUMENTS.items() if isin in url)
            rows = bars[bars.symbol == symbol].sort_values("timestamp", ascending=False)
            candles = [[(r.timestamp - pd.Timedelta(minutes=1)).isoformat(), r.open, r.high,
                        r.low, r.close, r.volume, 0] for r in rows.itertuples()]
            response = upstox.requests.Response()
            response.status_code = 200
            response._content = json.dumps({"status": "success", "data": {"candles": candles}}).encode()
            return response

        monkeypatch.setattr(upstox.requests, "get", get)
        main(["paper-watch", "--run-dir", str(run), "--upstox", "--calendar", str(calendar)])
        assert len(calls) == 13
        assert all("/intraday/NSE_EQ%7C" in url and url.endswith("/minutes/1") for url in calls)
    else:
        main(["paper-watch", *args])
    session = json.loads(capsys.readouterr().out)["result"]
    assert waits == ([3, 2] if provider == "csv" else [5]) + [60] * 6
    assert session["recorded_minutes"] == 2
    assert session["missed_minutes"] == 348
    assert session["missing"][0] == "09:37"
    assert session["missing"][-1] == "15:24"
    assert len(session["forecasts"]) == 2
    assert paper.watch(run, source, days) == session
    clock = clock.replace(hour=16)
    bars.to_csv(source, index=False)
    main(["paper-score", *args])
    result = json.loads(capsys.readouterr().out)["result"]
    account = result["account"]
    marked = paper.intraday_account(run, days[0], result["model_version"])
    assert marked["equity_inr"] == pytest.approx(account["ending_cash_inr"])
    assert marked["closed_trades"] == account["trades"]
    assert not marked["positions"] and not marked["pending"]
    assert account["starting_cash_inr"] == 100000
    if provider == "upstox":
        assert account["trades"] > 0
    assert account["trades"] + sum(account["skip_reasons"].values()) == 4
    repeat = paper.score(run, source, days)
    assert repeat["account"] == account
    with closing(sqlite3.connect(run / "paper_5m.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 1
    assert result["recorded"] == 4 and result["missed"] == 696
    assert result["completed_sessions"] == 1
    assert result["bootstrap"]["intervals"] is None
    assert result["accuracy"] in (0, 0.25, 0.5, 0.75, 1)
    assert result["target_status"] == "INCOMPLETE_RECORDING"
    assert result["per_session"][days[0]]["missed"] == 696
    assert result["per_session"][days[0]]["accuracy"] == result["accuracy"]
    assert result["directional_signals"]["coverage"] == result["directional_calls"] / 700
    assert paper.paper_calendar(run, result["model_version"]) == days
    assert result["first_session"] == result["last_session"] == days[0]
    assert set(result["per_symbol"]) == set(config.symbols)
    assert sum(stock["correct"] for stock in result["per_symbol"].values()) == result["accuracy"] * 4
    assert all(stock["recorded"] == 2 for stock in result["per_symbol"].values())

    clock += pd.Timedelta(days=1)
    second_day = generate_bars(sessions=1, symbols=config.symbols, start=days[1])
    combined = tmp_path / "two_days.csv"
    pd.concat([bars, second_day]).to_csv(combined, index=False)
    later = paper.score(run, combined, days)
    assert later["per_session"][days[1]] == {
        "eligible": 700, "recorded": 0, "missed": 700, "correct": 0, "accuracy": None}
    assert later["account"]["ending_cash_inr"] == account["ending_cash_inr"]
    assert later["account"]["daily"][-1]["net_inr"] == 0
    assert later["accuracy"] == result["accuracy"]
    assert later["recording_coverage"] == 4 / 1400


def test_target_requires_complete_coverage_and_both_interval_bounds():
    config = EngineConfig(holdout_sessions=60, bootstrap_samples=2000)
    summary = {"completed_sessions": 60, "missed": 0, "eligible": 63000}
    good = {"session_blocks": 60, "samples": 2000, "intervals": {
        "accuracy": {"lower": .90}, "accuracy_gain_over_best_baseline": {"lower": .01}}}
    tied = {**good, "intervals": {**good["intervals"], "accuracy_gain_over_best_baseline": {"lower": 0}}}
    assert paper._target_status(good, good, summary, config) == "NUMERICAL_CRITERIA_MET"
    assert paper._target_status(good, good, {**summary, "completed_sessions": 1}, config) == "IN_PROGRESS"
    assert paper._target_status(good, tied, summary, config) == "TARGET_MISSED"
    assert paper._target_status(tied, good, summary, config) == "TARGET_MISSED"
    assert paper._target_status(good, good, {**summary, "missed": 1}, config) == "INCOMPLETE_RECORDING"
