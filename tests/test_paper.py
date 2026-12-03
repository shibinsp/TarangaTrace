"""Exercise the paper CLI with synthetic fixtures and a controlled clock."""
import json

import pandas as pd
import pytest

from tarangatrace import paper
from tarangatrace.cli import main
from tarangatrace.config import EngineConfig
from tarangatrace.ingestion import generate_bars
from tarangatrace.pipeline import run_experiment


def test_paper_record_and_score(tmp_path, monkeypatch, capsys):
    config = EngineConfig(symbols=("INFY", "RELIANCE"), horizons=(5,), diagnostic_permutations=0,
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
        if clock.minute == 25:
            bars[bars.timestamp <= clock].to_csv(source, index=False)

    monkeypatch.setattr(paper, "sleep", advance)
    main(["paper-watch", *args])
    session = json.loads(capsys.readouterr().out)["result"]
    assert waits == [3, 2, 60]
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
    assert result["recorded"] == 4 and result["missed"] == 696
    assert result["completed_sessions"] == 1
    assert result["bootstrap"]["intervals"] is None
    assert result["accuracy"] in (0, 0.25, 0.5, 0.75, 1)
    assert result["target_status"] == "IN_PROGRESS"


def test_target_requires_complete_coverage_and_both_interval_bounds():
    config = EngineConfig(holdout_sessions=60, bootstrap_samples=2000)
    summary = {"completed_sessions": 60, "missed": 0, "eligible": 63000}
    good = {"session_blocks": 60, "samples": 2000, "intervals": {
        "accuracy": {"lower": .90}, "accuracy_gain_over_best_baseline": {"lower": .01}}}
    tied = {**good, "intervals": {**good["intervals"], "accuracy_gain_over_best_baseline": {"lower": 0}}}
    assert paper._target_status(good, good, summary, config) == "NUMERICAL_CRITERIA_MET"
    assert paper._target_status(good, tied, summary, config) == "TARGET_MISSED"
    assert paper._target_status(tied, good, summary, config) == "TARGET_MISSED"
    assert paper._target_status(good, good, {**summary, "missed": 1}, config) == "INCOMPLETE_RECORDING"
