"""Render every report page against a completed local synthetic run."""
from pathlib import Path

import pytest

pytest.importorskip("plotly")
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from tarangatrace.config import EngineConfig
from tarangatrace.pipeline import run_demo


def test_dashboard_pages_render_saved_run_without_errors(tmp_path, monkeypatch):
    run_demo(sessions=12, workspace=tmp_path, config=EngineConfig(
        symbols=("RELIANCE",), horizons=(5,), confidence_threshold=0.0,
        cost_bps_per_side=(5.0,), delay_bars=(0,),
        bootstrap_samples=0, diagnostic_permutations=0))
    # The pipeline writes report.json before the final audit completes.
    incomplete = tmp_path / "reports" / "runs" / "zzz-in-progress"
    incomplete.mkdir()
    (incomplete / "report.json").write_text("{}")
    (incomplete / "status.json").write_text('{"status":"RUNNING"}')
    monkeypatch.setenv("TARANGATRACE_WORKSPACE", str(tmp_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard" / "app.py",
                            default_timeout=30).run()
    assert not app.exception
    assert app.warning  # Clearly labeled as a synthetic software demonstration.
    for page in ("Overview", "Candles", "Market decoder", "Patterns", "Predictions",
                 "Prediction vs actual", "Market depth", "Model comparison",
                 "Backtesting", "Hypotheses", "Data quality"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
