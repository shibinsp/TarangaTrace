"""A saved run must detect ledger tampering after successful replay."""
import json

import pandas as pd

from tarangatrace.config import EngineConfig
from tarangatrace.pipeline import run_demo
from tarangatrace.validation import audit_run


def test_saved_run_audit_recomputes_trade_arithmetic_and_detects_tampering(tmp_path):
    config = EngineConfig(symbols=("RELIANCE",), horizons=(5,), confidence_threshold=0.0,
                          cost_bps_per_side=(5.0,), delay_bars=(0,),
                          bootstrap_samples=0, diagnostic_permutations=0)
    run_dir = run_demo(sessions=12, workspace=tmp_path, config=config)
    report = json.loads((run_dir / "report.json").read_text())
    assert report["artifact_audit"]["status"] == "PASS"
    assert report["backtests"][0]["number_of_trades"] > 0
    ledger_path = run_dir / "backtest_5m_cost5_delay0_ledger.csv"
    ledger = pd.read_csv(ledger_path)
    ledger.loc[0, "net_return"] += 0.01
    ledger.to_csv(ledger_path, index=False)
    audit = audit_run(run_dir)
    assert audit["status"] == "FAIL"
    assert any("independently recalculated net returns" in item for item in audit["failures"])
