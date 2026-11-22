"""Risk summaries for a fixed initial-capital, equal-symbol allocation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_risk(equity: pd.DataFrame, ledger: pd.DataFrame) -> dict:
    if equity.empty:
        return {"maximum_drawdown": 0.0, "session_sharpe_annualized": None,
                "sharpe_status": "no equity observations", "exposure": 0.0}
    values = equity["equity"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(np.r_[1.0, values])[1:]
    drawdown = (values - peaks) / peaks
    session_closes = equity.groupby("session", sort=True)["equity"].last()
    daily_pnl = session_closes.diff()
    daily_pnl.iloc[0] = session_closes.iloc[0] - 1
    sharpe = None
    status = "requires at least 30 sessions and nonzero daily P&L variance"
    if len(daily_pnl) >= 30 and daily_pnl.std(ddof=1) > 0:
        sharpe = float(np.sqrt(252) * daily_pnl.mean() / daily_pnl.std(ddof=1))
        status = "fixed-initial-capital daily P&L; 252-session annualization assumption"
    return {"maximum_drawdown": float(-drawdown.min()), "session_sharpe_annualized": sharpe,
            "sharpe_status": status, "risk_sessions": len(session_closes),
            "exposure": float(equity["exposure"].mean()),
            "equity_sampling": "one-minute closes, with entry and exit costs; intrabar extremes unavailable",
            "daily_pnl_on_initial_capital": {str(day): float(value) for day, value in daily_pnl.items()}}
