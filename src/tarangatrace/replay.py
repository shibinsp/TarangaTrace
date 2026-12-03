"""Summarize a completed replay using its frozen selection and saved ledger."""
import numpy as np
import pandas as pd

from .models.evaluation import CLASS_ORDER


def replay_table(run_dir, evaluation, scenario):
    horizon = evaluation["horizon_minutes"]
    forecasts = pd.read_csv(run_dir / f"predictions_{horizon}m.csv")
    name = f"backtest_{horizon}m_cost{scenario['cost_bps_per_side']:g}_delay{scenario['delay_bars']}"
    ledger = pd.read_csv(run_dir / f"{name}_ledger.csv")
    prior = np.array([evaluation["training_class_counts"][c] + 1 for c in CLASS_ORDER])
    prior = prior / prior.sum()
    records = []
    for symbol, part in forecasts.groupby("symbol", sort=True):
        actual = np.array([CLASS_ORDER.index(c) for c in part.actual_direction])
        probabilities = part[["p_down", "p_flat", "p_up"]].to_numpy()
        model_loss = -np.log(np.clip(probabilities[np.arange(len(part)), actual], 1e-15, 1)).mean()
        baseline_loss = -np.log(prior[actual]).mean()
        calls = part.loc[part.direction.isin(["UP", "DOWN"])]
        trades = ledger.loc[ledger.symbol.eq(symbol)]
        records.append({"Stock": symbol, "Model loss": model_loss, "Baseline loss": baseline_loss,
                        "Directional calls": len(calls), "Flat": part.direction.eq("FLAT").sum(),
                        "Abstained": part.direction.eq("ABSTAIN").sum(),
                        "Directional accuracy (%)": 100 * calls.direction.eq(calls.actual_direction).mean(),
                        "Trades": len(trades), "Net P&L per ₹100,000": 100000 * trades.portfolio_net_pnl.sum()})
    return pd.DataFrame(records)
