"""Research execution simulations; no broker integration or live orders."""
from .engine import BacktestResult, run_backtest

__all__ = ["BacktestResult", "run_backtest"]
