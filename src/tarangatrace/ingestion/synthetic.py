"""Seeded random-walk development fixture; never represents NSE observations."""
import numpy as np
import pandas as pd


def generate_bars(sessions=30, symbols=("RELIANCE", "INFY", "HDFCBANK"), seed=42,
                  start="2025-01-02"):
    if type(sessions) is not int or sessions < 1:
        raise ValueError("sessions must be a positive integer")
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be nonempty and unique")
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=sessions)
    chunks = []
    for stock_index, symbol in enumerate(symbols):
        price = 1000.0 + 400 * stock_index
        for day in days:
            times = pd.date_range(f"{day:%Y-%m-%d} 09:16", periods=375, freq="min",
                                  tz="Asia/Kolkata")
            returns = rng.normal(0, 0.00065, 375)
            opens = price * np.exp(np.r_[0, np.cumsum(returns[:-1])])
            closes = opens * np.exp(returns)
            excursion = rng.uniform(0.00001, 0.0008, 375)
            chunks.append(pd.DataFrame({
                "timestamp": times, "symbol": symbol, "open": opens,
                "high": np.maximum(opens, closes) * (1 + excursion),
                "low": np.minimum(opens, closes) * (1 - excursion), "close": closes,
                "volume": rng.integers(100, 10000, 375),
            }))
            price = closes[-1] * np.exp(rng.normal(0, 0.002))
    return pd.concat(chunks, ignore_index=True)
