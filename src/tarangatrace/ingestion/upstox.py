"""Upstox minute candles normalized to completed Indian market bar ends."""
import os
from urllib.parse import quote

import pandas as pd
import requests

INSTRUMENTS = {"RELIANCE": "INE002A01018", "INFY": "INE009A01021", "HDFCBANK": "INE040A01034"}
TOKEN_NAME = "UPSTOX_ANALYTICS_TOKEN"


def read_token(root):
    token = os.environ.get(TOKEN_NAME)
    path = root / ".env"
    if not token and path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == TOKEN_NAME:
                token = value.strip().strip("\"'")
    if not token:
        raise ValueError(f"Set {TOKEN_NAME} locally to fetch Upstox candles")
    return token


class SnapshotUnavailable(RuntimeError):
    """A transient transport or provider failure."""


def candle_rows(body, symbol):
    try:
        if body["status"] != "success":
            raise ValueError
        for stamp, opening, high, low, close, volume, _ in body["data"]["candles"]:
            start = pd.Timestamp(stamp)
            if start.tzinfo is None:
                raise ValueError
            end = start.tz_convert("Asia/Kolkata") + pd.Timedelta(minutes=1)
            yield end, symbol, opening, high, low, close, volume
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid Upstox minute candle response for {symbol}") from exc


def intraday(symbols, now, token):
    """Fetch one snapshot per stock and discard any still-forming candles."""
    unknown = set(symbols) - INSTRUMENTS.keys()
    if unknown:
        raise ValueError(f"Missing Upstox instrument mapping for {sorted(unknown)}")
    rows = []
    cutoff = now.floor("min")
    for symbol in symbols:
        instrument = quote("NSE_EQ|" + INSTRUMENTS[symbol], safe="")
        url = f"https://api.upstox.com/v3/historical-candle/intraday/{instrument}/minutes/1"
        try:
            response = requests.get(url, headers={"Authorization": f"Bearer {token}"},
                                    timeout=(3, 6), allow_redirects=False)
        except requests.RequestException:
            raise SnapshotUnavailable(f"Upstox connection failed for {symbol}") from None
        if response.status_code >= 500 or response.status_code == 408:
            raise SnapshotUnavailable(f"Upstox HTTP {response.status_code} for {symbol}")
        if response.status_code != 200:
            raise ValueError(f"Upstox HTTP {response.status_code} for {symbol}. Check data access and limits.")
        try:
            body = response.json()
        except ValueError:
            raise SnapshotUnavailable(f"Unreadable Upstox response for {symbol}") from None
        for row in candle_rows(body, symbol):
            if row[0] <= cutoff:
                rows.append(row)
    frame = pd.DataFrame(rows, columns=["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    return frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
