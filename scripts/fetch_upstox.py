"""Download Upstox one-minute candles into a local, ignored research directory."""
import argparse
import hashlib
import json
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INSTRUMENTS = {"RELIANCE": "INE002A01018", "INFY": "INE009A01021", "HDFCBANK": "INE040A01034"}
TOKEN_NAME = "UPSTOX_ANALYTICS_TOKEN"


def read_token():
    token = os.environ.get(TOKEN_NAME)
    path = ROOT / ".env"
    if not token and path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == TOKEN_NAME:
                token = value.strip().strip("\"'")
    if not token:
        raise ValueError(f"Set {TOKEN_NAME} locally to fetch historical candles")
    return token


def fetch(start, end, token):
    if end < start:
        raise ValueError("End date precedes start date")
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="upstox-", dir=folder))
    chunks, sources = [], []
    for symbol, isin in INSTRUMENTS.items():
        day = start
        while day <= end:
            last = min(day + timedelta(days=27), end)
            url = (f"https://api.upstox.com/v3/historical-candle/{quote('NSE_EQ|' + isin, safe='')}"
                   f"/minutes/1/{last}/{day}")
            response = requests.get(url, headers={"Authorization": f"Bearer {token}"},
                                    timeout=30, allow_redirects=False)
            if response.status_code != 200:
                raise ValueError(f"Upstox HTTP {response.status_code} for {symbol} {day} through {last}")
            raw = response.content
            name = f"{symbol}_{day}_{last}.json"
            (output / name).write_bytes(raw)
            body = json.loads(raw)
            if body.get("status") != "success":
                raise ValueError(f"Unexpected Upstox response for {symbol}")
            sources.append({"symbol": symbol, "url": url, "file": name,
                            "sha256": hashlib.sha256(raw).hexdigest()})
            for stamp, opening, high, low, close, volume, _ in body["data"]["candles"]:
                ts = pd.Timestamp(stamp)
                if ts.tzinfo is None:
                    raise ValueError("Expected a timestamp with an explicit timezone")
                chunks.append((ts.tz_convert("Asia/Kolkata") + pd.Timedelta(minutes=1),
                               symbol, opening, high, low, close, volume))
            day = last + timedelta(days=1)
    frame = pd.DataFrame(chunks, columns=["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    if set(frame.symbol) != set(INSTRUMENTS) or frame.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Missing instrument coverage or duplicate candle timestamps")
    frame.sort_values(["symbol", "timestamp"]).to_csv(output / "bars.csv", index=False)
    (output / "sources.json").write_text(json.dumps(sources, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    try:
        print(fetch(args.start, args.end, read_token()))
    except (ValueError, requests.RequestException) as error:
        parser.exit(1, f"{error}\n")
