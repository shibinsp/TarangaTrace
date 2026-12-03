"""Download Upstox one-minute candles into a local, ignored research directory."""
import argparse
import hashlib
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from tarangatrace.ingestion.csv_source import read_calendar
from tarangatrace.ingestion.upstox import INSTRUMENTS, candle_rows, read_token
from tarangatrace.validation import validate_bars

ROOT = Path(__file__).resolve().parents[1]


def fetch(start, end, token, *, sessions=None):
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
            chunks.extend(candle_rows(body, symbol))
            day = last + timedelta(days=1)
    frame = pd.DataFrame(chunks, columns=["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    if set(frame.symbol) != set(INSTRUMENTS) or frame.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Missing instrument coverage or duplicate candle timestamps")
    (output / "sources.json").write_text(json.dumps(sources, indent=2))
    frame = frame.sort_values(["symbol", "timestamp"])
    if sessions is not None:
        checked = validate_bars(frame, symbols=INSTRUMENTS, approved_sessions=sessions)
        (output / "data_quality.json").write_text(json.dumps(checked.report, indent=2))
        pd.DataFrame({"session": sorted(sessions)}).to_csv(output / "calendar.csv", index=False)
    frame.to_csv(output / "bars.csv", index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--calendar", type=Path, help="Derive the date range and validate every expected session")
    args = parser.parse_args()
    try:
        sessions = None
        if args.calendar:
            if args.start or args.end:
                parser.error("Choose --calendar or the --start and --end pair")
            sessions = read_calendar(args.calendar)
            dates = [date.fromisoformat(day) for day in sessions]
            args.start, args.end = min(dates), max(dates)
        elif not args.start or not args.end:
            parser.error("Supply --calendar or both --start and --end")
        print(fetch(args.start, args.end, read_token(ROOT), sessions=sessions))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
