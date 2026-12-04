"""Download Upstox one-minute candles into a local, ignored research directory."""
import argparse
from datetime import date
from pathlib import Path

from tarangatrace.ingestion.csv_source import read_calendar
from tarangatrace.ingestion.upstox import fetch_history, read_token

ROOT = Path(__file__).resolve().parents[1]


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
        print(fetch_history(args.start, args.end, read_token(ROOT), workspace=ROOT, sessions=sessions))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
