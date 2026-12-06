"""Local research CLI with optional read-only Upstox candle imports."""
import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from . import paper
from .config import EngineConfig
from .ingestion.csv_source import read_calendar, read_provenance
from .pipeline import run_demo, run_experiment
from .validation import audit_run, validate_bars


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"level": record.levelname, "event": record.getMessage(), "logger": record.name}
        for key in ("horizon", "run_dir", "data_mode"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description="TarangaTrace market research engine — no live trading")
    parser.add_argument("--config", type=Path, help="JSON experiment config (defaults are pre-registered)")
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="Root for data/report outputs")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run a clearly labeled synthetic software demonstration")
    demo.add_argument("--sessions", type=int, default=30)
    audit = sub.add_parser("audit", help="Recheck a trusted local run's saved artifacts")
    audit.add_argument("--run-dir", type=Path, required=True)
    paper_actions = {"paper-record": paper.record, "paper-score": paper.score, "paper-watch": paper.watch}
    for name in paper_actions:
        paper_command = sub.add_parser(name, help="Record or evaluate forward five-minute forecasts")
        paper_command.add_argument("--run-dir", type=Path, required=True)
        if name == "paper-score":
            paper_command.add_argument("--csv", type=Path, required=True)
            paper_command.add_argument("--capital", type=float, default=100000.0, help="Starting paper cash in INR")
        else:
            source = paper_command.add_mutually_exclusive_group(required=True)
            source.add_argument("--csv", type=Path)
            source.add_argument("--upstox", action="store_true", help="Fetch completed Upstox candles")
        paper_command.add_argument("--calendar", type=Path, required=True)
    for name in ("run", "validate"):
        command = sub.add_parser(name, help="Research run" if name == "run" else "Validate a canonical CSV")
        command.add_argument("--csv", type=Path, required=True)
        command.add_argument("--calendar", type=Path, required=True,
                             help="CSV with one 'session' column of approved YYYY-MM-DD dates")
        if name == "run":
            command.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args(argv)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.getLogger("tarangatrace").setLevel(logging.INFO)
    logging.getLogger("tarangatrace").handlers = [handler]
    config = EngineConfig.load(args.config) if args.config else EngineConfig()
    try:
        if args.command == "demo":
            result = run_demo(sessions=args.sessions, workspace=args.workspace, config=config)
        elif args.command == "run":
            result = run_experiment(args.csv, provenance=read_provenance(args.provenance),
                                    approved_sessions=read_calendar(args.calendar),
                                    workspace=args.workspace, config=config)
        elif args.command in paper_actions:
            action = paper_actions[args.command]
            options = {"capital": args.capital} if args.command == "paper-score" else {}
            result = action(args.run_dir, args.csv, read_calendar(args.calendar), **options)
        elif args.command == "audit":
            result = audit_run(args.run_dir)
            if result["status"] != "PASS":
                raise ValueError(str(result))
        else:
            result = validate_bars(pd.read_csv(args.csv), symbols=config.symbols,
                                    approved_sessions=read_calendar(args.calendar)).report
        print(json.dumps({"status": "OK", "result": str(result) if isinstance(result, Path) else result}, indent=2))
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
