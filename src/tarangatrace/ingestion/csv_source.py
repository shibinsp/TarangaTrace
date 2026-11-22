"""Content-addressed raw input copies. Source bytes are never normalized in place."""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_csv(path, raw_directory, provenance):
    source = Path(path).resolve()
    mode = provenance.get("data_mode")
    if mode not in ("BAR", "SYNTHETIC"):
        raise ValueError("CSV pipeline supports BAR or SYNTHETIC; QUOTE and EVENT need adapters")
    required = ("source", "authorization", "timestamp_convention", "corporate_actions")
    if any(not isinstance(provenance.get(k), str) or not provenance[k].strip() for k in required):
        raise ValueError(f"Nonempty provenance fields required: {required}")
    if provenance["timestamp_convention"] != "bar_end":
        raise ValueError("Input must be normalized explicitly to bar_end before ingestion")
    if mode == "BAR" and provenance.get("authorized_for_research") is not True:
        raise ValueError("Provenance must explicitly confirm authorized_for_research=true")
    digest = sha256_file(source)
    raw_dir = Path(raw_directory)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{digest}.csv"
    if target.exists():
        if sha256_file(target) != digest:
            raise ValueError("Existing content-addressed raw copy was modified")
    else:
        with source.open("rb") as original, target.open("xb") as copy:
            shutil.copyfileobj(original, copy)
        if sha256_file(target) != digest:
            target.unlink()
            raise ValueError("Source changed while copying; retry with a stable export")
        target.chmod(0o444)
    # Provenance is per run: identical bytes may legitimately have different metadata.
    manifest = {"sha256": digest, "raw_path": str(target.resolve()),
                "source_filename": source.name, "bytes": target.stat().st_size,
                "provenance": dict(provenance)}
    return pd.read_csv(target), manifest


def read_calendar(path):
    frame = pd.read_csv(path, dtype=str)
    if list(frame.columns) != ["session"] or frame.session.isna().any():
        raise ValueError("Calendar CSV must have exactly one column: session (YYYY-MM-DD)")
    if frame.session.duplicated().any() or frame.empty:
        raise ValueError("Calendar must contain unique dates and must not be empty")
    return frame.session.tolist()


def read_provenance(path):
    return json.loads(Path(path).read_text())
