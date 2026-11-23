#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/streamlit ]; then
  echo "Install the dashboard dependencies using the README, then rerun scripts/start.sh." >&2
  exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/streamlit run dashboard/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false "$@"
