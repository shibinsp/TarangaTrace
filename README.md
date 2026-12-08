# TarangaTrace

TarangaTrace is a local Indian equity market research engine. It validates one-minute OHLCV bars, builds causal candle features, compares simple baselines with logistic regression, evaluates 1- and 5-minute direction labels on chronological dates, and simulates cost-aware next-bar execution. It also provides a synthetic price-time matching engine and a separate analyzer for licensed quote snapshots.

**The engine does not place orders. Synthetic output is a software demonstration, not evidence of market predictability or profitability.** Bar-based simulation cannot establish executable fills, queue position, institution identity, or millisecond behavior.

## Start here

Python 3.11–3.13 is supported.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python '.[dev,dashboard]'
.venv/bin/python main.py demo --sessions 30
.venv/bin/streamlit run dashboard/app.py
```

The demo creates synthetic business dates and Gaussian random-walk prices. Its date sequence is not an NSE holiday calendar. Run `main.py --help` for the CSV research and validation commands.

## How accurate are the predictions?

**Real-market accuracy is unverified.** The figures below come from the 30-session synthetic demo with seed 42, run `20261123T064810455399Z_4b04d43b`. They cover all three symbols on six held-out sessions. A forecast counts as correct when its highest-probability class (`predicted_direction`) matches the observed `UP`, `FLAT` or `DOWN` label (`actual_direction`).

| Forecast horizon | Selected model | Correct / evaluated | Accuracy | Training-frequency baseline | Final signal |
| --- | --- | ---: | ---: | ---: | --- |
| 1 minute | Class frequency | 3,612 / 6,372 | 56.69% | 56.69% | FLAT on every row |
| 5 minutes | Logistic regression | 2,357 / 6,300 | 37.41% | 37.25% | ABSTAIN on every row |

The one-minute model scored 56.69% by predicting FLAT every time. At five minutes the model gained 0.16 percentage points in accuracy over the baseline, but its test log loss was slightly worse (1.08766 versus 1.08685, lower is better). Neither horizon issued an UP or DOWN signal after the decision rules ran, so the directional-signal hit rate is undefined. These results establish no trading edge.

### Research plan for a 90% accuracy target

Whether 90% is achievable on real bars is unknown. The proposed first experiment targets **five-minute, three-class forecast accuracy across every eligible bar** for RELIANCE, INFY and HDFCBANK. Five minutes gives one primary result to evaluate. Report the one-minute horizon separately. Keep the existing 5 basis point movement threshold fixed throughout the experiment.

| Stage | Work and decision |
| --- | --- |
| 1. Establish a real-data baseline | Obtain authorized one-minute bars, the session calendar and provenance described below. Aim for a year of shared sessions and reserve the newest 60 sessions before exploring outcomes. Validate the bars and spot-check labels against source closes at the forecast and target times. |
| 2. Find repeatable errors | On earlier dates, run chronological walk-forward evaluations with the session embargo. Compare class-frequency, always-FLAT and logistic predictions on identical rows. Inspect the confusion matrix and UP/DOWN recall by stock, time of day and volatility. Pick one repeated error to investigate. |
| 3. Test a specific improvement | For example, if the model repeatedly calls volatile bars FLAT, compare the baseline with a version that adds trailing volatility relative to the same time of day in prior sessions. Build features using only information available at forecast time. Test one change at a time, record failed experiments, and retain changes only when gains recur across validation windows. Run the existing shuffled-label and feature-removal checks before freezing the model. |
| 4. Score the frozen forecast | Record the data hash, features, settings and model version. Score the reserved dates once. Publish correct/total, the class distribution, balanced accuracy, directional recall and baseline scores. Estimate a 95% interval for accuracy and for improvement over the strongest baseline by resampling whole sessions jointly across stocks. |
| 5. Confirm prospectively | Log timestamped forecasts with the frozen model during the next 60 paper sessions, then score them after outcomes arrive. Report the historical and forward results separately. A revision after seeing either result starts a new experiment with fresh evaluation dates. |

To run the test from the dashboard, open **Five-minute accuracy test** in the sidebar. Review the February–October 2026 session calendar, then choose **Upload CSV** or **Upstox**. The CSV must cover all three stocks and use bar-end timestamps. Upstox reads `UPSTOX_ANALYTICS_TOKEN` from the local project `.env` or process environment. Enter the permission reference and corporate-action treatment, confirm the session and data permissions, then select **Run historical accuracy test**. The dashboard saves the run locally and opens **Overview** with accuracy, the strongest baseline and the forecast count. Select **Model comparison** to inspect confidence intervals.

Run the historical evaluation from the command line with the five-minute research preset after setting aside your development data and freezing the experiment settings:

```bash
.venv/bin/python main.py --config config/accuracy_research.json run \
  --csv bars.csv --calendar calendar.csv --provenance provenance.json
```

The preset reserves the latest 60 shared sessions and uses 2,000 whole-session bootstrap samples. Each sample compares the selected forecast with the highest accuracy among majority, frequency, persistence and no-change forecasts on the same rows. Read the paired gain interval and directional call counts under **Model comparison** or in `evaluation_5m.json`. The same page compares logistic regression with and without relative volatility on identical validation bars. The candidate divides ten-bar volatility by its mean at the same stock and minute across up to 20 earlier observations, requiring at least five. This diagnostic does not change model selection. The historical command scores its holdout on each run. Use an export ending before the reserved dates for exploratory runs. The forward paper period requires separately logged forecasts.

**Proposed success rule.** Claim support for 90% only if the lower endpoint of the accuracy interval reaches 90% and the lower endpoint for improvement over baseline exceeds zero, on both the reserved and forward periods. If the rule fails, publish the measured result and revisit the errors on development dates. The session counts and gates above are proposed research settings.

**If the goal is 90% correct buy/sell calls**, track that as a separate experiment. Directional hit rate is correct UP/DOWN calls divided by all issued UP/DOWN calls, including misses whose outcome was FLAT. Coverage is issued calls divided by all eligible bars. Before testing, choose a minimum useful coverage and minimum call count, then tune the confidence threshold on validation dates only. Publish both counts, separate UP and DOWN results, and simulated returns after costs. Zero calls gives an undefined hit rate.

### Record and score the forward paper test

Use a trusted, completed five-minute BAR run from the research preset. The CLI loads its fitted joblib model. Prepare a calendar with exactly 60 approved sessions after the historical holdout. The first recording locks the calendar and model in `paper_5m.sqlite` inside that run directory. Keep the computer clock synchronized.

1. Choose a data source. For [Upstox intraday candles](https://upstox.com/developer/api-documentation/v3/get-intra-day-candle-data/), set `UPSTOX_ANALYTICS_TOKEN` locally in the project root's `.env` or environment and run the watcher from that directory with `--upstox` in place of `--csv today.csv`. It fetches completed candles for the configured stocks, discards the open candle and retries late data or temporary connection failures every ten seconds within the minute. For CSV input, refresh `today.csv` from your authorized feed once per minute. Include all configured symbols from 09:16 IST through the latest completed minute using the input format below. Start `paper-watch` once on each approved day, ideally before 09:36 IST. Keep it running and the machine awake. It waits for the first eligible bar, retries missing or incomplete CSV snapshots every three seconds and records forecasts through 15:25 IST. It continues collecting prices through the 15:30 bar and stops at 15:31 IST. Restarting resumes the current session. Missed minutes cannot be backfilled. Use `paper-record` with the same arguments for a single snapshot.
2. After market close, put the full 375 bars per symbol for **all completed dates** on the paper calendar in `completed.csv`. Run the scoring command with the same calendar. It checks the saved forecasts against the frozen model and scores the five-minute outcomes.

```bash
RUN_DIR="/path/to/trusted/historical/run"
.venv/bin/python main.py paper-watch --run-dir "$RUN_DIR" --csv today.csv --calendar forward.csv
.venv/bin/python main.py paper-score --run-dir "$RUN_DIR" --csv completed.csv --calendar forward.csv
```

Accuracy uses recorded forecasts. A missed eligible bar in any closed session immediately marks the run `INCOMPLETE_RECORDING`. The dashboard and JSON report include daily counts, including days with zero recordings. UP and DOWN hit rates count FLAT outcomes as misses. Directional coverage divides all issued UP and DOWN calls by every eligible bar, including missed bars. Check `recording_coverage` and `missed` alongside it. For three stocks a complete day has 1,050 eligible forecasts. The 90% numerical check requires every eligible forecast across 60 forward sessions and the interval thresholds above in both periods. The local journal relies on your system clock and data exports. For dashboard scoring, open **Overview → Forward accuracy** on a run with a paper journal. After the first session closes, upload the completed bars or select **Upstox** to fetch them for the closed dates. Click **Score recorded forecasts** to compare accuracy with the best baseline, inspect results per stock and download the JSON report. The dashboard uses the calendar locked at the first recording. In **Overview**, select the paper session and click **Refresh recording status** to inspect missed minutes and the latest forecasts. A session summary also prints when the watcher stops.

### Virtual cash and trade ledger

During a paper session, open **Overview → Forward paper recording**, choose the session date and set **Starting virtual cash**. Click **Refresh recording status** to see paper equity, realized P&L and open positions through the displayed bar. The watcher saves the latest validated OHLC snapshot for each day in the local SQLite journal. A pending order becomes visible as a position when its entry bar closes. Open P&L uses the latest completed close and deducts entry costs. Exit costs apply when the trade closes. If an earlier day lacks its final prices, score the completed sessions first to restore them.

After the session closes, use **Overview → Forward accuracy** to score the recorded forecasts. The CLI accepts `paper-score --capital 100000` with the same CSV, calendar and run directory as above. Each score rebuilds the account from the frozen journal and completed bars. The run's SQLite journal stores distinct account snapshots by content hash. Repeating a score with identical results counts each trade once.

- The default ₹100,000 is split equally across the configured stocks. Each stock can hold one simulated long or short position. Sizing uses whole shares, reserves both sides' costs and reduces buying power after losses. Gains stay in cash.
- Entry uses the open one full minute after the signal bar ends. Exit uses the fifth held bar's close. A 15:25 forecast is scored for accuracy but has too little session time for this delayed trade.
- Each side deducts 10 basis points plus the run's slippage assumption (1 basis point by default) on entry notional. Short availability, margin, actual brokerage and exchange fills remain unverified.
- The dashboard shows daily closing cash, net P&L, minute-close drawdown and skip reasons. Download the trade CSV or the complete score JSON. Dates without recordings carry the previous balance forward and count as coverage gaps.

### Verify a run yourself

1. Run the demo above, or use the historical-data commands below. Use the run directory printed by the command. Audit a trusted local run with `.venv/bin/python main.py audit --run-dir "$RUN_DIR"` after setting `RUN_DIR` to that directory.
2. Recount the saved forecasts with the command below. It uses all held-out rows for forecast accuracy and counts actionable signals separately. In the dashboard, **Predictions** can show a narrower sample when you select a single stock or session.
3. Compare each horizon with its training-frequency baseline in the evaluation JSON. Check class counts and log loss alongside accuracy. For a real-market estimate, repeat on authorized historical bars and report the symbols, held-out dates, sample size and signal coverage with the result.

```bash
RUN_DIR="/path/to/reports/runs/your-run"
.venv/bin/python - "$RUN_DIR" <<'PYTHON'
import csv
import sys
from pathlib import Path

for path in sorted(Path(sys.argv[1]).glob("predictions_*m.csv")):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if rows:
        correct = sum(r["predicted_direction"] == r["actual_direction"] for r in rows)
        signals = sum(r["direction"] in {"UP", "DOWN"} for r in rows)
        print(f"{path.name}: {correct}/{len(rows)} correct ({correct/len(rows):.2%}), "
              f"{signals}/{len(rows)} directional signals")
PYTHON
```

### Diagnose and fix a poor result

- **If counts disagree**, check the run ID, horizon and dashboard filters first. Compare `predicted_direction` with `actual_direction` for forecast accuracy. Use `direction` to evaluate the final signal. If the artifact audit fails, correct the reported input or pipeline issue and generate a fresh run.
- **If labels look wrong**, inspect a row's bar-end time, target timestamp and closing prices against the source bars. Check the Asia/Kolkata time zone, session boundary and configured label threshold. Correct any timestamp conversion or data gaps at import, then rerun validation.
- **If one class dominates or most signals abstain**, inspect per-class outcomes and confidence on validation dates. Test feature or threshold changes there against the same baseline. Freeze the chosen settings before scoring on a fresh, untouched chronological period. Report forecast accuracy and directional coverage together.

## Inputs needed for real-market research

Use locally exported, authorized one-minute OHLCV data for **RELIANCE, INFY and HDFCBANK**. At least 30 shared sessions are needed to create chronological splits; several months are better for uncertainty and regime analysis. Canonical columns are:

```csv
timestamp,symbol,open,high,low,close,volume
```

Timestamps must be timezone-aware Asia/Kolkata bar-end times: the completed 09:15–09:16 bar is `09:16`, and a regular session ends at `15:30`. Also provide a CSV calendar with one `session` column and one approved `YYYY-MM-DD` date per row. The validator rejects incomplete sessions (375 one-minute bars per symbol/date), duplicate or out-of-order observations, missing time zones, inconsistent OHLC, and unapproved calendar dates. Special, short, halted and auction sessions need an explicitly reviewed policy.

Copy `config/provenance.example.json` and fill it with the provider/feed, a non-secret permission reference, timestamp conversion, and the price/volume corporate-action basis. Set `authorized_for_research` to true only when the provider terms permit your planned local storage and research. Never put credentials in chat or source control. The original CSV bytes are preserved by SHA-256 under `data/raw/`; the input file is not edited.

Example:

```bash
.venv/bin/python main.py validate --csv /path/to/bars.csv --calendar /path/to/calendar.csv
.venv/bin/python main.py run --csv /path/to/bars.csv --calendar /path/to/calendar.csv \
  --provenance /path/to/provenance.json
```

Runs are saved under `reports/runs/` with hashes, data-quality evidence, features, frozen models, held-out forecasts, walk-forward and validation-only randomized-label/feature-ablation diagnostics, pattern summaries, and cost/delay trade ledgers. Before completion, the engine audits saved probabilities, model identity, outcomes, hashes and trade arithmetic. Recheck a trusted local run with `.venv/bin/python main.py audit --run-dir /path/to/reports/runs/RUN_NAME`. Audit loads fitted joblib files, so do not audit artifacts from untrusted sources. Set nondefault experiments in a copy of `config/default.json`; the run stores its settings. A changed configuration starts a separate run.

## Engine boundary

- BAR is the implemented prediction path. It uses bar-end times, session-local contiguous features, 5 bp labels, common chronological dates, an embargo, training-only scaling and selection on validation log loss before the test forecasts.
- QUOTE implements best-quote spread, midpoint, queue imbalance, microprice and snapshot OFI. It does not infer every underlying event.
- EVENT reconstruction requires a separately licensed event feed, official protocol specifications and sequence/recovery rules; it is not implemented.
- The in-memory matching simulator follows price-time priority for software experiments. It is not an NSE gateway or exchange reconstruction.
- Synthetic runs are always marked `DEMONSTRATION_ONLY`. Historical runs remain `EMPIRICAL_VALIDATION_INCOMPLETE` until their remaining review gates are complete.

See [the development plan](docs/DEVELOPMENT_PLAN.md), [user input checklist](docs/USER_REQUIREMENTS.md), [algorithm specification](docs/ALGORITHM_SPEC.md), [cross-verification register](docs/CROSS_VERIFICATION.md), [provisional HLD](docs/HLD.md), [provisional LLD](docs/LLD.md), [preliminary literature review](research/LITERATURE_REVIEW.md), and the [master prompt](docs/MASTER_PROMPT.md). The original HLD and LLD named in the prompt were not present in the workspace; these are new drafts.

For Upstox historical data, install the dependencies above and set
`UPSTOX_ANALYTICS_TOKEN` in the local project .env or process environment.
The [sample regular-session calendar](config/nse_cm_2026_feb_oct.csv) covers February 2 through October 30, 2026. It uses weekdays excluding published [NSE capital market holidays](https://nsearchives.nseindia.com/content/circulars/CMTR71775.pdf). Review any special sessions or later exchange notices before using it for research. The importer checks each symbol against every expected date and writes `bars.csv` only after the full calendar passes.

```bash
.venv/bin/python scripts/fetch_upstox.py --calendar config/nse_cm_2026_feb_oct.csv
```

For a custom date range, run `.venv/bin/python scripts/fetch_upstox.py --start YYYY-MM-DD --end YYYY-MM-DD`
with the dates of your authorized research period. Each download directory under
`data/raw/` contains original responses, source hashes and a combined bars.csv.
The importer shifts candle start timestamps forward one minute to label bar ends.
Use the calendar and provenance inputs above to validate the export before training.

For local use after installation, run `./scripts/start.sh`. On a fresh workspace,
choose **Create sample experiment** to generate the first report. Open
**Predictions**, select a stock, horizon and session, then choose **Download
filtered forecasts** to export those rows with the data mode and model version.

Choose **Import an experiment** in the sidebar to upload the three files described
above. Select **Run experiment** to validate the input, train and evaluate the
models, and open the saved report. Imports retain local raw data and per-run
results under the dashboard workspace.
