# TarangaTrace engine-first development plan

Date: 2026-11-22. Status: software foundation implemented and exercised on synthetic data; real empirical validation has not started.

The first deliverable is a reproducible research engine: validated data in, causal features and independently evaluated predictions out. The dashboard follows the engine. The seven-day schedule is an implementation target, conditional on authorized data arriving; it is not a promise of predictive accuracy or completion of statistically meaningful market research.

## Starting point and decisions

- The supplied specification is preserved in `docs/MASTER_PROMPT.md`. It references previous HLD and LLD documents, but those documents were not supplied. The new HLD and LLD are provisional designs to reconcile when the originals arrive.
- Use one installable Python package, `src/tarangatrace/`, with small modules. This preserves the requested separation of responsibilities without creating many empty packages.
- Build BAR and SYNTHETIC modes first, including independent one-minute and five-minute models. A standalone QUOTE analyzer can calculate observations from genuine snapshots. Licensed EVENT ingestion and exchange reconstruction remain disabled until a feed, agreement and protocol are available.
- Use simple baselines and logistic regression. Treat pattern labels as descriptive rules until discovery and out-of-sample evaluation justify stronger claims.
- No real-market data or broker credentials are currently supplied. Synthetic output proves software behavior only.
- Completed foundation: package/CLI, immutable CSV ingestion and hashes, strict BAR validation, causal candle/snapshot features, descriptive decoder, training-fitted K-means states, matching simulator, chronological baselines/logistic evaluation, walk-forward and validation-only randomized-label/feature-ablation diagnostics, cost/delay backtesting, saved-artifact audit, read-only dashboard and provisional design/research documents.
- Verification on 2026-11-22: 150 automated tests passed; Ruff checks passed; 30-session synthetic end-to-end run completed for both horizons with 20 label permutations and five feature ablations per horizon, walk-forward diagnostics and 18 backtest scenarios; saved-artifact audit passed; all eleven dashboard views rendered without exceptions. See `docs/SOFTWARE_TEST_REPORT.md`.

## Seven-day sequence and exit criteria

| Day | Engine priority | Reviewable output and exit criterion |
| --- | --- | --- |
| 1 | Repository, environment, source review, ingestion contract, data quality, raw hashes | Reproducible synthetic generator; reject malformed/duplicate/off-session data; dataset manifest; initial source review and design documents |
| 2 | Causal features, simple decoder, synthetic matching engine | Manual feature examples; future-mutation checks; matching tests for price/time priority, partial fills and cancellations; explicitly limited snapshot analysis |
| 3 | Independent 1m/5m labels, common chronological split, baselines, logistic regression | Training-only preprocessing; fixed class order; deterministic model artifact; validation model-selection record |
| 4 | Prediction contract, abstention, evaluation, backtesting | Probability checks; identical benchmark observations; next-open ledger; no overlap; explicit cost/delay assumptions; session and gap protections |
| 5 | Read-only dashboard and report integration | Data quality, predictions, model comparison and backtest views read saved artifacts; synthetic mode and validation status prominent; dashboard output smoke checks |
| 6 | Freeze and independent cross-verification | Final holdout once after freeze; session-level bootstrap where coverage permits; walk-forward results, negative controls, ablations, stock/regime and delay sensitivity; each incomplete check marked NOT TESTED |
| 7 | Defects, packaging and handover | Reproducible end-to-end demonstration; executed test report; documentation; explicit software/research/trading-feasibility status and remaining work |

Development may overlap across days. Synthetic demonstrations can run before market data arrives. Real-market conclusions remain blocked until the data acceptance gate passes.

## Research protocol to freeze before real-market evaluation

1. Universe: RELIANCE, INFY and HDFCBANK; at least 30 shared historical sessions, preferably several months. Thirty sessions is a minimum ingestion/research gate, not a guarantee of statistical power.
2. One-minute bars use timezone-aware **bar END** timestamps in Asia/Kolkata. A regular session is represented by ends from 09:16 to 15:30. Only approved session dates enter the real-data experiment. Special sessions need explicit treatment.
3. Outcomes use close-to-future-close simple returns at 1 and 5 minutes. Returns strictly above +0.0005 are UP, strictly below -0.0005 DOWN, otherwise FLAT. Exclude horizon windows crossing a gap or session boundary.
4. Split common chronological sessions 60% training, 20% validation, 20% test. Apply the configured one-session embargo at boundaries, report exact retained dates and counts, and keep label windows inside their assigned split.
5. Fit all preprocessing and class frequencies on training only. Compare frequency, majority, persistence and no-change baselines with logistic regression on matching observations. Select the model and any confidence threshold using validation only. Persist the selection and model fingerprint before scoring test rows.
6. Evaluate discrimination and probability quality: accuracy, balanced accuracy, macro F1, class precision/recall, confusion matrix, log loss, Brier score, calibration, coverage and abstentions. Report per-symbol/per-session values and uncertainty; avoid declaring success from one aggregate metric.
7. Entries use the next available one-minute open proxy subject to exact continuity. Simulate 5/10/20 bps per side, non-overlapping positions per symbol, no overnight holdings and later delay sensitivity. Trade return and prediction label have distinct definitions.
8. Preserve failed experiments. Once the real holdout is opened, subsequent changes require a documented new experiment and new untouched data for a fresh confirmatory claim.

## Scope after the foundation

The first engine does not satisfy every research milestone. Training-only K-means state labels are implemented as an exploratory feature, but minimum-occurrence inference, multiple-testing control and stable validation on later market data remain incomplete. PCA, advanced models, sub-second forecasts, Hawkes processes, event-sequence inference and institutional attribution are separate research workstreams requiring appropriate observations. Add DuckDB only when storage scale warrants it.

## Evidence required for completion

Keep three conclusions independent:

- **Software:** executed tests and reproducible artifacts demonstrate the implementation works as specified.
- **Research:** authorized unseen observations and appropriate uncertainty establish whether a hypothesis is supported, rejected or inconclusive.
- **Trading feasibility:** execution and cost evidence, risk analysis and later prospective paper trading are required; V1 does not send orders.

The final report must state NOT TESTED for any omitted master-prompt validation item. Synthetic accuracy or simulated P&L must never be presented as NSE forecasting performance.
