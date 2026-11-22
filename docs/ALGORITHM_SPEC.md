# TarangaTrace V1 algorithm specification

Status: implemented software foundation; no authorized market dataset has been evaluated.

## Input and continuity

The BAR engine accepts one-minute OHLCV bars stamped at bar end in Asia/Kolkata, within the normal cash session 09:16–15:30. Every approved symbol/session must contain 375 unique bars. Features and outcomes reset for each symbol, session and missing-minute break. Incomplete sessions fail validation. Raw source bytes are stored unchanged and identified by SHA-256.

## Features and labels

The current feature vector uses contiguous close-to-close returns at 1 and 5 minutes, return acceleration, 10-bar rolling sample volatility, current volume relative to the prior 20-bar mean, range/body/wick fractions, EMA(10/20) distance, session cumulative typical-price volume-weighted average distance, prior 20-bar support/resistance breakout distances, and cyclical time-of-session values. Features at a prediction bar use that completed bar and older data. Warm-up values stay unavailable. The bar VWAP is a candle-level proxy, not trade VWAP.

For horizon `h` equal to one or five minutes, define `R_h(t) = close(t+h)/close(t) - 1`. `R_h > 0.0005` maps to UP, `R_h < -0.0005` maps to DOWN, and the inclusive interval between maps to FLAT. A label exists only when the exact future endpoint is present in the same contiguous session segment. The threshold is an input fixed before the experiment and never selected from the final test.

## Chronology, models and selection

Shared session dates are sorted and allocated 60% to training, 20% validation and 20% final test. The configured one-session embargo removes trailing dates from training and validation. Exact date assignments and label purges are recorded. All feature scaling and class frequencies are fitted on training observations only.

Models use a fixed class order DOWN, FLAT, UP. Baselines are additive-one training class-frequency probabilities, the training majority class, observed-return persistence, and always-FLAT. Logistic regression uses a training-only standard scaler and deterministic multiclass logistic regression. Each candidate is scored on identical eligible rows. Select the lowest validation multiclass log loss with a fixed tie preference for simpler baselines. Persist the selected model and selection record before calculating any final-test metrics.

Walk-forward diagnostics use expanding pre-holdout training windows, separate validation blocks and disjoint forward evaluation blocks. They never include the final holdout dates. Pattern exploration fits a standardized four-cluster K-means model on the current training partition; validation/test summaries are descriptive only. No pattern significance, multiple-testing adjustment, calibrated probability or statistical discovery is claimed.

Pre-holdout diagnostics compare the full logistic model with five fixed feature-group removals on the same validation rows. A label-permutation control shuffles training labels within each symbol/session, preserving each block's class counts, then evaluates the resulting model against untouched validation labels. The default run uses 20 seeded permutations. These diagnostics do not select the final model or use test rows. Validation loss differences are descriptive and cannot establish a causal feature effect or statistical significance.

## Predictions, metrics and uncertainty

Each prediction contains the observation timestamp, horizon, current close, model version, data mode, three probabilities, most probable class, descriptive state and quality/abstention status. Invalid or stale inputs abstain. Confidence below the configured threshold abstains. Historical results are tagged as replay.

Evaluation records accuracy, balanced accuracy, macro precision/recall/F1, multiclass log loss, multiclass Brier score, confusion matrix, per-class support, ten-bin calibration summaries, coverage, abstention rate, per-symbol and per-session metrics. Whole-session bootstrap intervals resample the same session blocks across symbols; fewer than five held-out dates yields an insufficient-block status. Synthetic runs remain software demonstrations irrespective of metric values.

## Execution simulation

A directional signal enters at the next exact one-minute bar open plus the configured whole-bar delay. Exit is the close after `h` bars. Both prices must exist within the same regular session and contiguous sequence. Positions cannot overlap for the same symbol. Initial capital is reserved equally across input symbols; positions are not independently compounded. Gross direction-adjusted return is `side * (exit/entry - 1)`. Net return deducts the configured cost plus slippage on each side of fixed entry notional. The standard scenarios are 5, 10 and 20 bps per side; these are assumptions, not a fee schedule. The ledger includes skipped signals and reasons.

This simulator does not model order-book queue position, actual fills, spread changes, market impact, borrow availability, taxes/brokerage or intrabar extremes. A positive simulated result would require further execution and prospective paper validation before any feasibility claim.

The saved-artifact audit rechecks the original input SHA-256, configuration hash, frozen model identity, prediction probabilities and labels, selected test accuracy/log loss/Brier/confusion/coverage, and every cost-scenario ledger's return and timing arithmetic. Run completion requires an audit PASS. This is a local software integrity check, not independent replication of market observations.

## Research boundaries

The synthetic matching engine uses integer ticks and shares, price-time FIFO, maker-price fills and explicit partial fills/cancellations. Snapshot quote features measure L1 spread, midpoint, queue imbalance, microprice and snapshot OFI. Candle data cannot establish aggressive order flow, institutional identity, hidden orders or millisecond price discovery. Event reconstruction is outside the implemented scope until licensed event data and official protocol details are supplied.
