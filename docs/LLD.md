# TarangaTrace — initial low-level design

Version: 0.1 draft, 2026-11-21. This specifies contracts and invariants for the first engine. Exact public functions are documented in code as implementation settles. Original referenced HLD/LLD documents are still needed for reconciliation.

## Input contract

BAR columns: `timestamp,symbol,open,high,low,close,volume`.

- Timestamp is timezone-aware and denotes one-minute bar END, normalized to Asia/Kolkata with seconds/subseconds equal to zero. Regular-session end times are 09:16–15:30 inclusive.
- Symbol is a nonempty normalized identifier. Initial research universe is RELIANCE, INFY, HDFCBANK.
- OHLC are finite and positive. `low <= min(open,close) <= max(open,close) <= high`. Volume is a finite, nonnegative integer number of shares under the declared provider convention.
- `(symbol,timestamp)` is unique. Source order must not conceal time disorder; any sort/normalization is explicit in the validation record.
- Dates must match an approved calendar for a real experiment. Fixed regular-session hours do not cover special sessions, outages or auctions.
- Preserve raw bytes before analysis, calculate SHA-256, and record mode/provider/permission reference, byte count, date span, row count, symbols and conventions. Derived data never overwrites raw input.
- Missing minutes break feature/label continuity. Missing sessions must be identified against the supplied calendar; a weekday heuristic is insufficient.

## Causal feature contract

Sort within each symbol only after validation. All rolling state resets at session boundaries and missing-minute gaps. A feature at `t` can use the completed bar at `t` and earlier valid bars only. Rolling windows must have their required history; warm-up observations are unavailable, not zero-filled.

Core formulas, with `C`, `O`, `H`, `L`, `V` as close/open/high/low/volume:

- Simple return `r(t,k) = C(t)/C(t-k)-1`, with exact contiguous elapsed time.
- Acceleration compares current and prior returns; rolling volatility uses historical returns.
- Candle body `(C-O)/(H-L)` and wick fractions require explicit zero-range handling.
- EMA recursively uses past/current closes with `alpha=2/(span+1)`; spans 10 and 20.
- Volume ratio compares current volume with a past-only rolling reference; zero denominators yield unavailable values.
- Bar VWAP proxy is `sum(((H+L+C)/3)*V)/sum(V)` within the current session/segment. It is not true trade-level VWAP.
- Prior support/resistance and breakout references exclude the current high/low using a lagged rolling window.
- Minute-of-session features are known at prediction time. Index-relative inputs remain disabled without aligned authorized observations.

Descriptive momentum, breakout and volume states do not constitute validated discovered patterns. Cluster/PCA fitting and multiple-testing-controlled pattern discovery are a later extension.

## Label and split contract

For `h` in `{1,5}`, `R_h(t)=C(t+h)/C(t)-1`. Class order is fixed as `DOWN, FLAT, UP`. `R_h<-0.0005` maps to DOWN, `R_h>+0.0005` to UP, and the inclusive interval between them to FLAT. Labels are absent when the endpoint or any intervening minute is unavailable, or the window crosses a session/split boundary.

Use chronological dates common to all required symbols; form 60/20/20 date blocks before applying a configurable one-session embargo at the boundaries. Persist actual retained date lists and excluded dates, and require nonempty blocks after embargo. Training, validation and test row sets must be disjoint. Never fit preprocessing or pattern state using future blocks.

## Modeling and predictions

Separate models are fitted for each horizon. Training-only class frequency gives a probability baseline; the majority baseline predicts the most frequent training class. No-change predicts FLAT. Persistence uses an already-observed return direction with the registered threshold. Logistic regression uses a scaler fitted only on training, then multiclass probabilities. Handle absent classes by explicitly mapping to the stable three-class schema; never rely on a library's incidental ordering.

Select the model by predeclared validation performance, with deterministic tie handling; persist that decision before test evaluation. A model/version identity must be reproducible from its fitted state and relevant configuration, not a claim that a source-code version alone identifies the trained model.

Prediction records contain symbol, forecast timestamp, horizon, current price, three probabilities, most probable class, descriptive pattern, model version, data mode, quality status and signal/abstention information. Probabilities must be finite, nonnegative and sum to one within tolerance. Directional action is withheld for invalid inputs, insufficient warm-up or confidence. A historical replay must be identified as such; a future live service needs explicit wall-clock freshness/latency checks.

## Synthetic matching engine

Represent each price level as a FIFO queue. A buy consumes the lowest acceptable asks; a sell consumes the highest acceptable bids. Equal-price priority follows acceptance order. Execution occurs at the resting order price. Partial fills decrement quantities; fully filled resting orders leave their queue. Unmatched limits rest; unmatched market quantity is explicitly unfilled/cancelled. Cancellation removes only remaining quantity. Reject invalid prices/quantities and duplicate active identifiers.

Expose best bid/ask, depth, midpoint when both sides exist and last trade price after a fill. Empty/one-sided books have undefined midpoint/spread. Numeric price handling must avoid floating-point priority ambiguity. This simulator omits auctions, exchange-specific order types, connectivity, market-wide controls and actual latency.

## Snapshot analytics and EVENT boundary

For a valid uncrossed best quote, spread is `ask-bid`, midpoint `(ask+bid)/2`, queue imbalance `(bid_qty-ask_qty)/(bid_qty+ask_qty)`, and a common depth-weighted price is `(ask*bid_qty+bid*ask_qty)/(bid_qty+ask_qty)`. The initial analyzer requires positive finite quantities/prices and rejects empty-sided or crossed quotes. It normalizes timestamps to UTC and uses Asia/Kolkata dates for boundary resets. Snapshot OFI resets by symbol, local date and a configurable maximum gap; feed-specific interruptions need explicit segmentation. Coarse snapshots cannot recover all intervening events. Arrival/cancellation rates, trade aggressor identity and individual event reconstruction require observations that snapshots may not contain.

## Backtest accounting

A prediction is issued after the bar closes. Entry uses the next contiguous bar's open proxy (or the explicitly configured later delay); no observed-close fills. The exit follows the configured holding horizon within that same contiguous session. Reject absent entry/exit prices, gap-crossing windows and overlapping positions per symbol. Store both bar labels and their actual interval timing so an end-labeled next-bar open is not misrepresented as the end time.

For side `s` in `{-1,+1}`, unlevered gross return is `s*(exit/entry-1)`. A per-side cost assumption `c` in bps produces a total two-sided deduction `2*c/10000` under the foundation's fixed-notional return convention; explicit slippage assumptions must not be counted twice. Run costs of 5, 10 and 20 bps per side. This is an approximation, not a broker tax/fee calculation. Report rejected trades and cost assumptions with the ledger. A label's close-to-close return is distinct from the entry-to-exit trade return.

## Verification and artifacts

Tests should cover malformed data, duplicates, boundaries, missing minutes, manual feature values, future-price mutation, holdout isolation, class ordering, probability normalization, reproducibility, matching priority/fills/cancels and hand-calculated trade costs. Reports must distinguish executed tests from planned checks. Additional research acceptance requires walk-forward analysis, session-block uncertainty, stock/regime checks, negative controls, ablations and an independent ledger review.

Every run should identify data hash, mode, seed, configuration, software/model version, split dates, model selection, quality warnings and artifact paths. Reports are append-only per run; a dashboard consumes their recorded values. Raw data and secrets are excluded from ordinary source-control commits.
