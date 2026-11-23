# TarangaTrace V1 cross-verification register

Evidence date: 2026-11-22. This register applies to software and synthetic fixtures only. It does not classify an NSE hypothesis as supported or rejected.

| Check | Status | Evidence and limit |
| --- | --- | --- |
| 1. Feature values against hand calculations | PASS — software | Hand-calculated returns, acceleration, volatility, volume ratio, candle geometry, EMA, VWAP proxy and support/resistance in `tests/test_data_features.py`; quote formulas in `tests/test_quotes.py`. |
| 2. Predictions against outcomes | PASS — synthetic only | The end-to-end run calculates all requested classification metrics and per-symbol/session comparisons against synthetic outcomes. Real held-out market observations are absent. |
| 3. Compare candidate models with baselines | PASS — synthetic only | Frequency, majority, persistence, no-change and logistic regression share the same eligible holdout rows; selection uses validation log loss. No empirical model advantage is established. |
| 4. Future mutation must not change earlier features | PASS — software | Later OHLC/volume changes leave earlier engineered features and decoder state unchanged; quote mutations also leave earlier snapshot outputs unchanged. |
| 5. Holdout mutation must not change the fitted model | PASS — software | Test values and labels can be changed without changing the fitted fingerprint, selected model or training-only scaler. Freeze callback executes before holdout metrics. |
| 6. Repeated run with the same inputs and seed | PASS — software | Prepared-input tests reproduce reports and prediction frames; seeded synthetic generation reproduces its bars. Timestamped run directory names are intentionally unique. |
| 7. Cross-stock evaluation | PASS — synthetic only | The end-to-end run reports per-symbol metrics for RELIANCE, INFY and HDFCBANK using generated observations. Cross-stock market generalization is NOT TESTED. |
| 8. Bullish, bearish, sideways and high-volatility regimes | PASS — synthetic evaluation only | Held-out forecasts are grouped by trailing five-minute return (±5 bp sideways band). High volatility is an overlapping group above the training 90th percentile. Real-market regime stability remains untested. |
| 9. Costs and execution delays | PASS — simulator path, synthetic only | The run writes 18 horizon/cost/delay combinations (5/10/20 bps per side; 0/1/2 bar delay), explicit skipped-signal records and fixed-capital ledgers. These do not represent executable fills. |
| 10. Negative controls with randomized labels or null data | PASS — synthetic control path only | Each horizon ran 20 seeded within-symbol/session training-label permutations, scored on the same untouched validation block. No significance or market conclusion follows from this software check. |
| 11. Feature ablation | PASS — validation path only | Five fixed feature groups were removed in turn; each variant used identical training/validation observations. The final holdout was excluded from these diagnostics. Effects are descriptive, not causal. |
| 12. Independent calculations of all metrics and trade ledgers | PARTIAL — software | The saved-artifact audit independently recomputes selected accuracy, log loss, Brier, confusion and coverage plus scenario ledger returns, capital weights and timing. It passed 78 checks on the default synthetic run and 659 checks on a separate 210-trade run; deliberate ledger tampering was detected. Complete independent replication of all metrics and real-market inputs remains open. |

The remaining checks require implementation decisions and, for empirical conclusions, authorized observations. Do not infer predictive value or trading feasibility from any PASS marked synthetic or software-only.
