# Software test report

Executed 2026-11-22 with the project virtual environment, Python 3.11.14, pytest 9.2.0, pandas 2.3.3, NumPy 2.4.6 and scikit-learn 1.9.1.

| Check | Result | Scope |
| --- | --- | --- |
| Full automated suite | PASS — 150 tests | Bar validation/features, causal future-price perturbation, data provenance, chronological models and walk-forward, randomized-label and feature-ablation holdout isolation, probability metrics, matching FIFO/partial-fill/cancel, quote features, stale execution rejection, cost and delay accounting, saved-artifact tamper detection and dashboard pages |
| Ruff static checks | PASS | `src`, `dashboard`, `tests` |
| Synthetic end-to-end run | PASS — completed | 30 artificial sessions, 3 symbols, 33,750 rows, 1- and 5-minute horizons, frozen models, walk-forward diagnostics, 20 randomized-label controls and five ablations per horizon, 18 cost/delay backtest combinations |
| Saved-artifact audit | PASS — 78 checks on default run; 659 on a nonzero-trade run | Input/config hashes, model identities, forecast replay, metrics, ledger timing and trade arithmetic. Deliberate ledger tampering was detected in an automated test. |
| Dashboard rendering | PASS — all 11 views | Streamlit AppTest rendered every page against a saved synthetic run without an exception; earlier local HTTP smoke check returned 200. |
| Real-market research validity | NOT TESTED | No authorized historical market dataset was supplied |
| Quote/event exchange reconstruction | NOT TESTED | No licensed quote/order-event data or protocol was supplied |
| Trading feasibility | NOT TESTED | Synthetic data cannot provide market evidence; prospective paper execution is not part of this run |

The run output is saved under `reports/runs/` locally and ignored by Git, along with raw data, synthetic input files and fitted model binaries. Test counts describe executed software checks only; they are not statistical evidence for predictive value.
