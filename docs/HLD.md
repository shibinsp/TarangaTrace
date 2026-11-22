# TarangaTrace — initial high-level design

Version: 0.1 draft, 2026-11-21. Baseline: supplied master prompt. The earlier HLD/LLD mentioned there were not supplied; reconciliation remains open. This document describes the foundation target and boundaries, not a claim that every component has passed acceptance.

## Purpose and boundaries

TarangaTrace is a local Python research system for measuring market behavior and testing one-minute/five-minute direction forecasts. It separates software correctness from empirical predictive advantage. No component routes live orders. Millisecond event reconstruction is unavailable without a licensed feed and its protocol.

```mermaid
flowchart LR
    A[Authorized BAR CSV or synthetic generator] --> B[Immutable raw copy and manifest]
    B --> C[Validation and session checks]
    C --> D[Causal features and descriptive decoder]
    D --> E[Common chronological split]
    E --> F[Training-only baselines and logistic model]
    F --> G[Validation selection and model freeze]
    G --> H[Holdout predictions and evaluation]
    H --> I[Next-open cost backtest]
    H --> J[Saved reports]
    I --> J
    J --> K[Read-only dashboard]
    L[Synthetic orders] --> M[Price-time matching simulator]
    N[Genuine quote snapshots] --> O[Standalone quote analyzer]
```

## Components

| Component | Responsibility | Boundary |
| --- | --- | --- |
| Ingestion and provenance | Read supported CSV, retain exact source bytes, SHA-256 manifest and source metadata | Does not acquire data without a configured authorized source |
| Validation | Schema, numerics, OHLC consistency, duplicates, timezone, minute precision, sessions and gaps | Reports/rejects bad inputs; does not fabricate missing observations |
| Features and decoder | Past returns, volatility, momentum, candle geometry, moving averages, volume context and descriptive states | Computed by symbol, session and contiguous segment; no institutional attribution |
| Labels and splitting | Independent 1m/5m outcomes, shared date splits and embargo | No random shuffle; no cross-session/gap targets |
| Models | Training-only baselines and standardized logistic regression | Advanced models deferred until simpler alternatives are credibly beaten |
| Prediction and evaluation | Stable probability schema, quality/confidence abstention, comparable metrics | Historical replay timestamps are not live-freshness claims |
| Backtesting and risk | Delayed observable-entry proxy, per-side costs, non-overlap, ledger and risk summaries | Candle prices cannot establish actual queue fills or executable capacity |
| Matching simulator | Synthetic limit/market orders, FIFO at a price, partial fills/cancellations | Educational/research mechanism; not a replica of every NSE rule |
| Quote analyzer | Spread, midpoint, queue imbalance and depth-weighted price from snapshots | Snapshot changes cannot identify every intervening event or trader |
| Reports/dashboard | Render saved run artifacts, metadata, quality and limitations | Read-only; does not retrain opportunistically when viewing test results |

## Data-mode policy

BAR and SYNTHETIC use distinct mode metadata throughout predictions and reports. QUOTE is a standalone analytical capability before any trained quote forecast exists. EVENT is a reserved mode with an explicit unavailable result until the feed/protocol integration is completed. No candle is converted into a purported exchange event, order ID or sub-second observation.

## Experiment lifecycle

1. Accept data and record its source, hash, timestamp/corporate-action conventions and approved sessions.
2. Derive causal features; split common dates; fit training state and candidates.
3. Choose candidates using validation, then save the frozen selection and configuration/model identity.
4. Score the untouched test set and generate comparable baselines, predictions and cost ledgers.
5. Store executed-test evidence and a separate PASS/FAIL/NOT TESTED cross-verification record.

For real data, 30 shared sessions is the minimum requested coverage, not a statistical sufficiency guarantee. Synthetic or insufficient-coverage runs must say demonstration-only. Repeated real holdout review invalidates claims that the set remained untouched for a later model choice.

## Deployment and persistence

V1 runs locally with Python, NumPy/Pandas, scikit-learn and pytest; a Streamlit viewer is secondary. Raw data, processed outputs, trained artifacts and reports live in separate directories. CSV/JSON are sufficient for the foundation; Parquet/DuckDB are later storage improvements. No cloud, accounts or recurring jobs are required to begin.

## Changes from the master prompt's proposed layout

The installable namespace `src/tarangatrace/` replaces independent top-level source folders. Modules retain the same responsibilities, simplify imports and support CLI/tests. Engine-first delivery deliberately precedes the eleven-page dashboard and advanced research methods. The original seven-day goal is preserved as a conditional schedule, while missing data, omitted checks and untested research claims remain explicit.
