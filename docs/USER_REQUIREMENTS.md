# What is needed from you

The software engine can be developed and tested now with clearly labeled synthetic data. The following inputs unlock real NSE research.

## Required before a real-market experiment

| Input | What to provide | Why it matters |
| --- | --- | --- |
| Authorized historical data | Local CSV file paths for RELIANCE, INFY and HDFCBANK, one-minute OHLCV, at least 30 shared trading sessions; several months preferred | Allows training, validation and an untouched holdout; longer coverage improves uncertainty and regime analysis |
| Provider and use permission | Provider/broker name, product/feed name, coverage, and a non-secret reference or description confirming your permitted research/storage use | Data access alone does not establish permission to store, analyze or redistribute it |
| Timestamp convention | Whether timestamps identify bar START or END; timezone; provider documentation/sample header | Prevents one-minute shifts and accidental look-ahead |
| Price/volume basis | Currency, share-volume units, adjusted versus unadjusted prices and corporate-action handling | Avoids splits, dividends and incompatible price bases becoming false patterns |
| Approved session calendar | Valid NSE cash-equity session dates for the dataset; identify holidays, special/short sessions, halts and exclusions | Weekday checks cannot establish exchange sessions or missing full days |

Supply data as local files, not screenshots. Canonical normalized columns are:

```csv
timestamp,symbol,open,high,low,close,volume
```

Use timezone-aware timestamps such as `2026-11-20T09:16:00+05:30` for the completed 09:15–09:16 bar. This is a **format example**, not a market observation. The engine's initial contract accepts bar END times from 09:16 through 15:30 in a regular session. Start-labeled provider data needs an explicit, recorded conversion; never silently relabel it. Original supplied bytes are preserved and hashed.

Keep API keys, passwords, access tokens and account secrets out of chat and version control. CSV ingestion needs no credentials. If a provider connector is requested later, configure secrets locally through an ignored environment file or an appropriate secret store.

## Useful now, but not required to continue the foundation

- The original HLD and LLD referenced in the master prompt. New provisional designs are available, but cannot be described as revisions of documents that were not supplied.
- Your current data provider or broker, if you need help choosing an export/integration path. Do not purchase a feed until its coverage and permitted use are checked.
- Intended audience: personal research or a product shared with others. This affects later display/redistribution permission and deployment design.
- Preferred research period and any known historical events to include. Defaults remain the three requested symbols and a sufficiently long common period.

## Needed only for later extensions

| Extension | Required inputs |
| --- | --- |
| Quote/depth research | Licensed timestamped best bid/ask or depth snapshots, quantities, sampling convention, quality/sequence information and permitted analysis use |
| Exchange order-event reconstruction | Licensed order-event history/feed, official current protocol, instrument master, sequence/recovery rules, order identifiers, timestamp semantics and rights to retain/process it |
| Nifty/sector-relative features | Authorized, time-aligned index/sector observations and a point-in-time membership definition |
| Public/cloud deployment | Hosting preference, budget, access policy, retention and data display/redistribution permission; no deployment decision is needed for local development |
| Any future order execution | Separate explicit scope, broker integration and current applicable regulatory review; live trading is outside V1 |

NSE's data policy makes permitted use and redistribution dependent on the relevant agreement. The project therefore requests a permission reference instead of assuming that a broker subscription covers every research or sharing use. See [NSE Data Sharing & Usage Policy](https://www.nseindia.in/static/market-data/nse-data-policy).
