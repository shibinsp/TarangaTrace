# Preliminary source review and research agenda

Reviewed 2026-11-21. This is an initial primary-source cross-check for the engine, **not the comprehensive literature review requested for the finished project**. No paper result below is a TarangaTrace experiment, and none establishes an edge on NSE equities. Exact source links are supplied so the claims can be rechecked.

## Exchange mechanics and data scope

**Matching.** NSE describes an order-driven system with best-price priority, then time priority; an active order can fill against multiple resting orders at resting prices. The simulator implements these basic mechanisms. It does not reproduce every exchange rule, auction or operational control. [NSE trading system](https://www.nseindia.in/static/products-services/equity-market-trading-system).

**Session convention.** NSE lists normal cash-equity trading from 09:15 to 15:30 and distinguishes pre-open, closing and other sessions. The engine's 09:16–15:30 bar END grid is a modeling convention for that regular interval, not a claim about provider labels. Special sessions need their own approved calendar. [NSE market timings](https://www.nseindia.in/static/market-data/market-timings).

**Data granularity.** NSE distinguishes best-quote, five-level and twenty-level depth feeds from tick-by-tick full-book data and separately describes timed snapshots. Consequently, BAR, QUOTE and EVENT contracts must remain separate; snapshots cannot reveal every intervening cancellation or execution. Feed availability does not establish the user's license. [NSE paid real-time data](https://www.nseindia.in/static/market-data/real-time-data-subscription).

**Permitted use.** NSE's policy ties use, handling and redistribution to agreements and includes restrictions on reverse engineering the supplied market data. TarangaTrace's permitted scope must therefore be established with the provider. Statistical market-behavior research must not be conflated with permission to reverse engineer proprietary feeds or distribute licensed observations. [NSE Data Sharing & Usage Policy](https://www.nseindia.in/static/market-data/nse-data-policy).

## Order flow imbalance

Cont, Kukanov and Stoikov, *The Price Impact of Order Book Events* (working paper 2010; journal publication 2014), study 50 US stocks and report a short-interval association between order flow imbalance and price changes, with impact related inversely to depth. [Primary paper](https://arxiv.org/abs/1011.6402), [full text](https://arxiv.org/html/1011.6402v1).

For consecutive best quotes `(b_n,qb_n,a_n,qa_n)`, an event contribution is:

```text
e_n = 1[b_n >= b_(n-1)] qb_n - 1[b_n <= b_(n-1)] qb_(n-1)
    - 1[a_n <= a_(n-1)] qa_n + 1[a_n >= a_(n-1)] qa_(n-1)
OFI(window) = sum(e_n)
delta_mid = beta * OFI + error
```

The empirical relation is substantially contemporaneous: it must not be relabeled as a forward prediction without a causal lagged test. A sparse snapshot OFI proxy can miss intervening changes. Implementation is feasible with genuine ordered best quotes; attribution to additions/cancellations requires richer events. NSE transfer is untested. Planned test: lagged OFI against future midpoint outcomes, with training-only fit, temporal holdout, depth controls and cost analysis. BAR mode cannot test the mechanism.

## Queue imbalance

Gould and Bonart (2015), *Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book*, fit logistic relationships on ten liquid Nasdaq stocks; results differ between large-tick and small-tick stocks. [Primary paper and full text](https://arxiv.org/html/1512.03492v1).

```text
I = (bid_size - ask_size) / (bid_size + ask_size)
P(next midpoint move is up | I) = 1 / (1 + exp(-(beta0 + beta1*I)))
```

This is a next-midpoint-change target, not the V1 one-minute close target. It needs valid quotes and sufficient depth, and the logistic coefficients are empirical rather than exchange laws. Calculation is inexpensive; an NSE test requires genuine quote history and chronological evaluation, separated by tick-size/liquidity regime. A favorable result would still not prove executable profit. Initial status: not testable from supplied BAR data, and no market dataset is currently supplied.

## DeepLOB and complexity gate

Zhang, Zohren and Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books* (2019), combine convolutional book representations with LSTM temporal processing and evaluate on benchmark and London Stock Exchange data. [Primary paper](https://arxiv.org/abs/1808.03668), [author-institution publication](https://www.oxford-man.ox.ac.uk/wp-content/uploads/2020/03/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books.pdf).

Conceptually `p(y|X)=softmax(W*h_CNN,LSTM(X)+b)` trained by classification loss. This motivates studying multi-level temporal structure, not replacing absent order books with candle-derived synthetic levels. Its published domains and event targets do not establish NSE performance or superiority to this project's baselines. Implementation needs substantial licensed depth history, careful normalization, chronological evaluation and compute. Deferred until a simple quote model produces reproducible evidence and suitable data exist.

## Regulatory boundary for a future execution phase

SEBI's February 4, 2025 circular describes a broker/exchange framework for retail algorithmic trading through APIs. The September 30, 2025 timeline circular states broad applicability from April 1, 2026. NSE's November 20, 2026 circular confirms implementation and clarifies static-IP use for tech-savvy retail investors. These are relevant to a future execution product; this source check is not a full compliance assessment and does not authorize live trading. V1 sends no orders. [SEBI original circular](https://www.sebi.gov.in/sebi_data/attachdocs/feb-2025/1738665456458.pdf), [SEBI timeline circular](https://www.sebi.gov.in/sebi_data/attachdocs/sep-2025/1759232056254.pdf), [NSE November 2026 clarification](https://nsearchives.nseindia.com/content/circulars/INSP77559.pdf).

## Hypothesis testability before data arrives

All statuses below describe the current absence of an authorized empirical dataset. An executable synthetic test does not change a market hypothesis to supported or rejected.

| ID | Hypothesis | Necessary observations / planned evidence | Initial status |
| --- | --- | --- | --- |
| H01 | Historical price/volume predicts short-term direction | BAR baseline versus model on untouched sessions | Inconclusive; data pending |
| H02 | Queue imbalance predicts midpoint direction | Genuine bid/ask sizes and future midpoint changes | Not testable with current inputs |
| H03 | Aggressive order flow increases directional pressure | Trades with reliable aggressor classification or event feed; distinguish contemporaneous impact from forecasts | Not testable with current inputs |
| H04 | Liquidity depletion precedes rapid moves | Depth time series/event reconstruction and predeclared depletion measure | Not testable with current inputs |
| H05 | Repeated activity suggests order splitting | Rich event/trade history, alternative explanations, no trader identity attribution from candles | Not testable with current inputs |
| H06 | Volume/volatility patterns precede reversals | BAR definitions frozen before later-session evaluation | Inconclusive; data pending |
| H07 | Similar market states have similar future outcomes | Training-fitted state definition, recurrence counts, uncertainty and multiplicity control | Inconclusive; data pending |
| H08 | ML improves on simple baselines | Identical holdout observations, calibrated probabilities and session-level uncertainty | Inconclusive; data pending |
| H09 | Patterns generalize across stocks/regimes | Per-stock/per-session results, predeclared regimes, longer coverage | Inconclusive; data pending |
| H10 | Advantage survives costs and delays | Non-overlap next-open ledger, 5/10/20 bps per side, delay tests; later paper trading | Inconclusive; data pending |

## Review backlog

The finished review still needs primary sources and critical replication plans for institutional order splitting, TWAP/VWAP execution, market impact, momentum/mean reversion, liquidity absorption, Hawkes processes, HMMs, matrix profiles/change points, forecasting transformers, multiple-testing control and financial time-series uncertainty. Each addition must record its target, dataset, mathematical assumptions, reported evidence, limitations, feasible implementation and the reason it may or may not transfer to Indian equities. No comprehensive-review milestone is complete yet.
