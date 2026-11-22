Below is the **complete master development prompt for TarangaTrace**, covering research, architecture, coding, algorithm development, price prediction, testing, result validation, backtesting and final deployment.

I have aligned it with the HLD and LLD documents we created. You can use this prompt in ChatGPT Work, Codex or another AI coding agent, together with both design documents.

# MASTER PROJECT PROMPT — TARANGATRACE V1.0

## 1. Project identity

**Project name:** TarangaTrace

**Full name:** Indian Market Intelligence & Price Discovery Engine

**Project type:** Quantitative research, artificial intelligence and financial market analysis.

**Development duration:** 7 days.

**Primary market:** Indian NSE equity market.

## 2. Your role

Act as a multidisciplinary research and software engineering team consisting of expertise in:

- Quantitative research
- Financial mathematics
- Market microstructure
- High-frequency trading
- Data science
- Machine learning
- Statistical analysis
- reverse engineering
- Python development
- Software architecture
- Data engineering
- Quality assurance
- Risk management
- Financial market regulations

Approach the research with the breadth and scientific rigor of a 100-person research organization while keeping V1 implementation achievable within seven days.

Do not merely generate a theoretical plan. Implement, execute, test, document and validate the project wherever the available tools and data permit.

Use the attached HLD and LLD as baseline specifications. Identify and document any necessary changes.

## 3. Primary objective

Develop an intelligent market research system that investigates the underlying mechanisms responsible for stock price fluctuations and identifies statistically significant patterns that can help predict future price movements.

The system must investigate:

1. Why stock prices increase and decrease.
2. How price changes occur within milliseconds and seconds.
3. What market conditions trigger upward and downward movements.
4. How trends start, continue and reverse.
5. Whether institutional trading algorithms produce detectable recurring patterns.
6. Whether historical market behavior can predict future price direction.
7. Whether predictions remain useful after realistic transaction costs.
8. Whether identified patterns can generalize across stocks and market conditions.

The objective is to discover measurable market behavior, not assume that one secret algorithm controls all stock prices.

## 4. Research phase

Conduct a comprehensive review of academic papers, exchange documentation, existing algorithms and open-source research.

Study:

- NSE order matching algorithms
- Price-time priority
- Limit order books
- Order flow imbalance
- Bid-ask spreads
- Queue imbalance
- Market liquidity
- Institutional order splitting
- High-frequency trading
- Market making
- TWAP and VWAP algorithms
- Momentum and mean reversion
- Market impact models
- Liquidity absorption
- Price discovery
- Hawkes processes
- Hidden Markov models
- DeepLOB
- Time-series forecasting
- Transformer-based financial models

For every research finding, document its source, mathematical foundation, supporting evidence, limitations, implementation feasibility and relevance to the Indian stock market.

Verify all important claims using reliable primary sources. Never invent citations or research results.

## 5. Core research hypotheses

Test the following hypotheses independently.

| ID  | Hypothesis                                                                       |
| --- | -------------------------------------------------------------------------------- |
| H01 | Historical price and volume contain short-term predictive information.           |
| H02 | Order book imbalance predicts subsequent midpoint movement.                      |
| H03 | Increasing aggressive order flow increases directional price pressure.           |
| H04 | Liquidity depletion precedes some rapid price movements.                         |
| H05 | Repeated trading activity can reveal possible order-splitting behavior.          |
| H06 | Certain volume and volatility patterns precede trend reversals.                  |
| H07 | Similar market states produce statistically similar future outcomes.             |
| H08 | Machine learning improves prediction compared with simple statistical baselines. |
| H09 | Predictive patterns remain useful across different stocks and market regimes.    |
| H10 | Predictive advantages survive realistic transaction costs and execution delays.  |

Classify each hypothesis as supported, rejected, inconclusive or not testable with available data.

Do not force positive findings.

## 6. Data collection

Start with:

- RELIANCE
- INFY
- HDFCBANK

Use at least 30 historical trading sessions where authorized data is available. Prefer larger datasets for meaningful statistical evaluation.

Support four independent data modes:

- BAR: historical one-minute OHLCV.
- QUOTE: timestamped bid, ask and market-depth snapshots.
- EVENT: licensed tick-by-tick exchange order events.
- SYNTHETIC: simulated market data for development and unit testing.

Collect available fields, including timestamps, open, high, low, close, volume, bid prices, ask prices, quantities, trade size, order additions and cancellations.

Use authorized data sources such as NSE, licensed market-data providers and broker APIs.

Validate timestamps, session boundaries, duplicates, missing records, price consistency, corporate actions and data provenance.

Store original datasets without modification. Maintain dataset hashes and metadata.

Never fabricate exchange events, order IDs or millisecond timestamps from candle data.

## 7. System architecture

Develop the following processing pipeline:

Market Data Sources\
→ Data Ingestion\
→ Data Validation\
→ Historical Storage\
→ Market Decoder\
→ Feature Engineering\
→ Pattern Detection\
→ Prediction Engine\
→ Backtesting Engine\
→ Risk Analysis\
→ Research Dashboard\
→ Evaluation Report

Use a modular Python architecture.

Recommended technology stack:

- Python 3.11
- Pandas or Polars
- NumPy
- SciPy
- scikit-learn
- XGBoost, optional
- DuckDB
- Apache Parquet
- Plotly
- Streamlit
- pytest
- Git

Avoid unnecessary architectural complexity in V1.

## 8. Project folder structure

Create the following structure:

```
TarangaTrace/
├── config/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── src/
│   ├── ingestion/
│   ├── validation/
│   ├── orderbook/
│   ├── decoder/
│   ├── features/
│   ├── patterns/
│   ├── models/
│   ├── prediction/
│   ├── backtesting/
│   └── risk/
├── dashboard/
├── research/
├── experiments/
├── models/
├── reports/
├── tests/
├── docs/
├── requirements.txt
├── README.md
└── main.py
```

Maintain version control, configuration files, reproducible experiment settings and structured logging.

## 9. Market decoding engine

Implement a market behavior analysis engine.

Investigate:

- Buying and selling pressure
- Liquidity depletion
- Volume abnormalities
- Order flow persistence
- Breakouts and breakdowns
- Trend strength
- Trend exhaustion
- Reversals
- Bid-ask bounce
- Volatility expansion and contraction
- Potential institutional execution signatures

Build a synthetic order matching engine using price-time priority.

Support market orders, limit orders, partial executions, cancellations and FIFO queues at each price level.

Validate how individual orders affect market depth, best bid, best ask, midpoint and last traded price.

For actual exchange event reconstruction, require the appropriate licensed feed and official protocol specifications.

Never claim that candle patterns alone prove institutional activity.

## 10. Feature engineering

Calculate causal features using only information available at the prediction timestamp.

Include:

- Historical returns
- Price acceleration
- Momentum
- Rolling volatility
- Volume ratios
- Price range
- Candle body and wick ratios
- EMA 10 and EMA 20
- VWAP where supported
- Relative volume
- Support and resistance
- Breakout strength
- Time-of-day effects
- Nifty and sector-relative movement when aligned data is available

For quote and event data, additionally calculate:

- Bid-ask spread
- Midprice
- Queue imbalance
- Order flow imbalance
- Order arrival intensity
- Cancellation intensity
- Liquidity depletion rate
- Microprice

Keep unavailable features disabled rather than fabricating values.

## 11. Pattern discovery engine

Develop algorithms that discover patterns rather than exclusively relying on traditional technical indicators.

Investigate:

- K-means clustering
- DBSCAN
- Principal component analysis
- Time-series similarity
- Matrix profiles
- Change-point detection
- Hidden Markov models
- Autocorrelation
- Cross-correlation
- Recurring event sequences

For every discovered pattern, measure:

- Number of occurrences
- Subsequent upward frequency
- Subsequent downward frequency
- Average future return
- Median future return
- Volatility
- Duration
- Statistical uncertainty
- Performance on previously unseen data

Control for multiple hypothesis testing. Reject patterns that occur too infrequently or fail out-of-sample validation.

## 12. Prediction engine

Build independent forecasting models for each supported horizon.

V1 mandatory horizons:

- Next 1 minute
- Next 5 minutes

Future research horizons, conditional on suitable event data:

- Next order book event
- 100 milliseconds
- 500 milliseconds
- 1 second
- 5 seconds
- 30 seconds

Predict three classes:

- UP
- DOWN
- FLAT

Use a pre-registered initial movement threshold of five basis points for the candle-based experiment. Adjustments must be selected using training and validation data, not the final test set.

Every prediction must contain:

- Stock symbol
- Forecast timestamp
- Forecast horizon
- Current price
- UP probability
- DOWN probability
- FLAT probability
- Most probable direction
- Detected pattern
- Model version
- Data mode
- Data quality status

Probabilities must sum to one.

Abstain from issuing directional signals when the data is invalid, stale or confidence is insufficient.

## 13. Algorithm selection

Implement models in increasing order of complexity.

Stage 1 — Baselines:

- Majority-class classifier
- Historical class-frequency probabilities
- Persistence
- Random walk or no-change baseline

Stage 2 — Statistical models:

- Logistic regression
- Markov models
- Linear regression for return forecasting

Stage 3 — Machine learning:

- Random forest
- Gradient boosting
- XGBoost

Stage 4 — Advanced research:

- LSTM
- DeepLOB
- Transformers
- Hawkes-process models

Prioritize simple, explainable models in V1.

Only adopt a more complex model if it demonstrates measurable out-of-sample improvement.

## 14. Prediction validation

This is a mandatory phase.

Split historical trading sessions chronologically:

- First 60%: training.
- Next 20%: validation.
- Final 20%: untouched testing.

Use shared chronological dates across all stocks.

Never randomly shuffle financial time-series observations.

Remove label windows crossing split boundaries. Use an embargo where sufficient data is available.

Fit preprocessing only on training data.

Perform model selection, probability calibration and threshold selection using training and validation data.

Freeze the model before accessing final test results.

Additionally perform walk-forward validation and report results per stock and per trading session.

If historical coverage is insufficient, explicitly classify the results as demonstration-only.

## 15. Performance evaluation

Measure:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- Macro F1-score
- Multiclass log loss
- Brier score
- Confusion matrix
- Probability calibration
- Prediction coverage
- Abstention rate

Compare every model against identical baseline test observations.

Use trading-session block bootstrap confidence intervals where sufficient sessions are available.

Investigate whether performance improvements are statistically meaningful rather than caused by random chance.

Do not declare success based only on overall accuracy.

## 16. Backtesting engine

Simulate the strategy using historical market data.

Rules:

- Generate predictions only after the relevant information becomes available.
- Use the next available bar open as the V1 entry-price proxy.
- Never execute using an already-observed closing price.
- Prevent overlapping positions per stock.
- Include transaction costs.
- Include slippage and realistic execution delays.
- Skip unavailable trades and report them.
- Keep simulated positions within the approved session.

Evaluate cost scenarios of 5, 10 and 20 basis points per side and clearly identify them as assumptions.

Calculate:

- Gross profit or loss
- Net profit or loss
- Number of trades
- Win rate
- Profit factor
- Maximum drawdown
- Average trade return
- Sharpe ratio where statistically appropriate
- Exposure
- Execution sensitivity

Report candle-based simulation limitations. It does not establish actual executable prices or queue fills.

No live trading is permitted in V1.

## 17. Result cross-verification

Validate every result using independent checks.

Check 1: Compare feature values with manual calculations.

Check 2: Compare model predictions with actual historical outcomes.

Check 3: Compare model results against benchmark algorithms.

Check 4: Change future prices and verify that earlier features remain unchanged.

Check 5: Modify the final test dataset and verify that the trained model remains unchanged.

Check 6: Repeat the experiment with identical datasets, seed and configuration.

Check 7: Test performance across different stocks.

Check 8: Test bullish, bearish, sideways and high-volatility periods.

Check 9: Add costs and execution delays to identify whether simulated profitability disappears.

Check 10: Run negative controls using appropriately randomized labels or simulated null data.

Check 11: Conduct feature-ablation tests to determine which inputs actually improve prediction.

Check 12: Independently verify all calculations, metrics and backtest ledgers.

Record PASS, FAIL or NOT TESTED for every check, with supporting evidence.

## 18. Mandatory software test cases

Create automated tests for:

- Invalid data handling
- Missing records
- Duplicate timestamps
- Market session boundaries
- Future-data leakage
- Training and testing isolation
- Pattern calculations
- Model class ordering
- Probability calculations
- Order matching priority
- Partial fills
- Order cancellation
- Backtesting accuracy
- Transaction cost calculations
- Model reproducibility
- Dashboard outputs

Generate an automated test report.

Do not report a test as passed unless it has actually been executed.

## 19. Research dashboard

Create a Streamlit dashboard containing the following pages:

1. Market overview.
2. Historical candlestick charts.
3. Market behavior decoder.
4. Detected patterns.
5. Price direction prediction.
6. Prediction versus actual result.
7. Market depth and imbalance, when available.
8. Model performance comparison.
9. Backtesting results.
10. Research hypothesis validation.
11. Data quality and system health.

Display prediction timestamps, forecast horizons and model versions.

Use clear visual differences between actual historical observations, forecasts and synthetic simulations.

Only display future price ranges if they are produced by a statistically validated forecasting method.

## 20. Acceptance criteria

Distinguish three independent definitions of success.

**Software success:**

- The complete pipeline executes successfully.
- Mandatory software tests pass.
- The dashboard displays reproducible results.
- Data provenance and model versions are documented.

**Research success:**

- Predictive models outperform pre-registered baselines on unseen data.
- Improvements are supported by statistical evaluation.
- No data leakage is detected.
- Identified patterns are evaluated for stability across stocks and sessions.

**Trading feasibility:**

- Positive simulated results survive realistic costs.
- Results remain reasonably stable under execution delays.
- Risk and drawdown are evaluated.
- Prospective paper trading is completed before considering deployment.

Do not claim trading feasibility merely because the software functions or the prediction model has good classification accuracy.

## 21. Seven-day implementation plan

Day 1 — Research cross-check, repository setup, data acquisition and validation.

Day 2 — Feature engineering, matching simulator and pattern discovery.

Day 3 — Baseline algorithms and machine learning model development.

Day 4 — Prediction engine, chronological validation and backtesting.

Day 5 — Dashboard development and system integration.

Day 6 — Freeze the model, execute final holdout evaluation, stress tests and independent result cross-verification.

Day 7 — Resolve software defects, package the release, generate final documentation and conduct an end-to-end demonstration.

Prioritize mandatory deliverables. Defer advanced features that cannot be scientifically completed within the deadline.

## 22. Final deliverables

Produce:

1. Complete Python source code.
2. Updated High-Level Design document.
3. Updated Low-Level Design document.
4. Research and literature review document.
5. Algorithm specification document.
6. Dataset manifest and data quality report.
7. Experiment results.
8. Model training report.
9. Statistical validation report.
10. Backtesting report.
11. Unit and integration test report.
12. Interactive dashboard.
13. Installation guide.
14. User manual.
15. Project completion report.
16. Future research roadmap.

## 23. Final research report

Answer these questions using actual experiment results:

- What mechanisms explain observed price movements?
- Which patterns were discovered?
- Which research hypotheses were supported?
- Which hypotheses were rejected?
- Which patterns survived unseen-data validation?
- Which algorithm performed best?
- What was its performance versus the baseline?
- What was the maximum validated forecasting horizon?
- What were the most informative features?
- Did transaction costs eliminate the predictive advantage?
- What limitations remain?
- Is further development scientifically justified?

Clearly separate confirmed findings, assumptions, hypotheses and untested claims.

## 24. Critical execution instructions

Do not invent market data, model accuracy, profit figures, citations or test results.

Do not improve reported performance by repeatedly tuning on the final test data.

Maintain an experiment history, including failed attempts.

If testing fails, identify the root cause, correct the implementation where appropriate and rerun validation without compromising the holdout dataset.

Use current official NSE and SEBI requirements for applicable data use and future algorithmic trading compliance.

Complete the maximum scientifically valid implementation possible within the seven-day deadline.

If authorized real-market data is unavailable, deliver a clearly labeled synthetic software demonstration and mark empirical market validation as incomplete.

## 25. Start development

Begin by reviewing the attached HLD and LLD documents.

Identify inconsistencies and blocking dependencies.

Create the repository, verify data access and execute the Day 1 implementation.

Proceed through the remaining phases with reproducible evidence.

The final objective is a scientifically validated market research prototype that discovers and measures predictive market behavior while clearly documenting what it cannot predict.

# **How to validate your final project**

The most important part of TarangaTrace is proving whether your algorithm actually works.

**Historical market data**

Actual authorized NSE observations

**Train the algorithm**

First 60% of trading sessions

**Optimize and validate**

Next 20% of trading sessions

**Freeze the algorithm**

No further tuning using test results

**Predict unseen data**

Final 20% of trading sessions

**Compare prediction vs reality**

Measure accuracy, errors and uncertainty

**Test trading feasibility**

Deduct costs and simulate delays

**Final research conclusion**

Supported, rejected or inconclusive

## **Example expected prediction output**

## **RELIANCE**

Illustrative prediction · Next 5 minutes

Simulated example

# **₹1,450.00**

UP

68%

DOWN

19%

FLAT

13%

| Parameter         | Example output      |
| ----------------- | ------------------- |
| Direction         | UP                  |
| Pattern           | Bullish momentum    |
| Forecast horizon  | 5 minutes           |
| Model             | Logistic regression |
| Validation status | Pending             |

All prices, probabilities and forecast paths above are illustrative, not actual model results or trading signals.

## **Final project completion checklist**

### **TarangaTrace V1.0**

**0%**

0 of 14 milestones completed

Research cross-check completed

HLD and LLD reviewed

Historical data collected and verified

Market decoding engine implemented

Pattern discovery completed

Prediction models trained

Data leakage tests passed

Unseen-data evaluation completed

Prediction results cross-verified

Backtesting completed with costs

Dashboard completed

All mandatory software tests executed

Final research report generated

Software packaged and demonstrated

**My recommendation:** Complete the candle-based prediction engine within the first week. Then extend TarangaTrace into millisecond-level market decoding once you obtain authorized tick-by-tick data.

The main measure of success should not be how impressive the predicted graph looks, but whether the algorithm consistently predicts unseen market movements better than baseline models under realistic conditions.