# TCC2 Volatility Modeling MVP — Design

## Goal
Deliver a reproducible, functional TCC2 codebase that models next-day Bitcoin volatility from daily historical market data, compares recurrent sequence models, and tests whether adding a market-sentiment signal improves performance.

## Academic continuity
The TCC1 report defines Bitcoin historical data, LSTM, data engineering, data-integrity controls, and MSE/RMSE/MAE as core elements. This MVP preserves those commitments while adding a sentiment signal and an alternative recurrent model for comparison.

## Research question implemented by the code
Does adding a daily market-sentiment variable improve one-step-ahead Bitcoin volatility modeling compared with using market variables alone, and how do LSTM and GRU compare under the same experimental protocol?

## Scope frozen for MVP
- Asset: BTCUSDT only.
- Frequency: daily candles.
- Market source: Binance public REST API.
- Sentiment source, default: Alternative.me Crypto Fear & Greed Index (daily, no key required).
- Optional sentiment extension: FinBERT over timestamped financial/Bitcoin headlines supplied as CSV.
- Target: next-day 7-day realized volatility, computed as rolling standard deviation of log returns and shifted one day ahead.
- Look-back: 30 daily observations by default.
- Models: LSTM and GRU in PyTorch.
- Feature sets:
  1. market-only baseline;
  2. market + sentiment.
- Evaluation: chronological train/validation/test split; MSE, RMSE, MAE on original target scale.
- Outputs: metrics CSV/JSON, predictions CSV, training history, plots, dataset hashes.

## Data flow
1. Download daily BTCUSDT OHLCV candles from Binance.
2. Normalize timestamps to UTC and validate monotonic unique daily index.
3. Compute log returns and technical/volatility features.
4. Download Fear & Greed history and map its 0-100 index to [-1, 1].
5. Merge by UTC calendar day.
6. Build target `target_volatility` = realized volatility at t+1.
7. Split chronologically before fitting scalers.
8. Fit scalers using training data only.
9. Convert each split into 30-day sequences without crossing split boundaries.
10. Train LSTM and GRU for both feature sets.
11. Inverse-transform predictions and calculate MSE/RMSE/MAE.
12. Save artifacts and SHA-256 hashes for traceability.

## Features
Market features:
- `log_return`
- `range_pct`
- `volume_log_change`
- `ma7_gap`
- `ma30_gap`
- `realized_vol_7`
- `realized_vol_30`

Sentiment feature:
- `sentiment_score`, default = `(fear_greed_value - 50) / 50`, clipped to [-1, 1].

Optional FinBERT feature:
- headline sentiment score = `P(positive) - P(negative)`;
- aggregate by UTC day using mean;
- may replace or be compared with the Fear & Greed score later without changing model code.

## Leakage controls
- Target is shifted forward one day.
- Data is never randomly shuffled across time for train/test splitting.
- Scalers are fit on training rows only.
- Sequence windows are built independently inside train, validation, and test partitions.
- Metrics are computed after inverse-transforming target values.

## Integrity and reproducibility
- Save raw and processed CSV files where practical.
- Save SHA-256 for every dataset used in an experiment.
- Record configuration and random seed.
- Fixed seeds for NumPy and PyTorch.
- No trading recommendation or buy/sell output.

## Failure behavior
- Network/API failures raise clear errors and never silently substitute fabricated real data.
- `--synthetic` exists only for offline smoke tests and is labeled as non-academic data.
- Missing sentiment days are forward-filled only after sorting; remaining leading gaps are neutral (0.0).
- Insufficient rows for rolling windows or look-back raise explicit validation errors.

## Success criteria for day 1
- Unit tests for features, chronological split, sequence construction, metrics, and hashing pass.
- Offline synthetic end-to-end experiment trains at least one model and writes metrics/predictions.
- Live data collectors for Binance and Alternative.me are implemented and callable.
- README contains one-command Colab/local execution instructions.
