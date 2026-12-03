# Gate 5 — Real Bitcoin Volatility Experiment Design

## Goal
Implement the Gate 4 protocol as a reproducible real-data experiment that tests how model complexity, information richness, and market regime affect one-day-ahead Bitcoin realized-variance forecasting.

## Academic continuity
This design preserves the TCC I core: Bitcoin, volatility, LSTM, historical market data, Python, data engineering, integrity controls, and quantitative evaluation. It extends the earlier MVP by replacing the daily rolling-volatility target with intraday realized variance and adding strong statistical/econometric baselines, regime analysis, and compute-cost measurement.

## Research question implemented by the code
To what extent do additional model complexity and richer information improve out-of-sample Bitcoin volatility forecasts, and how stable are those gains across volatility regimes relative to their computational cost?

## Frozen market scope
- Asset: BTCUSDT Spot only.
- Primary source: official Binance Data Collection historical files (`data.binance.vision`).
- Raw frequency: 5-minute candles.
- Calendar: 24/7 market, UTC only.
- Main period: 2020-01-01 00:00:00 UTC through 2026-09-30 23:59:59 UTC.
- No October 2026 data in the main sample because the month is incomplete at protocol freeze time.
- No price-direction, trading, BUY/SELL, or portfolio objective.

## Realized-variance target
For each 5-minute close P[d,i], compute intraday log return:

`r[d,i] = ln(P[d,i] / P[d,i-1])`

Daily realized variance is:

`RV[d] = sum_i r[d,i]^2`

The primary supervised target is one day ahead:

`target[d] = RV[d+1]`

All predictors for target day d+1 must be available no later than the forecasting cut-off at the end of day d.

For human-readable volatility metrics, realized volatility is `sqrt(RV)`; QLIKE remains on the positive variance scale.
## Information sets
Three nested information sets are frozen:

- `I0_VOL`: historical realized-variance information only (lags and backward-looking aggregates).
- `I1_MARKET`: `I0_VOL` plus market information available by the forecast cut-off, including daily return, absolute return, volume-derived features, and daily log range `ln(high/low)`.
- `I2_MARKET_FGI`: `I1_MARKET` plus the Alternative.me Crypto Fear & Greed Index when its timestamp proves availability by the forecast cut-off.

Fear & Greed is treated as a composite market-state/sentiment proxy, not as pure sentiment and not as a causal variable. If historical publication timing cannot be established for an observation, that observation cannot be used as contemporaneously available input.

## Models
The final candidate set is:

1. Persistence: `RV_hat[t+1] = RV[t]`.
2. HAR-RV using Bitcoin calendar horizons 1, 7, and 30 days.
3. GARCH(1,1).
4. EGARCH(1,1).
5. Ridge regression.
6. Linear SVR.
7. LSTM.
8. GRU.

LSTM remains the TCC I central neural model. GRU is the recurrent comparator. HAR/GARCH-family models are finance baselines; Persistence is the sanity baseline; Ridge and Linear SVR test whether relatively simple machine-learning models capture most attainable gain.

## Chronological partitions
- Split: 70% train / 15% validation / 15% sealed test.
- No random shuffle.
- Objective data-quality exclusions happen before split boundaries are calculated.
- The sealed test cannot be used for model selection, feature selection, lookback selection, architecture selection, seed selection, or sentiment inclusion decisions.
- All scalers and transformations that estimate parameters are fit on training data only.

## Neural input windows and tuning
Candidate lookbacks: `{7, 14, 30, 60}` days.

Base neural search space:
- hidden units: `{32, 64}`;
- recurrent layers: `{1, 2}`;
- dropout: `{0.0, 0.2}` where valid;
- optimizer: Adam;
- learning rate: `1e-3`;
- batch size: `32`;
- maximum epochs: `200`;
- early stopping patience: `20`;
- model-selection loss: validation QLIKE.

The test set is not opened during this selection.
## Seeds and neural reporting
Frozen seeds are `{17, 42, 73}`.

For the selected LSTM/GRU configuration, each seed is executed independently. The primary neural point forecast is the mean of the three seed forecasts. Seed-level metrics are retained to quantify training variability.

## Information ablation
The same selected recurrent architecture is evaluated under the nested information sets:

`I0_VOL -> I1_MARKET -> I2_MARKET_FGI`

The ablation is designed to isolate whether additional observable information improves out-of-sample performance. Hyperparameters must not be separately retuned on the sealed test or selected after seeing test results.

## Capacity experiment
A separate LSTM capacity experiment uses:
- fixed information set selected before test evaluation;
- lookback `30`;
- one recurrent layer;
- hidden units `{16, 32, 64, 128}`;
- seeds `{17, 42, 73}`;
- same optimization/evaluation rules.

This experiment evaluates marginal forecast gain versus computational cost. It does not establish a universal computational limit of financial markets and cannot be used to claim irreducible unpredictability.

## Metrics
Primary metric on variance scale:

`QLIKE = RV / RV_hat - ln(RV / RV_hat) - 1`

Lower is better. Predictions supplied to QLIKE must be strictly positive; implementation must use a documented positive-floor safeguard only for numerical validity, not to improve ranking.

Secondary metrics on realized-volatility scale `sqrt(RV)`:
- MSE;
- RMSE;
- MAE.

The reporting layer must keep variance-scale and volatility-scale metrics explicitly separated.

## Predictive-comparison statistics
Primary pairwise statistical comparisons use Diebold-Mariano loss differentials when methodological assumptions are satisfied.

Priority comparisons:
- each candidate versus HAR-RV;
- selected LSTM versus best non-neural baseline.

When multiple related hypotheses are tested, use Holm correction. Model Confidence Set may be added only as a documented robustness analysis; it is not a Gate 5 release blocker.

## Regime analysis
Volatility regimes are defined without looking at validation/test outcomes.

Using training-set RV only:
- low regime: `RV <= train q33`;
- medium regime: `train q33 < RV < train q67`;
- high regime: `RV >= train q67`.

The frozen training thresholds are then applied unchanged to validation/test periods.
## Data-quality rules
A valid UTC day must contain exactly 288 distinct 5-minute candles after sorting and deduplication.

For missing/duplicate/malformed candles:
1. attempt recovery from the official Binance historical source;
2. record the anomaly and recovery action;
3. never interpolate or fabricate market prices;
4. if completeness cannot be established, invalidate that day;
5. features/windows depending on an invalid day must not silently bridge across the gap.

OHLC prices must be positive, volume non-negative, timestamps unique and strictly increasing after normalization.

## Leakage controls
For a forecast of day `t+1`, every model input must be derivable using information timestamped no later than the end of day `t` UTC.

Mandatory automated assertions:
- target date is strictly after the latest input timestamp;
- scaler fit statistics come from training rows only;
- train/validation/test dates do not overlap;
- recurrent windows do not cross partition boundaries;
- regime thresholds come from train only;
- sentiment availability timestamp is not later than forecast cut-off;
- no test metric is read by tuning/model-selection code.

## Computational-cost measurements
Record for every model/run where applicable:
- training wall-clock time;
- inference wall-clock time;
- peak memory or the closest reproducible available process/device measure;
- hardware/device identifier;
- trainable parameter count for neural models;
- Python and package versions.

Cost measurements are descriptive. They are interpreted jointly with forecast performance and cannot by themselves establish market predictability limits.

## Integrity and artifacts
Persist SHA-256 and provenance for:
- downloaded raw Binance archives/files;
- normalized 5-minute dataset;
- daily realized-variance dataset;
- merged modeling dataset;
- chronological split manifest;
- prediction files.

Persist experiment configuration, commit SHA, seeds, selected hyperparameters, package versions, model checkpoints, predictions, metrics, statistical-test outputs, regime thresholds, data-quality report, and compute-cost report.

## Failure behavior
- Network/download failure must raise a clear error; no synthetic fallback in real mode.
- Synthetic mode remains software-only and must be labeled non-academic.
- Missing or temporally ambiguous Fear & Greed data must never be backfilled with future information.
- Nonpositive RV predictions passed to QLIKE must trigger the documented numerical floor and an audit count.
- Insufficient data after objective exclusions must stop the run rather than relax the protocol silently.

## Success criteria for Gate 5
Gate 5 passes only when:
1. the legacy 18-test baseline is preserved or intentionally replaced by stronger tests;
2. official 5-minute Binance historical acquisition works for a bounded smoke interval;
3. daily RV construction is numerically verified on a hand-checkable fixture;
4. data-completeness and UTC checks pass;
5. split/scaling/window leakage tests pass;
6. Persistence, HAR-RV, GARCH, EGARCH, Ridge, Linear SVR, LSTM, and GRU are executable through a common experiment interface;
7. QLIKE plus MSE/RMSE/MAE are tested against known values;
8. real-data smoke execution produces traceable artifacts without opening the final sealed test for model tuning;
9. no scientific claim is made from synthetic data.

## Non-goals
- predicting Bitcoin price or direction;
- trading recommendations;
- portfolio optimization;
- multiple cryptocurrencies;
- Transformer/FinBERT expansion in the primary Gate 5 experiment;
- claiming quantum computing solves forecasting;
- claiming residual error is irreducible or purely informational.
## Warm-up and target transformation
Historical acquisition must include a pre-2020 warm-up buffer sufficient for the maximum 60-day lookback and 30-day HAR/feature aggregates. Warm-up observations are used only to construct valid features for the frozen main sample; they are not counted as main-sample observations. The implementation must record the exact warm-up start date in configuration.

For Ridge, Linear SVR, LSTM, and GRU, the supervised response used for fitting is `z = ln(RV)`. Model output is transformed back with `RV_hat = exp(z_hat)` before QLIKE and realized-volatility metrics are calculated. No post-hoc transformation chosen using sealed-test results is permitted.

GARCH(1,1) and EGARCH(1,1) are fit to daily log returns available through the forecast origin and produce one-step-ahead conditional-variance forecasts, which are compared against next-day realized variance. HAR-RV and Persistence forecast realized variance directly.