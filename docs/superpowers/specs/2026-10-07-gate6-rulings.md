# Gate 6 Pre-Test Rulings

## Ruling 001 — Architecture selection information set
LSTM and GRU architectures are selected only on `I1_MARKET`. `I0_VOL` and `I2_MARKET_FGI` do not get their own architecture search. After architecture selection, the same frozen architecture for each recurrent family is evaluated across I0/I1/I2.

**Reason:** this separates model-capacity selection from the information-ablation question and prevents the optional FGI variable from choosing the network architecture.

## Ruling 002 — Common validation origins across lookbacks
All neural configurations are scored on the same validation forecast origins: the origins eligible under the maximum frozen lookback of 60 days within each contiguous validation segment. Shorter-lookback models may use their shorter windows, but their QLIKE used for architecture ranking is restricted to this common origin set.

**Reason:** otherwise 7-, 14-, 30-, and 60-day models would be ranked on different calendar samples.

## Ruling 003 — Common final origins for primary model comparison
After LSTM and GRU lookbacks are selected and frozen, the primary sealed-test comparison will use the intersection of forecast origins available to every primary model. The common recurrent start is determined by `max(selected_lstm_lookback, selected_gru_lookback)` within each contiguous test segment. Baseline predictions are restricted to the same origin dates for primary cross-model tables and predictive-comparison tests.

**Reason:** model rankings and DM comparisons must not be confounded by different test dates.

## Ruling 004 — Parameter fitting policy
HAR-RV, Ridge, Linear SVR, LSTM, and GRU estimate learned coefficients/weights from the training split only. Validation is used for architecture selection and neural early stopping, not as additional fitting rows for the primary locked model. GARCH/EGARCH remain expanding one-step-ahead econometric baselines that re-estimate using daily returns observed up to each forecast origin; this asymmetry will be disclosed as part of the benchmark design and limitation.

## Ruling 005 — Deterministic tie break
Validation QLIKE is the sole primary architecture-selection score. Values within `1e-8` are treated as tied. Ties prefer fewer trainable parameters, then shorter lookback, fewer layers, smaller hidden size, lower dropout, and finally lexical configuration key.

## Ruling 006 — CPU execution
The experiment host reports `torch.cuda.is_available() == False`; therefore recurrent Gate 6 runs use CPU. Hardware/software metadata and run timings are preserved. This is an implementation constraint, not evidence about computational limits of Bitcoin markets.
