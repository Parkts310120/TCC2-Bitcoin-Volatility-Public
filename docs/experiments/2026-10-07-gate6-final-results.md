# Gate 6 — Final sealed-test results — 2026-10-07

## Status

Gate 6 final sealed-test evaluation completed once, with no post-test retuning.

- Gate 5 validated SHA: `24eaeb0f3ae6764326c071214779351201345df7`
- Canonical pre-test selection manifest commit: `39eb12e29574b5c1bed230737e3b1a317a703897`
- Final-evaluation runner commit: `c13a8109fb11ee3a30f970c616029fde1f747a7e`
- Sealed-test commitment: `952a76ea74f6e26704ca85936922caf534a49dfa15c6f04d0029126b81a1df9a`
- Observed opened-test SHA-256: `952a76ea74f6e26704ca85936922caf534a49dfa15c6f04d0029126b81a1df9a`
- Opening event UTC: `2026-10-07T14:38:56.832028+00:00`
- Opening marker status: `opened_for_gate6_evaluation`
- Common final origins: 358
- Common-origin interval: `2025-10-07` through `2026-09-29` UTC
- Successful primary models: 8/8
- Primary failures: 0
- Ablation failures: 0
- DM pairwise comparisons: 28
- Post-test retuning: **none**

## Audit chronology

1. `39eb12e` — `2026-10-07T11:28:22-03:00` — canonical model-selection manifest frozen before test access.
2. `c13a810` — `2026-10-07T11:35:54-03:00` — final evaluation runner frozen.
3. Sealed test opened once at `2026-10-07T14:38:56.832028Z` (`11:38:56-03:00`) by runner commit `c13a810`; observed SHA matched the precommitted SHA exactly.
4. `bb997f2` — `2026-10-07T11:58:29-03:00` — a second manifest-like artifact was created after the opening event. **This is a non-canonical post-opening archival duplicate and MUST NOT be cited as the pre-test selection lock.** The canonical lock is `39eb12e`, which is also the `selection_manifest_commit` recorded by the final evaluation.

This chronology is preserved explicitly so the existence of `bb997f2` cannot be mistaken for post-test model selection. No model, feature set, lookback, seed, or hyperparameter was changed after the test was opened.

## Primary sealed-test metrics

Primary metric: QLIKE on variance scale. Secondary metrics: MSE/RMSE/MAE on `sqrt(RV)`.

| Model | Information set | n | QLIKE | MSE | RMSE | MAE |
|---|---|---:|---:|---:|---:|---:|
| LSTM | I1_MARKET | 358 | **0.1922262257** | 0.0000579095 | 0.0076098268 | 0.0049309969 |
| GRU | I1_MARKET | 358 | 0.1962990215 | **0.0000535357** | **0.0073168069** | **0.0045529574** |
| Linear SVR | I1_MARKET | 358 | 0.2999753074 | 0.0000839927 | 0.0091647539 | 0.0062043050 |
| Ridge | I1_MARKET | 358 | 0.3058078487 | 0.0000860196 | 0.0092746762 | 0.0062706901 |
| GARCH | native | 358 | 0.3283415072 | 0.0001068836 | 0.0103384526 | 0.0075458959 |
| EGARCH | native | 358 | 0.3346165018 | 0.0001056601 | 0.0102791084 | 0.0079081165 |
| HAR-RV | native | 358 | 0.4047291414 | 0.0001334294 | 0.0115511629 | 0.0094177094 |
| Persistence | native | 358 | 0.4716803936 | 0.0000980532 | 0.0099021840 | 0.0063943411 |

Under the pre-specified primary metric, LSTM ranks first and GRU second. Under RMSE/MAE, GRU ranks first. Therefore the result is metric-sensitive in the ordering of the two recurrent models, while both remain substantially stronger than the non-recurrent candidates on global QLIKE.

## Diebold–Mariano + Holm

The LSTM–GRU difference is **not statistically significant**: raw `p = 0.744396`, Holm-adjusted `p = 0.978673`.

Both recurrent models have significantly lower QLIKE loss than the stronger linear baselines after Holm correction:

- Ridge vs LSTM: Holm `p = 7.24065e-08`; mean loss difference = `+0.113582` (Ridge worse).
- Ridge vs GRU: Holm `p = 2.41111e-06`; mean loss difference = `+0.109509` (Ridge worse).
- Linear SVR vs LSTM: Holm `p = 1.81458e-07`; mean loss difference = `+0.107749` (Linear SVR worse).
- Linear SVR vs GRU: Holm `p = 1.98427e-05`; mean loss difference = `+0.103676` (Linear SVR worse).
- GARCH vs LSTM: Holm `p = 9.27895e-11`; mean loss difference = `+0.136115` (GARCH worse).
- GARCH vs GRU: Holm `p = 1.74953e-06`; mean loss difference = `+0.132042` (GARCH worse).
- EGARCH vs LSTM: Holm `p = 1.07129e-09`; mean loss difference = `+0.142390` (EGARCH worse).
- EGARCH vs GRU: Holm `p = 2.28399e-05`; mean loss difference = `+0.138317` (EGARCH worse).

These tests support superiority of the recurrent families over these baselines on aggregate QLIKE in this sealed sample, but do not establish superiority of LSTM over GRU.

## Regime stability

QLIKE by train-threshold regime:

| Regime | Best model | QLIKE | Key implication |
|---|---|---:|---|
| Low | LSTM | **0.2150991779** | recurrent model best |
| Medium | GRU | **0.1508308330** | recurrent model best; LSTM nearly tied at 0.1517271787 |
| High | EGARCH | **0.1687853218** | recurrent models are not uniformly best across regimes |

Selected recurrent-model QLIKE by regime:

- LSTM: low `0.215099`; medium `0.151727`; high `0.196221`.
- GRU: low `0.224486`; medium `0.150831`; high `0.188554`.

The regime result directly supports a bounded conclusion: aggregate gains from recurrent models are not perfectly stable across market states. In the high-volatility regime, EGARCH achieved the lowest QLIKE.

## Information-set ablation

Architectures were frozen from I1 validation selection and not retuned by information set.

| Model | I0_VOL QLIKE | I1_MARKET QLIKE | I2_MARKET_FGI QLIKE |
|---|---:|---:|---:|
| LSTM | 0.4096128594 | **0.1922262257** | 0.5079462644 |
| GRU | 0.2610898663 | **0.1962990215** | 0.5855611920 |

The market-information set I1 was best for both recurrent families. Adding the FGI proxy in I2 did not improve sealed-test QLIKE; it materially worsened it in this experiment. This does **not** prove that sentiment is useless or causal effects are absent. It only shows that this specific lagged FGI proxy did not add predictive value under the frozen design and sample.

## Capacity experiment — validation only

Fixed LSTM design: I1_MARKET, lookback 30, one recurrent layer, seeds `{17,42,73}`.

| Hidden size | Parameters | Validation QLIKE | Training seconds |
|---:|---:|---:|---:|
| 16 | 1,617 | 0.2871628260 | 44.636 |
| 32 | 5,281 | 0.3102038648 | 75.693 |
| 64 | 18,753 | 0.2748802605 | 212.812 |
| 128 | 70,273 | **0.2569414587** | 75.425 |

Within this capacity sweep, increasing hidden size did not produce monotonic predictive gains (16→32 worsened QLIKE), and the best capacity-sweep configuration (`h=128`, QLIKE 0.256941) was still worse than the independently selected LSTM architecture (`lookback=7`, `h=64`, validation QLIKE 0.193961). Training time is host/run specific and is descriptive rather than a universal complexity bound.

## Cost observations

Primary wall-clock times on the recorded CPU host:

- Persistence: ~0.0006 s
- HAR-RV: ~0.0073 s
- Ridge: ~0.0032 s
- Linear SVR: ~0.146 s
- GARCH: ~4.72 s
- EGARCH: ~7.02 s
- LSTM: ~28.01 s
- GRU: ~61.82 s

The recurrent gains therefore came with materially higher compute cost than the simple linear baselines, consistent with the thesis hypothesis that predictive gains need not scale monotonically or cheaply with model complexity.

## Final artifact hashes

Artifacts remain under `artifacts/gate6/final-results/20261007T143850398217Z_sealed_open/` on the experiment host.

- `FINAL_EVALUATION_COMPLETE.json` — `6540b6dee1514fa928d64d56cee974ff7dd73113070ba4029255b5a7bb28e92d`
- `primary_metrics.csv` — `828cb3bbfca5ffe90bfde766ffc799f5b34e2f81510bdcf425e6c63cc84bdef9`
- `primary_predictions.csv` — `d899878cb977c8b259d90f6a31dd94f734335cb18f91f79dd62978e16ea8cee7`
- `regime_metrics.csv` — `ad6e0e6c0fdf0a5d53391e115f72badff01c17b458b3c093f71a095418825396`
- `dm_holm.csv` — `b4eff04ee89c27b143c6990cc1e281c7af160cefd5977aa85ec12b31df4f5701`
- `ablation_metrics.csv` — `b5a9065ba278af43e6099f03e3090c1ccb8a8dfec27e1af3b47e558a068efde9`
- `ablation_predictions.csv` — `55088c5c0b66595277faa55236fbf6b3686d547e0b9c4ec7661d7fdf08c022fc`
- `costs.csv` — `60cdad9ffbd5b45157e21010c98be63230f8f2fb457673d333517990f44dc296`
- `failures.csv` — `d964fd33bc9ec1a312fb54344934825dfaed5e454e71c822fb1f7f7ee37ab7e6`

## Scientific interpretation boundary

The sealed experiment supports the following bounded statements:

1. On aggregate QLIKE over this sealed sample, the frozen LSTM and GRU substantially outperformed Persistence, HAR-RV, GARCH, EGARCH, Ridge and Linear SVR.
2. There is no evidence here that LSTM is statistically superior to GRU after multiplicity correction.
3. The recurrent advantage is not perfectly stable by regime; EGARCH leads QLIKE in the high-volatility regime.
4. Enriching I1 with the lagged FGI proxy did not improve performance and substantially worsened QLIKE for both recurrent models in this experiment.
5. Greater neural capacity did not produce monotonic gains in validation, and recurrent improvements came with materially higher compute cost.

These are sample- and protocol-specific results. They do not establish causality, universal market predictability, or that richer information or greater complexity is generally harmful. Quantum-computing discussion remains prospective only.
