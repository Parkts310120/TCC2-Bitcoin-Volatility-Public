# Gate 5 Verification Record

Verification date: 2026-10-07 UTC
Branch: `feat/gate5-real-experiment`

## Success criteria

1. **PASS — legacy baseline preserved.** Full suite: `60 passed`.
2. **PASS — official Binance 5-minute acquisition.** Bounded real smoke completed with official Sep/Oct 2024 BTCUSDT 5m monthly archives and checksum validation.
3. **PASS — realized variance numeric fixture.** `tests/test_realized.py` verifies explicit sum of squared 5-minute log returns.
4. **PASS — completeness/UTC checks.** Tests reject incomplete/invalid days and the real smoke produced an auditable quality report without interpolation.
5. **PASS — leakage controls.** Train-only scaling, chronological partitions, train-only regime thresholds, target alignment, and gap-safe recurrent windows are covered by tests.
6. **PASS — common interface for all eight candidates.** `tests/test_experiment.py` executes Persistence, HAR-RV, GARCH, EGARCH, Ridge, Linear SVR, LSTM, and GRU through `tcc2.experiment.run_candidate_model`.
7. **PASS — QLIKE and secondary metrics.** Known-value tests cover QLIKE and MSE/RMSE/MAE on realized-volatility scale; DM/Holm tests are also present.
8. **PASS — traceable real-data smoke with sealed test.** Smoke artifacts include config, environment, raw/normalized/RV/modeling hashes, split manifest plus its hash, quality report, regime thresholds, and `SMOKE_ONLY.txt`; `test_is_sealed=true`.
9. **PASS — no synthetic scientific claim.** Synthetic mode remains explicitly software-only and the Gate 5 real smoke contains no synthetic fallback marker.

## Adversarial FGI smoke

Alternative.me coverage audit for 2020-01-01..2026-09-30 found one missing source date: `2024-10-26 UTC`. Because contemporaneous timing is conservatively lagged one day, the affected forecast origin is `2024-10-27 UTC`.

The Oct-2024 real smoke confirmed that this origin is excluded by the common-sample policy before split boundaries are calculated. I0/I1/I2 therefore use the same eligible forecast-origin sample for information-ablation comparisons, without forward filling.

## Final verification commands

- `python -m compileall -q src`
- `python -m pytest -q` -> `60 passed`
- `git diff --check` -> no whitespace errors
- `python -m tcc2.gate5_pipeline smoke --start-date 2024-10-01 --end-date 2024-10-31 --warmup-start 2024-09-01 ...` -> exit 0

## Scope boundary

Gate 5 PASS means the real experimental machinery is implemented and audited. It does not establish support for the TCC hypothesis. Final model selection and scientific results belong to Gate 6 and later gates, and the final sealed test must remain unopened until validation-only selection is complete.
