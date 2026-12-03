# Gate 5 Implementation Rulings

## Ruling 001 — Common sample for information ablation

**Observed:** The Alternative.me historical Fear & Greed series queried during Gate 5 contained one missing source date inside the frozen 2020-01-01..2026-09-30 period: 2024-10-26 UTC.

**Risk:** If I0/I1 retained forecast origins that I2 had to drop, apparent performance differences could be confounded by different evaluation samples rather than information richness.

**Decision:** Targets are aligned on the full contiguous market timeline first. Then rows without a complete I2 feature vector are excluded before chronological 70/15/15 split boundaries are calculated. The same resulting forecast-origin sample is therefore available to I0, I1, and I2. Missing FGI is never forward-filled.

**Scientific impact:** This is a conservative anti-confounding rule. It can only reduce the usable sample; it does not add information or use future observations.

## Ruling 002 — Unified model execution interface

**Observed:** Baselines and recurrent models were individually executable but initially exposed through separate APIs.

**Risk:** Separate execution paths make timing, metric calculation, alignment, and provenance easier to implement inconsistently.

**Decision:** All eight frozen candidates are dispatched through `tcc2.experiment.run_candidate_model`, which returns aligned positive variance forecasts, common QLIKE/volatility metrics, and a common process-cost record.

**Scientific impact:** No model specification was changed. This ruling standardizes evaluation plumbing only.

## Ruling 003 — Strong sealed-test boundary for tuning

**Observed:** The first tuning-preparation implementation persisted the complete modeling dataset, which physically exposed final-test targets even though no test metric was calculated.

**Risk:** Availability of final-test targets could permit accidental or informal model selection against the sealed set.

**Decision:** Gate 6 tuning artifacts persist only training and validation rows. The final-test partition is represented only by row/date metadata and a deterministic SHA-256 commitment. Opening the test later records the same partition commitment in `SEALED_TEST_OPENED.json`.

**Scientific impact:** The final test remains materially unavailable during model selection while its identity is cryptographically committed in advance.
