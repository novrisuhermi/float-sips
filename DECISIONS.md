# Decision log
- 2026-12-03 D1. AEMO sets added (NSW, QLD, SA, TAS, VIC-L); training window 2007-2012, validation 2013, test 2014 (PROTOCOL v1).
- 2026-12-03 D2. Headline metric across sets: MASE; MAPE kept for system loads.
- 2026-12-03 D3. No weather inputs in this version (stated as a limitation).
- 2026-12-03 D4. Pilot on AEMO with the networks that are fastest on one CPU core (TimeXer, SegRNN, iTransformer, DLinear,
  CycleNet); TimeMixer and PatchTST are pending compute, not excluded by result.
- 2026-12-03 D5. Gate 2 rewritten as in PROTOCOL section 9 (Wilcoxon-Holm and MCS on >= 75% of sets) before any AEMO result.
- Earlier (logged retrospectively): the gate penalty was changed after a test result had been seen (replaced by
  validation-based selection); the Hijri lag and the one-year-back token for networks were tested and rejected.
