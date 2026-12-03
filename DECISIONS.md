# Decision log
- 2026-12-03 D1. AEMO sets added (NSW, QLD, SA, TAS, VIC-L); training window 2007-2012, validation 2013, test 2014 (PROTOCOL v1).
- 2026-12-03 D2. Headline metric across sets: MASE; MAPE kept for system loads.
- 2026-12-03 D3. No weather inputs in this version (stated as a limitation).
- 2026-12-03 D4. Pilot on AEMO with the networks that are fastest on one CPU core (TimeXer, SegRNN, iTransformer, DLinear,
  CycleNet); TimeMixer and PatchTST are pending compute, not excluded by result.
- 2026-12-03 D5. Gate 2 rewritten as in PROTOCOL section 9 (Wilcoxon-Holm and MCS on >= 75% of sets) before any AEMO result.
- Earlier (logged retrospectively): the gate penalty was changed after a test result had been seen (replaced by
  validation-based selection); the Hijri lag and the one-year-back token for networks were tested and rejected.
- 2026-12-04 D6. Deviation found: PROTOCOL section 4 lists FARX / FARX14 / FARXG as anchor candidates, but the pilot implementation
  of SAFE chooses between FARX and FARXG only. FARX14 as an anchor is to be implemented before the final stage; pilot tables
  compare SAFE with the anchor it actually used.
- 2026-12-04 D7. Pilot status of Gate 2 (five systems): (a) not met - FARXG has the best average rank, SAFE the second, and the
  Wilcoxon-Holm tests cannot be significant with so few systems; (b) met - SAFE is never significantly worse than its anchor;
  (c) open - ablations on a second system are missing.
- 2026-12-04 D8. The manuscript text on SIPS-L was aligned with PROTOCOL sections 4-5: the 364-day curve is offered to the
  validation gate on every set and SIPS-L is reported next to it (in South Australia the gate admits the curve although
  SIPS-L finds no long-range lag in the daily aggregate).
- 2026-12-04 D9. Pilot status of Gate 2 with all nine sets (seven systems): (a) partly met - SAFE shares the best average rank
  with FARXG and has the lowest mean MASE; it is not significantly worse than any competitor, but the model confidence
  set including SAFE has not been computed; (b) met; (c) open. The pilot uses one seed and default configurations.
