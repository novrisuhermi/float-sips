# Revision plan (from the internal self-review)
Phase 1 - fairness and evaluation setting (decisive)
- [ ] target-day calendar for every baseline (calendar head)
- [ ] refit on train + validation (2020-2023) after validation-based selection of the number of updates
- [ ] calendar-aware linear functional baseline (FARX) and LightGBM with lags + calendar
- [ ] FLOAT with a calendar-aware FAR path (FARX warm start)
- [ ] several seeds for all neural models
Phase 2 - breadth: temperature curves for Victoria, more public double-seasonal data sets, time-series foundation models
Phase 3 - method/theory: horizon-specific SIPS for direct multi-day models, SIPS as a plug-in for other networks,
          approximate-recovery result for non-level-preserving operators, larger simulation, SIPS-K multiplicity control
Phase 4 - writing: sensitivity analyses, attention faithfulness tests, reproducibility statement
