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
- 2026-12-05 D10. PROTOCOL amended to version 2 (computational deviation in section 6, documented above); the manuscript
  states the deviation. SAFE is evaluated as the average over seeds of single models; earlier tables averaged the forecasts
  of the seeds (a seed ensemble), which favoured SAFE against single-seed baselines - corrected.
- 2026-12-05 D11. Main results restricted to one test set per power system; East Java test 2023 and Victoria (vic_elec) moved
  to the history-length analysis. Ablations repeated on a second system (QLD).
- 2026-12-05 D12. Gate 2 on the amended evidence (seven systems; SAFE averaged over seeds of single models):
  (a) met - SAFE shares the best average rank with FARXG, is not significantly worse than any competitor (Wilcoxon-Holm 5%)
  and is in the 10% model confidence set on 7 of 7 systems; (b) met - never significantly worse than its anchor (DM 5%);
  (c) NOT met - on East Java and Queensland only the anchor token and the one-year-back token are needed; the mixture of
  experts, the gate and the lag attention change MAPE by at most 0.01 points, and the in-sample anchor is slightly more
  accurate than the cross-fitted one. By section 9 the rule is to simplify and retarget. Reported as such in the paper.
- 2026-12-05 D13. East Java removed from the manuscript at the authors' request: its data are not public, so the
  time-series foundation models (run on external compute) cannot be evaluated on it. All reported results now use the six
  public systems (ES, NSW, QLD, SA, TAS, VIC); Queensland replaces East Java as the illustrated system (Fig. 1,
  interpretation, day types, cost), ablations are on Queensland and Victoria, and the history-length analysis uses
  Victoria only. The rejected-design table (all East Java experiments) is dropped. Consequences on the six systems:
  FARXG has the best average rank (2.00) and SAFE the second (2.17); mean MASE FARXG 0.5377, SAFE 0.5383; SAFE is in the
  10% MCS on 6 of 6 systems. Gate 2(a) is therefore not met on the best-rank criterion. The East Java code paths stay in
  the repository (data loader, Hijri map) but are not used in the paper.
- 2026-12-05 D14. Zero-shot foundation models run on Google Colab with final_stage/tsfm_colab.ipynb (public data
  byte-identical to the paper's; seasonal naive reproduces the benchmark). Chronos-2: MAPE 2.08-5.28, less accurate than
  SAFE on 6 of 6 systems. TimesFM 2.5: MAPE 0.59-2.44, 1.1-5.5 times below the best model trained on the training years.
  Its pretraining corpus (Salesforce/GiftEvalPretrain) contains australian_electricity_demand (Monash, five states,
  2002-2015), elecdemand (one year of half-hourly readings, 71 KB: Victoria 2014, our Victorian test year) and spain:
  test-set leakage. Both models are reported but excluded from all tests. Pairwise DM tests over the ten clean models:
  SAFE, FARXG and FARX14 are in the 10% MCS on 6 of 6 systems; FARXG and FARX14 are never significantly beaten, SAFE once
  (FARX14 on Spain), every network on at least two systems. SAFE is therefore not the single best model.
- 2026-12-06 D15. Terminology: "no-harm selection" renamed "anchor-fallback selection" (early stopping whose candidates
  include update 0, where SAFE equals its anchor); the guarantee of Proposition 6 is called non-inferiority. The
  history-length analysis now uses the same five AEMO series with two training years (2011-2012; keys NSW2y, QLD2y, SA2y,
  TAS2y, VICL2y in code/data.py) instead of the separate vic_elec data. Fig. 3 shows the MASE matrix only.
- 2026-12-06 D16. Time-series foundation models are excluded from the manuscript entirely: their pretraining corpora
  contain the public test series (D14), so their errors are not comparable. The evidence stays in this log and in
  results/tsfm_results.jsonl in case a reviewer asks.
- 2026-12-06 D17. Repository aligned with the manuscript: README rewritten; the roadmap, the revision results log, scripts not
  used in the paper and the East Java and vic_elec result files removed; results/summary.json and results/sips_long.json keep
  the six public systems; the foundation-model check (D14, D16) moved to audit/foundation_models/. Repository renamed to safe.
- 2026-12-06 D18. Terminology and references, no change to models, code paths or results: "daypart attention" renamed
  "time-of-day attention" (the term "daypart" comes from broadcasting and is not used in the load-forecasting or ML
  literature) in the manuscript, Fig. 1, README and code comments; the anchor is related to the anchor boxes of Faster
  R-CNN (Ren et al., IEEE TPAMI 2017), calendar-specialised experts to Devaine et al. (Machine Learning 2013), and
  non-inferiority to the FDA guidance of November 2016. PROTOCOL.md is unchanged.
- 2026-12-06 D19. Pre-submission review and reframing. The registered gate 2 failed on both conditions (D12, D13), so the
  manuscript now reports SAFE as the tested question: title "What Does a Neural Correction Add to Functional Autoregression? A Fair
  Benchmark for Day-Ahead Electricity Demand Curves", Computer Society template, a table of registered rules, deviations and outcomes,
  SIPS described as a magnitude heuristic and SIPS-L as a diagnostic, Proposition 6 restated as the excess risk of the stage-one checkpoint,
  the Faster R-CNN and FDA references of D18 removed. Exploratory analyses added after the review (not registered): residual correctors
  (linear, MLP, LightGBM; exp2.py --model CORR), lag selectors (FLOAT_LAGS), FARX14G, SAFE averaged with a validation-chosen network, and a
  third SAFE seed on every system (code/jobs.py). Networks keep one seed; the registered tuning stage was not run.
- 2026-12-06 D20. The registered final stage (PROTOCOL §6: 20 configurations chosen on validation and five seeds for every neural model,
  SAFE included) is prepared for Google Colab: final_stage/run_final.py resumes finished runs, runs the models of the paper by default,
  logs every run and reuses the selection run as seed 0; tools/final_stage_colab.ipynb runs it with the results kept on Google Drive.
  Its results will replace the single-seed, fixed-setting networks and the three-seed SAFE in the tables once available.
