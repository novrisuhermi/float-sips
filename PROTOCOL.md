# PROTOCOL (pre-registered) - version 1, 3 December 2026; amended to versions 2 and 3, 5 December 2026 (see the end)

Written and committed before any run on the AEMO sets. Changes after this commit are logged in DECISIONS.md.

## 1. Task
Day-ahead forecasting of the next daily curve and recursive forecasts 1-7 days ahead.

## 2. Test sets and splits (training / validation / test)
| Set | Series | Splits |
|---|---|---|
| EJ 2024 | East Java system load, 30 min (private) | 2020-22 / 2023 / 2024-01-01..2025-01-06 |
| EJ 2023 | same system, second origin | 2020-21 / 2022 / 2023 |
| VIC-S | Victoria `vic_elec`, 30 min | 2012-01..2013-08 / 2013-09..12 / 2014 |
| ES | Spain total load, 1 h | 2015-16 / 2017 / 2018 |
| NSW, QLD, SA, TAS, VIC-L | AEMO demand, 30 min, NEM time (tsibbledata `data-raw/vic_elec/<STATE>2015`) | 2007-12 / 2013 / 2014 |

The AEMO training window is the six most recent years before validation (structural change in Australian demand,
volume comparable to East Java); it is the same for every model. Planned: ECL and Traffic panels, Solar-AL, a second
AEMO origin (test 2013).

## 3. Information set
Every model receives the past curves and the calendar of past days and of the target day (weekday, public holiday,
festival window, Ramadan where relevant, annual harmonics). Public holidays are known in advance. No weather inputs.
Networks read a 14-day window plus a calendar head for the target day; experts and SAFE read the screened lags.

## 4. Selection
Every choice (number of updates, penalties, anchor among FARX / FARX14 / FARXG, use of a long lag, combination
weights) is made on the validation period with models fitted on the training years. Models are then refitted on
training + validation data. Test data are never used for a decision. A change made after seeing a test result is
flagged in DECISIONS.md and redone with validation-based selection.

## 5. Structure discovery
SIPS on the training years: J = 14, BH q = 0.05, mass 0.95, at most 8 lags. SIPS-L candidates {357, 364, 365, 371, 728}
and the Hijri map (East Java only), BH q = 0.05, rounding to whole weeks, validation gate. Sensitivity: Benjamini-Yekutieli.

## 6. Seeds and tuning
Final protocol: 5 seeds for every neural model (mean and sd); the same tuning budget (20 configurations per model per
set, including the look-back) selected on validation.
Status at version 1: PILOT - seed 0 (SAFE up to 3 seeds) and the default configurations of the official implementations.
Pilot results are labelled as such and do not change this protocol.

## 7. Metrics
Headline across sets: MASE (scale = in-sample MAE of the weekly seasonal naive on the training years). Also MAPE (system
loads), RMSE, errors by day type, horizons 1-7, interval coverage and width.

## 8. Tests
Per set: Diebold-Mariano with the Harvey-Leybourne-Newbold correction on daily mean squared errors of standardised
curves; model confidence set (10%). Across sets: average ranks, Friedman test, Wilcoxon signed-rank test of SAFE against
each competitor with Holm correction. Independence: one set per system (EJ 2024, ES, NSW, QLD, SA, TAS, VIC-L); all sets
as a sensitivity analysis. Forecast origins and horizons are not counted as data sets.

## 9. Gate 2 (fixed now)
A TPAMI submission goes ahead only if SAFE
(a) has the best average rank across systems, is not significantly worse than any competitor (Wilcoxon-Holm, 5%) and lies
    in the 10% model confidence set on at least 75% of the sets;
(b) is never significantly worse than its anchor (DM, 5%);
(c) each component is needed in ablations on at least two systems.
Otherwise the method is simplified (screened expert + combination) and the paper is retargeted.

## 10. Leakage rules
Scaling constants from the training years; no drop-last in evaluation; identical calendars for all models; SIPS and
SIPS-L recomputed for every origin from its training years only.

## 11. Foundation models
Zero-shot Chronos-2, TimesFM-2.5 and Moirai-2 through local scripts. Results on public sets are flagged for possible
exposure in pretraining corpora; East Java is the clean zero-shot test.

## Amendment, version 2 (5 December 2026)
Deviation from section 6, for computational reasons (single processor core, no access to model hubs): the neural
baselines are run with one seed and the default configuration of their official implementations; SAFE is run with three
seeds and its default configuration, and its accuracy is reported as the average over seeds of single models (not the
accuracy of a seed ensemble). The main results use one test set per power system (seven systems); the second East Java
forecast origin and the short Victorian history are reported as a study of history length. Time-series foundation models
are not included. The decision rules of section 9 are unchanged and are evaluated on the amended evidence.

## Amendment, version 3 (5 December 2026)
The manuscript reports only the six public systems (ES, NSW, QLD, SA, TAS, VIC); East Java is dropped because its data
cannot be moved to the external compute used for the time-series foundation models (DECISIONS D13). The history-length
analysis uses the short Victorian history (vic_elec). Decision rules unchanged.
