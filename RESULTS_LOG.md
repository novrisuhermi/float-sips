# Results log of the revision (seed 0 unless noted; MAPE in %)

## 1. Fair setting: target-day calendar for every model, refit on training + validation
East Java, test 2024 (372 d): TimeXer 1.61, SegRNN 1.62, TimeMixer 1.63, FLOATX 1.68, FARX 1.71, PatchTST 1.73, TiDE 1.74,
FLOAT 1.82, LightGBM (level-adjusted) 1.83, CycleNet 1.84, iTransformer 1.89, DLinear 1.92 (first version of the paper: FLOAT 1.95).
Victoria, test 2014: FLOAT 3.82, DLinear 3.85, FLOATX 3.93, TiDE 4.10, FARX14 4.10, TimeMixer 4.15, FARX 4.17, SegRNN 4.18, TimeXer 4.33.

## 2. Annual lags in the linear functional expert (FARX + curve of one year earlier)
East Java 2024: FARXG (364 d, same weekday) 1.52, FARXD (364 d + Hijri-aligned) 1.52, FARXH0 (Hijri-aligned) 1.59, FARX 1.71.
East Java 2023 (rolling origin: train 2020-21, validation 2022; SIPS lags unchanged {1,2,7,8,14}):
SegRNN 1.41, FARXG 1.49, FARX 1.61, DLinear 1.62, TimeMixer 1.63, FARXH 1.63, TimeXer 1.76, PatchTST 1.88.
Festival window: the Hijri-aligned lag helps in 2024 (2.37 vs 2.61) but hurts in 2023 (3.61 vs 3.29) -> not robust.
Victoria: FARXG 4.62 (only about two years of history).

## 3. Statistical-neural combination (weights from out-of-sample validation forecasts; gate penalty by blocked CV)
East Java 2024, expert FARXG: TimeMixer 1.42, PatchTST 1.43, TimeXer 1.44, SegRNN 1.46; equal weights 1.43-1.48;
best pair of two networks 1.51-1.54 (DM p vs pair 0.04-0.48).
East Java 2023, expert FARXG: SegRNN 1.35 (equal weights 1.33; network pair 1.38, p = 0.996), DLinear 1.44, TimeMixer 1.44, PatchTST 1.48.
Victoria: no gain over network pairs (best: FLOAT + SegRNN, equal weights, 3.63).
The calendar gate is not better than equal weights (forecast-combination puzzle). Joint training of the gate collapses
to the expert (selected update 0 for 6 of 9 networks).

## 4. Other checks
SIPS sensitivity (27 settings of q, pi-mass, K_max): East Java 2 lag sets, Victoria 6.
Attention faithfulness (East Java, FLOATX): the most-attended lag is the most influential one on 37% of days; correlation 0.19.
Under the fair setting SIPS lags vs all 14 lags make no material difference (FARX 1.71 vs FARX14 1.74; 2023: 1.61 vs 1.61).

## 5. Long-range lags (SIPS-L) and one-year-back tokens
SIPS-L (autocorrelation of the residuals of the SIPS weekly regression-SARIMA at candidate lags 357, 364, 365, 371, 728
and the Hijri map aligned at Eid; Bartlett test, BH q = 0.05; training data only):
East Java selects 365 at both origins (r = +0.145, p = 1e-4; r = +0.167, p = 0.002); 364 is not significant; the Hijri map
gives p = 0.019 (2024 origin) and 0.25 (2023 origin) and is not selected. Victoria selects 357, which worsens the
validation error (0.211 vs 0.189 without it): long lags need a validation check.
Curve token at 364 (the selected 365 rounded to a whole number of weeks, same weekday) vs 365 in FARXG: equivalent on
validation (2024: 0.0421 vs 0.0426; 2023: 0.0492 vs 0.0493) and test.
One-year-back token for the networks (+L), test MAPE:
2024: FLOATX 1.68 -> 1.54, FLOAT 1.82 -> 1.81, TimeXer 1.61 -> 1.64, SegRNN 1.62 -> 1.53, TimeMixer 1.63 -> 1.57,
PatchTST 1.73 -> 2.02 (worse, DM p = 0.01), DLinear 1.92 -> 1.91.  2023: FLOATX 1.56 -> 1.52, SegRNN 1.41 -> 1.44.
Not a consistent plug-in gain; no network with the token beats the linear FARXG (1.52 / 1.49).
Equal-weight combination of a +L network with FARXG: 2024 1.43-1.62, 2023 1.35-1.42 (consistent gain over the network).

## 6. Cross-dataset benchmark (results/summary.json)
Test sets: East Java 2024, East Java 2023, Victoria 2014, Spain 2018 (ECL customer panel still running).
Expert chosen on validation: FARXG (East Java), FARX (Victoria, Spain). SIPS-L selects 365 d for East Java and Spain,
357 d for Victoria; the annual lag passes the validation gate only for East Java.
Equal-weight combination with the expert improves 26 of 27 networks significantly (DM 5%), by 1.0-19.0% (median 8.5%);
in 24 of 27 cases it is not significantly different from averaging with a second network.


## 7. Pilot under PROTOCOL v1 with the Australian states (9 test sets, 7 systems)
SAFE and FARXG share the best average rank over systems (2.00); SAFE and every screened expert rank above every network; SAFE has the lowest mean MASE (0.513). Friedman p <0.001; smallest Holm-adjusted Wilcoxon p of SAFE against a competitor 0.141.
SAFE against its anchor: significantly better on 2 sets, anchor kept on 2, significantly worse on 0; more accurate than the best network of the set on 6 of 9.
Equal-weight combination with the screened expert improves 54 of 57 networks significantly (median gain 8.5%).
Per set (MAPE %): East Java 2024: anchor 1.52, SAFE 1.46, best network TimeXer 1.61; East Java 2023: anchor 1.49, SAFE 1.49, best network SegRNN 1.41; Victoria 2014: anchor 4.17, SAFE 4.17, best network DLinear 3.85; Spain 2018: anchor 5.21, SAFE 5.18, best network iTransformer 5.01; NSW 2014: anchor 2.26, SAFE 2.2, best network CycleNet 2.28; QLD 2014: anchor 1.94, SAFE 1.91, best network SegRNN 2.01; SA 2014: anchor 4.91, SAFE 4.73, best network SegRNN 5.14; TAS 2014: anchor 2.77, SAFE 2.76, best network TimeXer 2.76; VIC-L 2014: anchor 3.18, SAFE 3.16, best network CycleNet 3.18.
Gate 2 status: see DECISIONS.md (D7).
