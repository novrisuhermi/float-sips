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
