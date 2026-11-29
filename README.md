# FLOAT + SIPS: statistically guided functional forecasting of double-seasonal series

Code and manuscript sources for *FLOAT: SARIMA-Guided Functional Lag-Operator Attention for Forecasting Double-Seasonal Time Series*
(N. Suhermi, M. S. Akbar, Suhartono, A. E. Wijayanti, D. W. Saputra; Department of Statistics, ITS).

* **SIPS** (`code/sips.py`): regression-SARIMA on the calendar-adjusted daily aggregate, implied AR(infinity) weights,
  delta-method standard errors, Akaike-weighted averaging, BH-FDR and pi-mass selection of lagged days.
* **FLOAT** (`code/float_model.py`): functional lag tokens, low-rank spline integral kernels, calendar-queried daypart lag
  attention and a nested functional autoregression with closed-form warm start.
* Experiments (`code/exp.py`, `code/exp2.py`), simulation (`code/sim.py`), tables and figures (`code/post.py`, `code/fig_overview.py`, `code/make_arch.py`).

## Data
* East Java (PLN) half-hourly load 2020-2025: **confidential, not included**. Place the workbook as `BKJP_REAL.xlsx` (columns `Tanggal, Waktu, Y, LN, LNADJ`).
* Victoria half-hourly demand 2012-2014: `vic_elec.rda` from the R package tsibbledata (github.com/tidyverts/tsibbledata).
* ECL / Traffic: LSTNet versions (github.com/laiguokun/multivariate-time-series-data).

## Setup
```
pip install -r requirements.txt
./setup_baselines.sh          # official TSLib / CycleNet code for the baselines
```
Paths are set at the top of `code/data.py` and `code/exp.py` (`FLOAT_DATA`, `FLOAT_RES` environment variables).

## Status
Work in progress (revision towards IEEE TPAMI). See `REVISION_PLAN.md`.
