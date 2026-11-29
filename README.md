<p align="center"><img src="docs/assets/framework.png" width="100%" alt="framework"></p>

<h1 align="center">FLOAT · SIPS</h1>
<p align="center"><b>Statistically screened functional experts for forecasting multi-seasonal daily curves</b><br>
lag screening with false-discovery control · functional autoregression with calendar functions · a fair benchmark against neural forecasters</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="pytorch">
<img src="https://img.shields.io/badge/test%20sets-4-0f766e" alt="test sets">
<img src="https://img.shields.io/badge/networks%20improved-26%2F27-15803d" alt="networks improved">
<img src="https://img.shields.io/badge/status-research%20code-b45309" alt="status">
</p>

---

## ✨ Highlights

- **Fair protocol.** Every model receives the calendar of the target day, every choice is made on a validation year, and every model is refitted on training + validation data before testing.
- **Sparse structure, found statistically.** *SIPS* reads the useful recent lags from the implied AR weights of a weekly regression-SARIMA; *SIPS-L* finds long-range and calendar-mapped lags (one year back, Hijri year back) in its residuals. Both use Benjamini–Hochberg control.
- **A closed-form expert that holds its own.** A functional autoregression on the screened lags with calendar coefficient functions is the most accurate single model on East Java 2024 and second on East Java 2023.
- **A partner for any network.** Averaging the expert with a neural forecaster improves **26 of 27** networks significantly (Diebold–Mariano, 5%), by 1.0–19.0% (median 8.5%) — the gain of a second deep network for the cost of one ridge fit.
- **Honest negatives.** Calendar gates, joint training, Hijri-aligned lags and one-year-back tokens for networks were tested and did not help robustly; see [`RESULTS_LOG.md`](RESULTS_LOG.md).

## 🔍 How it works

| Step | What it does | Code |
|---|---|---|
| 1. Daily curves | fold a half-hourly / hourly series into one curve per day | `code/data.py` |
| 2. SIPS | weekly regression-SARIMA on the calendar-adjusted daily mean → implied AR(∞) weights → delta-method SEs, Akaike averaging, BH-FDR, mass rule | `code/sips.py`, `code/run_sips.py` |
| 3. SIPS-L | residual autocorrelation at long and calendar-mapped lags (357, 364, 365, 371, 728 days, Hijri map) with BH-FDR; rounding to whole weeks; validation gate | `code/sips_long.py` |
| 4. Expert | FARX: functional AR on the screened lags + calendar coefficient functions, ridge in closed form | `code/exp2.py` |
| 5. Networks | TimeXer, TimeMixer, SegRNN, PatchTST, iTransformer, DLinear, … with a calendar head; FLOAT | `code/exp2.py`, `code/float_model.py` |
| 6. Combination | weights from out-of-sample validation forecasts; DM tests and model confidence sets | `code/bench.py` |

<p align="center"><img src="docs/assets/screening.png" width="92%" alt="screening"></p>

## 📊 Results

| Test set | Best network · MAPE % | Expert · MAPE % | Best combination · MAPE % | Networks improved |
|---|---|---|---|---|
| East Java 2024 | TimeXer · 1.61 | FARXG · 1.52 | **TimeMixer + FARXG · 1.43** | 7 / 7 |
| East Java 2023 | SegRNN · 1.41 | FARXG · 1.49 | **SegRNN + FARXG · 1.33** | 6 / 6 |
| Victoria 2014 | DLinear · 3.85 | FARX · 4.17 | **FLOATX + FARX · 3.72** | 7 / 7 |
| Spain 2018 | iTransformer · 5.01 | FARX · 5.21 | **iTransformer + FARX · 4.74** | 6 / 7 |

<p align="center"><img src="docs/assets/combination.png" width="100%" alt="combination"></p>

Grey: network alone · green: network averaged with the screened expert · dashed: expert alone. All numbers come from [`results/summary.json`](results/summary.json); one seed per network in this version.

## 🧭 Repository layout

```
code/            data loaders, SIPS / SIPS-L, experts, networks, FLOAT, benchmark and combination
tools/           README figures (framework, screening, combination)
results/         aggregate results only (screening statistics, benchmark summary)
docs/assets/     figures used in this README
RESULTS_LOG.md   every experiment and its numbers, including designs that did not work
ROADMAP.md       what comes next
```

## 🚀 Quick start

```bash
pip install -r requirements.txt
./setup_baselines.sh                       # official Time-Series-Library and CycleNet code
export FLOAT_DATA=data FLOAT_RES=results FLOAT_TSLIB=tslib FLOAT_CYCLENET=cyclenet

python code/run_sips.py VIC ES             # SIPS on the training years
python code/sips_long.py                   # SIPS-L residual screening
python code/exp2.py --data ES --model FARX       # screened functional expert (closed form)
python code/exp2.py --data ES --model TimeXer    # network + calendar head, refit on train + validation
python code/bench.py                       # benchmark, expert selection, combinations, DM tests, MCS
python tools/make_readme_figures.py && python tools/plot_summary.py
```

## 🗂️ Data

| Set | Source | Resolution | Availability |
|---|---|---|---|
| East Java | PLN system load 2020–2025 | 30 min | confidential (not included) |
| Victoria | `vic_elec`, R package *tsibbledata* | 30 min | public |
| Spain | ENTSO-E total load 2015–2018 via the *darts* repository | 1 h | public |
| ECL panel | UCI ElectricityLoadDiagrams20112014 (32 customers) | 1 h | public · runs in progress |

## 📬 Contact

Novri Suhermi — Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya · novri.suhermi@its.ac.id
