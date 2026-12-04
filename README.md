<p align="center"><img src="docs/assets/framework.png" width="100%" alt="framework"></p>

<h1 align="center">FLOAT · SIPS · SAFE</h1>
<p align="center"><b>SAFE: Statistically Anchored Functional Experts — functional neural networks for forecasting multi-seasonal functional data</b><br>
lag screening with false-discovery control · functional autoregression with calendar functions · anchored neural correction · a fair, pre-registered benchmark</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="pytorch">
<img src="https://img.shields.io/badge/test%20sets-9-0f766e" alt="test sets">
<img src="https://img.shields.io/badge/power%20systems-7-0f766e" alt="systems">
<img src="https://img.shields.io/badge/stage-pilot-b45309" alt="stage">
</p>

---

## ✨ Highlights

- **Fair, pre-registered protocol.** Every model receives the calendar of the target day, every choice is made on a validation period, and every model is refitted before testing. Splits, metrics, tests and the decision gate were committed in [`PROTOCOL.md`](PROTOCOL.md) before the Australian sets were run.
- **Structure, found statistically.** *SIPS* reads the useful recent lags from the implied AR weights of a weekly regression-SARIMA; *SIPS-L* finds long-range and calendar-mapped lags (one year back, Hijri year back) in its residuals. Both use Benjamini–Hochberg control.
- **Screened experts outrank the networks.** SAFE and FARXG share the best average rank over systems (2.00); SAFE and every screened expert rank above every network; SAFE has the lowest mean MASE (0.513). (Friedman p <0.001).
- **SAFE is safe.** The network starts from a closed-form functional anchor and is kept only if it improves the validation error: significantly better than its anchor on 2 of 9 sets, anchor kept on 2, significantly worse on 0.
- **A partner for any network.** Averaging the screened expert with a neural forecaster improves 54 of 57 networks significantly (median gain 8.5%).
- **Honest negatives.** Calendar gates, joint training, Hijri-aligned lags, one-year-back tokens for networks and quantile heads did not help robustly; see [`RESULTS_LOG.md`](RESULTS_LOG.md).

> **Status: pilot stage** — one seed and default configurations for the networks. Gate 2 of the protocol is not met yet (see [`DECISIONS.md`](DECISIONS.md)); the final stage prescribes five seeds, equal tuning budgets and all networks on all sets.

## 🧠 SAFE: Statistically Anchored Functional Experts

<p align="center"><img src="docs/assets/safe_architecture.png" width="100%" alt="SAFE architecture"></p>
<p align="center"><sub>Top: structure discovery and anchor · middle: the neural correction · bottom: inside the trained East Java model. Curves are illustrative; model internals are real.</sub></p>

A closed-form functional anchor (FARX / FARXG) gives the starting forecast; the anchor and the screened lag curves become **functional tokens** (FiLM by lag and calendar), processed by **low-rank spline integral operators** and **calendar-queried daypart attention**; a **calendar-routed mixture of correction experts** and a **gate g(t, c)** decide where the correction applies. Early stopping includes update 0 (= the anchor): *no-harm selection*.

## 📊 Results (pilot, MAPE %)

| Test set | Anchor | SAFE | Best network | Best network + expert |
|---|---|---|---|---|
| East Java 2024 | 1.52 | 1.46 | TimeXer · 1.61 | TimeMixer + FARXG · 1.43 |
| East Java 2023 | 1.49 | 1.49 (kept the anchor) | SegRNN · 1.41 | SegRNN + FARXG · 1.33 |
| Victoria 2014 (short history) | 4.17 | 4.17 (kept the anchor) | DLinear · 3.85 | FLOATX + FARX · 3.72 |
| Spain 2018 | 5.21 | 5.18 | iTransformer · 5.01 | iTransformer + FARX · 4.74 |
| New South Wales 2014 | 2.26 | 2.20 | CycleNet · 2.28 | CycleNet + FARX14 · 2.16 |
| Queensland 2014 | 1.94 | 1.91 | SegRNN · 2.01 | SegRNN + FARXG · 1.88 |
| South Australia 2014 | 4.91 | 4.73 | SegRNN · 5.14 | SegRNN + FARXG · 4.77 |
| Tasmania 2014 | 2.77 | 2.76 | TimeXer · 2.76 | TimeXer + FARXG · 2.70 |
| Victoria 2014 (long history) | 3.18 | 3.16 | CycleNet · 3.18 | CycleNet + FARX14 · 2.95 |

<p align="center"><img src="docs/assets/ranks.png" width="100%" alt="scaled errors and ranks"></p>

Numbers: [`results/summary.json`](results/summary.json) and [`results/safe_summary.json`](results/safe_summary.json).

## 🔍 How it works

| Step | What it does | Code |
|---|---|---|
| 1. Daily curves | fold a half-hourly / hourly series into one curve per day | `code/data.py` |
| 2. SIPS | weekly regression-SARIMA on the calendar-adjusted daily mean → implied AR(∞) weights → delta-method SEs, Akaike averaging, BH-FDR, mass rule | `code/sips.py`, `code/run_sips.py` |
| 3. SIPS-L | residual autocorrelation at long and calendar-mapped lags with BH-FDR; rounding to whole weeks; validation gate | `code/sips_long.py` |
| 4. Experts | FARX / FARX14 / FARXG: functional AR on the screened lags + calendar coefficient functions, ridge in closed form | `code/exp2.py` |
| 5. Networks | TimeXer, TimeMixer, SegRNN, PatchTST, iTransformer, DLinear, CycleNet, … with a calendar head; FLOAT; **SAFE** | `code/exp2.py`, `code/safe_model.py`, `code/float_model.py` |
| 6. Evaluation | expert selection on validation, combinations, DM tests, MCS, MASE, ranks, Friedman, Wilcoxon–Holm | `code/bench.py` |

<p align="center"><img src="docs/assets/screening.png" width="92%" alt="screening"></p>

## 🧭 Repository layout

```
code/            data loaders, SIPS / SIPS-L, experts, networks, FLOAT, SAFE, drivers and benchmark
tools/           README figures
results/         aggregate results only (screening statistics, benchmark summaries)
docs/assets/     figures used in this README
PROTOCOL.md      pre-registered protocol        DECISIONS.md   decision log
RESULTS_LOG.md   every experiment and its numbers, including designs that did not work
```

## 🚀 Quick start

```bash
pip install -r requirements.txt
./setup_baselines.sh                       # official Time-Series-Library and CycleNet code
export FLOAT_DATA=data FLOAT_RES=results FLOAT_TSLIB=tslib FLOAT_CYCLENET=cyclenet

python code/run_set.py NSW QLD VICL SA TAS   # one data set end to end: SIPS, SIPS-L, experts, SAFE, networks
python code/bench.py                         # expert selection, combinations, tests, results/summary.json
```

## 🗂️ Data

| Set | Source | Resolution | Availability |
|---|---|---|---|
| East Java | PLN system load 2020–2025 | 30 min | confidential (not included) |
| NSW, QLD, SA, TAS, VIC-L | AEMO demand 2007–2014, `tsibbledata/data-raw/vic_elec/<STATE>2015` | 30 min | public |
| Victoria (short) | `vic_elec`, R package *tsibbledata* | 30 min | public |
| Spain | ENTSO-E total load 2015–2018 via the *darts* repository | 1 h | public |

## 📬 Contact

Novri Suhermi — Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya · novri.suhermi@its.ac.id
