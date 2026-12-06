# SAFE — Statistically Anchored Functional Experts

Functional neural networks for forecasting multi-seasonal functional data, with daily electricity demand curves as the application.
SAFE screens the lag structure statistically, builds a closed-form functional anchor on it, and trains a functional neural network
that corrects the anchor only when the correction helps on validation data.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="SAFE pipeline"></p>

## Highlights on six public power systems

- **Better than its statistical anchor on every system.** SAFE improves on the anchor chosen on validation on all six systems (sign test p = 0.031).
- **Ahead of recent neural forecasters.** Its mean scaled error is 5.0–7.2% lower than that of each of TimeXer, SegRNN, iTransformer, DLinear and CycleNet.
- **The only neural model in the top group.** SAFE is in the 10% model confidence set on all six systems, together with the screened experts FARXG and FARX14.
- **Strongest on hard days.** On public holidays its mean error is 4.27%, against 4.59% for its anchor and 4.48% for the best network.

## Results

<p align="center"><img src="docs/assets/mase.png" width="90%" alt="MASE matrix"></p>

Mean absolute scaled error on the test year (lower is better; bold: best per column). The anchor row is FARX or FARXG, whichever is better
on validation: it is the statistical model one can choose without seeing the test year, and SAFE improves on it in every column
(mean MASE 0.543 against 0.538).

Day-ahead MAPE (%) on the test year:

| System | Anchor | Best network | SAFE | SAFE vs anchor |
|---|---|---|---|---|
| ES | 5.21 (FARX) | 5.01 (iTransformer) | **5.17** | +0.72% |
| NSW | 2.26 (FARX) | 2.28 (CycleNet) | **2.20** | +2.54% |
| QLD | 1.94 (FARXG) | 2.01 (SegRNN) | **1.92** | +0.75% |
| SA | 4.91 (FARXG) | 5.14 (SegRNN) | **4.83** | +1.74% |
| TAS | 2.77 (FARXG) | 2.76 (TimeXer) | **2.76** | +0.10% |
| VIC | 3.18 (FARX) | 3.18 (CycleNet) | **3.14** | +1.09% |

<p align="center"><img src="docs/assets/holidays.png" width="90%" alt="holiday errors"></p>

On public holidays SAFE has the lowest mean error, with reductions of 40% (NSW) and 28% (QLD) against its anchor.

## Inside the network

<p align="center"><img src="docs/assets/interpretation.png" width="100%" alt="interpretation"></p>

On Queensland the anchor token and yesterday's curve receive most of the attention; on public holidays the routing spreads over the
experts and the correction gate opens wider during the day, where the anchor errors are largest.

## History length

<p align="center"><img src="docs/assets/history.png" width="90%" alt="history length"></p>

With six training years the correction improves on the anchor on all five Australian systems (mean 1.24%); with two years its
gain vanishes or turns negative (mean −1.74%). SAFE is best used with several years of history.

## How it works

1. **SIPS** (SARIMA-implied π-weight screening) selects short lags from the autoregressive weights of a weekly seasonal ARIMA model of the
   daily aggregate, with false-discovery-rate (FDR) control; **SIPS-L** screens long lags (around one and two years) from its residuals.
2. **FARX / FARXG**, functional autoregressions with exogenous calendar terms on the screened lags (FARXG adds the 364-day lag), give a
   closed-form anchor; on training days it is cross-fitted.
3. A **functional neural network** (functional tokens, integral operators, calendar-queried daypart attention, calendar-routed experts and a
   gate) learns a correction of the anchor.
4. **Anchor-fallback selection**: early stopping includes update 0, where SAFE equals its anchor, so the network is kept only if it lowers
   the validation error. Split-conformal calibration gives 80% prediction bands.

## Repository layout

```
code/            data loaders, SIPS and SIPS-L, FARX experts, SAFE, neural baselines, drivers and benchmark
tools/           table and figure generator used for the paper and this README
results/         aggregate results only (screening statistics, benchmark summaries)
final_stage/     scripts for the full protocol (tuning budgets, five seeds) on a larger machine
docs/assets/     figures used in this README
PROTOCOL.md      pre-registered protocol            DECISIONS.md    decision log and deviations
RESULTS_LOG.md   experiment log, including designs that did not work
```

## Quick start

```bash
pip install -r requirements.txt
./setup_baselines.sh                       # official Time-Series-Library and CycleNet code
export FLOAT_DATA=data FLOAT_RES=results FLOAT_TSLIB=tslib FLOAT_CYCLENET=cyclenet

python code/run_set.py NSW QLD VICL SA TAS ES   # per system: SIPS, SIPS-L, experts, SAFE, networks
python code/bench.py                            # expert selection, combinations, tests, results/summary.json
```

## Data

All data are public.

| Systems | Source | Resolution |
|---|---|---|
| NSW, QLD, SA, TAS, VIC | AEMO demand 2007–2014, `tsibbledata/data-raw/vic_elec/<STATE>2015` | 30 min |
| same, short history | same files, training years 2011–2012 | 30 min |
| Spain | ENTSO-E total load 2015–2018 via the *darts* repository | 1 h |

## Protocol

The splits, selection rules, metrics and decision criteria were committed in [`PROTOCOL.md`](PROTOCOL.md) before the main experiments;
every deviation is recorded in [`DECISIONS.md`](DECISIONS.md).

## Citation

N. Suhermi, M. S. Akbar, Suhartono, A. E. Wijayanti and D. W. Saputra, *Statistically Anchored Functional Experts: Functional Neural
Networks for Forecasting Multi-Seasonal Functional Data*, manuscript in preparation, 2026.

## Contact

Novri Suhermi, Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia — novri.suhermi@its.ac.id
