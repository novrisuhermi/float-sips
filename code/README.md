# Code

Python 3.12 and PyTorch 2.x; a CPU is sufficient. The neural baselines use the official Time-Series-Library
(github.com/thuml/Time-Series-Library) and CycleNet (github.com/ACAT-SCUT/CycleNet) code, installed by `setup_baselines.sh`.

| File | Content |
|---|---|
| `data.py` | loaders for the AEMO state demand (NSW, QLD, SA, TAS, VIC) and the Spanish load, their two-training-year variants (`<SYSTEM>2y`), calendar attributes (weekday, public holiday, Christmas window, annual phase) and the training, validation and test splits |
| `sips.py`, `run_sips.py` | SIPS: weekly regression-SARIMA of the daily aggregate, AR(∞) π-weights with delta-method standard errors, Benjamini–Hochberg FDR control; writes `sips_<SYSTEM>.json` |
| `sips_long.py` | SIPS-L: residual autocorrelations at 357, 364, 365, 371 and 728 days with FDR control and the validation gate |
| `exp2.py` | the statistical experts FARX, FARXG and FARX14 (functional autoregressions with calendar coefficient functions, ridge, closed form, cross-fitting) and SAFE |
| `safe_model.py`, `float_model.py` | the SAFE network: functional tokens with FiLM, low-rank spline integral operators, calendar-queried time-of-day attention, calendar-routed experts, gate and quantile offsets |
| `exp.py` | common training and evaluation protocol and the neural baselines (TimeXer, SegRNN, iTransformer, DLinear, CycleNet) with the calendar head |
| `run_set.py` | one system end to end: SIPS, SIPS-L, experts, anchor choice on validation, SAFE and the baselines |
| `bench.py`, `post.py` | expert selection, combinations, Diebold–Mariano tests, model confidence sets and `results/summary.json` |

Environment variables: `FLOAT_DATA` (data folder), `FLOAT_RES` (results), `FLOAT_TSLIB` and `FLOAT_CYCLENET` (baseline code).
