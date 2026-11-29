# FLOAT: SARIMA-Guided Functional Lag-Operator Attention -- reproducibility code

Requirements: Python 3.12, PyTorch 2.x (CPU is sufficient), numpy, pandas, scipy, statsmodels, holidays, pyreadr,
openpyxl, matplotlib. Baselines use the official Time-Series-Library (github.com/thuml/Time-Series-Library) and the
official CycleNet / SparseTSF repositories (github.com/ACAT-SCUT/CycleNet, github.com/lss-1138/SparseTSF);
in `tslib/layers/Embed.py` and `tslib/models/TiDE.py` add the key `'c': 7` to `freq_map` (seven calendar time marks).

Files
- `data.py`      : loaders (East Java workbook - confidential, not included; Victoria from tsibbledata::vic_elec),
                   calendar attributes (day of week, holiday, festival offset, Ramadan, day of year), splits.
- `sips.py`      : SIPS - stepwise regression-SARIMA on the daily aggregate, AR(infinity) pi-weights, delta-method
                   standard errors, Akaike-weighted averaging, BH-FDR + pi-mass selection; PACF baseline; SIPS-K.
- `run_sips.py`  : runs SIPS / PACF / SIPS-K on a data set and writes `sips_<data>.json`.
- `float_model.py`: the FLOAT network (FKO integral-kernel blocks, daypart lag attention, FAR path, warm start).
- `exp.py`       : unified training/evaluation protocol for FLOAT, the nine deep baselines, FAR and naive references.
                   Example: `python exp.py --data EJ --model FLOAT --variant sips --seed 0 --multi` (--multi adds recursive 1-7-day forecasts)
                   Ablation variants: full14, pacf, multi, nocal, noattn, nofko, nolin, noprior, nowarm.
- `sim.py`       : Monte Carlo study (S1 linear level-preserving, S2 nonlinear with special days, S3 invisible lag).
                   `python sim.py --mode screen --scen S1 --reps 0-11` ; `python sim.py --mode forecast --scen S2 --reps 0-0`
- `post.py`      : metrics, Diebold-Mariano tests, model confidence sets, LaTeX tables and figures.
- `runner_fg.py` : time-boxed sequential job runner used on a single CPU core.
