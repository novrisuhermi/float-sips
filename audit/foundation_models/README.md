# Zero-shot check of time-series foundation models

Not part of the paper's comparison. Chronos-2 and TimesFM 2.5 were run zero shot on the six public test years
(`tsfm_colab.ipynb`, `tsfm_remote.py`; results in `tsfm_results.jsonl`). The pretraining corpus of TimesFM 2.5 contains the
Australian and Spanish demand series used here, including the Victorian test year, so these errors are not comparable with
models trained on the training years only. The decision is recorded in `DECISIONS.md` (D14, D16).
