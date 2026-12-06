# Equal-budget tuning and five seeds

The main runs use fixed settings chosen by the authors (one seed for the networks). This folder repeats the
benchmark with an equal tuning budget for every model on a machine with several cores or a GPU.

```bash
python final_stage/run_final.py NSW QLD SA TAS VICL ES
```

For every system and model, 20 configurations are drawn (the setting of the main runs is always the first), each is trained once and the
one with the lowest validation error is kept; five seeds of that configuration are then refitted on training and validation data and
forecast the test year. Results are written to `$FLOAT_RES/final/<SYSTEM>_p1/` with the usual file names, so `code/bench.py` reads
them directly.

Finished runs are skipped, so an interrupted job resumes where it stopped; `tools/final_stage_colab.ipynb` runs the stage on Google
Colab with the results kept on Google Drive. By default only the models of the paper are run (TimeXer, SegRNN, iTransformer,
DLinear, CycleNet and SAFE); `--models` and `--seeds` select others.
