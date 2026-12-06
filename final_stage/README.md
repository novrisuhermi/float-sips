# Equal-budget tuning and five seeds

The paper runs the neural baselines with the default configurations of their official implementations. This folder repeats the
benchmark with an equal tuning budget for every model on a machine with several cores or a GPU.

```bash
python final_stage/run_final.py NSW QLD SA TAS VICL ES
```

For every system and model, 20 configurations are drawn (the official default is always one of them), each is trained once and the
one with the lowest validation error is kept; five seeds of that configuration are then refitted on training and validation data and
forecast the test year. Results are written to `$FLOAT_RES/final/<SYSTEM>_p1/` with the usual file names, so `code/bench.py` reads
them directly.
