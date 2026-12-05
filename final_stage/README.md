# Final stage (to run outside the authoring environment)

The manuscript reports the networks with one seed and their default configurations (PROTOCOL v2, amendment). This
folder completes section 6 of the protocol on a machine with several cores or a GPU.

1. `python final_stage/run_final.py NSW QLD SA TAS VICL ES EJ` - 20 configurations per model and system (equal budget,
   selected on validation, the official default included), then five seeds of the selected configuration.
   Expect several hours per system on a single GPU. Results: `$FLOAT_RES/final/<SYSTEM>_p1/`.
2. Time-series foundation models (zero shot): open `final_stage/tsfm_colab.ipynb` in Google Colab (free GPU), or run
   `python final_stage/tsfm_remote.py SeasonalNaive Chronos2 TimesFM25 > tsfm_results.jsonl` on any machine with internet access.
   Older entry point: `python final_stage/tsfm_zero_shot.py` exports the test contexts and
   runs Chronos-2 and TimesFM 2.5 if their packages are installed. The model calls were written against the public
   package documentation and could not be tested in the authoring environment; check them against the current READMEs.
   Results on public sets must be flagged: these sets may be part of the models' pretraining corpora.
3. Re-run `code/bench.py` with `FLOAT_RES` pointing to the final results and rebuild the tables.
