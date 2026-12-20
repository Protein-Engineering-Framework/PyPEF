# Run ProteinGym cross-validation benchmark

Download and extract required data from ProteinGym (if not cached already):
```
cd data
chmod a+x ./download_data.sh
./download_data.sh
cd ..
```

Install package requirements:
```
chmod a+x ./get_py_packages.sh
./get_py_packages.sh
```

Example random_fold run for first dataset `DMS_idx=0` (llm options: ESM (`llm=esm`), ProSST (`llm=prosst`), ProteinMPNN (`llm=pmpnn`) and combinations, e.g. `llm=prosst+esm+pmpnn`):
```bash
cd benchmark_runs
python pgym_cv_benchmark.py split_method=fold_random_5 DMS_idx=0 llm=prosst # overwrite=true
```

For benchmarking all datasets for a specific CV split method (e.g., fold_random_5) you can run:
```bash
cd benchmark_runs
chmod a+x ./run_over_all.sh
./run_over_all.sh split_method=fold_random_5
```

All steps can also performed with running `do_all.sh` (if writing output to output.log, running `python remove_tqdm_lines_log.py` is handy for removing the tqdm progress bars from the output log for eased log reading).

## Evaluation

Quick per-DMS/per-split overview (pooled out-of-fold Spearman per DMS):
```bash
cd benchmark_runs
python estimate_performance.py
```

Ranking against the published supervised baselines with the official ProteinGym summary script
(requires a clone of the [ProteinGym repository](https://github.com/OATML-Markslab/ProteinGym), default `~/dev/ProteinGym`).
Only DMS with results for all three CV schemes are evaluated, for all models:
```bash
cd benchmark_runs
python pgym_official_performance.py
```
Options (all optional):
- `--proteingym_dir`: ProteinGym repository clone (default: `~/dev/ProteinGym`)
- `--llm`: PLM combination of the runs to evaluate (default: `prosst+esm+pmpnn`)
- `--scores_dir`: folder with the score CSVs `<cv_scheme>/pypef_hybrid/<llm>/<DMS_id>.csv` (default: `model_scores/supervised_substitutions`)
- `--model_name`: name of the PyPEF model in the output tables (default: `PyPEF hybrid (<llm>)`)
- `--output_dir`: output folder (default: `official_performance/<llm>`)
- `--number_assay_reshuffle`: bootstrap resamples for the standard errors (default: 1000; official: 10000, slow)

Full example with all options set:
```bash
cd benchmark_runs
python pgym_official_performance.py \
    --proteingym_dir ~/dev/ProteinGym \
    --llm prosst+esm+pmpnn \
    --scores_dir model_scores/supervised_substitutions \
    --model_name "PyPEF hybrid (prosst+esm+pmpnn)" \
    --output_dir official_performance/20261202_current \
    --number_assay_reshuffle 10000
```
Writes the official summary tables and `violin_Spearman.png` (per-DMS Spearman distributions per CV scheme, models in official rank order) to the output folder.
`--baselines_only` reproduces the published leaderboard (sanity check).
MSE: PyPEF's targets and predictions are standardized per CV fold with the training folds' std, as the baselines' targets are (e.g. Kermut `standardize: true`).

<p align="center">
    <img src="../../../.github/imgs/violin_Spearman.png" alt="Per-DMS Spearman distributions per CV scheme, models in official rank order" width="1000"/>
</p>