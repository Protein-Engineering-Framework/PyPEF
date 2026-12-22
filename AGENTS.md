# AGENTS.md

Guidance for coding agents working on PyPEF (Pythonic Protein Engineering Framework).
User-facing docs live in [README.md](README.md). This file covers how to work on the code.

## Project at a glance

- Python package `pypef/`, Python >= 3.10 (CI tests 3.10–3.14 on Ubuntu and Windows).
- Entry points (see [pyproject.toml](pyproject.toml)):
  - `pypef` → `pypef.main:run_main`, a docopt-based CLI. The usage docstring at the top of
    [pypef/main.py](pypef/main.py) **is** the argument parser: when you add or rename a
    flag, update that docstring.
  - `python -m pypef` → [pypef/\_\_main\_\_.py](pypef/__main__.py), which calls the same `run_main`.
  - `pypef-gui` / `pypef-gui-cli` → `pypef.gui.qt_window:run_app` (PySide6, optional extra `[gui]`).
- The version is set in [pypef/\_\_init\_\_.py](pypef/__init__.py) (`__version__`) and
  read dynamically by setuptools.

## Layout

| Path | Contents |
|------|----------|
| `pypef/main.py` | CLI docstring, argument validation, dispatch to `ml` / `hybrid` / `directevo` runners |
| `pypef/ml/` | Pure-ML models (encodings: AAindex, one-hot, DCA; regressors), `ml/AAindex/` data |
| `pypef/dca/` | DCA encodings: plmc `.params` reader, GREMLIN inference |
| `pypef/hybrid/` | Hybrid modeling (MERGE: DCA/PLM zero-shot plus supervised ensemble), model pickling |
| `pypef/plm/` | Protein language models: ESM, ProSST (`prosst_structure/`), ProteinMPNN (`pmpnn/`, bundled weights), LoRA tuning |
| `pypef/gaussian_process/` | GP embedding optimization, Kermut structure kernel |
| `pypef/utils/` | Splits, learning/test sets, SSM, directed evolution, low-N / extrapolation, plotting, metrics |
| `pypef/gui/` | Qt GUI wrapping the CLI |
| `tests/` | pytest suite; `tests/gui/` and `tests/cli/` (pip install, wheel packaging, version) |
| `scripts/` | Not shipped. Benchmarks (ProteinGym), CLI smoke tests, CI-local runner, notebooks |
| `datasets/` | Example data (ANEH, avGFP). The `.params` and `.sto` files are **git-lfs** |

Package data shipped in the wheel is listed under `[tool.setuptools.package-data]` in
`pyproject.toml`. If you add a non-Python file that must ship, add it there as well;
`tests/cli/test_wheel_packaging.py` checks this.

## Setup

```bash
pip install -r requirements.txt     # CUDA torch via the cu132 extra index, plus pytest etc.
pip install -e .                    # adds the `pypef` command; requirements.txt alone does not
pip install -e .[gui]               # the same plus the optional Qt GUI
```

PLM tests download models from the Hugging Face Hub. Set `HF_TOKEN` to avoid rate limits.

### git-lfs files

`*.params` (plmc DCA parameters) and `*.sto` (Stockholm MSAs) are stored with git-lfs
(see [.gitattributes](.gitattributes)):

- `datasets/ANEH/ANEH_72.6.params`, `datasets/ANEH/ANEH_jhmmer.sto`
- `datasets/AVGFP/uref100_avgfp_jhmmer_119_plmc_42.6.params`, `datasets/AVGFP/uref100_avgfp_jhmmer_119.sto`

Without git-lfs, a clone contains only small text pointer files in their place
(`version https://git-lfs.github.com/spec/v1` / `oid sha256:...` / `size ...`). To get the
real files:

```bash
git lfs install            # once per machine
git lfs pull               # download all LFS objects of the current checkout
git lfs pull --include="datasets/ANEH/ANEH_72.6.params"   # or a single file
git lfs ls-files           # '*' = real file checked out, '-' = pointer only
```

Alternatively, download a file directly through its `raw/` URL. A `blob/` URL returns the
HTML page instead. For example (about 200 MB):

```bash
curl -L -o datasets/ANEH/ANEH_72.6.params \
  https://github.com/niklases/PyPEF/raw/main/datasets/ANEH/ANEH_72.6.params
```

Or generate the `.params` file from the MSA with [plmc](https://github.com/debbiemarkslab/plmc).

The pytest suite does not need the LFS files. The CLI smoke-test scripts skip their
PLMC-based runs when only the pointer files are present. GREMLIN (`pypef param_inference`
on the `.a2m` MSA) needs no LFS files.

## Tests and lint

[run_tests.sh](run_tests.sh) (Linux/macOS) and [run_tests.ps1](run_tests.ps1) (Windows) run
the lint and test steps of CI in the currently active environment, with the right
`PYTHONPATH` and reproducibility variables already set. Extra pytest arguments are passed
through, so `./run_tests.sh -k hybrid -x` works. They do not switch conda environments.

Or run the steps by hand (see [.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
# lint: CI fails only on syntax errors and undefined names
flake8 ./pypef --count --select=E9,F63,F7,F82 --show-source --statistics

# main suite, against the source tree. PYTHONPATH is needed by
# tests/cli/test_version.py, which runs `python pypef/main.py --version` in a
# subprocess: that child inherits PYTHONPATH but not pytest's sys.path entries.
export PYTHONPATH="$PWD"
python -m pytest tests/ -m "not (pip_specific or requires_gpu or wheel_build)"

# a focused subset while iterating
python -m pytest tests/test_pmpnn_hybrid.py -k torch -x
```

pytest markers (defined in `pyproject.toml`):

- `pip_specific`: runs against the **installed** package. Run it from a neutral directory
  with `--import-mode=importlib` after `pip install .[gui]`, so that `import pypef` does
  not resolve to the source tree.
- `wheel_build`: builds a wheel in a temporary venv and checks its contents.
- `requires_gpu`: not run on CI.
- `gui_slow`: hours-long GUI end-to-end runs with PLMs. Opt-in only (`-m gui_slow`).

To run the whole CI matrix locally in isolated conda envs, use
[scripts/CI/run_ci_locally.sh](scripts/CI/run_ci_locally.sh) (`-p 3.13 -s main -- -k hybrid -x`).

CLI end-to-end smoke tests: [scripts/CLI/run_cli_tests_win.ps1](scripts/CLI/run_cli_tests_win.ps1)
and [scripts/CLI/run_cli_tests_linux.sh](scripts/CLI/run_cli_tests_linux.sh). They recreate a
conda env named `pypef` and take many hours (GPU recommended). Don't start them unless asked.
PLMC-based steps are skipped when the git-lfs `.params` files are only pointer files or
not available (see [git-lfs files](#git-lfs-files)).

## Quick CLI checks

A fast end-to-end check after changing `ml`, `hybrid`, `dca`, `plm` or `gaussian_process`
code, using the small ANEH set (37 variants; `LS.fasl` 28 / `TS.fasl` 9). PyPEF writes its
outputs (`Pickles/`, `Model_Results.txt`, plots, `CV_performance/`) to the **current
directory**, and `mklsts` overwrites `LS.fasl`/`TS.fasl`. So run the checks in a scratch
copy, never inside `datasets/ANEH/`. Setup (bash):

```bash
mkdir -p /tmp/pypef_aneh && cd /tmp/pypef_aneh
cp <repo>/datasets/ANEH/{Sequence_WT_ANEH.fasta,37_ANEH_variants.csv,ANEH_jhmmer.a2m,AF-Q9UR30-F1-model_v4.pdb,LS.fasl,TS.fasl,37_ANEH_variants_prediction_set.fasta} .
export TQDM_DISABLE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
pypef() { python <repo>/run.py "$@"; }   # source-tree run; skip if `pypef` is installed
W="--wt Sequence_WT_ANEH.fasta --pdb AF-Q9UR30-F1-model_v4.pdb"
```

Use a function, not an alias: non-interactive shells don't expand aliases. If each command
runs in a fresh shell, repeat the `cd`, `export`, function and `W=` lines in each call.

Rough times in the table were measured with a CUDA GPU and models already in the Hugging
Face cache. The first PLM run downloads the models. On CPU, the PLM runs take much longer.

**ML and DCA (seconds each):**

| Command | Checks |
|---------|--------|
| `pypef mklsts -w Sequence_WT_ANEH.fasta -i 37_ANEH_variants.csv` | learning/test split |
| `pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor pls` | ML training (writes `Pickles/ONEHOT`) |
| `pypef ml -e onehot -m ONEHOT -t TS.fasl` | load model + test |
| `pypef ml -e onehot -m ONEHOT -p 37_ANEH_variants_prediction_set.fasta` | load model + predict |
| `pypef param_inference --msa ANEH_jhmmer.a2m -w Sequence_WT_ANEH.fasta --opt_iter 100` | GREMLIN inference (~30 s, writes `Pickles/GREMLIN`) |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN` | DCA hybrid (expect Spearman ≈ 0.85) |
| `pypef hybrid -m HYBRIDGREMLIN -t TS.fasl --params GREMLIN` | load hybrid model + test |

**PLM and PLM+DCA hybrids (need `Pickles/GREMLIN` from above):**

| Command | Checks | ~Time (GPU) |
|---------|--------|-------------|
| `pypef hybrid --ts TS.fasl --plm esm --wt Sequence_WT_ANEH.fasta` | PLM zero-shot only | 10 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm` | DCA+ESM hybrid (default weight tuning) | 15 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm --lora` | ESM LoRA fine-tuning | 1 min |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm prosst $W --lora` | ProSST (structure) LoRA | 40 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm $W --gauss_opt --seed 42` | GP on PLM embeddings | 15 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm+prosst $W --gauss_opt --gauss_comb` | combined GP over two PLMs | 25 s |

Every command must exit with code 0. With only 9 test variants the Spearman values are
noisy. Use them to spot breakage (NaN, values near 0 where they used to be high), not to
judge model quality. Hybrid training (`-l`) needs DCA parameters (`--params`). Only
`--ts`/`--ps` runs work with a PLM alone. PLM-only hybrid training is a known limitation,
planned for a future version: don't treat the "No provided model. Specify a model for
DCA-based encoding." error as a bug, and don't work around it unless asked.

## Running PyPEF on new data

The checks above use the bundled example sets. For a user's own dataset the input
contract matters more than the command names; user-facing docs are
[Running Examples](README.md#running-examples) and
[Preprocessing for DCA-based Sequence Encoding](README.md#preprocessing-for-dca-based-sequence-encoding)
in the README. Collected here is what actually breaks runs.

### Input contract

- **Wild type**: a single-record FASTA (`--wt`). Every variant position is interpreted
  against this sequence, so it defines the numbering of the whole run.
- **Variant-fitness CSV** (`--input`): variant in the first column, fitness in the
  second, unless `--variant_key` / `--fitness_key` name them; further columns are
  ignored. The column separator defaults to `;` (`--sep`), but the reader retries
  `;`, `,` and tab, so a comma CSV usually needs no flag (`datasets/ANEH` is
  comma-separated, `datasets/AVGFP` semicolon-separated). Note that `--sep` is forwarded by
  `mklsts`, `reformat_csv` and `shift_pos`, while `mkps`, `encode` and
  `directevo --usecsv` call `drop_rows` without it and rely on that detection. Substitutions within one
  variant are joined by `/` (`--mutation_sep`), e.g. `L215F/R219S`. The unmutated
  reference row is named `WT` or `WILD_TYPE`. The wild-type residue may be omitted
  (`215F` for `L215F`); PyPEF fills it in from the `--wt` sequence.
- **Positions are 1-based with respect to the `--wt` sequence** and the stated
  wild-type residue must match it, else:
  `RuntimeError: Position of amino acids in given sequence does not match the given
  positions in the input data!`. This is the most frequent failure on new data.
  Fix the data, not the code:
  - `pypef shift_pos --input data.csv --offset 25` subtracts 25 from every position
    (construct numbered from a different start, cleaved signal peptide, missing
    initiator Met, ...),
  - `pypef reformat_csv --input data.csv --sep ';' --mutation_sep ','` rewrites
    separators to the default `;` / `/` (identical to `shift_pos --offset 0`). The two
    separators must differ: with `--sep , --mutation_sep ,` a row like
    `L215F,R219S,-0.85` has three fields and pandas raises a ParserError.

    Both write `<input>_new.csv` with the columns `variant;fitness`, and both require
    the full `L215F` form (a bare `215F` is misparsed); `WT` / `WILD_TYPE` rows are
    passed through unchanged.
- Rows with a non-numeric fitness, a fitness below `--drop THRESHOLD`, or an
  unparsable variant are dropped; the count is logged. A dataset that silently
  shrinks is almost always a wrong `--mutation_sep`.

### What the data-prep commands write (into the current directory)

| Command | Output |
|---------|--------|
| `mklsts` | `LS.fasl`, `TS.fasl`; `--numrnd N` adds `LS_default_random_<i>.fasl` / `TS_default_random_<i>.fasl`; `--random` / `--modulo` / `--cont` add `LS_<technique>_<1..5>.fasl` / `TS_<technique>_<1..5>.fasl` |
| `mkps --input data.csv` | `data_prediction_set.fasta` |
| `mkps --ssm` | `ssm_singles.fasta` (needs no CSV) |
| `mkps --drecomb` / `--ddiverse` / ... | one folder per level, `Recomb_Double_Split/`, `Diverse_Double_Split/`, ..., predicted with `--pmult` |
| `encode` | the encoded CSV that `ml`/`hybrid` `low_n` and `extrapolation` consume |
| `param_inference --msa ...` | `Pickles/GREMLIN`, referred to afterwards as `--params GREMLIN` |
| `predict_ssm` | `SSM_landscape.png` (heatmap) and `SSM_landscape.csv` (one row per variant: `Variant`, `Sequence`, `Variant_Score`) |

Modeling runs add `Pickles/<MODEL>`, `Model_Results.txt`, plots, and, for `--ps` / `--pmult`
runs, `Predictions_<model>_<prediction set>.txt`.

### What each route needs

| Route | Requirements |
|-------|--------------|
| `ml -e onehot` / `-e aaidx` | learning and test set only |
| `ml -e dca`, and any `hybrid` **training** (`--ls`) | DCA parameters: `--params GREMLIN` after `param_inference`, or a plmc `--params *.params` |
| `--plm esm` | model download from the Hugging Face Hub (`HF_TOKEN` against rate limits) |
| `--plm prosst`, `--plm pmpnn`, `--pmpnn`, `--gauss_opt` | additionally `--pdb` and `--wt`; the PDB residue numbering must agree with the wild-type sequence |
| an MSA for `param_inference` | built by the user: jackhmmer against e.g. UniRef100, then `pypef sto2a2m --sto FILE` (see the README section linked above) |

Zero-shot scoring (`--ts` / `--ps` with `--plm`, or `predict_ssm`) needs no learning
set and no DCA parameters. Supervised hybrid training with a PLM but *without* DCA
parameters is a known limitation, see [Quick CLI checks](#quick-cli-checks).

For a dataset with no measured variants at all, the whole route is
`pypef predict_ssm --wt my_wt.fasta --plm esm` (add `--pdb` for `prosst` / `pmpnn`,
or score with DCA instead via `--params GREMLIN`): it scores every single substitution
of the wild type without a CSV. It takes **exactly one** scoring model, so
`--plm esm+prosst` raises `ValueError: SSM prediction requires a single model (DCA,
ESM, ProSST or PMPNN), ...`; combinations are for hybrid training only.

`pypef hybrid directevo -m <MODEL> --params <PARAMS> --wt ...` runs in-silico evolution
with any pickled hybrid model, PLM components included: the PLMs come out of the pickle
(pretrained weights reloaded, LoRA adapter applied, ProSST's structure tokens stored),
and the log line `Running hybrid prediction with: ['y_dca', 'y_ridge', 'ESM_base']`
names the components in use. Two consequences:

- `--params` is required and must be the parameters the model was trained with, because
  every proposed variant is DCA-encoded for the supervised component.
- `--plm` and `--pdb` are accepted by the usage line but **ignored** here (they never
  reach `DirectedEvolution`). They neither have to match the model nor can they add a
  PLM to a DCA-only model; a ProSST model runs without `--pdb`.

It writes `<MODEL>_DE_trajectories.png` and `EvoTraj/Trajectories.csv`.

### Minimal chain for a fresh dataset

```bash
# DCA + ESM hybrid model from my_variants.csv and my_wt.fasta, plus an MSA my_msa.a2m
pypef mklsts --wt my_wt.fasta --input my_variants.csv --ls_proportion 0.8 --seed 42
pypef param_inference --msa my_msa.a2m --wt my_wt.fasta --opt_iter 100
pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --wt my_wt.fasta --plm esm
# predict new variants with the pickled model
pypef mkps --wt my_wt.fasta --input my_candidates.csv
pypef hybrid --model HYBRIDGREMLIN --params GREMLIN --ps my_candidates_prediction_set.fasta
```

Without an MSA, drop `param_inference` and use `pypef ml -e onehot` for the supervised
part, or score zero-shot only with `pypef hybrid --ts TS.fasl --plm esm --wt my_wt.fasta`.

## Reproducibility

Several tests compare seeded runs or check golden values such as Spearman rho. CI sets:

```
PYTHONHASHSEED=42  CUBLAS_WORKSPACE_CONFIG=:4096:8  TQDM_DISABLE=1
```

Set them as well when you reproduce a CI failure. If a change intentionally moves model
performance, update the golden value in the test and say so in the commit message. Don't
loosen tolerances to make a test pass.

`mklsts` splits are seeded: `--ls_proportion`, `--numrnd` and the five-fold `--random`
splits all follow `--seed` (default 42), so repeated runs give identical LS/TS files.

On a GPU, identical results are only expected within one environment. ProSST's structure
quantizer is `torch.compile`d, so its numerics depend on the Triton version: Triton 3.10
flips the default of `TRITON_DEFAULT_FP_FUSION` from enabled to disabled. The Dockerfile
pins `TRITON_DEFAULT_FP_FUSION=1`; set it for GPU runs outside the container too when you
compare Spearman values across machines or torch versions.

## Conventions

- Every PyPEF module (other than `__init__.py`; vendored code is exempt) starts with the header:
  ```python
  # PyPEF - Pythonic Protein Engineering Framework
  # https://github.com/niklases/PyPEF
  ```
- Use `logging` (`logger = logging.getLogger('pypef.<module>')`), not `print`, for
  diagnostics. Progress bars use `tqdm` and must respect `TQDM_DISABLE`.
- The code must keep working on both Windows and Linux. Use `os.path` / `pathlib`, not
  hard-coded separators. Parallel code (`pathos`, `ml/parallelization.py`) also has to
  work under Windows' spawn start method.
- GPU is optional everywhere: fall back to CPU when CUDA is unavailable.
- `pypef/plm/__init__.py` replaces `torch.cuda.is_current_stream_capturing` with a
  constant `False` when CUDA is unavailable. Don't remove it or move it behind the
  transformers calls: with a CUDA build of torch and no usable NVIDIA driver, the
  original call kills the process on Windows (access violation, not catchable).
- `pypef/plm/__init__.py` also defaults `USE_HUB_KERNELS` to `NO`. transformers >= 5
  otherwise kernelizes models with kernels downloaded from the Hugging Face Hub (e.g.
  `kernels-community/rotary` for ESM, fetched again when `model.train()` switches
  mode). Every such load asks the Hub whether the publisher is trusted, so a rate limit
  or a missing network aborts PLM training with "could not verify publisher trust
  status", and training numerics depend on Hub access. `USE_HUB_KERNELS=YES` opts back
  in. transformers reads the variable at call time, so the default must be set before
  the first model load; `tests/test_hub_kernels_disabled.py` covers both cases.
- torch 2.16 removed `torch.jit.script`, which linear_operator (gpytorch), torch_geometric
  (ProSST's structure encoder) and ProSST's remote `modeling_prosst.py` still call at
  import time. `pypef/utils/torch_compat.py` restores it as a no-op; the package
  `__init__` of `pypef.plm` and `pypef.gaussian_process` install it, so any import
  path into those subpackages is covered. A new subpackage that reaches one of these
  libraries must install it too. Code outside PyPEF needs it first as well: the
  Dockerfile inlines it before preloading ProSST. `tests/conftest.py` installs it
  for the whole suite, so only the subprocess checks in
  `tests/test_torch_jit_script_shim.py` notice a missing one.
- The `--extra-index-url` in `requirements.txt` decides whether CI tests a CPU or a CUDA
  build of torch. pip takes the highest version across PyPI and that index, so an
  outdated index silently gives Windows the CPU build. Check the `torch-...` version in
  the CI install log after changing it.
- Trained models are pickled and written to `Pickles/` in the current working directory.
  PLM/LoRA training keeps its best weights in memory and writes no `model_saves/`
  checkpoints (`tests/test_plm_train.py`). Keep
  `hybrid_model.slim_hybrid_model_for_pickle` / `save_model_to_dict_pickle` backward
  compatible with how `get_model_and_type` loads models; `tests/test_model_pickles.py`
  covers this.
- When you add a CLI flag, also cover it in the GUI (`pypef/gui/qt_window.py`) if it is
  user-facing, and add it to the CLI smoke-test scripts where it makes sense.
- Bundled third-party code (ProteinMPNN, ProSST, Kermut, PyTorch Scatter, EVmutation)
  and data (the 566 AAindex files) keep their license. See the Licenses section of the README. Every source file except
  `dca/plmc_encoding.py` carries `SPDX-License-Identifier` (its `CouplingsModel` comes
  from EVmutation, which publishes no license -- see README section 8); use the upstream license for vendored code and
  `GPL-3.0-or-later` for PyPEF's own, and ship the upstream notice (as
  `pypef/plm/pmpnn/LICENSE` and `pypef/gaussian_process/kermut/LICENSE` do) when the
  license requires it, wiring it into `package-data`, `license-files`, `MANIFEST.in`
  and `tests/cli/test_wheel_packaging.py`.
- **Do not re-sync the vendored ProSST files**
  (`plm/prosst_structure/quantizer.py`, `encoder/gvp.py`, `encoder/layer.py`) from
  current upstream. They were taken in February 2025 from commit `66a0f16`, which was
  GPL-3.0; ProSST has since relicensed to CC BY-NC-ND 4.0 (`LICENSE.txt` on `main`),
  which forbids derivative works and commercial use and cannot be combined with
  PyPEF's GPLv3. The snapshot commit pinned in the README is therefore load-bearing.
  Those three files are tagged `GPL-3.0-or-later`, not `GPL-3.0-only`: the snapshot
  ships the bare GPLv3 text and specifies no version in its sources, and GPLv3
  section 14 lets the recipient choose any published version in that case. Tagging
  them `-only` would also contradict the distribution's `GPL-3.0-or-later`.

## Git

- `main` is the default (release) branch. The PyPI release
  (`.github/workflows/release.yml`) runs on `release: types: [published]`, i.e. when a
  GitHub Release is **published** -- not when a `v*` tag is pushed. A tag on its own
  builds nothing; create or pick the tag in the GitHub Release form (target `main`).
  Publishing uploads an sdist and a wheel built from the tagged commit to PyPI via OIDC,
  and PyPI refuses a second upload of the same version, so check `__version__` in
  [pypef/\_\_init\_\_.py](pypef/__init__.py) first. Saving a draft release triggers
  nothing.
- Branching for new work: `develop` is the integration branch. Small changes (CI, docs,
  single fixes) may go directly to `develop`; larger work gets its own `feature/<name>`
  branch off `develop` (e.g. `feature/plm_only_hybrid`), merged back into `develop`.
  `main` only ever receives `develop`; don't commit to `main` directly. Note that a branch named
  `develop` and branches named `develop/<name>` cannot coexist -- git stores refs as
  paths, so `refs/heads/develop` cannot be both a file and a directory. Hence
  `feature/<name>`, not `develop/<name>`. Older branches (`dev-0.5.1`, `dev-0.4.4`,
  `pmpnn`) predate this convention.
- Merging `develop` into `main` fast-forwards when `main` has not moved
  (`git merge --ff-only develop`), which keeps the individual commits and adds no merge
  commit. GitHub's merge button cannot do this: "Create a merge commit" adds one,
  "Squash and merge" collapses the branch into a single commit, and "Rebase and merge"
  rewrites every SHA so the branches diverge afterwards.
- Don't commit generated outputs: `Pickles/`, `model_saves/`, encoded CSVs, plots,
  ProteinGym downloads, `build/`, `*.egg-info/`, or logs such as `scripts/CLI/log.txt`.
- Don't modify or delete the git-lfs files under `datasets/` unless asked (see
  [git-lfs files](#git-lfs-files)).
