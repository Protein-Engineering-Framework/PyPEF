#!/usr/bin/env bash
# Run the test selection of the GitHub Actions jobs (.github/workflows/ci.yml) locally,
# in the currently active Python environment. Extra pytest arguments are passed through:
#   ./run_tests.sh -k hybrid -x
#   ./run_tests.sh --collect-only
#
# Activate the environment that has the dependencies first (e.g. `conda activate pypef`);
# this script deliberately does not switch environments.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"   # the repo root, wherever this clone lives

# tests/cli/test_version.py runs `python pypef/main.py --version` in a subprocess, which
# inherits PYTHONPATH but not pytest's sys.path entries: without this it fails with
# "ModuleNotFoundError: No module named 'pypef'".
export PYTHONPATH="$PWD"
# Same reproducibility settings as CI (see the Reproducibility section of AGENTS.md).
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 TQDM_DISABLE=1

if python -m flake8 --version >/dev/null 2>&1; then
    echo "== flake8 (syntax errors and undefined names; the count is the last line) =="
    python -m flake8 ./pypef --count --select=E9,F63,F7,F82 --show-source --statistics
else
    echo "flake8 not installed in this environment - skipping the lint step."
fi

echo "== pytest =="
python -m pytest tests/ -m "not (pip_specific or requires_gpu or wheel_build)" -q "$@"
