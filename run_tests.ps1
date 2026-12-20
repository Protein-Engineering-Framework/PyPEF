### Run the test selection of the GitHub Actions jobs (.github/workflows/ci.yml) locally,
### in the currently active Python environment. Extra pytest arguments are passed through:
###   .\run_tests.ps1 -k hybrid -x
###   .\run_tests.ps1 --collect-only
###
### Activate the environment that has the dependencies first (e.g. `conda activate pypef`);
### this script deliberately does not switch environments.

Set-Location -Path $PSScriptRoot   # the repo root, wherever this clone lives

# tests/cli/test_version.py runs `python pypef/main.py --version` in a subprocess, which
# inherits PYTHONPATH but not pytest's sys.path entries: without this it fails with
# "ModuleNotFoundError: No module named 'pypef'".
$env:PYTHONPATH = $PWD.Path
# Same reproducibility settings as CI (see the Reproducibility section of AGENTS.md).
$env:PYTHONHASHSEED = '42'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:TQDM_DISABLE = '1'

python -m flake8 --version *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "== flake8 (syntax errors and undefined names; the count is the last line) =="
    python -m flake8 ./pypef --count --select=E9,F63,F7,F82 --show-source --statistics
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "flake8 not installed in this environment - skipping the lint step."
}

Write-Host "== pytest =="
python -m pytest tests/ -m "not (pip_specific or requires_gpu or wheel_build)" -q @args
exit $LASTEXITCODE
