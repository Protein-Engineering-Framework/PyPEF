#!/bin/bash

### Bash script for testing some PyPEF CLI commands 
### based on the two datasets provided (ANEH and avGFP)
### REQUIRES MINICONDA OR ANACONDA BEING INSTALLED
printf 'For successful running, following files are required:\n\nin test_dataset_aneh/\n\t
Sequence_WT_ANEH.fasta\n\t37_ANEH_variants.csv
\tANEH_jhmmer.a2m\n\tANEH_72.6.params (optional, git-lfs file: generated using PLMC or dowloaded from 
https://github.com/niklases/PyPEF/blob/main/datasets/ANEH/ANEH_72.6.params)\n
in test_dataset_avgfp/\n\tP42212_F64L.fasta\n\tavGFP.csv\n\turef100_avgfp_jhmmer_119.a2m
\turef100_avgfp_jhmmer_119_plmc_42.6.params (optional, git-lfs file: generated using PLMC or dowloaded from 
https://github.com/niklases/PyPEF/blob/main/datasets/AVGFP/uref100_avgfp_jhmmer_119_plmc_42.6.params)\n
If only git-lfs pointer files are present (git-lfs not installed), the PLMC-based runs are skipped.\n\n'

set -x  # echo on
set -e  # exit on (PyPEF) errors
export PS4='+(Line ${LINENO}): '  # echo script line numbers 

### RUN ME FROM CURRENT FILE DIRECTORY:
### $ ./run_cli_tests_linux.sh                      # printing STDOUT and STDERR to terminal
### $ ./run_cli_tests_linux.sh &> test_cli_run.log  # writing STDOUT and STDERR to log file

TEST_PYPI_REMOTE_INSTALL=false   # Change to true, if you want to test the pip(remote)-installed version

cd '../'
path=$( echo ${PWD%/*} )
cd 'CLI'  
### if using downloaded/locally stored pypef .py files:
##########################################################################################################################
yes | conda env remove -n pypef || true
conda create -n pypef python=3.14 -y
eval "$(conda shell.bash hook)"
conda activate pypef
if $TEST_PYPI_REMOTE_INSTALL; then
    python -m pip install --no-cache-dir -U pypef
    pypef=pypef
else
    python -m pip install --no-cache-dir -r "$path/requirements.txt"
    #pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128  # ONLY IF NIGHTLY IS NEEDED, E.G., NEW BLACKWELL GPU GENERATION 
    export PYTHONPATH=${PYTHONPATH}:$path
    pypef="python3 $path/pypef/main.py"
fi
##########################################################################################################################
# threads are only used for some parallelization of AAindex and DCA-based sequence encoding
# if pypef/settings.py defines USE_RAY = True
threads=1
##########################################################################################################################

# ANSI Color Codes
BLUE='\033[0;34m'
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "~~~~~~~~~~~~~~~~~~ WHERE ~~~~~~~~~~~~~~~~~~"
PYPEF_PATH=$(command -v pypef 2>/dev/null || echo "pypef not found in PATH")
echo -e "${BLUE}${PYPEF_PATH}${NC}"
echo "~~~~~~~~~~~~~~~~~~ WHERE ~~~~~~~~~~~~~~~~~~"

echo "~~~~~~~~~~~~~~~~~~ GPU CHECK ~~~~~~~~~~~~~~~~~~"
# sys.exit(0) if CUDA available, sys.exit(1) if False
python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
gpuAvailable=$?

if [ $gpuAvailable -eq 0 ]; then
    echo "GPU available?: True"
    echo -e "${GREEN}GPU detected! Proceeding with execution...${NC}"
else
    echo "GPU available?: False"
    echo -e "${RED}GPU not available. Sleeping for 10 seconds if user wants to abort here...${NC}"
    sleep 10
fi
echo "~~~~~~~~~~~~~~~~~~ GPU CHECK ~~~~~~~~~~~~~~~~~~"

echo "~~~~~~~~~~~~~~~~~~ PLMC PARAMS CHECK ~~~~~~~~~~~~~~~~~~"
### The PLMC .params files are stored with git-lfs. A checkout without git-lfs only contains small text
### pointer files instead, which pypef cannot read. In that case all commands that need them (prefixed with
### if_aneh_plmc / if_avgfp_plmc) are skipped with a warning. GREMLIN-based runs are unaffected.
plmc_params_available() {  # true if $1 exists and is not a git-lfs pointer text file
    [ -f "$1" ] || return 1
    if [ "$(wc -c < "$1")" -lt 1024 ] && head -n 1 "$1" | grep -q '^version https://git-lfs'; then return 1; fi
    return 0
}
aneh_plmc=false
avgfp_plmc=false
plmc_params_available "$path/datasets/ANEH/ANEH_72.6.params" && aneh_plmc=true
plmc_params_available "$path/datasets/AVGFP/uref100_avgfp_jhmmer_119_plmc_42.6.params" && avgfp_plmc=true
echo "ANEH PLMC params available?: $aneh_plmc"
echo "avGFP PLMC params available?: $avgfp_plmc"
if $aneh_plmc && $avgfp_plmc; then
    echo -e "${GREEN}PLMC params found! Proceeding with execution...${NC}"
else
    echo -e "${RED}PLMC .params file(s) missing or only git-lfs pointer files (install git-lfs and run 'git lfs pull' to get them).${NC}"
    echo -e "${RED}PLMC-based runs will be SKIPPED. Sleeping for 10 seconds if user wants to abort here...${NC}"
    sleep 10
fi
plmc_skipped=0
run_if() {  # run_if <true|false> <command...>
    local available="$1"; shift
    if $available; then
        "$@"
    else
        echo -e "${RED}SKIPPED (PLMC params not available): $*${NC}"
        plmc_skipped=$((plmc_skipped + 1))
    fi
}
if_aneh_plmc() { run_if "$aneh_plmc" "$@"; }
if_avgfp_plmc() { run_if "$avgfp_plmc" "$@"; }
echo "~~~~~~~~~~~~~~~~~~ PLMC PARAMS CHECK ~~~~~~~~~~~~~~~~~~"

### threads=1 shows progress bar where possible
### CV-based mlp and rf regression option take a long time and related testing commands are commented out/not included herein

### Pure ML (and some hybrid model) tests on ANEH dataset
cd "$path/datasets/ANEH"
#######################################################################
echo

$pypef --version
echo
$pypef -h
echo
$pypef mklsts -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta
echo

$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor pls --label
echo
$pypef ml --show
echo
$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor pls_loocv
echo
$pypef ml --show
echo
$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor ridge
echo
$pypef ml --show
echo
$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor lasso
echo
$pypef ml --show
echo
$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor elasticnet
echo
$pypef ml --show
echo
#$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor mlp
#$pypef ml --show
#$pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor rf
#$pypef ml --show

$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor pls --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor pls_loocv --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor ridge --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor lasso --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor elasticnet --threads $threads
echo
$pypef ml --show
echo

$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor pls --nofft --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor pls_loocv --nofft --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor ridge --nofft --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor lasso --nofft --threads $threads
echo
$pypef ml --show
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor elasticnet --nofft --threads $threads
echo
$pypef ml --show
echo

if_aneh_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params ANEH_72.6.params --threads $threads
echo
$pypef ml --show
echo
if_aneh_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls_loocv --params ANEH_72.6.params --threads $threads
echo
$pypef ml --show
echo
if_aneh_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor ridge --params ANEH_72.6.params --threads $threads
echo
$pypef ml --show
echo
if_aneh_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor lasso --params ANEH_72.6.params --threads $threads
echo
$pypef ml --show
echo
if_aneh_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor elasticnet --params ANEH_72.6.params --threads $threads
echo
$pypef ml --show
echo

$pypef param_inference --msa ANEH_jhmmer.a2m --opt_iter 100
echo
$pypef save_msa_info --msa ANEH_jhmmer.a2m -w Sequence_WT_ANEH.fasta --opt_iter 100
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params GREMLIN
echo
$pypef ml --show
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls_loocv --params GREMLIN
echo
$pypef ml --show
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor ridge --params GREMLIN
echo
$pypef ml --show
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor lasso --params GREMLIN
echo
$pypef ml --show
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor elasticnet --params GREMLIN
echo
$pypef ml --show
echo

$pypef ml -e aaidx -m FAUJ880104 -t TS.fasl
echo
$pypef ml -e onehot -m ONEHOT -t TS.fasl
echo
if_aneh_plmc $pypef ml -e dca -m MLPLMC -t TS.fasl --params ANEH_72.6.params --threads $threads
echo
$pypef ml -e aaidx -m FAUJ880104 -t TS.fasl --label
echo
$pypef ml -e onehot -m ONEHOT -t TS.fasl --label
echo
if_aneh_plmc $pypef ml -e dca -m MLPLMC -t TS.fasl --label --params ANEH_72.6.params --threads $threads
echo

$pypef mkps -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta
echo
$pypef ml -e aaidx -m FAUJ880104 -p 37_ANEH_variants_prediction_set.fasta
echo
$pypef ml -e onehot -m ONEHOT -p 37_ANEH_variants_prediction_set.fasta
echo
if_aneh_plmc $pypef ml -e dca -m MLPLMC -p 37_ANEH_variants_prediction_set.fasta --params ANEH_72.6.params --threads $threads
echo
$pypef ml -e dca -m MLGREMLIN -p 37_ANEH_variants_prediction_set.fasta --params GREMLIN
echo

$pypef mkps -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --drecomb --trecomb --qarecomb --qirecomb --ddiverse
echo
$pypef ml -e aaidx -m FAUJ880104 --pmult --drecomb --trecomb --qarecomb --qirecomb --ddiverse
echo
$pypef ml -e onehot -m ONEHOT --pmult --drecomb --trecomb --qarecomb --qirecomb --ddiverse
echo
if_aneh_plmc $pypef ml -e dca -m MLPLMC --params ANEH_72.6.params --pmult --drecomb --trecomb --qarecomb --qirecomb --ddiverse --threads $threads
echo
$pypef ml -e dca -m MLGREMLIN --params GREMLIN --pmult --drecomb --trecomb --qarecomb --qirecomb --ddiverse
echo

$pypef ml -e aaidx directevo -m FAUJ880104 -w Sequence_WT_ANEH.fasta --negative
echo
$pypef ml -e onehot directevo -m ONEHOT -w Sequence_WT_ANEH.fasta --negative
echo
if_aneh_plmc $pypef ml -e dca directevo -m MLPLMC -w Sequence_WT_ANEH.fasta --negative --params ANEH_72.6.params
echo
$pypef ml -e dca directevo -m MLGREMLIN -w Sequence_WT_ANEH.fasta --negative --params GREMLIN
echo
$pypef ml -e aaidx directevo -m FAUJ880104 -w Sequence_WT_ANEH.fasta --numiter 10 --numtraj 8 --negative
echo
$pypef ml -e onehot directevo -m ONEHOT -w Sequence_WT_ANEH.fasta --numiter 10 --numtraj 8 --negative
echo
if_aneh_plmc $pypef ml -e dca directevo -m MLPLMC -w Sequence_WT_ANEH.fasta --numiter 10 --numtraj 8 --negative --params ANEH_72.6.params
echo
$pypef ml -e dca directevo -m MLGREMLIN -w Sequence_WT_ANEH.fasta --numiter 10 --numtraj 8 --negative --params GREMLIN
echo
$pypef ml -e aaidx directevo -m FAUJ880104 -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --temp 0.1 --usecsv --csvaa --negative
echo
$pypef ml -e onehot directevo -m ONEHOT -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --temp 0.1 --usecsv --csvaa --negative
echo
if_aneh_plmc $pypef ml -e dca directevo -m MLPLMC -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --temp 0.1 --usecsv --csvaa --negative --params ANEH_72.6.params
echo
$pypef ml -e dca directevo -m MLGREMLIN -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --temp 0.1 --usecsv --csvaa --negative --params GREMLIN
echo

$pypef ml -e aaidx -l LS.fasl -t TS.fasl --regressor pls --nofft
echo
$pypef ml --show
echo
$pypef ml -e aaidx directevo -m WEBA780101 -w Sequence_WT_ANEH.fasta --negative --nofft
echo

$pypef encode -i 37_ANEH_variants.csv -e aaidx -m FAUJ880104 -w Sequence_WT_ANEH.fasta
echo
$pypef encode -i 37_ANEH_variants.csv -e onehot -w Sequence_WT_ANEH.fasta
echo
if_aneh_plmc $pypef encode -i 37_ANEH_variants.csv -e dca -w Sequence_WT_ANEH.fasta --params ANEH_72.6.params --threads $threads
echo
if_aneh_plmc mv 37_ANEH_variants_dca_encoded.csv 37_ANEH_variants_plmc_dca_encoded.csv || true
echo
$pypef encode -i 37_ANEH_variants.csv -e dca -w Sequence_WT_ANEH.fasta --params GREMLIN
echo
mv 37_ANEH_variants_dca_encoded.csv 37_ANEH_variants_gremlin_dca_encoded.csv || true
echo

$pypef ml low_n -i 37_ANEH_variants_aaidx_encoded.csv
echo
$pypef ml low_n -i 37_ANEH_variants_onehot_encoded.csv
echo
if_aneh_plmc $pypef ml low_n -i 37_ANEH_variants_plmc_dca_encoded.csv
echo
$pypef ml low_n -i 37_ANEH_variants_gremlin_dca_encoded.csv
echo

$pypef ml extrapolation -i 37_ANEH_variants_aaidx_encoded.csv
echo
$pypef ml extrapolation -i 37_ANEH_variants_onehot_encoded.csv
echo
if_aneh_plmc $pypef ml extrapolation -i 37_ANEH_variants_plmc_dca_encoded.csv
echo
$pypef ml extrapolation -i 37_ANEH_variants_gremlin_dca_encoded.csv
echo

$pypef ml extrapolation -i 37_ANEH_variants_aaidx_encoded.csv --conc
echo
$pypef ml extrapolation -i 37_ANEH_variants_onehot_encoded.csv --conc
echo
if_aneh_plmc $pypef ml extrapolation -i 37_ANEH_variants_plmc_dca_encoded.csv --conc
echo
$pypef ml extrapolation -i 37_ANEH_variants_gremlin_dca_encoded.csv --conc
echo

if_aneh_plmc $pypef hybrid -l LS.fasl -t TS.fasl --params ANEH_72.6.params --threads $threads
echo
if_aneh_plmc $pypef hybrid -m HYBRIDPLMC -t TS.fasl --params ANEH_72.6.params --threads $threads
echo

$pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN
echo
$pypef hybrid -m HYBRIDGREMLIN -t TS.fasl --params GREMLIN
echo

### Reproducibility check: with a fixed --seed, hybrid training (train/validation
### split + differential-evolution beta optimization) must give identical results.
### --seed has [default: 42], so runs are seeded even without the flag; it is passed
### explicitly to make the intent visible. No specific value is asserted: the number is
### hardware/library dependent.
seed_perf_1=$($pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
seed_perf_2=$($pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
echo -e "${BLUE}Seeded hybrid reproducibility: run1=${seed_perf_1} run2=${seed_perf_2}${NC}"
if [ -z "$seed_perf_1" ] || [ "$seed_perf_1" != "$seed_perf_2" ]; then
    echo -e "${RED}Reproducibility FAILED: seeded (--seed 42) hybrid runs differ (${seed_perf_1} != ${seed_perf_2})${NC}"
    exit 1
fi
echo -e "${GREEN}Reproducibility OK: seeded (--seed 42) hybrid runs are identical (${seed_perf_1}).${NC}"
echo

$pypef mkps -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta
echo
if_aneh_plmc $pypef hybrid -m HYBRIDPLMC -p 37_ANEH_variants_prediction_set.fasta --params ANEH_72.6.params --threads $threads
echo
if_aneh_plmc $pypef hybrid -m HYBRIDPLMC --params ANEH_72.6.params --pmult --drecomb --threads $threads
echo

if_aneh_plmc $pypef hybrid directevo -m HYBRIDPLMC -w Sequence_WT_ANEH.fasta --negative --params ANEH_72.6.params
echo
if_aneh_plmc $pypef hybrid directevo -m HYBRIDPLMC -w Sequence_WT_ANEH.fasta --numiter 10 --numtraj 8 --negative --params ANEH_72.6.params
echo
if_aneh_plmc $pypef hybrid directevo -m HYBRIDPLMC -i 37_ANEH_variants.csv -w Sequence_WT_ANEH.fasta --temp 0.1 --usecsv --csvaa --negative --params ANEH_72.6.params
echo

if_aneh_plmc $pypef encode -i 37_ANEH_variants.csv -e dca -w Sequence_WT_ANEH.fasta --params ANEH_72.6.params --threads $threads
echo
if_aneh_plmc $pypef hybrid low_n -i 37_ANEH_variants_dca_encoded.csv
echo
if_aneh_plmc $pypef hybrid extrapolation -i 37_ANEH_variants_dca_encoded.csv
echo
if_aneh_plmc $pypef hybrid extrapolation -i 37_ANEH_variants_dca_encoded.csv --conc
echo

# 0.4.0 features: hybrid DCA-LLM modeling
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm
echo
$pypef hybrid -m HYBRIDGREMLINESM --ts TS.fasl --params GREMLIN
echo
$pypef mkps -i 37_ANEH_variants.csv --wt Sequence_WT_ANEH.fasta
echo
$pypef hybrid -m HYBRIDGREMLINESM --ps 37_ANEH_variants_prediction_set.fasta --params GREMLIN
echo
$pypef hybrid directevo -m HYBRIDGREMLINESM -w Sequence_WT_ANEH.fasta --negative --params GREMLIN
echo

if_aneh_plmc rm 37_ANEH_variants_plmc_dca_encoded.csv
echo
rm 37_ANEH_variants_gremlin_dca_encoded.csv
echo

### Hybrid model (and some pure ML and pure DCA) tests on avGFP dataset 
cd '../AVGFP'
#######################################################################
echo

$pypef mklsts -i avGFP.csv -w P42212_F64L.fasta
echo
$pypef param_inference --msa uref100_avgfp_jhmmer_119.a2m --opt_iter 100
echo
# Check MSA coevolution info
$pypef save_msa_info --msa uref100_avgfp_jhmmer_119.a2m -w P42212_F64L.fasta --opt_iter 100
###
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --params GREMLIN
echo
$pypef hybrid -m GREMLIN -t TS.fasl --params GREMLIN
echo
# Similar to line above
$pypef hybrid -t TS.fasl --params GREMLIN
echo
$pypef ml -e dca -l LS.fasl -t TS.fasl --params GREMLIN
echo
$pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN
echo
$pypef hybrid -m GREMLIN -t TS.fasl --params GREMLIN
echo
# pure statistical
$pypef hybrid -t TS.fasl --params GREMLIN
echo

# using .params file
if_avgfp_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo
# ML LS/TS
$pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params GREMLIN
echo
if_avgfp_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params uref100_avgfp_jhmmer_119_plmc_42.6.params
echo
# Transforming .params file to DCAEncoding and using DCAEncoding Pickle; output file: Pickles/MLPLMC.
# That means using uref100_avgfp_jhmmer_119_plmc_42.6.params or PLMC as params file is identical.
if_avgfp_plmc $pypef param_inference --params uref100_avgfp_jhmmer_119_plmc_42.6.params
echo
if_avgfp_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params PLMC --threads $threads
echo
# ml only TS
if_avgfp_plmc $pypef ml -e dca -m MLPLMC -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo
$pypef ml -e dca -m MLGREMLIN -t TS.fasl --params GREMLIN --threads $threads
echo

echo
if_avgfp_plmc $pypef ml -e dca -l LS.fasl -t TS.fasl --params PLMC --threads $threads
echo
if_avgfp_plmc $pypef hybrid -l LS.fasl -t TS.fasl --params PLMC --threads $threads
echo
if_avgfp_plmc $pypef hybrid -m PLMC -t TS.fasl --params PLMC --threads $threads
echo

# No training set given: Statistical prediction, Hybrid: pure statistical
if_avgfp_plmc $pypef hybrid -t TS.fasl --params PLMC --threads $threads
echo
if_avgfp_plmc $pypef hybrid -p TS.fasl --params PLMC --threads $threads
echo
# Same as above command
if_avgfp_plmc $pypef hybrid -p TS.fasl -m PLMC --params PLMC --threads $threads
echo
$pypef hybrid -t TS.fasl --params GREMLIN
echo
$pypef hybrid -p TS.fasl --params GREMLIN
echo
if_avgfp_plmc $pypef hybrid -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo

# Same as above command
$pypef hybrid -p TS.fasl -m GREMLIN --params GREMLIN
echo
$pypef hybrid -m GREMLIN -t TS.fasl --params GREMLIN
echo
$pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN
echo
$pypef save_msa_info --msa uref100_avgfp_jhmmer_119.a2m -w P42212_F64L.fasta --opt_iter 100
# Encode CSV
$pypef encode -e dca -i avGFP.csv --wt P42212_F64L.fasta --params GREMLIN
echo
if_avgfp_plmc $pypef encode --encoding dca -i avGFP.csv --wt P42212_F64L.fasta --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads 12

#Extrapolation
echo
$pypef ml low_n -i avGFP_dca_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_dca_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_dca_encoded.csv --conc --regressor ridge
echo

# Direct Evo
$pypef ml -e dca directevo -m MLGREMLIN --wt P42212_F64L.fasta --params GREMLIN
echo
if_avgfp_plmc $pypef ml -e dca directevo -m MLPLMC --wt P42212_F64L.fasta --params PLMC
echo
$pypef hybrid directevo -m GREMLIN --wt P42212_F64L.fasta --params GREMLIN
echo
if_avgfp_plmc $pypef hybrid directevo -m PLMC --wt P42212_F64L.fasta --params PLMC
echo
$pypef hybrid directevo --wt P42212_F64L.fasta --params GREMLIN
echo
if_avgfp_plmc $pypef hybrid directevo --wt P42212_F64L.fasta --params PLMC
echo

# Hybrid prediction using GREMLIN parameters
$pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN
echo 
$pypef hybrid -m HYBRIDGREMLIN -t TS.fasl --params GREMLIN
echo 

# SSM: predict_ssm
$pypef predict_ssm -w P42212_F64L.fasta --params GREMLIN
echo
$pypef predict_ssm -w P42212_F64L.fasta --plm esm
echo
$pypef predict_ssm -w P42212_F64L.fasta --plm prosst --pdb GFP_AEQVI.pdb
echo
$pypef predict_ssm -w P42212_F64L.fasta --plm pmpnn --pdb GFP_AEQVI.pdb
echo

if_avgfp_plmc $pypef encode -i avGFP.csv -e dca -w P42212_F64L.fasta --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo
$pypef encode -i avGFP.csv -e onehot -w P42212_F64L.fasta
echo
$pypef ml -e aaidx -l LS.fasl -t TS.fasl --threads $threads
echo
$pypef ml --show
echo
$pypef encode -i avGFP.csv -e aaidx -m GEIM800103 -w P42212_F64L.fasta 
echo

if_avgfp_plmc $pypef hybrid -l LS.fasl -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo
if_avgfp_plmc $pypef hybrid -m HYBRIDPLMC -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo

if_avgfp_plmc $pypef ml -e dca -m MLPLMC -t TS.fasl --params uref100_avgfp_jhmmer_119_plmc_42.6.params --label --threads $threads
echo

$pypef mkps -i avGFP.csv -w P42212_F64L.fasta
echo
if_avgfp_plmc $pypef hybrid -m HYBRIDPLMC -p avGFP_prediction_set.fasta --params uref100_avgfp_jhmmer_119_plmc_42.6.params --threads $threads
echo
$pypef mkps -i avGFP.csv -w P42212_F64L.fasta --drecomb
echo
# many single variants for recombination, takes too long
#$pypef hybrid -m HYBRIDPLMC --params uref100_avgfp_jhmmer_119_plmc_42.6.params --pmult --drecomb --threads $threads  
#echo
$pypef hybrid --ps avGFP_prediction_set.fasta --plm esm --wt P42212_F64L.fasta
echo
$pypef hybrid --ps avGFP_prediction_set.fasta --plm prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
$pypef hybrid -m HYBRIDGREMLIN --params GREMLIN --pmult --drecomb
echo

if_avgfp_plmc $pypef hybrid directevo -m HYBRIDPLMC -w P42212_F64L.fasta --params uref100_avgfp_jhmmer_119_plmc_42.6.params
echo
$pypef hybrid directevo -m HYBRIDGREMLIN -w P42212_F64L.fasta --params GREMLIN
echo
if_avgfp_plmc $pypef hybrid directevo -m HYBRIDPLMC -w P42212_F64L.fasta --numiter 10 --numtraj 8 --params uref100_avgfp_jhmmer_119_plmc_42.6.params
echo
if_avgfp_plmc $pypef hybrid directevo -m HYBRIDPLMC -i avGFP.csv -w P42212_F64L.fasta --temp 0.1 --usecsv --csvaa --params uref100_avgfp_jhmmer_119_plmc_42.6.params

$pypef hybrid --ts TS.fasl --plm esm --wt P42212_F64L.fasta
echo
$pypef hybrid --ts TS.fasl --plm prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo

# 0.4.0 features: hybrid DCA-LLM modeling
$pypef mklsts -i avGFP.csv -w P42212_F64L.fasta --ls_proportion 0.02 --seed 42
echo
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm
echo
$pypef hybrid -m HYBRIDGREMLINESM --ts TS.fasl --params GREMLIN
echo

$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm prosst --wt P42212_F64L.fasta  --pdb GFP_AEQVI.pdb
echo
$pypef hybrid -m HYBRIDGREMLINPROSST --ts TS.fasl --params GREMLIN --wt P42212_F64L.fasta  --pdb GFP_AEQVI.pdb
echo

$pypef hybrid directevo -m HYBRIDGREMLINESM -w P42212_F64L.fasta --params GREMLIN
echo
$pypef hybrid directevo -m HYBRIDGREMLINPROSST -w P42212_F64L.fasta --params GREMLIN
echo

# Takes long.. better delete 7 out of the 8 recomb txt files
#$pypef hybrid -m HYBRIDGREMLINESM -w P42212_F64L.fasta --params GREMLIN --pmult --drecomb
#echo
#$pypef hybrid -m HYBRIDGREMLINPROSST -w P42212_F64L.fasta --params GREMLIN --pdb GFP_AEQVI.pdb --pmult --drecomb
#echo
$pypef hybrid -m HYBRIDGREMLINESM -w P42212_F64L.fasta --params GREMLIN -p avGFP_prediction_set.fasta
echo
$pypef hybrid -m HYBRIDGREMLINPROSST -w P42212_F64L.fasta --params GREMLIN --pdb GFP_AEQVI.pdb -p avGFP_prediction_set.fasta
echo

# 0.5.0 features: multi-PLM (DCA+ESM+ProSST), LoRA fine-tuning, and Gaussian-process (GP) optimization.
# These commands run PLM fine-tuning/GP training and are computationally intensive; use a small
# learning set to keep the runtime tractable.
$pypef mklsts -i avGFP.csv -w P42212_F64L.fasta --ls_proportion 0.02
echo
# Multiple PLMs can be combined via '+' (also ',' or whitespace): DCA + ESM + ProSST hybrid model
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
$pypef hybrid -m HYBRIDGREMLINESMPROSST --ts TS.fasl --params GREMLIN --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
$pypef hybrid -m HYBRIDGREMLINESMPROSST --ps avGFP_prediction_set.fasta --params GREMLIN --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
# LoRA-based supervised PLM fine-tuning (--lora)
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm --lora
echo
# Directed evolution with the LoRA-tuned model. The adapter weights travel in the pickle,
# so no --plm here; must follow its training directly, as later runs overwrite the pickle.
$pypef hybrid directevo -m HYBRIDGREMLINESM -w P42212_F64L.fasta --params GREMLIN
echo
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --lora
echo
# Gaussian-process (GP) optimization as an alternative to LoRA tuning (--gauss_opt, requires --wt and --pdb)
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt
echo
# Directed evolution with the GP-tuned model: the GP embeds every proposed variant itself
$pypef hybrid directevo -m HYBRIDGREMLINESM -w P42212_F64L.fasta --params GREMLIN
echo
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt
echo
# Combined multi-PLM GP over both PLM embeddings (--gauss_comb, requires --gauss_opt and two PLMs)
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --gauss_comb
echo
# ... and directed evolution over all six components (DCA, two PLM zero-shots, two PLM GPs, combined GP)
$pypef hybrid directevo -m HYBRIDGREMLINESMPROSST -w P42212_F64L.fasta --params GREMLIN
echo
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst+pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt
echo

# PMPNN-specific combinations (cheap: PMPNN needs no PLM weights, only the PDB)
# PMPNN as the only "PLM" next to DCA: zero-shot component only (no --gauss_opt -> no PMPNN GP)
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
# ... and the same with the PMPNN Gaussian process
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt
echo
# --pmpnn is equivalent to listing pmpnn in --plm
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
# --pmpnn_cond_probs reuses precomputed conditional log probabilities. No CLI flag writes that NPZ
# (run_protein_mpnn_conditional(save_npz_files=...) is not exposed), so it is created via the API here.
python3 -c "import numpy as np; from pypef.plm.pmpnn.get_cond_probs import run_protein_mpnn_conditional; np.savez('pmpnn_cond_probs.npz', **run_protein_mpnn_conditional('GFP_AEQVI.pdb', seed=42))"
echo
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --pmpnn_cond_probs pmpnn_cond_probs.npz --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
# Save -> load -> predict for a PMPNN-containing model (pickled as Pickles/HYBRIDGREMLINPMPNN);
# reloading runs the feature-name/beta consistency checks of the hybrid model
$pypef hybrid -m HYBRIDGREMLINPMPNN --ts TS.fasl --params GREMLIN --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
$pypef hybrid -m HYBRIDGREMLINPMPNN --ps avGFP_prediction_set.fasta --params GREMLIN --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo
$pypef hybrid directevo -m HYBRIDGREMLINPMPNN -w P42212_F64L.fasta --params GREMLIN
echo
# Combined multi-PLM GP together with PMPNN = the library default configuration
# (gauss_comb_plm_emb + gp_comb_all_zero_shot + PMPNN), and its model round trip
$pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst+pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --gauss_comb
echo
$pypef hybrid -m HYBRIDGREMLINESMPROSSTPMPNN --ts TS.fasl --params GREMLIN --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb
echo

### DCA-Ridge auto rule (use_dca_ridge=None, the default): the supervised DCA-Ridge is kept when it
### would otherwise be the only supervised ensemble member, and dropped as soon as a GP (or LoRA)
### predictor exists. This is a model-content check, which a pure run/fail check cannot see, so the
### component list that the hybrid model logs is asserted instead of a performance value.
ridge_components_dca=$($pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN 2>&1 | sed -n 's/.*Running hybrid prediction with: \(\[[^]]*\]\).*/\1/p' | tail -1)
ridge_components_gp=$($pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt 2>&1 | sed -n 's/.*Running hybrid prediction with: \(\[[^]]*\]\).*/\1/p' | tail -1)
echo -e "${BLUE}DCA-Ridge auto rule: pure DCA -> ${ridge_components_dca} | with GP -> ${ridge_components_gp}${NC}"
if [[ "$ridge_components_dca" != *"y_ridge"* ]]; then
    echo -e "${RED}DCA-Ridge auto rule FAILED: pure DCA hybrid must keep the supervised DCA-Ridge (got ${ridge_components_dca})${NC}"
    exit 1
fi
if [[ "$ridge_components_gp" == *"y_ridge"* ]]; then
    echo -e "${RED}DCA-Ridge auto rule FAILED: with a GP predictor the DCA-Ridge must be dropped (got ${ridge_components_gp})${NC}"
    exit 1
fi
echo -e "${GREEN}DCA-Ridge auto rule OK: kept without and dropped with a GP predictor.${NC}"
echo

### Value recheck for the new PMPNN path: the DCA+PMPNN hybrid with a PMPNN Gaussian process
### must give the identical performance value across runs with the same seed. This is the cheapest
### command that exercises GP training (no PLM weights are loaded), so it is a fast guard against
### nondeterminism creeping into the GP/beta path. Note --seed defaults to 42, so it is passed
### explicitly only to make the intent visible. No specific value is asserted: the number is
### hardware/library dependent.
pmpnn_gp_perf_1=$($pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
pmpnn_gp_perf_2=$($pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
echo -e "${BLUE}Seeded DCA+PMPNN+GP reproducibility: run1=${pmpnn_gp_perf_1} run2=${pmpnn_gp_perf_2}${NC}"
if [ -z "$pmpnn_gp_perf_1" ] || [ "$pmpnn_gp_perf_1" != "$pmpnn_gp_perf_2" ]; then
    echo -e "${RED}Reproducibility FAILED: seeded (--seed 42) DCA+PMPNN+GP runs differ or failed to parse (${pmpnn_gp_perf_1} != ${pmpnn_gp_perf_2})${NC}"
    exit 1
fi
echo -e "${GREEN}Reproducibility OK: seeded (--seed 42) DCA+PMPNN+GP runs are identical (${pmpnn_gp_perf_1}).${NC}"
echo

### Reproducibility check INCLUDING a PLM (and GP training): with a fixed --seed the
### PLM-based hybrid (zero-shot PLM scores + Gaussian-process optimization + beta adjustment)
### must be identical run to run. --seed has [default: 42], so runs are seeded even without
### the flag; it is passed explicitly to make the intent visible. Only reproducibility is
### asserted, not a specific value (results are hardware/library dependent).
plm_perf_1=$($pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
plm_perf_2=$($pypef hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt --seed 42 2>&1 | sed -n 's/.*Hybrid performance: \([-0-9.]*\).*/\1/p' | tail -1)
echo -e "${BLUE}Seeded PLM+GP hybrid reproducibility: run1=${plm_perf_1} run2=${plm_perf_2}${NC}"
if [ -z "$plm_perf_1" ] || [ "$plm_perf_1" != "$plm_perf_2" ]; then
    echo -e "${RED}Reproducibility FAILED: seeded (--seed 42) PLM+GP hybrid runs differ (${plm_perf_1} != ${plm_perf_2})${NC}"
    exit 1
fi
echo -e "${GREEN}Reproducibility OK: seeded (--seed 42) PLM+GP hybrid runs are identical (${plm_perf_1}).${NC}"
echo

$pypef hybrid low_n -i avGFP_dca_encoded.csv
echo
$pypef hybrid extrapolation -i avGFP_dca_encoded.csv
echo
$pypef hybrid extrapolation -i avGFP_dca_encoded.csv --conc
echo

$pypef ml low_n -i avGFP_dca_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_dca_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_dca_encoded.csv --conc --regressor ridge
echo

$pypef ml low_n -i avGFP_onehot_encoded.csv --regressor pls
echo
$pypef ml extrapolation -i avGFP_onehot_encoded.csv --regressor pls
echo
$pypef ml extrapolation -i avGFP_onehot_encoded.csv --conc --regressor pls
echo

$pypef ml low_n -i avGFP_aaidx_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_aaidx_encoded.csv --regressor ridge
echo
$pypef ml extrapolation -i avGFP_aaidx_encoded.csv --conc --regressor ridge
echo

if [ "$plmc_skipped" -gt 0 ]; then
    echo -e "${RED}${plmc_skipped} PLMC-based runs were SKIPPED (PLMC .params files not available, see PLMC PARAMS CHECK above).${NC}"
fi
echo 'All runs finished without error!'
