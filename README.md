
> ⚠️ **Important:** This repository is mostly a mirror of the `main` branch of
>
> https://github.com/niklases/PyPEF
>
> (mirrored here to the `master` branch), where (active) development takes place.
> Please open issues and pull requests there.

## Table of Contents
[PyPEF: Pythonic Protein Engineering Framework](#pypef-pythonic-protein-engineering-framework)
  - [Quick Installation](#quick-installation)
    - [GUI](#gui)
    - [Setup and Run Docker Image](#setup-and-run-docker-image)
  - [Requirements](#requirements)
  - [Input Data Format](#input-data-format)
  - [Running Examples](#running-examples)
  - [Tutorial](#tutorial)
  - [Encoding Technique Options](#encoding-technique-options)
  - [Modeling Techniques](#modeling-techniques)
    - [Pure Machine Learning (ML)-based Modeling](#pure-machine-learning-ml-based-modeling)
    - [Hybrid Modeling Using the MERGE Method](#hybrid-modeling-using-the-merge-method)
  - [Setting Up the Scripts Yourself](#setting-up-the-scripts-yourself)
  - [Preprocessing for DCA-based Sequence Encoding](#preprocessing-for-dca-based-sequence-encoding)
  - [Unsupervised/zero-shot prediction vs. supervised few-shot prediction](#unsupervisedzero-shot-prediction-vs-supervised-few-shot-prediction)
  - [API Usage for Sequence Encoding](#api-usage-for-sequence-encoding)
  - [Licenses](#licenses)
  - [Citation](#citation)

-------------------------------

<a name="pypef"></a>
# PyPEF: Pythonic Protein Engineering Framework
[![PyPI version](https://img.shields.io/pypi/v/PyPEF?color=blue)](https://pypi.org/project/pypef/)
[![Python version](https://img.shields.io/pypi/pyversions/PyPEF)](https://www.python.org/downloads/)
[![Build](https://github.com/niklases/PyPEF/actions/workflows/ci.yml/badge.svg)](https://github.com/niklases/PyPEF/actions/?query=workflow:ci)
[![PyPI Downloads](https://static.pepy.tech/badge/pypef)](https://pepy.tech/projects/pypef)

a framework written in Python 3 for performing sequence-based machine learning-assisted protein engineering to predict a protein's fitness from its sequence (and structure, if the used protein language model (PLM) token embedding considers that) using different forms of sequence encodings and PLM embeddings:

- One-hot encoding
- Amino acid descriptor sets (taken from AAindex database) encoding
- Direct coupling analysis (amino acid coevolution based on multiple sequence alignments) based encoding
- PLM embeddings and amino acid probabilites (currently, [ESM](https://github.com/facebookresearch/esm), [ProSST](https://github.com/ai4protein/ProSST), and [ProteinMPNN](https://github.com/dauparas/ProteinMPNN))

<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/ML_Model_Performance_DCA_GREMLIN.png" alt="drawing" width="500"/>
</p>

When incorporating DCA and PLM features, both models are fine-tuned via few-shot learning on a subset of the training data. Subsequently, a weighted ensemble of the original (unsupervised) and fine-tuned model outputs is constructed. The ensemble weights are optimized using differential evolution, with the objective function based on performance metrics (Spearman rank correlation) evaluated on the held-out validation split of the training set.

<p align="center">
<img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/splitting_workflow.png" alt="drawing" width="1000"/>
</p>

<a name="installation"></a>
## Quick Installation
A quick installation of the PyPEF command line framework using PyPI for Linux and Windows and Python >= 3.10 can be performed with:

```bash
# For GPU support (e.g., using CUDA 13.2, see requirements section below):
pip install torch --index-url https://download.pytorch.org/whl/cu132  # --force-reinstall
# Or, without an NVIDIA GPU, the smaller CPU build is sufficient:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -U pypef
```

After successful installation, PyPEF should work by calling `pypef` in the shell:

```
pypef --help
```

<a name="gui"></a>
### GUI

```
pip install -U pypef[gui]
```

After installation, a rudimentary graphical user interface (GUI) can be invoked using the command

```bash
pypef-gui      # loading takes some seconds
# or
pypef-gui-cli  # command for keeping background debug/tqdm progress information in terminal (only Windows OS-specific)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/pypef_gui_screenshot.png" alt="drawing" width="1000"/>
</p>

The detailed routine for setting up a new virtual environment with Anaconda, installing the necessary Python packages for that environment, and running the Jupyter notebook tutorial can be found below in the Tutorial section.
A quick file setup and run test can be performed running files in [scripts/Setup](scripts/Setup) containing a Batch script for Windows and a Bash script for Linux (the latter requires conda, i.e. Miniconda3 or Anaconda3, already being installed).


<a name="docker-installation"></a>
### Setup and Run Docker Image

Pull from Docker Hub or build the image using the stored [Dockerfile](./Dockerfile):

- pulling from Docker Hub by specifying the version tag
  ```bash
  # docker pull niklases/pypef:VERSION_TAG, or :latest, e.g.
  docker pull niklases/pypef:latest
  ```
  a chained container command using the pulled Docker image can be run with e.g. (using also ProteinMPNN implemented in v.0.6.0):
  ```bash
  docker run --gpus=all -v ./datasets/:/datasets --workdir /datasets/AVGFP niklases/pypef:latest /bin/bash -c \
      "python /app/run.py mklsts --wt P42212_F64L.fasta --input avGFP.csv --ls_proportion 0.01 --seed 42 && \
       python /app/run.py param_inference --msa uref100_avgfp_jhmmer_119.a2m --wt P42212_F64L.fasta && \
       python /app/run.py hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst+pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt"
  ```
- building image from Dockerfile
  ```bash
  docker build -t pypef . # --progress=plain --no-cache
  ```
  a chained container command using the built Docker image can be run with e.g. (using also ProteinMPNN implemented in v.0.6.0):
  ```bash
  docker run --gpus=all -v ./datasets/:/datasets --workdir /datasets/AVGFP pypef /bin/bash -c \
      "python /app/run.py mklsts --wt P42212_F64L.fasta --input avGFP.csv --ls_proportion 0.01 --seed 42 && \
       python /app/run.py param_inference --msa uref100_avgfp_jhmmer_119.a2m --wt P42212_F64L.fasta && \
       python /app/run.py hybrid --ls LS.fasl --ts TS.fasl --params GREMLIN --plm esm+prosst+pmpnn --wt P42212_F64L.fasta --pdb GFP_AEQVI.pdb --gauss_opt"
  ```

<a name="requirements"></a>
## Requirements
- Python >=3.10
    - numpy [![Python version](https://img.shields.io/pypi/pyversions/numpy?label=numpy%3A%20python)](https://github.com/numpy/numpy)
    - scipy [![Python version](https://img.shields.io/pypi/pyversions/scipy?label=scipy%3A%20python)](https://github.com/scipy/scipy)
    - pandas [![Python version](https://img.shields.io/pypi/pyversions/pandas?label=pandas%3A%20python)](https://github.com/pandas-dev/pandas)
    - torch [![Python version](https://img.shields.io/pypi/pyversions/torch?label=torch%3A%20python)](https://github.com/pytorch/pytorch)
    - torch-geometric [![Python version](https://img.shields.io/pypi/pyversions/torch-geometric?label=torch-geometric%3A%20python)](https://github.com/pyg-team/pytorch_geometric)
    - gpytorch [![Python version](https://img.shields.io/pypi/pyversions/gpytorch?label=gpytorch%3A%20python)](https://github.com/cornellius-gp/gpytorch)
    - scikit-learn [![Python version](https://img.shields.io/pypi/pyversions/scikit-learn?label=scikit-learn%3A%20python)](https://github.com/scikit-learn/scikit-learn)
    - peft [![Python version](https://img.shields.io/pypi/pyversions/peft?label=peft%3A%20python)](https://github.com/huggingface/peft)
    - transformers [![Python version](https://img.shields.io/pypi/pyversions/transformers?label=transformers%3A%20python)](https://github.com/huggingface/transformers)
    - nvidia-ml-py [![Python version](https://img.shields.io/pypi/pyversions/nvidia-ml-py?label=nvidia-ml-py%3A%20python)](https://pypi.org/project/nvidia-ml-py)
    - huggingface_hub[hf_xet] [![Python version](https://img.shields.io/pypi/pyversions/huggingface_hub?label=huggingface_hub%3A%20python)](https://github.com/huggingface/huggingface_hub)
    - matplotlib [![Python version](https://img.shields.io/pypi/pyversions/matplotlib?label=matplotlib%3A%20python)](https://github.com/matplotlib/matplotlib)
    - tqdm [![Python version](https://img.shields.io/pypi/pyversions/tqdm?label=tqdm%3A%20python)](https://github.com/tqdm/tqdm)
    - biopython [![Python version](https://img.shields.io/pypi/pyversions/biopython?label=biopython%3A%20python)](https://github.com/biopython/biopython)
    - biotite [![Python version](https://img.shields.io/pypi/pyversions/biotite?label=biotite%3A%20python)](https://github.com/biotite-dev/biotite)
    - schema [![Python version](https://img.shields.io/pypi/pyversions/schema?label=schema%3A%20python)](https://github.com/keleshev/schema)
    - docopt-ng [![Python version](https://img.shields.io/pypi/pyversions/docopt-ng?label=docopt-ng%3A%20python)](https://github.com/jazzband/docopt-ng)
    - adjustText [![Python version](https://img.shields.io/pypi/pyversions/adjusttext?label=adjusttext%3A%20python)](https://github.com/Phlya/adjustText)
    - pathos [![Python version](https://img.shields.io/pypi/pyversions/adjusttext?label=pathos%3A%20python)](https://github.com/uqfoundation/pathos)

and optionally ray[default] and scikit-learn-intelex. PLM/DCA-related tasks can be accelerated using a GPU for computations. As PyTorch is shipped with its own CUDA runtime, for running on GPU, only a recent NVIDIA driver and a CUDA-compatible GPU is needed (a compatibility list can be found at [NVIDIA website](https://developer.nvidia.com/cuda-gpus) and [Wikipedia](https://en.wikipedia.org/wiki/CUDA#GPUs_supported)) next to an installed CUDA toolkit version that fits the GPU driver version (see [download link](https://developer.nvidia.com/cuda-downloads) and [release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html), Table 2). 
Usually, running the command presented at https://pytorch.org/get-started/locally/ using the latest CUDA version is working for setting up the GPU, e.g.:
```
pip install torch --index-url https://download.pytorch.org/whl/cu132
```
If errors occur with third-party packages, you can check the required Python version dependencies (if available); also, as a rule of thumb, it is often helpful to use the second most recent Python version instead of the latest, since development for the latest version is often ongoing.

<a name="input-data-format"></a>
## Input Data Format

PyPEF requires two inputs: the wild-type sequence as a single-record FASTA file (`-w`/`--wt`) and variant-fitness data as a CSV file (`-i`/`--input`), e.g.:

```
variant,fitness
WT,0.0
L215F,-1.5
L215F/R219S,-0.85
```

- **Columns**: the first column holds the variant and the second the fitness value; further columns are ignored. Differently ordered or named columns can be selected with `--variant_key` and `--fitness_key`. The optional `--sequence_key` (for `mklsts` only) names a sequence column that is then validated against the wild-type sequence and the listed substitutions.
- **Column separator**: comma, semicolon and tab are all accepted and detected automatically, so `--sep` (default `;`) usually does not have to be set. PyPEF writes `;`-separated CSV files itself.
- **Substitution separator**: `--mutation_sep`, by default `/`, e.g. `L215F/R219S` for a double-substituted variant.
- **Wild type**: a row named `WT` or `WILD_TYPE` denotes the unmutated reference sequence.
- **Positions** are counted from 1 with respect to the provided wild-type sequence and the given wild-type amino acid must match it, i.e. `L215F` requires an L at position 215 of the FASTA sequence. Otherwise, PyPEF raises
  ```
  RuntimeError: Position of amino acids in given sequence does not match the given positions in the input data!
  ```
  The wild-type amino acid may also be omitted (`215F` instead of `L215F`); it is then filled in from the wild-type sequence.
- Rows with a non-numeric fitness value or an unparsable variant are discarded, as are variants with a fitness below `--drop THRESHOLD`. The number of discarded rows is printed.

If your data is numbered differently, e.g. starting at the first residue of a crystallized construct instead of at the start of the provided wild-type sequence, all positions can be shifted by a constant offset (here 25, i.e. `L240F` becomes `L215F`):

```
pypef shift_pos --input VARIANT-FITNESS_DATA.csv --offset 25
```

If the substitutions of a variant are separated by something other than `/`, e.g. `L215F,R219S`, either pass `--mutation_sep` to each command or convert the file once to the default style (`;` and `/`):

```
pypef reformat_csv --input VARIANT-FITNESS_DATA.csv --sep ';' --mutation_sep ','
```

Both commands write a new file `VARIANT-FITNESS_DATA_new.csv` with the columns `variant;fitness` and require substitutions in the full format including the wild-type amino acid (`L215F`, not `215F`).

<a name="examples"></a>
## Running Examples
Printing the help function:
```
pypef --help
```

Creating sets for model learning and testing (output: "FASL" files):
```
pypef mklsts -w WT_SEQUENCE.fasta -i VARIANT-FITNESS_DATA.csv 
```

Training and testing a model (encoding technique = {`aaidx`, `onehot`, `dca`}, regression model = {`pls`, `ridge`, `lasso`, `elasticnet`, `svr`, `rf`, `mlp`}):
```
pypef ml -e aaidx -l LEARNING_SET.fasl -t TEST_SET.fasl --regressor pls 
```

Show the model performance(s) (reads and prints the created Model_Results.txt file):
```
pypef ml --show
```

Load a trained model, predict fitness of test sequences using that model, and plot the measured versus the predicted fitness values:
```
pypef ml -e aaidx -m MODEL -t TEST_SET.fasl
```
`-m MODEL`is the saved model Pickle file name, for `-e aaidx` this will be the AAindex to use for encoding, e.g. `-m ARGP820101`, for `-e onehot` it will be `-m ONEHOTMODEL` and for `-e dca` it will be `-m DCAMODEL`.

Load a trained model and use it for predicting the fitness of sequences of a prediction set (with unknown corresponding fitness):
```
pypef ml -e aaidx -m MODEL -p PREDICTION_SET.fasta
```

Systematic creation of prediction sets – double, triple, or quadruple substituted variant recombinations of already identified amino acid substitutions (`--drecomb`, `--trecomb`, `--qarecomb`, `--qirecomb`) or naturally diverse combinations of all 20 canonical amino acids at the identified positions (`--ddiverse`, `--tdiverse`, `--qdiverse`):
```
pypef mkps -w WT_SEQUENCE.fasta -i VARIANT-FITNESS_DATA.csv --drecomb
```

Systematic prediction of the created (re)combination prediction sets:
```
pypef ml -e aaidx -m MODEL --pmult --drecomb
```

An alternative way of prediction and variant identification is the *in silico* [directed evolution](https://en.wikipedia.org/wiki/Directed_evolution) using the [Metropolis-Hastings](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) algorithm:
```
pypef directevo ml -e -m MODEL -w WT_SEQUENCE.fasta --usecsv -i VARIANT-FITNESS_DATA.csv
```

Encoding a variant-fitness CSV file and writing it to a new CSV file (for the different encodings, also specify the AAindex name with the `-m` option next to `-e aaidx`):

```
pypef encode -i VARIANT-FITNESS_DATA.csv -w WT_SEQUENCE.fasta -e aaidx
```

Using the created variant-encoded sequence-fitness CSV file for a simulated "low *N*" engineering task:

```
pypef ml low_n -i VARIANT-FITNESS-ENCODING_DATA.csv --regressor pls
```

Using the created variant-encoded sequence-fitness CSV file for a simulated "mutation extrapolation" task (requires higher/deeply-substituted variants):
```
pypef ml extrapolation -i VARIANT-FITNESS-ENCODING_DATA.csv --regressor pls
```

The use of the hybrid model (`pypef hybrid`) - instead of a pure ML model (`pypef ml`) as described in the steps above - is quite similar in terms of commands, but does not require the definition of the `-e`/`--encoding` and the `--regressor` flags, since it depends only on the DCA-based encoding technique and (so far) only uses Ridge regression for modeling. However, DCA-based encoding of sequences always requires a parameter file as input, which comes from the preprocessing of a query-specific multiple sequence alignment (MSA) and results in the parameter file generated by [plmc](https://github.com/debbiemarkslab/plmc). E.g. for training a model on a learning set and testing it on a test set, the command for hybrid modeling is:

```
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params PLMC_FILE.params
```

Also, it is now possible to infer DCA model parameters using [GREMLIN](https://www.pnas.org/doi/10.1073/pnas.1314045110)'s [TensorFlow implementation](https://github.com/sokrypton/GREMLIN_CPP/blob/master/GREMLIN_TF.ipynb) and a generated MSA in FASTA or A2M format:

```
pypef param_inference --msa MSA.fasta -w WT_SEQUENCE.fasta --opt_iter 250
```

For getting coupling information and highly evolved amino acids:
```
pypef save_msa_info --msa MSA.fasta -w WT_SEQUENCE.fasta --opt_iter 250
```

Using saved GREMLIN model for testing:

```
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN
```

Adding a PLM model as blend, just add it to the command prompt; note however, that PLM finetuning requires a decent GPU (and video RAM) or quite some time when running on the CPU:

```
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm esm
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm prosst --wt WT_SEQUENCE.fasta --pdb PDB_STRUCTURE.pdb
```

Multiple PLMs can be stacked next to the DCA model by combining them with a `+` (or a comma or whitespace), e.g. for a DCA+ESM+ProSST hybrid model:

```
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm esm+prosst --wt WT_SEQUENCE.fasta --pdb PDB_STRUCTURE.pdb
```

By default, the supervised PLM contribution is tuned via a lightweight adjustment of the ensemble weights. Two alternative supervised tuning strategies are available (see the [Hybrid Modeling](#hybrid-modeling-using-the-merge-method) section):

- `--lora`: [LoRA](https://arxiv.org/abs/2106.09685)-based fine-tuning of the PLM itself (requires `--plm`).
- `--gauss_opt`: as an alternative to LoRA fine-tuning, a Gaussian process (GP) is fitted on the PLM embeddings and zero-shot scores (requires `--plm`, `--wt`, and `--pdb`). The GP modeling follows the composite-kernel approach of [Kermut](https://github.com/petergroth/kermut) (Groth et al., NeurIPS 2024). With two PLMs, `--gauss_comb` additionally builds a single combined GP over both embedding sets.

```
# LoRA-based PLM fine-tuning:
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm esm --lora
# Gaussian-process embedding optimization:
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm prosst --wt WT_SEQUENCE.fasta --pdb PDB_STRUCTURE.pdb --gauss_opt
# Combined GP over two PLMs' embeddings:
pypef hybrid -l LEARNING_SET.fasl -t TEST_SET.fasl --params GREMLIN --plm esm+prosst --wt WT_SEQUENCE.fasta --pdb PDB_STRUCTURE.pdb --gauss_opt --gauss_comb
```

The `--plm` flag replaces the now-deprecated `--llm` alias (still accepted for backward compatibility).

Sample files for testing PyPEF routines are provided in the workflow directory, which are also used when running the notebook tutorial. PyPEF's package dependencies are linked [here](https://github.com/niklases/PyPEF/network/dependencies).
Further, for designing your own API based on the PyPEF workflow, modules can be adapted from the [source code](pypef).

As standard input files, PyPEF requires the target protein wild-type sequence in [FASTA](https://en.wikipedia.org/wiki/FASTA) format and variant-fitness data in [CSV](https://en.wikipedia.org/wiki/Comma-separated_values) format to split the collected variant-fitness data in learning and test sets that resemble the aligned FASTA format and additionally contain lines indicating the fitness of each corresponding variant (see [ANEH sample files](datasets/ANEH), [avGFP sample files](datasets/AVGFP), and [MERGE SSM & DMS files](https://github.com/Protein-Engineering-Framework/MERGE/tree/main/Data/_variant_fitness_wtseq)). The bundled example datasets, their source publications and their per-dataset column layouts are documented in [datasets/README.md](datasets/README.md).

<a name="tutorial"></a>
## Tutorial

A basic example workflow procedure (tutorial) is explained in the [Jupyter notebook](scripts/CLI/Workflow_PyPEF.ipynb) (.ipynb) protocol.
Before starting running the tutorial, it is a good idea to set up a new Python environment using Anaconda, https://www.anaconda.com/, e.g. using [Anaconda](https://www.anaconda.com/download#downloads) ([Anaconda3-2026.07-1-Linux-x86_64.sh installer download](https://repo.anaconda.com/archive/Anaconda3-2026.07-1-Linux-x86_64.sh)) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
Change to the download directory and run the installation, e.g. in Linux:

```
bash Anaconda3-2026.07-1-Linux-x86_64.sh
```

After accepting all steps, the conda setup should also be written to your `~/.bashrc`file, so that you can call anaconda typing `conda`.
Next, to download this repository click Code > Download ZIP and unzip the zipped file, e.g. with `unzip PyPEF-main.zip`, or just clone this repository using your bash shell to your local machine `git clone https://github.com/niklases/PyPEF` and change the directory to the cloned repo (`cd PyPEF` or `cd PyPEF-main` dependent on the downloaded file name).

It is recommended to create a new Python environment:

```
conda create --name pypef python=3.14
```

To activate the environment you can define:

```
conda activate pypef
```

After activating the environment you can install required packages after changing the directory to the PyPEF directory (`cd PyPEF` or `cd PyPEF-main`) and install required packages with pip (if using conda, packages will be installed in anaconda3/envs/pypef/lib/python3.10/site-packages):

```
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

Without an NVIDIA GPU, you can run `python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu` before these commands to get the smaller CPU build of PyTorch, which is then kept.

The first command installs the required packages and the second PyPEF itself, which provides the `pypef` command. If you only install the requirements, run PyPEF from the repository root as `python3 run.py` instead of `pypef`.

To run the tutorial after installing required packages, open a Jupyter notebook. If you have installed Anaconda, Jupyter notebook and other commonly used packages for scientific computing and data science should be already installed in Python. If not, you can also install Jupyter via `python3 -m pip install ipython jupyter`. To use the pypef environment as a specified kernel inside the Jupyter notebook, you need to install `ipykernel` and set the kernel name:

```
python3 -m pip install ipykernel jupyter
python3 -m ipykernel install --user --name=pypef
```

Now change the directory to ./scripts/CLI (`cd scripts/CLI`) and run the .ipynb file (after downloading the files it might be necessary to make the script executable first: `chmod +x Workflow_PyPEF.ipynb`):

```
jupyter-notebook
```

Copy the notebook URL in your internet browser and select the Workflow_PyPEF.ipynb file to open it. Now you can select the pypef Python environment at the top notebook menu: Kernel > Change kernel > pypef (otherwise you would use your default Python version as environment, i.e. you would have to install the required packages for this interpreter as well; for this case the installation of the prerequisite packages can also be done within the notebook in provided code fields).

<a name="encoding-options"></a>
## Encoding Technique Options

- AAindex: Sequence encoding based on AAindex descriptor sets; e.g. using AAindex https://www.genome.jp/entry/aaindex:ARGP820101 for encoding and without subsequent fast Fourier transform (FFT) of the encoded sequence:<br> 
    &nbsp;&nbsp;sequence 'MKLLF' --> [1.18, 1.15, 1.53, 1.53, 2.02]<br>
    and with FFT of the encoded sequence:<br>
    &nbsp;&nbsp;sequence 'MKLLF' --> [0.0000, 1.0000, 0.1435, 0.3010]<br>
- OneHot: Occurence of a specific amino acid at a specific residue position indicated as a 1 and else as a 0:<br>
    &nbsp;&nbsp;sequence 'MKLLF' --><br>
    &nbsp;&nbsp;[&nbsp;0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, <br>
     &nbsp;&nbsp;&nbsp;&nbsp;0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, <br>
     &nbsp;&nbsp;&nbsp;&nbsp;0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, <br>
     &nbsp;&nbsp;&nbsp;&nbsp;0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, <br>
     &nbsp;&nbsp;&nbsp;&nbsp;0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0&nbsp;]<br>

- DCA: Direct coupling analysis of multiple sequence alignments to extract evolutionary query-specific features. DCA-based features will be generated from the local and coupling terms of the parameter file (paramfile) output by [plmc](https://github.com/debbiemarkslab/plmc) for each target variant sequence. This encoding technique generally outperforms the other encoding techniques described here, but depends on finding and aligning a minimum set of evolutionarily related/homologous sequences - which is not possible for every target sequence. Preprocessing steps for generating the paramfile based on a target sequence are described in the [hybrid model repository](https://github.com/Protein-Engineering-Framework/Hybrid_Model/blob/main/Examples/example_pabp.ipynb). Unlike the other encoding techniques presented, this evolution-based encoding technique is system-specific rather than amino acid-specific, i.e. it does not treat each amino acid the same, but according to its evolutionary position- and coupling-specific history. The DCA-based encoding technique is further also provided for constructing a pure ML model:<br>
  &nbsp;&nbsp;sequence 'MKLLF' --> [2.3445, 1.3294, 1.6245, 0.8901, 3.2317]&nbsp;&nbsp;, while<br>
  &nbsp;&nbsp;sequence 'MKLKF' --> [2.3472, 1.3601, 1.5431, 1.3749, 3.0186]&nbsp;&nbsp;.  

In addition to these (simple) sequence encodings, protein sequences can be numerically transformed into embedding vectors by protein language models (PLMs), as described in [Modeling Techniques](#modeling-techniques).

<a name="modeling-techniques"></a>
## Modeling Techniques

<a name="pure-ml"></a>
### Pure Machine Learning (ML)-based Modeling

Several linear and non-linear modeling options are available by default to construct supervised regression models based on the generated sequence features, i.e. encoded sequences.
Regression models are trained, i.e. model hyperparameters are optimized, by *k*- fold (by default, fivefold) cross-validation on training samples. Here, the model aims to map the encoded variant sequences that are the features (***X***) for predicting the corresponding fitness labels (***y***) such that *f(***X***)* --> ***y*** – while cross-validation and/or using a model implementing a penalty will be necessary for better model generalization behavior.
Following regression options from [Scikit-learn](https://scikit-learn.org/stable/) are implemented (for optimized hyperparameters, see Model Hyperparameters section below):

- [Partial Least Squares Regression (linear model)](https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html)
- [Lasso Regression (fit with Least Angle Regression, L1-penalty regularized linear model)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LassoLars.html)
- [Ridge Regression (L2-penalty regularized linear model)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [ElasticNet Regression (combined L1- and L2-penalty regularized linear model)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- [Support Vector Machines Regression (nonlinear model)](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)
- [Random Forest Regression (nonlinear ensemble model)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [Multilayer-Perceptron Regression ("Deep" learning with a single hidden layer, nonlinear model)](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)

<a name="hybrid-modeling"></a>
### Hybrid Modeling Using the MERGE Method

Optimization of the model contributions to the final hybrid model using the [differential evolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html) algorithm (see the [hybrid model preprint](https://www.biorxiv.org/content/10.1101/2022.06.07.495081v1) and the corresponding repository of the method termed [MERGE](https://github.com/Protein-Engineering-Framework/MERGE)). At its core, the hybrid model blends an unsupervised statistical component with a supervised component, so no `-e`/`--encoding` flag is required for hybrid modeling:

- DCA-based statistical prediction of the evolutionary energy, i.e., probability, of a variant relative to the wild type (see [EVmutation](https://marks.hms.harvard.edu/evmutation/); [EVmutation repository](https://github.com/debbiemarkslab/EVmutation)/[EVcouplings repository](https://github.com/debbiemarkslab/EVcouplings)).
- ML-based supervised training with Ridge regression on training subsets of DCA-encoded sequences and the corresponding fitness values (similar to the pure ML approach using the DCA-based encoding technique in combination with Ridge regression).

Beyond the DCA-only case, one or more protein language models (PLMs; currently [ESM](https://github.com/facebookresearch/esm), [ProSST](https://github.com/ai4protein/ProSST), and [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)) can be added as additional components via `--plm` (multiple PLMs combined with `+`, e.g. `--plm esm+prosst`). Each PLM contributes an unsupervised zero-shot score and a supervised, few-shot-tuned prediction; the supervised PLM tuning can be performed by (i) a lightweight adjustment of the ensemble weights (default), (ii) [LoRA](https://arxiv.org/abs/2106.09685)-based fine-tuning of the PLM (`--lora`), or, as an alternative to LoRA fine-tuning, (iii) a Gaussian process (GP) fitted on the PLM embeddings and zero-shot scores (`--gauss_opt`, with `--gauss_comb` building a single combined GP across two PLMs). The GP modeling adapts the composite-kernel approach of [Kermut](https://github.com/petergroth/kermut) (Groth et al., *Kermut: Composite kernel regression for protein variant effects*, NeurIPS 2024, [OpenReview](https://openreview.net/forum?id=jM9atrvUii)). All unsupervised and supervised component outputs are then blended into the final ensemble prediction.

<a name="set-up"></a>
## Setting Up the Scripts Yourself

PyPEF was developed to be run from a command-line interface while `python3 ./pypef/main.py` (when using the downloaded version of this repository and setting the `PYTHONPATH`) is equal to `pypef` when installed with pip. 
Downloading/cloning the repository files (manually or with `wget`/`git clone`):<br>
```
wget https://github.com/niklases/PyPEF/archive/main.zip
```

Unzipping the zipped file (manually or e.g. with `unzip`):
```
unzip main.zip
```

Setting the `PYTHONPATH` (so that no import errors occur stating that the package `pypef` and thus dependent absolute imports are unknown):<br>
&nbsp;&nbsp;Windows (example path, PowerShell)
```
$env:PYTHONPATH="C:\Users\name\path\to\PyPEF-main"
```

&nbsp;&nbsp;Linux (example path)
```
export PYTHONPATH="${PYTHONPATH}:/home/name/path/to/PyPEF-main"
```
Installing the requirements (without an NVIDIA GPU, optionally run `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` first to get the smaller CPU build of PyTorch):<br>
&nbsp;&nbsp;Windows (PowerShell)
```
python -m pip install -r requirements.txt
```

&nbsp;&nbsp;Linux
```
python3 -m pip install -r requirements.txt
```

Running the main script (from PyPEF-main directory):<br>
&nbsp;&nbsp;Windows (PowerShell)
```
python .\pypef\main.py
```

&nbsp;&nbsp;Linux
```
python3 ./pypef/main.py
```

<a name="dca-preprocessing"></a>
## Preprocessing for DCA-based Sequence Encoding

1. Downloading sequence database (e.g. UniRef100):
   ```
   wget https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref100/uniref100.fasta.gz
   ```

2. Extracting sequence database:
   ```
   gunzip uniref100.fasta.gz
   ```

3. After [installing jackhmmer as part of the HMMER package](http://hmmer.org/documentation.html), construct an MSA for your target sequence provided in FASTA format (and for example set `--incT` to half the sequence length (0.5*L*) and the number of used CPUs for computing):
   ```
   jackhmmer --incT 199 --cpu 16 --noali -A ANEH_jhmmer.sto Sequence_WT_ANEH.fasta /path/to/uniref100.fasta
   ```

4. Convert the created MSA from [Stockholm](https://en.wikipedia.org/wiki/Stockholm_format) (.sto) format to [A2M](https://en.wikipedia.org/wiki/FASTA_format#Extensions) format:

   ```
   pypef sto2a2m --sto ANEH_jhmmer.sto
   ```

5. Now you can follow approaches 5.1 (using GREMLIN; implemented in TensorFlow) or 5.2 (using plmc; extern parameter generation in C).

    5.1. Running GREMLIN on the generated MSA (in FASTA or A2M format):

    ```
    pypef param_inference --msa ANEH_jhmmer.a2m -w WT_SEQUENCE.FASTA --opt_iter 250
    ```

    The pickled GREMLIN file can then be used for encoding new/test sequences:

    ```
    pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params GREMLIN
    ```

    Or for hybrid modeling:

    ```
    pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN
    ```

    5.2 After [installing plmc](https://github.com/debbiemarkslab/plmc#compilation), generate the evolutionary coupling file, which is used for encoding sequences. For example, set `-le` to the value output by `sto2a2m`:

    ```
    plmc -o ANEH_72.6.params -le 72.6 -m 100 -g -f WT_ANEH ANEH_jhmmer.a2m
    ```

    The output parameter (.params) file can be used for encoding sequences with the DCA-based encoding technique (`-e dca`) by providing it to PyPEF; e.g. for pure ML modeling:

    ```
    pypef ml -e dca -l LS.fasl -t TS.fasl --regressor pls --params ANEH_72.6.params
    ```

    Or for hybrid modeling:

    ```
    pypef hybrid -l LS.fasl -t TS.fasl --params ANEH_72.6.params
    ```

<a name="zero-shot-prediction"></a>
## Unsupervised/zero-shot prediction vs. supervised few-shot prediction

Several developed methods allow unsupervised prediction of a proteins fitness based on its sequence (and/or structure).
These methods have the advantage that no initial knowledge about a proteins fitness is required for prediction, while a correlation of the predicted score and a protein's natural fitness is assumed.
DCA itself is a statistical/unsupervised method based on MSA information that outperforms simpler MSA-based methods (such as (un)coupled raw MSA sequence frequencies or BLOSUM scores), e.g., see [scripts/GREMLIN_numba/using_gremlin_functionalities.ipynb](scripts/GREMLIN_numba/using_gremlin_functionalities.ipynb).
To make zero-shot predictions using PyPEF (plmc-DCA or GREMLIN-DCA) just do not provide a training set (no `-l` flag, only a `-t` or `-p` flag) for hybrid modeling, e.g., for the avGFP data, try

```
pypef param_inference --msa uref100_avgfp_jhmmer_119.a2m
pypef hybrid -t TS.fasl --params GREMLIN
pypef hybrid -p PS.fasta --params GREMLIN
```

using the GREMLIN parameters, or,

```
pypef param_inference --params uref100_avgfp_jhmmer_119_plmc_42.6.params
pypef hybrid -t TS.fasl --params PLMC
pypef hybrid -p PS.fasta --params PLMC
```

using the plmc parameters.

To score all possible single amino acid substitutions of the wild-type sequence without any variant-fitness data, use `predict_ssm` with DCA parameters (`--params`) or a single PLM (`--plm esm`, `--plm prosst`, or `--plm pmpnn`; ProSST and ProteinMPNN additionally require `--pdb`):

```
pypef predict_ssm --wt WT_SEQUENCE.fasta --params GREMLIN
pypef predict_ssm --wt WT_SEQUENCE.fasta --plm prosst --pdb STRUCTURE.pdb
```

The predicted landscape is written to `SSM_landscape.csv` and plotted as `SSM_landscape.png`.

Other well-performing zero-shot prediction methods with available source code can be obtained from the ProteinGym [repository](https://github.com/OATML-Markslab/ProteinGym) and [website](https://proteingym.org/) that provide a more detailed overview of available methods and achieved performances (as well as many benchmark data sets).

The performance of the GREMLIN model used is shown in the following for predicting single substitution effects (blue), including Hybrid model performances with N_Train = {100, 200, 1000}.
Hybrid GREMLIN-PLM low-N-tuned models using [ESM](https://github.com/facebookresearch/esm) and [ProSST](https://github.com/ai4protein/ProSST) achieved increased performances compared to the pure DCA-tuned hybrid model for ProteinGym datasets tested using the scripts located at [scripts/ProteinGym_runs](scripts/ProteinGym_runs):

<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/low_n_mut_performance_violin.png" alt="drawing" width="750"/>
</p>
<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/low_n_mut_performance.png" alt="drawing" width="1000"/>
</p>

For estimating model performances for different splitting techniques (random, modulo, continuous), a faster-to-compute subset (limited sequence length and number of variant-fitness pairs) of the ProteinGym data was evaluated (example dataset split technique-dependent data distribution and performances on the ProteinGym subset):

<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/A0A247D711_LISMN_Stadelmann_2021_pos_aa_distr.png" alt="drawing" width="750"/>
</p>
<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/crossval_mut_performance_violin.png" alt="drawing" width="750"/>
</p>

The official supervised ProteinGym benchmark runs can be performed using scripts provided at [scripts/ProteinGym_runs/official](scripts/ProteinGym_runs/official). However, these benchmark runs are time-consuming, as cross-validation must be performed for each dataset and across all the split methods being evaluated.

<a name="api-usage"></a>
## API Usage for Sequence Encoding
For script-based encoding of sequences using PyPEF and the available AAindex-, OneHot- or DCA-based techniques, the classes and corresponding functions can be imported, i.e. `OneHotEncoding`, `AAIndexEncoding`, `GREMLIN` (DCA),  `PLMC` (DCA), and `DCALLMHybridModel`. In addition, implemented functions for CV-based tuning of regression models can be used to train and validate models, eventually deriving them to obtain performances on retained data for testing. An exemplary script and a Jupyter notebook for CV-based (low-*N*) tuning of models and using them for testing is provided at [scripts/Encoding_low_N/api_encoding_train_test.py](scripts/Encoding_low_N/api_encoding_train_test.py) and [scripts/Encoding_low_N/api_encoding_train_test.ipynb](scripts/Encoding_low_N/api_encoding_train_test.ipynb), respectively.

<p align="center">
    <img src="https://raw.githubusercontent.com/niklases/PyPEF/main/.github/imgs/low_N_avGFP_extrapolation.png" alt="drawing" width="500"/>
</p>

<a name="Licenses"></a>
## Licenses

PyPEF is released under the **GNU General Public License v3.0 (GPLv3)** due to the integration of GPL-licensed software components.

Third-party dependencies, algorithms, repositories, and data used within PyPEF are credited below alongside their original licenses:

### 1. ProteinMPNN
* **Author / Repository:** [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN)
* **License:** MIT License
* **Usage:** Utilized for structure-based sequence design and score predictions.

### 2. ProSST
* **Author / Repository:** [ai4protein/ProSST](https://github.com/ai4protein/ProSST/tree/66a0f16c50022ecf27a4d2a0e390b2ca22a3ff64)
* **License:** GNU General Public License v3.0 (GPLv3) *(Snapshot commit `66a0f16`)*
* **Usage:** Integrated for protein structure-sequence representation and embeddings.
* **Note:** The snapshot commit is pinned deliberately. The code bundled in
  `pypef/plm/prosst_structure/` was taken from commit `66a0f16`, which was published under GPLv3,
  and is redistributed here under those terms (that license text is kept alongside the code as
  `pypef/plm/prosst_structure/LICENSE_prosst_66a0f16`). Upstream ProSST has since relicensed to
  CC BY-NC-ND 4.0 (`LICENSE.txt` on `main`), which permits neither derivative works nor commercial
  use and is incompatible with PyPEF's GPLv3, so these files must not be updated from current
  upstream. The ProSST model weights (`AI4Protein/ProSST-2048`), downloaded from the Hugging Face
  Hub at runtime rather than shipped with PyPEF, carry no license statement on their model card;
  check with the ProSST authors before relying on them in a commercial setting.

### 3. ESM (Evolutionary Scale Modeling)
* **Author / Repository:** [Meta AI / Evolutionary Scale (facebookresearch/esm)](https://github.com/facebookresearch/esm)
* **License:** MIT License
* **Usage:** Used for protein language modeling embeddings and representations.

### 4. GREMLIN / DCA
* **Author / Repository:** [sokrypton/GREMLIN_CPP](https://github.com/sokrypton/GREMLIN_CPP)
* **License:** THE BEER-WARE LICENSE (Revision 42)
* **Usage:** Utilized for Direct Coupling Analysis (DCA) and co-evolutionary contact prediction.

### 5. Kermut
* **Author / Repository:** [petergroth/kermut](https://github.com/petergroth/kermut) (Groth et al., *Kermut: Composite kernel regression for protein variant effects*, NeurIPS 2024)
* **License:** MIT License
* **Usage:** Adapted composite-kernel Gaussian process regression (`pypef/gaussian_process/kermut`), used by `--gauss_opt`.

### 6. PyTorch Scatter
* **Author / Repository:** [rusty1s/pytorch_scatter](https://github.com/rusty1s/pytorch_scatter) (Matthias Fey)
* **License:** MIT License
* **Usage:** Scatter operations used by the ProSST structure quantizer (`pypef/plm/prosst_structure/scatter.py`), avoiding a compiled dependency.

### 7. AAindex
* **Author / Repository:** [AAindex](https://www.genome.jp/aaindex/) (Kawashima et al., *Nucleic Acids Res.* **36**, D202-D205, 2008), hosted at GenomeNet, Kyoto University Bioinformatics Center
* **License:** No license or terms of use are published for AAindex itself (neither on the database pages, in `aaindex.doc`, nor in the data files). The indices are numerical values derived from published literature, and every entry cites its original publication; attribution by citation is the expected practice. Note that GenomeNet distributes KEGG, a different database, under separate academic/commercial terms that do not mention AAindex -- commercial users may want to confirm the status of AAindex with the maintainers.
* **Usage:** The 566 amino acid index files bundled in `pypef/ml/AAindex/`, used by the AAindex-based encoding (`-e aaidx`). Each bundled file retains its description, authors and literature reference.

### 8. EVmutation / EVcouplings
* **Author / Repository:** [debbiemarkslab/EVmutation](https://github.com/debbiemarkslab/EVmutation) (Thomas Hopf, Marks and Sander labs, Harvard Medical School), superseded by [debbiemarkslab/EVcouplings](https://github.com/debbiemarkslab/EVcouplings)
* **License:** The EVmutation repository itself states no license; the same module is distributed in the successor package EVcouplings under the MIT License (Copyright (c) 2017 EVcouplings development team).
* **Usage:** The `CouplingsModel` class (shortened) for reading plmc coupling parameter files (`pypef/dca/plmc_encoding.py`).


<a name="Citation"></a>
## Citation

This repository contains the source files and supplementary information for the PyPEF framework, which is described in<br>

Niklas E. Siedhoff<sup>*1,§*</sup>, Alexander-Maurice Illig<sup>*1,§*</sup>, Ulrich Schwaneberg<sup>*1,2*</sup>, Mehdi D. Davari<sup>*3,\**</sup>, <br>
PyPEF – An Integrated Framework for Data-Driven Protein Engineering,<br>
*J. Chem. Inf. Model.* 2021, 61, 3463-3476 <br>
https://doi.org/10.1021/acs.jcim.1c00099 <br>

as well as additional framework features (supervised DCA model fine-tuning using linear models) described in the preprint<br>

Alexander-Maurice Illig<sup>*1,§*</sup>, Niklas E. Siedhoff<sup>*1,§*</sup>, Ulrich Schwaneberg<sup>*1,2*</sup>, Mehdi D. Davari<sup>*3,\**</sup>, <br>
A hybrid model combining evolutionary probability and machine learning leverages data-driven protein engineering,<br>
preprint available at bioRxiv: https://doi.org/10.1101/2022.06.07.495081<br>
*now published as*<br>
Evolutionary Probability and Stacked Regressions Enable Data-Driven Protein Engineering with Minimized Experimental Effort,<br>
*J. Chem. Inf. Model.* 2024, 64, 16, 6350–6360<br>
https://doi.org/10.1021/acs.jcim.4c00704

<sup>*1*</sup><sub>Institute of Biotechnology, RWTH Aachen University, Worringer Weg 3, 52074 Aachen, Germany</sub> <br>
<sup>*2*</sup><sub>DWI-Leibniz Institute for Interactive Materials, Forckenbeckstraße 50, 52074 Aachen, Germany</sub> <br>
<sup>*3*</sup><sub>Department of Bioorganic Chemistry, Leibniz Institute of Plant Biochemistry, Weinberg 3, 06120 Halle, Germany</sub> <br>
<sup>*\**</sup><sub>Corresponding author</sub> 
<sup>*§*</sup><sub>Equal contribution</sub> <br>

and more unpublished features such as the hybrid DCA–protein language model (PLM) modeling with [ESM](https://github.com/facebookresearch/esm), [ProSST](https://github.com/ai4protein/ProSST), and [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) (`--plm`), including supervised PLM tuning via [LoRA](https://arxiv.org/abs/2106.09685)-based fine-tuning (`--lora`) or [Kermut](https://github.com/petergroth/kermut)-like Gaussian process regression on PLM embeddings and zero-shot scores (`--gauss_opt`, `--gauss_comb`), the graphical user interface ([GUI](#gui)), and the scripts for [ProteinGym](https://proteingym.org/) low-N and supervised cross-validation benchmarking ([scripts/ProteinGym_runs](scripts/ProteinGym_runs)).
