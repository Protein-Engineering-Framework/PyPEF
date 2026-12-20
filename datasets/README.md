# Example datasets

The example data bundled with PyPEF, and where it comes from. The CLI examples in the
main [README](../README.md#running-examples) and the quick checks in
[AGENTS.md](../AGENTS.md#quick-cli-checks) use ANEH and AVGFP.

PyPEF reads the variant from the first CSV column and the fitness from the second unless
`--variant_key` / `--fitness_key` name them, so the "fitness" column below is what a
default run optimizes against. Positions are 1-based with respect to the wild-type FASTA.

| Dataset | Protein | Variants | CSV columns (separator) | Wild type |
|---------|---------|----------|-------------------------|-----------|
| `ANEH` | Epoxide hydrolase, *Aspergillus niger* (UniProt [Q9UR30](https://www.uniprot.org/uniprotkb/Q9UR30), 398 aa) | 37 | `Variants,ddG,E-value` (`,`) | `Sequence_WT_ANEH.fasta` |
| `AVGFP` | Green fluorescent protein, *Aequorea victoria* (UniProt [P42212](https://www.uniprot.org/uniprotkb/P42212), 238 aa, **F64L** variant) | 51,713 | `variant;fitness` (`;`) | `P42212_F64L.fasta` |
| `BLAT_ECOLX` | TEM-1 beta-lactamase, *E. coli* (286 aa) | 4,996 (all single) | `mutant,mutated_sequence,DMS_score,DMS_score_bin` (`,`) | `blat_ecolx_wt.fasta` |
| `GRB2` | Growth factor receptor-bound protein 2, human (217 aa) | 63,366 (1,034 single, 62,332 multiple) | `mutant,mutated_sequence,DMS_score,DMS_score_bin` (`,`) | — (MSA + PDB only) |

The two ProteinGym CSVs keep their upstream column layout, so point PyPEF at the right
columns: `--variant_key mutant --fitness_key DMS_score --sep ','`.

## ANEH

Variant data from:

> Yosephine Gumulya, Joaquin Sanchis, Manfred T. Reetz,
> *Many Pathways in Laboratory Evolution Can Lead to Improved Enzymes: How to Escape from
> Local Minima*,
> **ChemBioChem** 2012, 13 (7), 1060–1066.
> [doi:10.1002/cbic.201100784](https://doi.org/10.1002/cbic.201100784)

The CSV carries two numeric columns: `ddG`, used as the fitness by default, and
`E-value`, the enantioselectivity. Note that the fitness here is a thermodynamic
quantity derived from enantioselectivity, not an activity or stability measurement:
more negative is better, so CLI runs on this set use `--negative` (see the smoke-test
scripts).

Supporting files: `ANEH_jhmmer.a2m` / `.sto` (jackhmmer MSA against UniRef100),
`ANEH_72.6.params` (plmc couplings, git-lfs), and `AF-Q9UR30-F1-model_v4.pdb`
(AlphaFold DB model v4 for Q9UR30).

**License:** no terms are stated for the variant data itself; cite the paper above.

## AVGFP

Variant data from the deep mutational scan of:

> Karen S. Sarkisyan, Dmitry A. Bolotin, Margarita V. Meer, *et al.* (21 authors),
> *Local fitness landscape of the green fluorescent protein*,
> **Nature** 2016, 533 (7603), 397–401.
> [doi:10.1038/nature17995](https://doi.org/10.1038/nature17995)

Deposited data: *Local fitness landscape of the green fluorescent protein*, figshare,
2016 (Bolotin),
[doi:10.6084/m9.figshare.3102154](https://doi.org/10.6084/m9.figshare.3102154).
`avGFP.csv` derives from its `amino_acid_genotypes_to_brightness.tsv`. Raw reads are at
SRA BioProject [PRJNA282342](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA282342).

**License:** the figshare deposit is published under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/),
so redistributing `avGFP.csv` requires attributing the source above. `datasets/` is not
part of the PyPEF wheel, so this applies to the repository rather than to a PyPEF
release.

The fitness is log-scaled fluorescence brightness (higher is better). The wild-type
FASTA is avGFP carrying **F64L**, so variant positions are numbered against that
sequence, not against plain P42212.

Supporting files: `uref100_avgfp_jhmmer_119.a2m` / `.sto`,
`uref100_avgfp_jhmmer_119_plmc_42.6.params` (git-lfs), `GFP_AEQVI.pdb`, and
`pmpnn_cond_probs.npz` (precomputed ProteinMPNN conditional probabilities).

## BLAT_ECOLX and GRB2

Both are [ProteinGym](https://proteingym.org/) substitution DMS assays, listed in the
bundled ProteinGym index
[`_Description_DMS_substitutions_data.csv`](../scripts/ProteinGym_runs/_Description_DMS_substitutions_data.csv)
as `DMS_sub_23` (`BLAT_ECOLX_Stiffler_2015`) and `DMS_sub_69`
(`GRB2_HUMAN_Faure_2021`). See
[scripts/ProteinGym_runs/README.md](../scripts/ProteinGym_runs/README.md) for the data
download and the benchmark runs.

`BLAT_ECOLX_Stiffler_2015`:

> Michael A. Stiffler, Doeke R. Hekstra, Rama Ranganathan,
> *Evolvability as a Function of Purifying Selection in TEM-1 β-Lactamase*,
> **Cell** 2015, 160 (5), 882–892.
> [doi:10.1016/j.cell.2015.01.035](https://doi.org/10.1016/j.cell.2015.01.035)

`GRB2_HUMAN_Faure_2021`:

> Andre J. Faure, Júlia Domingo, Jörn M. Schmiedel, Cristina Hidalgo-Carcedo,
> Guillaume Diss, Ben Lehner,
> *Mapping the energetic and allosteric landscapes of protein binding domains*,
> **Nature** 2022, 604 (7904), 175–183.
> [doi:10.1038/s41586-022-04586-4](https://doi.org/10.1038/s41586-022-04586-4)

ProteinGym's `_2021` suffix refers to the preprint
([doi:10.1101/2021.09.14.460249](https://doi.org/10.1101/2021.09.14.460249)), which is why
the file name and the journal year differ.

**License:** see [ProteinGym](https://proteingym.org/) for the terms under which it
redistributes these assays, and cite the source studies above.

## Note on the committed run outputs

These folders also contain many generated files from past example runs (`Pickles/`,
`Model_Results.txt`, `*.png`, `*_encoded.csv`, `EvoTraj/`, split folders). PyPEF writes
its outputs into the current working directory, so running the examples inside these
folders overwrites them. Work in a scratch copy instead, as
[AGENTS.md](../AGENTS.md#quick-cli-checks) describes.
