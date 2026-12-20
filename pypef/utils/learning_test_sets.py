# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Modules for creating training and test sets
from input CSV file (with value separators sep=',' or sep=';')
having the CSV-format

HEADER_VARIANTS;HEADER_VARIANTS_FITNESS
VARIANT_1;FITNESS_VALUE_1
VARIANT_2;FITNESS_VALUE_2
...

according to the self devised training and test set convention
> VARIANT_NAME_1
; FITNESS_1
VARIANT_SEQUENCE_1
> VARIANT_NAME_2
; FITNESS_2
VARIANT_SEQUENCE_2
...
"""

import logging
logger = logging.getLogger('pypef.utils.learning_test_sets')

import numpy as np
import pandas as pd
import re
from os import path


def csv_input(csv_file):
    """
    Gets input data from defined .csv file (that contains variant names and fitness labels)
    """
    if csv_file is None:
        raise FileNotFoundError(
            f'Did not find (specified) csv file! '
            f'Used csv input file instead: {str(csv_file)}.'
        )
    return csv_file


def read_variant_csv(csv_file, csv_sep=';'):
    """Read variant data, accepting the requested separator or common alternatives."""
    for separator in dict.fromkeys((csv_sep, ';', ',', '\t')):
        df = pd.read_csv(csv_file, sep=separator)
        if len(df.columns) >= 2:
            return df
    raise ValueError("Required CSV format: variant and at least one fitness column.")


def drop_rows(
        csv_file,
        amino_acids,
        threshold_drop,
        csv_sep: str = ';',
        mutation_sep: str = '/',
        fitness_key: str = None,
        variant_key: str = None,
        sequence_key: str = None
):
    """
    Drops rows from .csv data if below defined fitness threshold or if
    amino acid/variant name is unknown or if fitness label is not a digit.
    """
    df_raw = read_variant_csv(csv_file, csv_sep)
    variant_key = variant_key or df_raw.columns[0]
    fitness_key = fitness_key or df_raw.columns[1]
    keys = [variant_key, fitness_key] + ([sequence_key] if sequence_key else [])
    for key in keys:
        if key not in df_raw.columns:
            raise ValueError(f"CSV column {key!r} not found. "
                             f"Available columns: {', '.join(df_raw.columns)}")
    if len(set(keys)) != len(keys):
        raise ValueError("Variant, fitness and sequence columns must be different.")
    df_raw = df_raw.loc[:, keys].copy()
    label = df_raw.iloc[:, 1]
    sequence = df_raw.iloc[:, 0]
    dropping_rows = []
    for i, row in enumerate(label):
        try:
            row = float(row)
            if row < threshold_drop:
                dropping_rows.append(i)
        except ValueError:
            dropping_rows.append(i)
    for i, variant in enumerate(sequence):
        try:
            if mutation_sep in variant:
                m = re.split(rf'{mutation_sep}', variant)
                for a, splits in enumerate(m):
                    if splits[0].isdigit() and variant[-1] in amino_acids:
                        continue
                    elif splits[0] not in amino_acids or splits[-1] not in amino_acids:
                        if i not in dropping_rows:
                            dropping_rows.append(i)
            else:
                if ',' in variant or ';' in variant or '\t' in variant:
                    raise SystemError("Found invalid characters (';', ',', or tabulator) in variants. "
                                      "Check the --mutation_sep flag and try specifying it, e.g. --mutation_sep \',\'.")
                if variant[0].isdigit() and variant[-1] in amino_acids:
                    continue
                elif variant not in ['wt', 'wild_type']:
                    if variant[0] not in amino_acids or variant[-1] not in amino_acids:
                        dropping_rows.append(i)
        except TypeError:
            raise TypeError('You might consider checking the input .csv for empty first two columns,'
                            ' e.g. in the last row.')

    logger.info(f'No. of dropped rows: {len(dropping_rows)}. '
                f'Total given variants (if provided plus WT): {len(df_raw)}')
    df = df_raw.drop(dropping_rows).dropna().reset_index(drop=True)
    return df


def wt_identical_variants(variants, mutation_sep: str = '/') -> list[str]:
    """
    Return the variant names that consist only of synonymous "substitutions" (same
    amino acid before and after, e.g. L215L or L215L/R219R/F244F), i.e. variants
    whose sequence is identical to the wild type. Such entries are often the WT
    reference measurement written in the notation of a combinatorial library.
    """
    found = []
    for variant in variants:
        subs = str(variant).split(mutation_sep)
        matches = [re.fullmatch(r'([A-Za-z])(\d+)([A-Za-z])', sub.strip()) for sub in subs]
        if matches and all(m is not None and m.group(1).upper() == m.group(3).upper() for m in matches):
            found.append(str(variant))
    return found


def log_wt_identical_variants(variants, mutation_sep: str = '/'):
    """Log a note for variants identical to the WT (kept in the data)."""
    found = wt_identical_variants(variants, mutation_sep)
    if found:
        examples = ', '.join(found[:5]) + (', ...' if len(found) > 5 else '')
        logger.info(
            f'Note: {len(found)} variant(s) contain only synonymous substitutions and are '
            f'identical to the WT sequence: {examples}. They are kept (e.g. as WT reference '
            f'measurement).'
        )
    return found


def get_variants(
        df,
        amino_acids,
        wild_type_sequence,
        mutation_sep: str = '/',
        verbose=True
):
    """
    Gets variants and divides and counts the variant data for single substituted
    and higher substituted variants. Raises RuntimeError if variant naming is not
    matching the given wild-type sequence, e.g. if variant A17C would define
    a substitution at residue Ala-17 to Cys but the wild-type sequence has no Ala
    at position 17.
    """
    x = df.iloc[:, 0]
    y = df.iloc[:, 1]
    wt_position = None
    single_variants, higher_variants, index_higher, index_lower, \
        higher_values, single_values = [], [], [], [], [], []
    single, double, triple, quadruple, quintuple, sextuple, septuple,\
        octuple, nonuple, decuple, higher = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    for i, variant in enumerate(x):
        if mutation_sep in variant:
            count = variant.count(mutation_sep)
            if count == 1:
                double += 1
            elif count == 2:
                triple += 1
            elif count == 3:
                quadruple += 1
            elif count == 4:
                quintuple += 1
            elif count == 5:
                sextuple += 1
            elif count == 6:
                septuple += 1
            elif count == 7:
                octuple += 1
            elif count == 8:
                nonuple += 1
            elif count == 9:
                decuple += 1
            else:
                higher += 1
            m = re.split(rf'{mutation_sep}', variant)
            for a, splits in enumerate(m):
                if splits[0].isdigit() or splits[0] in amino_acids and splits[-1] in amino_acids:
                    new = int(re.findall(r'\d+', splits)[0])
                    if splits[0] in amino_acids:
                        if splits[0] != wild_type_sequence[new - 1]:
                            raise RuntimeError(
                                'Position of amino acids in given sequence does not match the given '
                                'positions in the input data! E.g. see position {} and position {} being {} '
                                'in the given sequence'.format(variant, new, wild_type_sequence[new - 1])
                            )
                    higher_var = wild_type_sequence[new - 1] + str(new) + str(splits[-1])
                    m[a] = higher_var
                    if a == len(m) - 1:
                        higher_variants.append(m)
                        if i not in index_higher:
                            index_higher.append(i)
        else:
            single += 1
            if variant.upper() == 'WT' or variant.upper() == 'WILD_TYPE':
                wt_position = i

                continue

            elif variant[0].isdigit() or variant[0] in amino_acids and variant[-1] in amino_acids:
                try:
                    num = int(re.findall(r'\d+', variant)[0])
                except IndexError:
                    raise IndexError('Wrong input format. Please check if the input CSV corresponds to the '
                                     'required input style (while the wild-type protein must be designated as \'WT\').')
                if variant[0] in amino_acids:
                    try:
                        if variant[0] != wild_type_sequence[num - 1]:
                            raise RuntimeError('Position of amino acids in given sequence does not match the given '
                                               'positions in the input data! E.g. see position {} and position {} being {} '
                                                'in the given sequence.'.format(variant, num, wild_type_sequence[num - 1]))
                    except IndexError:
                        raise IndexError("Found variant sequence position {} in data which "
                                         "is out of range of wild-type sequence length.".format(str(num)))
                try:
                    full_variant = wild_type_sequence[num - 1] + str(num) + str(variant[-1])
                except IndexError:
                    raise IndexError("Found variant sequence position {} in data which "
                                     "is out of range of wild-type sequence length.".format(str(num)))
                single_variants.append([full_variant])
                if i not in index_lower:
                    index_lower.append(i)
    if verbose:
        logger.info(
            'Single (for mklsts if provided plus WT): {}, Double: {}, Triple: {}, Quadruple: {}, Quintuple: {}, '
            'Sextuple: {}, Septuple: {}, Octuple: {}, Nonuple: {}, Decuple: {}, Higher (>Decuple): {}'.format(
                single, double, triple, quadruple, quintuple, sextuple, septuple, octuple, nonuple, decuple, higher
            )
        )
    for vals in y[index_higher]:
        higher_values.append(vals)
    for vals in y[index_lower]:
        single_values.append(vals)
    if wt_position is not None:
        single_variants.append(['WT'])
        single_values.append(y[wt_position])

    single_variants, single_values = tuple(single_variants), tuple(single_values)
    higher_variants, higher_values = tuple(higher_variants), tuple(higher_values)

    return single_variants, single_values, higher_variants, higher_values


def random_index_split(
        n_total: int,
        ls_proportion: float,
        seed: int | None = None
) -> tuple[list[int], list[int]]:
    """
    Draws a random learning/test set index split of n_total samples using the
    provided random seed, i.e., identical seeds yield identical splits.
    Returns the learning set indices (in random order) and the remaining
    test set indices (in ascending order).
    """
    rng = np.random.default_rng(seed)
    n_ls = int(np.ceil(n_total * ls_proportion))
    n_ls = int(np.clip(n_ls, 0, n_total))
    shuffled = rng.permutation(n_total)
    ls_indices = [int(i) for i in shuffled[:n_ls]]
    ts_indices = sorted(int(i) for i in shuffled[n_ls:])
    if n_total > 0 and not ts_indices:
        logger.warning(f'The learning set proportion ({ls_proportion}) puts all '
                       f'{n_total} variants in the learning set, the test set is empty.')
    return ls_indices, ts_indices


def make_sub_ls_ts(
        single_variants,
        single_values,
        higher_variants,
        higher_values,
        ls_proportion: float | None = None,
        seed: int | None = None
):
    """
    Creates learning and test sets, fills learning set with single substituted variants and splits
    rest (higher substituted) for learning and test sets: 3/4 to LS and 1/4 to TS.
    If a learning set proportion is provided, the split is drawn randomly using the
    provided seed (making the split reproducible).
    """
    logger.info(f'No. of single substituted variants (if provided plus WT): {len(single_variants)}. '
                f'No. of values: {len(single_values)}.')
    logger.info(f'No. of higher substituted variants: {len(higher_variants)}. '
                f'No. of values: {len(higher_values)}.')

    if len(single_values) != len(single_variants):
        logger.info(f'Error due to different lengths for given variants and label! '
                    'No. of single substituted variants: {len(single_variants)}. '
                    'Number of given values: {len(single_values)}.')

    if len(higher_values) != len(higher_variants):
        logger.info(f'Error due to different lengths for given variants and label! '
                    f'No. of higher subst. variants: {len(higher_variants)}. '
                    f'Number of given values: {len(higher_values)}.')

    # 1. CREATION OF LS AND TS SPLIT FOR SINGLE FOR LS AND HIGHER VARIANTS FOR TS
    all_variants = single_variants + higher_variants
    all_values = single_values + higher_values
    sub_ts = []  # Substitutions of TS
    values_ts = []  # Values of TS
    sub_ls = []
    values_ls = []

    if len(higher_variants) != 0 and ls_proportion is None:
        sub_ls = list(single_variants)  # Substitutions of LS
        values_ls = list(single_values)  # Values of LS
        for i in range(len(higher_variants)):
            if len(higher_variants) < 6:  # if less than 6 higher variants --> all higher variants to TS
                sub_ts.append(higher_variants[i])
                values_ts.append(higher_values[i])
            elif (i % 3) == 0 and i != 0:  # 1/4 of higher variants to TS, 3/4 to LS
                sub_ts.append(higher_variants[i])
                values_ts.append(higher_values[i])
            else:                       # 3/4 to LS
                sub_ls.append(higher_variants[i])
                values_ls.append(higher_values[i])
    else:  # if no higher substituted variants are available split 80%/20%
        if ls_proportion is None:
            ls_proportion = 0.8
        ls_indices, ts_indices = random_index_split(
            len(all_variants), ls_proportion, seed)
        for num in ls_indices:  # e.g. 80 % Learning Set
            sub_ls.append(all_variants[num])
            values_ls.append(all_values[num])
        for num in ts_indices:  # e.g. 20 % Test Set
            sub_ts.append(all_variants[num])
            values_ts.append(all_values[num])

    return sub_ls, values_ls, sub_ts, values_ts


def make_sub_ls_ts_randomly(
        single_variants,
        single_values,
        higher_variants,
        higher_values,
        ls_proportion: float | None = None,
        seed: int | None = None
):
    """
    Creation of learning set and test set by randomly splitting sets.
    Identical seeds yield identical splits.
    """
    if ls_proportion is None:
        ls_proportion = 0.8
    length = len(single_variants) + len(higher_variants)
    ls, ts = random_index_split(length, ls_proportion, seed)

    combined_variants = single_variants + higher_variants  # substitutions
    combined_values = single_values + higher_values  # values

    sub_ls = []
    values_ls = []
    tot_sub_ls, tot_values_ls = [], []
    tot_sub_ts, tot_values_ts = [], []

    for i in ls:
        sub_ls.append(combined_variants[i])
        values_ls.append(combined_values[i])

    sub_ts = []
    values_ts = []
    for j in ts:
        sub_ts.append(combined_variants[j])
        values_ts.append(combined_values[j])

    # Variants are lists of substitutions, e.g. ['L215F', 'R219S'] --> tuples as set keys
    overlap = {tuple(subs) for subs in sub_ls} & {tuple(subs) for subs in sub_ts}
    for subs in sorted(overlap):
        logger.warning(f'\nWarning: LS and TS overlap for: {list(subs)} - '
                       f'You might want to consider checking the provided '
                       f'datasets for multiple entries.')

    tot_sub_ls.append(sub_ls)
    tot_values_ls.append(values_ls)
    tot_sub_ts.append(sub_ts)
    tot_values_ts.append(values_ts)

    return tot_sub_ls[0], tot_values_ls[0], tot_sub_ts[0], tot_values_ts[0]


def make_fasta_ls_ts(
        filename,
        wt_seq,
        substitutions,
        fitness_values
):
    """
    Creates learning and test sets (.fasta style-like files with fitness values
    indicated by starting semicolon ';')

    filename: str
        String for defining the filename for the learning and test set "fasta-like" files.
    wt: str
        Wild-type sequence as string
    substitutions: list
        List of substitutions of a single variant of the format:
            - Single substitution variant, e.g. variant A123C: ['A123C']
            - Higher variants, e.g. variant A123C/D234E/F345G: ['A123C', 'D234E, 'F345G']
            --> Full substitutions list, e.g.: [['A123C'], ['A123C', 'D234E, 'F345G']]
    fitness_values: list
        List of ints/floats of the variant fitness values, e.g. for two variants: [1.4, 0.8]
    """
    myfile = open(filename, 'w')
    for i, var in enumerate(substitutions):  # var are lists of (single or multiple) substitutions
        temp = list(wt_seq)
        name = ''
        separation = 0
        if var == ['WT']:
            name = 'WT'
        else:
            for single_var in var:  # single entries of substitution list
                position_index = int(str(single_var)[1:-1]) - 1
                new_amino_acid = str(single_var)[-1]
                temp[position_index] = new_amino_acid
                # checking if multiple entries are inside list
                if separation == 0:
                    name += single_var
                else:
                    name += '/' + single_var
                separation += 1
        print(f'>{name}', file=myfile)
        print(f';{fitness_values[i]}', file=myfile)
        print(''.join(temp), file=myfile)
        # print(name+';'+str(val[i])+';'+''.join(temp), file=myfile)  # uncomment output: CSV format
    myfile.close()
    logger.info(f"Created file {path.abspath(filename)} with {len(substitutions)} entries...")
