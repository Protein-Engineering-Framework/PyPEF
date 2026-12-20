"""
The random MKLSTS learning/test set split drawn for a given --ls_proportion is
reproducible: the same --seed (default 42) yields the same split, a different
seed yields a different one.
"""
import logging
from pathlib import Path

import pytest

from pypef.main import run_main
from pypef.utils.learning_test_sets import random_index_split

ANEH = Path(__file__).resolve().parent.parent / 'datasets' / 'ANEH'


def _wt_seq():
    return ''.join(l.strip() for l in (ANEH / 'Sequence_WT_ANEH.fasta').read_text().splitlines()
                   if not l.startswith('>'))


def _write_csv(tmp_path, n=20):
    wt = _wt_seq()
    rows = [f'{wt[99 + i]}{100 + i}A;{i * 0.1}' for i in range(n)]
    csv = tmp_path / 'variants.csv'
    csv.write_text('Variants;ddG\n' + '\n'.join(rows) + '\n')
    return csv


def _split(tmp_path, csv, *extra):
    run_main(argv=['mklsts', '--wt', str(ANEH / 'Sequence_WT_ANEH.fasta'),
                   '--input', str(csv), '--ls_proportion', '0.6', *extra])
    return ((tmp_path / 'LS.fasl').read_text(), (tmp_path / 'TS.fasl').read_text())


def test_identical_seeds_give_identical_splits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = _write_csv(tmp_path)
    first = _split(tmp_path, csv)            # default seed
    assert _split(tmp_path, csv) == first    # default seed again
    assert _split(tmp_path, csv, '--seed', '42') == first
    assert _split(tmp_path, csv, '--seed', '7') != first


@pytest.mark.parametrize('n_total, proportion, n_ls', [
    (20, 0.6, 12), (37, 0.6, 23), (10, 1.0, 10), (100, 0.01, 1),
])
def test_random_index_split_sizes_and_completeness(n_total, proportion, n_ls):
    ls, ts = random_index_split(n_total, proportion, seed=42)
    assert len(ls) == n_ls and len(ts) == n_total - n_ls
    assert sorted(ls + ts) == list(range(n_total))  # no overlap, nothing lost
    assert ls == random_index_split(n_total, proportion, seed=42)[0]


def test_five_fold_random_split_honors_the_seed(tmp_path, monkeypatch):
    """The --random five-fold split stays reproducible (seeded with 42 by default)
    and follows a non-default --seed."""
    monkeypatch.chdir(tmp_path)
    csv = _write_csv(tmp_path, n=30)
    wt = str(ANEH / 'Sequence_WT_ANEH.fasta')

    def run(*extra):
        run_main(argv=['mklsts', '--wt', wt, '--input', str(csv), '--random', *extra])
        return [(tmp_path / f'{s}_random_{i}.fasl').read_text()
                for s in ('LS', 'TS') for i in range(1, 6)]

    default = run()
    assert run() == default
    assert run('--seed', '42') == default
    assert run('--seed', '7') != default


def test_overlapping_variants_are_reported_once_each(tmp_path, monkeypatch, caplog):
    """Duplicated CSV entries can end up in both the LS and the TS of a --numrnd
    random set; each such variant is warned about exactly once."""
    monkeypatch.chdir(tmp_path)
    wt = _wt_seq()
    rows = [f'{wt[99 + i]}{100 + i}A;{i * 0.1}' for i in range(12)]
    rows += [rows[0], rows[3]]  # duplicated entries
    csv = tmp_path / 'dup.csv'
    csv.write_text('Variants;ddG\n' + '\n'.join(rows) + '\n')
    with caplog.at_level(logging.WARNING, logger='pypef'):
        run_main(argv=['mklsts', '--wt', str(ANEH / 'Sequence_WT_ANEH.fasta'),
                       '--input', str(csv), '--ls_proportion', '0.5', '--numrnd', '1'])
    overlaps = [r.getMessage() for r in caplog.records if 'LS and TS overlap' in r.getMessage()]
    assert len(overlaps) == len(set(overlaps)) > 0


def test_invalid_ls_proportion_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = _write_csv(tmp_path)
    with pytest.raises(ValueError, match='ls_proportion'):
        run_main(argv=['mklsts', '--wt', str(ANEH / 'Sequence_WT_ANEH.fasta'),
                       '--input', str(csv), '--ls_proportion', '1.5'])
