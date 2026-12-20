# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later
"""
`shift_pos` and `reformat_csv` rewrite a variant-fitness CSV to the default
style (column separator ';', substitution separator '/'), optionally shifting
every substitution position by a constant offset. Both must cope with the
unmutated reference row, which mklsts and drop_rows accept as 'WT' or
'WILD_TYPE' and which carries no position to shift.
"""
import pytest

from pypef.main import run_main


def _run(tmp_path, text, *extra, name='variants.csv'):
    csv = tmp_path / name
    csv.write_text(text)
    run_main(argv=['shift_pos', '--input', str(csv), '--offset', '25', *extra])
    return (tmp_path / f'{csv.stem}_new.csv').read_text().splitlines()


def test_shift_pos_shifts_every_position(tmp_path):
    out = _run(tmp_path, 'variant,fitness\nL240F,-1.5\nL240F/R244S,-0.85\n')
    assert out[0] == 'variant;fitness'
    assert out[1].split(';')[0] == 'L215F'
    assert out[2].split(';')[0] == 'L215F/R219S'


@pytest.mark.parametrize('wt_name', ['WT', 'WILD_TYPE', 'wt'])
def test_wild_type_row_is_passed_through(tmp_path, wt_name):
    """A WT row has no position: it must survive instead of raising ValueError."""
    out = _run(tmp_path, f'variant,fitness\n{wt_name},0.0\nL240F,-1.5\n')
    assert out[1] == f'{wt_name};0.0'
    assert out[2].split(';')[0] == 'L215F'


def test_reformat_csv_keeps_positions(tmp_path):
    """reformat_csv is shift_pos with offset 0 and a differing --mutation_sep."""
    csv = tmp_path / 'commas.csv'
    csv.write_text('variant;fitness\nWT;0.0\nL215F,R219S;-0.85\n')
    run_main(argv=['reformat_csv', '--input', str(csv),
                   '--sep', ';', '--mutation_sep', ','])
    out = (tmp_path / 'commas_new.csv').read_text().splitlines()
    assert out[1] == 'WT;0.0'
    assert out[2].split(';')[0] == 'L215F/R219S'
