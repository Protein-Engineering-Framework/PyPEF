# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later
"""
torch.jit.script compatibility shim (pypef/utils/torch_compat.py).

torch >= 2.16 has no torch.jit.script, which linear_operator, torch_geometric and
ProSST's remote code still use at import time. The import checks run in a fresh
interpreter for two reasons: tests/conftest.py installs the shim for the whole
suite, which would hide a missing one, and deleting torch.jit.script there
reproduces torch 2.16 on whichever torch version is installed.
"""
import os
import subprocess
import sys

import pytest
import torch

from pypef.utils.torch_compat import _no_op_script, ensure_torch_jit_script

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_without_jit_script(code: str) -> subprocess.CompletedProcess:
    """Runs code in a fresh interpreter whose torch lacks torch.jit.script."""
    prelude = (
        "import torch\n"
        "if hasattr(torch.jit, 'script'):\n"
        "    del torch.jit.script\n"
    )
    env = dict(os.environ)
    env['PYTHONPATH'] = REPO_ROOT + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run(
        [sys.executable, '-c', prelude + code],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=600,
    )


def test_no_op_script_bare_and_called():
    def f(x):
        return x + 1
    assert _no_op_script(f) is f                  # @torch.jit.script
    assert _no_op_script()(f) is f                # @torch.jit.script()
    assert _no_op_script(optimize=True)(f) is f   # @torch.jit.script(...)


def test_ensure_leaves_existing_script_alone():
    # The suite runs with the shim or a real torch.jit.script in place
    # (tests/conftest.py), so a second call must change nothing.
    before = torch.jit.script
    assert ensure_torch_jit_script() is False
    assert torch.jit.script is before


@pytest.mark.parametrize('module', ['pypef.plm', 'pypef.gaussian_process'])
def test_subpackage_init_installs_shim(module):
    result = _run_without_jit_script(
        f"import {module}\n"
        "from pypef.utils.torch_compat import _no_op_script\n"
        "assert torch.jit.script is _no_op_script, torch.jit.script\n"
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('module', [
    'pypef.plm.prosst_lora_tune',   # torch_geometric via the ProSST structure encoder
    'pypef.plm.inference',
    'pypef.gaussian_process.gauss_opt',   # gpytorch / linear_operator
])
def test_direct_submodule_import_without_jit_script(module):
    # Importing these directly, not through pypef.main, failed on torch 2.16 with
    # "AttributeError: module 'torch.jit' has no attribute 'script'".
    result = _run_without_jit_script(f"import {module}\n")
    assert result.returncode == 0, result.stderr
