# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Compatibility shim applied before gpytorch/linear_operator are imported.

All gpytorch imports of PyPEF live in this subpackage, and a package's __init__
runs before any of its submodules, so this is the single place where the shim
has to be installed. It only covers PyPEF's own import paths, though: code that
imports gpytorch or linear_operator itself has to import this package first,
which is what tests/conftest.py does for the test suite.

torch 2.16 removed torch.jit.script (2.15 only deprecated it), while
linear_operator (<= 0.6.1, imported by gpytorch) still decorates two helper
functions of its linear conjugate gradients implementation with it at import
time, raising `AttributeError: module 'torch.jit' has no attribute 'script'`.
TorchScript is an optimization there: the decorated functions are plain tensor
math and are semantically identical when run eagerly. So instead of pinning
torch below 2.16, the decorator is restored as a no-op when torch no longer
provides it. Remove this once linear_operator stops using torch.jit.script.
"""
import logging

import torch

logger = logging.getLogger('pypef.gaussian_process')


def _no_op_script(obj=None, *args, **kwargs):
    """Mimics torch.jit.script, used bare (@script) or called (@script(...))."""
    if obj is None or not callable(obj):
        return lambda func: func
    return obj


def ensure_torch_jit_script() -> bool:
    """
    Restores torch.jit.script as a no-op decorator if this torch no longer has it.
    Returns True if the shim was installed.
    """
    if hasattr(torch.jit, 'script'):
        return False                  # torch < 2.16: touch nothing at all
    torch.jit.script = _no_op_script  # torch >= 2.16: mutating the torch.jit module object
    logger.debug(
        f"torch {torch.__version__} provides no torch.jit.script; added a no-op "
        f"fallback so that gpytorch/linear_operator can be imported (their "
        f"TorchScript-compiled helpers then run eagerly)."
    )
    return True


ensure_torch_jit_script()
