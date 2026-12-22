# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
torch.jit.script compatibility shim for torch >= 2.16.

torch 2.16 removed torch.jit.script (2.15 only deprecated it), but third-party
code that PyPEF imports still decorates functions with it at import time:

- linear_operator (<= 0.6.1, imported by gpytorch), in utils/linear_cg.py,
- torch_geometric (imported by the vendored ProSST structure encoder), in
  nn/pool/select/base.py,
- ProSST's remote modeling code on the Hugging Face Hub (modeling_prosst.py,
  loaded with trust_remote_code=True).

Each of these then raises `AttributeError: module 'torch.jit' has no attribute
'script'`. TorchScript is only an optimization for the decorated functions: they
are plain tensor math and are semantically identical when run eagerly. So instead
of pinning torch below 2.16, the decorator is restored as a no-op when torch no
longer provides it.

The shim has to be in place before any of these modules is imported, so it is
installed by the package __init__ of both PyPEF subpackages that reach them,
pypef.gaussian_process (gpytorch) and pypef.plm (torch_geometric, ProSST). Code
outside PyPEF that imports them itself has to call ensure_torch_jit_script()
first, as tests/conftest.py and the Dockerfile's model preload do. Remove the shim
once none of them uses torch.jit.script any more.
"""

import logging

import torch

logger = logging.getLogger('pypef.utils.torch_compat')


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
        return False                  # torch < 2.16, or shim already installed
    torch.jit.script = _no_op_script  # torch >= 2.16: mutating the torch.jit module object
    logger.debug(
        f"torch {torch.__version__} provides no torch.jit.script; added a no-op "
        f"fallback so that gpytorch/linear_operator, torch_geometric and ProSST's "
        f"remote code can be imported (their TorchScript-decorated functions then "
        f"run eagerly)."
    )
    return True
