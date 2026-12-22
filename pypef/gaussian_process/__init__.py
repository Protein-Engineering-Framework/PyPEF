# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Installs the torch.jit.script compatibility shim (see pypef/utils/torch_compat.py)
before gpytorch/linear_operator are imported: all gpytorch imports of PyPEF live in
this subpackage, and a package's __init__ runs before any of its submodules.
"""

from pypef.utils.torch_compat import ensure_torch_jit_script

ensure_torch_jit_script()
