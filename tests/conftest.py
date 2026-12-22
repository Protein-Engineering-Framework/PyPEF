# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Collection-time setup shared by the whole test suite.

pytest imports conftest.py before any test module, so importing
pypef.gaussian_process here installs the torch.jit.script compatibility shim
(see pypef/utils/torch_compat.py) before a test module can import gpytorch or
linear_operator directly. tests/test_torch_jit_script_shim.py checks PyPEF's own
import paths in fresh interpreters, which this conftest does not reach. Without it, such a module fails at
collection on torch >= 2.16 with
"AttributeError: module 'torch.jit' has no attribute 'script'".
"""
import pypef.gaussian_process  # noqa: F401  (imported for its side effect)
