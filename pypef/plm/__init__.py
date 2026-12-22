# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Compatibility shims applied before transformers loads or runs a model.

Hub kernels: transformers >= 5 depends on the `kernels` package and, when it is
installed, defaults to use_kernels=True in from_pretrained. model.train() then
re-kernelizes for training and swaps layers such as ESM's rotary embedding for
compiled kernels downloaded from the Hugging Face Hub (kernels-community/rotary).
Each of these loads asks the Hub whether the publisher is trusted; when that request
fails (rate limit without HF_TOKEN, no network), `kernels` raises a ValueError and PLM
training aborts. The swapped kernels also make training numerics depend on Hub access.
PyPEF therefore defaults USE_HUB_KERNELS to NO; setting USE_HUB_KERNELS=YES in the
environment opts back in.

CUDA capture query: transformers >= 5 asks torch on every mask build whether a CUDA graph capture is
underway (masking_utils.sdpa_mask -> is_tracing -> is_cuda_stream_capturing).
torch.cuda.is_current_stream_capturing calls into the CUDA runtime without checking
torch.cuda.is_available() first. With a CUDA-built wheel (what requirements.txt
installs) on a machine with no usable NVIDIA driver, that call raises on Linux - which
transformers catches - but faults with an access violation on Windows, killing the
process. Since no capture can be underway when CUDA is unavailable, answering False
without entering the C call is correct as well as safe.

torch.jit.script: torch >= 2.16 no longer has it, while torch_geometric (imported by
the vendored ProSST structure encoder) and ProSST's remote modeling code still use it
at import time; see pypef/utils/torch_compat.py.
"""

import os

import torch

import logging
logger = logging.getLogger('pypef.plm')

from pypef.utils.torch_compat import ensure_torch_jit_script  # noqa: E402

ensure_torch_jit_script()

# Read by transformers at call time (integrations/hub_kernels._kernels_enabled), so
# setting it here, before any model is loaded, suffices. An explicit user value wins.
os.environ.setdefault('USE_HUB_KERNELS', 'NO')


def _no_capture_possible() -> bool:
    """Stand-in for torch.cuda.is_current_stream_capturing when CUDA is unavailable:
    without CUDA no graph capture can be underway."""
    return False


def ensure_safe_cuda_capture_query() -> bool:
    """Returns True if the guard was installed."""
    if torch.cuda.is_available():
        return False
    patched = False
    # Patch the public alias and the defining module, so callers that reach the
    # function as torch.cuda.graphs.is_current_stream_capturing are covered too.
    for module in (torch.cuda, getattr(torch.cuda, 'graphs', None)):
        if module is not None and hasattr(module, 'is_current_stream_capturing'):
            module.is_current_stream_capturing = _no_capture_possible
            patched = True
    if patched:
        logger.debug('No CUDA device available: torch.cuda.is_current_stream_capturing '
                     'replaced by a constant False to avoid a crash inside transformers.')
    return patched


ensure_safe_cuda_capture_query()
