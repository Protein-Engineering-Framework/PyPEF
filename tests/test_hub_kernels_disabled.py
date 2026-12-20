# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
pypef.plm disables transformers' Hub kernels by default: with them enabled, PLM
training (model.train() re-kernelizes) downloads kernels-community/rotary and fails
with "could not verify publisher trust status" whenever the Hub request fails.

Each case runs in a fresh interpreter, because the default is applied at import time
and the test process may already have imported pypef.plm.

transformers' `_kernels_enabled` is private and changed form: up to 5.20 (the last
release for Python 3.10) it is a bool computed when hub_kernels is imported, later a
function reading the variable at call time. Both are handled below. (5.20 defaults to
use_kernels=False in from_pretrained anyway, so it never fetched the rotary kernel.)
Up to 5.20 `kernels` is also only an optional extra; without it, `_kernels_enabled`
is False whatever USE_HUB_KERNELS says, so opting in can only enable kernels where
the package is installed.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip('transformers.integrations.hub_kernels')

_CHECK = (
    'import pypef.plm, os; '
    'from transformers.integrations import hub_kernels; '
    'from transformers.utils import is_kernels_available; '
    'enabled = hub_kernels._kernels_enabled; '
    'enabled = enabled() if callable(enabled) else enabled; '
    'print(os.environ["USE_HUB_KERNELS"], enabled, is_kernels_available())'
)


def _run(env_value):
    env = dict(os.environ)
    env.pop('USE_HUB_KERNELS', None)
    if env_value is not None:
        env['USE_HUB_KERNELS'] = env_value
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [repo_root, env.get('PYTHONPATH')]))
    out = subprocess.run([sys.executable, '-c', _CHECK], env=env, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    value, enabled, available = out.stdout.strip().splitlines()[-1].split()
    return value, enabled == 'True', available == 'True'


def test_hub_kernels_disabled_by_default():
    value, enabled, _ = _run(None)
    assert (value, enabled) == ('NO', False)


def test_explicit_user_setting_wins():
    value, enabled, available = _run('YES')
    assert value == 'YES'
    assert enabled is available
