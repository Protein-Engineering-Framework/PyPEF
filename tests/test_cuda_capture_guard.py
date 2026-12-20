# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for the CUDA capture-query guard in pypef.plm (Windows access violation)."""

import torch

import pypef.plm as plm


def test_capture_query_returns_false_without_crash():
    # On a GPU-less Windows runner with a CUDA-built torch, this exact call killed
    # the process before the guard existed. With a GPU it is the real function and
    # must also return False outside a capture.
    assert torch.cuda.is_current_stream_capturing() is False


def test_guard_installs_when_cuda_unavailable(monkeypatch):
    def faulting():
        raise AssertionError('CUDA runtime must not be entered')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', faulting)
    monkeypatch.setattr(torch.cuda.graphs, 'is_current_stream_capturing', faulting)

    assert plm.ensure_safe_cuda_capture_query() is True
    assert torch.cuda.is_current_stream_capturing() is False
    assert torch.cuda.graphs.is_current_stream_capturing() is False


def test_guard_skipped_when_cuda_available(monkeypatch):
    def original():
        return False

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', original)

    assert plm.ensure_safe_cuda_capture_query() is False
    assert torch.cuda.is_current_stream_capturing is original
