"""
A CPU-only torch wheel (PyPI's default on Windows) makes every PLM/DCA computation
run on the CPU. get_device() warns about that once when an NVIDIA GPU is present.
The same holds for a CUDA build without kernels for the (older) GPU at hand.
"""
import logging

import pytest
import torch

from pypef.utils import helpers


@pytest.fixture
def no_cuda(monkeypatch):
    """A machine with an NVIDIA GPU whose torch reports no usable CUDA device."""
    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    monkeypatch.setattr(helpers, 'get_nvidia_gpu_info_pynvml',
                        lambda: ('NVIDIA GeForce RTX 5090', '580.196.07'))


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_cpu_only_torch_build_is_reported_once(no_cuda, monkeypatch, caplog):
    monkeypatch.setattr(torch.version, 'cuda', None)
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
        assert helpers.get_device() == 'cpu'  # warned once, not per call
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert 'CPU-only build' in msgs[0] and 'RTX 5090' in msgs[0]
    assert 'download.pytorch.org/whl/cu' in msgs[0]  # how to fix it


def test_cuda_build_without_a_usable_device_is_reported(no_cuda, monkeypatch, caplog):
    monkeypatch.setattr(torch.version, 'cuda', '13.2')
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert 'torch.cuda.is_available() is False' in msgs[0]
    assert 'CPU-only build' not in msgs[0]  # different cause, different advice


@pytest.mark.parametrize('gpu_info', [
    ('NVMLError', 'no driver'),                      # no NVIDIA driver
    pytest.param(None, id='nvml-raises'),            # pynvml missing or no GPU listed
])
def test_no_nvidia_gpu_warns_nothing(monkeypatch, caplog, gpu_info):
    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)

    def info():
        if gpu_info is None:
            raise IndexError('no GPU information found')
        return gpu_info

    monkeypatch.setattr(helpers, 'get_nvidia_gpu_info_pynvml', info)
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
    assert _warnings(caplog) == []


@pytest.fixture
def cuda_launch(monkeypatch):
    """
    A machine on which torch reports a CUDA device. Set 'error' in the returned dict to the
    error that launching a kernel raises there (None: it works); 'launches' counts the attempts.
    """
    real_zeros = torch.zeros
    state = {'error': None, 'launches': 0}

    def zeros(*args, device=None, **kwargs):
        state['launches'] += 1
        if state['error'] is not None:
            raise state['error']
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *_: 'NVIDIA GeForce GTX 1070')
    monkeypatch.setattr(torch, 'zeros', zeros)
    helpers.cuda_runs_kernels.cache_clear()
    yield state
    helpers.cuda_runs_kernels.cache_clear()  # don't leak the faked result


def _cuda_error(message, error_code=None):
    error = RuntimeError(message)
    if error_code is not None:  # only set by newer torch versions
        error.error_code = error_code
    return error


@pytest.mark.parametrize('error', [
    pytest.param(_cuda_error('CUDA error: no kernel image is available for execution '
                             'on the device'), id='text-only'),
    pytest.param(_cuda_error('CUDA error: reworded', error_code=209), id='code-only'),
])
def test_gpu_without_kernels_falls_back_to_cpu_and_warns_once(cuda_launch, caplog, error):
    cuda_launch['error'] = error
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
        assert helpers.get_device() == 'cpu'
    assert cuda_launch['launches'] == 1  # checked once, not per call
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert 'GTX 1070' in msgs[0] and 'whl/cu126' in msgs[0]


def test_occupied_gpu_is_still_used(cuda_launch, caplog):
    cuda_launch['error'] = torch.cuda.OutOfMemoryError('CUDA out of memory')
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cuda'
    assert _warnings(caplog) == []


def test_other_cuda_errors_are_not_hidden(cuda_launch):
    cuda_launch['error'] = _cuda_error('CUDA error: unknown error', error_code=999)
    with pytest.raises(RuntimeError, match='unknown error'):
        helpers.get_device()


def test_available_cuda_device_is_used_without_warning(cuda_launch, caplog):
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cuda'
    assert _warnings(caplog) == []
