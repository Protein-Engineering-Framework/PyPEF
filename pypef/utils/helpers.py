# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
logger = logging.getLogger('pypef.utils.helpers')

import functools
import os
import shutil
import subprocess
import torch
import pynvml
from pynvml import NVMLError
from tqdm import tqdm as _tqdm

from pypef.settings import USE_RAY


class ConditionalDecorator(object):
    def __init__(self, decorator, condition):
        self.decorator = decorator
        self.condition = condition

    def __call__(self, func):
        if not self.condition:
            # Return the function unchanged, not decorated
            return func
        return self.decorator(func)


if USE_RAY:
    import ray
    ray_conditional_decorator = ConditionalDecorator(ray.remote, USE_RAY)
else:
    ray_conditional_decorator = ConditionalDecorator(None, False)


_warned_about_unused_gpu = False


def warn_if_gpu_is_not_usable():
    """
    Warns once if an NVIDIA GPU is present but torch cannot use it, which otherwise
    only shows up as PLM/DCA computations silently running (much slower) on the CPU.
    The most common cause is a CPU-only torch wheel: on Windows, PyPI's default torch
    wheel ships without CUDA, so torch has to be installed from the PyTorch index.
    """
    global _warned_about_unused_gpu
    if _warned_about_unused_gpu:
        return
    _warned_about_unused_gpu = True
    try:
        gpu_name, driver_version = get_nvidia_gpu_info_pynvml()
    except Exception:  # no NVML/driver at all, or no GPU: running on CPU is expected
        return
    if gpu_name == "NVMLError":
        return
    if torch.version.cuda is None:
        logger.warning(
            f"Found an NVIDIA GPU ({gpu_name}, driver {driver_version}), but the "
            f"installed torch ({torch.__version__}) is a CPU-only build without CUDA "
            f"support, so all computations run on the CPU. For GPU support, reinstall "
            f"torch from the PyTorch index, e.g.: pip install torch --index-url "
            f"https://download.pytorch.org/whl/cu132 --force-reinstall"
        )
    else:
        logger.warning(
            f"Found an NVIDIA GPU ({gpu_name}, driver {driver_version}) and a torch "
            f"build for CUDA {torch.version.cuda} ({torch.__version__}), but "
            f"torch.cuda.is_available() is False, so all computations run on the CPU. "
            f"The driver is likely too old for this CUDA version; see "
            f"https://pytorch.org/get-started/locally/ for a matching torch build."
        )


@functools.lru_cache(maxsize=1)
def cuda_runs_kernels() -> bool:
    """
    Returns False (and warns) if the installed torch build has no kernels for the GPU,
    e.g. a Pascal GPU with a cu132 build. torch.cuda.is_available() is True there, but
    every computation fails with "no kernel image is available for execution on the
    device". Other errors are raised, as they do not mean that the GPU is unsupported.
    Only call this if torch.cuda.is_available(). Checked once per process.
    """
    try:
        (torch.zeros(1, device='cuda') + 1).item()  # forces a real kernel launch
    except torch.cuda.OutOfMemoryError:
        return True  # a fully occupied GPU is still a supported one
    except RuntimeError as e:
        # 209: cudaErrorNoKernelImageForDevice (older torch versions only give the text)
        unsupported_gpu = getattr(e, 'error_code', None) == 209 or 'no kernel image' in str(e)
        if not unsupported_gpu:
            raise
        logger.warning(
            f"The installed torch ({torch.__version__}) does not support this GPU "
            f"({torch.cuda.get_device_name(0)}), so all computations run on the CPU. "
            f"Older GPUs need a torch build for an older CUDA version, e.g.: pip install "
            f"torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall"
        )
        return False
    return True


def get_device():
    if torch.cuda.is_available():
        return "cuda" if cuda_runs_kernels() else "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    warn_if_gpu_is_not_usable()
    return "cpu"


def get_vram(verbose: bool = True):
    if not torch.cuda.is_available():
        msg = "No CUDA/GPU device available for VRAM checking"
        if verbose:
            print(msg + ".")
        return msg, msg
    free = torch.cuda.mem_get_info()[0] / 1024 ** 3
    total = torch.cuda.mem_get_info()[1] / 1024 ** 3
    total_cubes = 24
    free_cubes = int(total_cubes * free / total)
    total_str = f"Total VRAM: {total:.2f}GB"
    usage_str = f'VRAM: {total - free:.2f}/{total:.2f}GB  VRAM:[' + (
            total_cubes - free_cubes) * '▮' + free_cubes * '▯' + ']'
    if verbose:
        print(usage_str)
    return total_str, usage_str


def get_torch_version():
    return torch.__version__


def tqdm(*args, **kwargs):
    if os.environ.get("TQDM_DISABLE") == "1":
        kwargs["disable"] = True
    return _tqdm(*args, **kwargs)


def get_gpu_info_nvidia_smi():
    if shutil.which("nvidia-smi"):
        output = subprocess.check_output("nvidia-smi").decode("utf-8").split("\n")
        output = "GPU: " + output[8].split('|')[1][6:-6].strip()
    else:
        output = "No nvidia-smi (and hence GPU) found."
    return output


def get_nvidia_gpu_info_pynvml():
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            driver_version = pynvml.nvmlSystemGetDriverVersion()
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu = {
                "index": i,
                "name": name.decode() if isinstance(name, bytes) else name,
                "driver_version": driver_version.decode() if isinstance(driver_version, bytes) else driver_version,
                "memory_total_MB": mem_info.total // 1024**2,
                "memory_used_MB": mem_info.used // 1024**2,
                "memory_free_MB": mem_info.free // 1024**2,
                "temperature_C": temp,
                "gpu_utilization_percent": util.gpu,
                "memory_utilization_percent": util.memory
            }
            gpus.append(gpu)
        pynvml.nvmlShutdown()
        if not gpus:  # Will dict be partially filled with None/empty strings?
            print("No GPU information found.")
        gpu_0_name = gpus[0]["name"]
        gpu_0_driver = gpus[0]["driver_version"]
        return gpu_0_name, gpu_0_driver
    except NVMLError as e:
        return "NVMLError", e

