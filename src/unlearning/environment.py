"""Hardware and software provenance, recorded with every run.

Wall-clock numbers are only comparable within one device, so the device identity is stored
alongside every timing rather than assumed.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def environment_record() -> dict:
    record = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    try:
        import torchvision

        record["torchvision"] = torchvision.__version__
    except ImportError:
        record["torchvision"] = None

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        record["gpu_name"] = properties.name
        record["gpu_memory_gb"] = round(properties.total_memory / 1024**3, 2)
        record["gpu_capability"] = f"{properties.major}.{properties.minor}"
        try:
            record["driver_version"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            record["driver_version"] = None
    else:
        record["gpu_name"] = None

    return record


def gpu_memory_snapshot() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
    }


def reset_gpu_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
