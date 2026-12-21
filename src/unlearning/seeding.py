"""Reproducibility controls.

The noise generator is kept separate from the data-pipeline generator so that changing
the noise family does not shift the batch sequence, which would otherwise confound the
comparison between families.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def noise_generator(seed: int, device: torch.device) -> torch.Generator:
    """Generator used only for drawing the noise tensor."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed * 7919 + 104729)
    return generator


def data_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
