"""Configuration objects and filesystem layout for the noise-distribution unlearning study."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
TABLES_DIR = EXPERIMENTS_DIR / "tables"
CHECKPOINTS_DIR = EXPERIMENTS_DIR / "checkpoints"
CONFIGS_DIR = EXPERIMENTS_DIR / "configs"

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR, CHECKPOINTS_DIR, CONFIGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

NOISE_FAMILIES = [
    "gaussian",
    "uniform",
    "rademacher",
    "laplacian",
    "student_t",
    "sparse_impulse",
    "structured_lowfreq",
]

SIGMA_GRID = [0.25, 0.5, 1.0, 2.0]
DEFAULT_SIGMA = 1.0
SPARSE_IMPULSE_P = 0.05
SPARSE_IMPULSE_P_GRID = [0.01, 0.05, 0.1]
STUDENT_T_DF = 5
CLIP_SIGMAS = 4.0

UNLEARNING_METHODS = ["usifr", "dnf"]
REFERENCE_METHODS = ["finetune", "neggrad", "unsir"]

RELEARN_EPOCH_CAP = 110
RELEARN_SAMPLE_SIZE = 500
DIVERGENCE_RETAIN_FRACTION = 0.5


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    channels: int
    image_size: int
    val_size: int
    horizontal_flip: bool


DATASETS = {
    "cifar10": DatasetSpec("cifar10", 10, 3, 32, 5000, True),
    "cifar100": DatasetSpec("cifar100", 100, 3, 32, 5000, True),
    "fashion_mnist": DatasetSpec("fashion_mnist", 10, 1, 28, 5000, False),
}


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for S1 (original) and S2 (gold-standard) training. Identical by construction."""

    epochs: int
    learning_rate: float
    batch_size: int = 128
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 5e-4
    warmup_epochs: int = 5
    amp: bool = True
    grad_clip: float | None = None


TRAINING_CONFIGS = {
    ("cifar10", "converged"): TrainingConfig(epochs=150, learning_rate=0.1),
    ("cifar100", "converged"): TrainingConfig(epochs=150, learning_rate=0.1),
    ("fashion_mnist", "converged"): TrainingConfig(epochs=60, learning_rate=0.05, warmup_epochs=0),
    ("cifar10", "paper_matched"): TrainingConfig(epochs=40, learning_rate=0.1),
    ("cifar100", "paper_matched"): TrainingConfig(epochs=40, learning_rate=0.1),
    ("fashion_mnist", "paper_matched"): TrainingConfig(epochs=40, learning_rate=0.05, warmup_epochs=0),
}


@dataclass(frozen=True)
class UnlearningConfig:
    """Hyperparameters taken from Rizwan et al. and held fixed across every noise family."""

    impair_lr: float
    repair_lr: float
    batch_size: int
    retain_subset_size: int | None
    retain_per_class: int | None
    noise_batches: int
    repair_epochs: int
    impair_epochs: int = 1
    noise_alpha: float = 0.1
    noise_steps: int = 100
    noise_lr: float = 0.1
    grad_clip: float = 1.0


UNLEARNING_CONFIGS = {
    ("cifar10", "resnet18"): UnlearningConfig(0.02, 0.01, 250, 1000, None, 1, 1),
    ("cifar10", "allcnn"): UnlearningConfig(0.009, 0.001, 250, 1000, None, 1, 1),
    ("cifar100", "resnet18"): UnlearningConfig(0.00065, 0.0001, 250, None, 100, 5, 2),
    ("cifar100", "mobilenetv2"): UnlearningConfig(0.0007, 0.0001, 250, None, 100, 5, 2),
    ("fashion_mnist", "resnet18"): UnlearningConfig(0.02, 0.01, 250, 1000, None, 1, 1),
}

# The reference paper's impair learning rates do not produce any forgetting on properly
# trained base models: at the published rate the impair step leaves forget accuracy
# unchanged. The rate is therefore calibrated once per dataset/architecture against the
# paper's own target of near-zero forget accuracy, written to this file by
# scripts/calibrate_impair.py, and then held fixed across every noise family and magnitude
# so that the distribution remains the only variable. Experiment E1 deliberately keeps the
# published rates, and reports the failure to reproduce as a result.
IMPAIR_CALIBRATION_PATH = RESULTS_DIR / "impair_calibration.json"
CALIBRATION_TARGET_FORGET_ACCURACY = 1.0

# The impair rate alone is not sufficient. The reference paper repairs for one epoch over a
# 1000-sample retain subset, which at batch 250 is four gradient steps, and that budget is
# what holds retain accuracy 26 points below the original model: measured on CIFAR-10,
# forget accuracy stays at 0.00 for every repair budget while retain accuracy rises from
# 68.79% at four steps to 88.63% at forty. On AllCNN the retain subset size governs
# forgetting itself, dropping forget accuracy from 60.20% to 5.00%. The impair rate and the
# repair budget are therefore calibrated jointly by scripts/calibrate_operating_point.py,
# and the resulting operating point takes precedence over the impair-only table.
OPERATING_POINT_PATH = RESULTS_DIR / "operating_point.json"
CALIBRATION_RETAIN_TOLERANCE = 5.0


def _calibration_entry(path: Path, dataset: str, architecture: str) -> dict | None:
    if not path.exists():
        return None
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = table.get(f"{dataset}/{architecture}")
    return entry if entry and "impair_lr" in entry else None


def unlearning_config(dataset: str, architecture: str, calibrated: bool = True) -> UnlearningConfig:
    """Hyperparameters for one configuration, optionally at the calibrated operating point."""
    config = UNLEARNING_CONFIGS[(dataset, architecture)]
    if not calibrated:
        return config

    entry = _calibration_entry(OPERATING_POINT_PATH, dataset, architecture)
    if entry is not None:
        return dataclasses.replace(
            config,
            impair_lr=float(entry["impair_lr"]),
            repair_epochs=int(entry["repair_epochs"]),
            retain_subset_size=entry["retain_subset_size"],
            retain_per_class=entry["retain_per_class"],
        )

    entry = _calibration_entry(IMPAIR_CALIBRATION_PATH, dataset, architecture)
    if entry is not None:
        return dataclasses.replace(config, impair_lr=float(entry["impair_lr"]))
    return config


@dataclass
class RunRecord:
    """One experiment run: full configuration plus every metric it produced."""

    experiment: str
    dataset: str
    architecture: str
    method: str
    noise_family: str | None
    sigma: float | None
    forget_classes: list[int]
    seed: int
    subset_index: int
    base_variant: str
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    diverged: bool = False
    error: str | None = None

    @property
    def run_id(self) -> str:
        joined = "-".join(str(c) for c in self.forget_classes)
        # CIFAR-100 forgets up to 60 classes at once; the literal list would overrun the
        # Windows filename limit, so long sets are identified by a digest instead.
        classes = joined if len(joined) <= 40 else hashlib.sha1(joined.encode()).hexdigest()[:12]
        parts = [
            self.experiment,
            self.dataset,
            self.architecture,
            self.base_variant,
            self.method,
            self.noise_family or "none",
            f"sig{self.sigma}" if self.sigma is not None else "nosig",
            f"nf{len(self.forget_classes)}",
            f"cls{classes}",
            f"s{self.seed}",
            f"sub{self.subset_index}",
        ]
        return "__".join(parts)

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or RESULTS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path
