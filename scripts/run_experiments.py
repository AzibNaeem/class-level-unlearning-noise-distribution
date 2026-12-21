"""Command-line driver for the approved experiment grid.

Experiments are independent and idempotent: a run whose JSON record already exists is
skipped, so an interrupted sweep resumes where it stopped rather than restarting. Models
are trained once, cached on disk, and shared across every noise family and method.

    python scripts/run_experiments.py --stage e2
    python scripts/run_experiments.py --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlearning.config import DEFAULT_SIGMA, RESULTS_DIR  # noqa: E402
from unlearning.environment import environment_record, select_device  # noqa: E402
from unlearning.experiments import (  # noqa: E402
    experiment_1_reproduction,
    experiment_2_core_sweep,
    experiment_3_sparsity,
    experiment_4_multiclass,
    experiment_5_cross_dataset,
    experiment_6_residual_information,
    experiment_7_relearn_time,
    experiment_8_noise_diagnostics,
    experiment_9_alpha_sensitivity,
    experiment_10_qualitative,
)
from unlearning.runner import Runner  # noqa: E402

STAGES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10"]


def record_stage_timing(stage: str, runs: int, seconds: float) -> None:
    """Persist a stage's measured wall clock so the progress view stops estimating it."""
    path = RESULTS_DIR / "stage_timings.json"
    try:
        table = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        table = {}
    table[stage] = {"runs": runs, "hours": round(seconds / 3600.0, 3)}
    path.write_text(json.dumps(table, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", help=f"one of {STAGES + ['all']}")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA,
                        help="best magnitude, used by every stage after E2")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    device = select_device()
    if device.type != "cuda":
        print("ERROR: CUDA unavailable; refusing to launch the grid on CPU.")
        sys.exit(1)

    env = environment_record()
    print(f"device: {env['gpu_name']} ({env['gpu_memory_gb']} GB)  torch {env['torch']}  cuda {env['cuda_version']}")

    stages = STAGES if args.stage == "all" else [args.stage.lower()]
    verbose = not args.quiet
    started = time.perf_counter()

    cifar10 = Runner("cifar10", device, verbose=verbose)

    for stage in stages:
        stage_started = time.perf_counter()
        print(f"\n{'=' * 78}\n{stage.upper()}\n{'=' * 78}")

        if stage == "e1":
            n = experiment_1_reproduction(cifar10, ["resnet18", "allcnn"])
        elif stage == "e2":
            n = experiment_2_core_sweep(cifar10, "resnet18")
        elif stage == "e3":
            n = experiment_3_sparsity(cifar10, "resnet18", args.sigma)
        elif stage == "e4":
            n = experiment_4_multiclass(cifar10, ["resnet18", "allcnn"], args.sigma)
        elif stage == "e5":
            n = 0
            # Fashion-MNIST runs cost about five seconds each and CIFAR-100 runs cost
            # two minutes, so the cheap arm is executed first. It is also the arm whose
            # calibration succeeded, which makes it the one that actually carries the
            # dataset-generalisation claim; running it first means an interrupted E5
            # still leaves that claim answered rather than half-measured.
            fmnist = Runner("fashion_mnist", device, verbose=verbose)
            n += experiment_5_cross_dataset(fmnist, ["resnet18"], (1, 6), args.sigma)
            del fmnist
            cifar100 = Runner("cifar100", device, verbose=verbose)
            n += experiment_5_cross_dataset(cifar100, ["resnet18"], (20,), args.sigma)
            del cifar100
        elif stage == "e6":
            n = experiment_6_residual_information(cifar10, "resnet18", args.sigma)
        elif stage == "e7":
            n = experiment_7_relearn_time(cifar10, ["resnet18", "allcnn"], args.sigma)
        elif stage == "e8":
            n = len(experiment_8_noise_diagnostics(cifar10, "resnet18", args.sigma))
        elif stage == "e10":
            n = experiment_10_qualitative(cifar10, "resnet18", args.sigma)
        elif stage == "e9":
            n = experiment_9_alpha_sensitivity(cifar10, "resnet18", args.sigma)
        else:
            print(f"unknown stage: {stage}")
            continue

        elapsed = time.perf_counter() - stage_started
        record_stage_timing(stage.upper(), n, elapsed)
        print(f"\n{stage.upper()} complete: {n} runs in {elapsed / 60:.1f} min")

    print(f"\nTotal elapsed: {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
