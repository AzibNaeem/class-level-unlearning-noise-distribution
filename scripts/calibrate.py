"""Measured calibration pass.

Establishes three things before any long run is launched:

1. that the noise samplers actually meet their variance and kurtosis targets,
2. measured per-epoch training cost for every dataset/architecture pair, and
3. measured cost of a single unlearning run for each method,

and projects the full experiment grid from those measurements. Nothing here is estimated:
every number printed is timed on this machine, and the projection is arithmetic over
measured per-epoch and per-run costs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlearning.config import (  # noqa: E402
    DATASETS,
    NOISE_FAMILIES,
    RESULTS_DIR,
    SIGMA_GRID,
    TRAINING_CONFIGS,
    unlearning_config,
    TrainingConfig,
)
from unlearning.data import DataModule  # noqa: E402
from unlearning.environment import environment_record, select_device  # noqa: E402
from unlearning.methods import METHOD_REGISTRY  # noqa: E402
from unlearning.models import build_model, count_parameters  # noqa: E402
from unlearning.noise import EXCESS_KURTOSIS, NoiseSpec, sample_noise, tensor_statistics  # noqa: E402
from unlearning.seeding import noise_generator, set_global_seed  # noqa: E402
from unlearning.train import train_model  # noqa: E402

CONFIGURATIONS = [
    ("cifar10", "resnet18"),
    ("cifar10", "allcnn"),
    ("cifar100", "resnet18"),
    ("cifar100", "mobilenetv2"),
    ("fashion_mnist", "resnet18"),
]

CALIBRATION_EPOCHS = 3


def verify_noise_samplers(device: torch.device) -> list[dict]:
    print("\n=== Noise sampler verification (target sigma = 1.0) ===")
    print(f"{'family':<22}{'realised std':>14}{'mean':>10}{'exc. kurtosis':>16}{'expected':>11}")
    rows = []
    generator = noise_generator(0, device)
    for family in NOISE_FAMILIES:
        spec = NoiseSpec(family, 1.0)
        tensor = sample_noise(spec, (256, 3, 32, 32), generator, device)
        stats = tensor_statistics(tensor)
        expected = EXCESS_KURTOSIS.get(family)
        if family == "sparse_impulse":
            expected = 1.0 / spec.sparse_p - 3.0
        print(f"{spec.label:<22}{stats['std']:>14.4f}{stats['mean']:>10.4f}"
              f"{stats['excess_kurtosis']:>16.3f}{expected if expected is not None else float('nan'):>11.2f}")
        rows.append({"family": spec.label, "expected_excess_kurtosis": expected, **stats})
    return rows


def measure_training(device: torch.device) -> list[dict]:
    print("\n=== Measured training cost ===")
    print(f"{'dataset / architecture':<34}{'params':>12}{'s/epoch':>10}{'150ep (min)':>13}{'60ep (min)':>12}")
    rows = []
    for dataset, architecture in CONFIGURATIONS:
        data = DataModule(dataset, device)
        spec = DATASETS[dataset]
        set_global_seed(0)
        model = build_model(architecture, spec.num_classes, spec.channels).to(device)
        parameters = count_parameters(model)

        warm = TrainingConfig(epochs=1, learning_rate=0.1, warmup_epochs=0)
        train_model(model, data, data.train, warm, 0, device, track_best=False)

        config = TrainingConfig(epochs=CALIBRATION_EPOCHS, learning_rate=0.1, warmup_epochs=0)
        started = time.perf_counter()
        train_model(model, data, data.train, config, 0, device, track_best=False)
        seconds_per_epoch = (time.perf_counter() - started) / CALIBRATION_EPOCHS

        full_epochs = TRAINING_CONFIGS[(dataset, "converged")].epochs
        print(f"{dataset + ' / ' + architecture:<34}{parameters['total']:>12,}"
              f"{seconds_per_epoch:>10.2f}{seconds_per_epoch * 150 / 60:>13.1f}{seconds_per_epoch * 60 / 60:>12.1f}")
        rows.append({
            "dataset": dataset,
            "architecture": architecture,
            "parameters": parameters["total"],
            "seconds_per_epoch": seconds_per_epoch,
            "converged_epochs": full_epochs,
            "converged_minutes": seconds_per_epoch * full_epochs / 60,
        })
        del model, data
        torch.cuda.empty_cache() if device.type == "cuda" else None
    return rows


def measure_unlearning(device: torch.device) -> list[dict]:
    print("\n=== Measured unlearning cost (one run, CIFAR-10 / ResNet-18) ===")
    print(f"{'method':<12}{'noise (s)':>12}{'impair (s)':>12}{'repair (s)':>12}{'total (s)':>12}")
    data = DataModule("cifar10", device)
    spec = DATASETS["cifar10"]
    config = unlearning_config("cifar10", "resnet18")
    forget_classes = [0]

    set_global_seed(0)
    base = build_model("resnet18", spec.num_classes, spec.channels).to(device)
    train_model(base, data, data.train, TrainingConfig(epochs=1, learning_rate=0.1, warmup_epochs=0),
                0, device, track_best=False)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    retain_sub = data.retain_subset(forget_classes, 0, config.retain_subset_size, config.retain_per_class)

    rows = []
    for method in ("dnf", "usifr", "unsir"):
        model = build_model("resnet18", spec.num_classes, spec.channels).to(device)
        model.load_state_dict(base_state)
        generator = noise_generator(0, device)
        batch_gen = torch.Generator(device=device)
        batch_gen.manual_seed(0)
        started = time.perf_counter()
        outcome = METHOD_REGISTRY[method](
            model, data, retain_sub, forget_classes, NoiseSpec("gaussian", 1.0),
            config, generator, batch_gen, device,
        )
        total = time.perf_counter() - started
        timings = outcome.timings
        print(f"{method:<12}{timings.get('noise_seconds', 0):>12.3f}"
              f"{timings.get('impair_seconds', 0):>12.3f}{timings.get('repair_seconds', 0):>12.3f}{total:>12.3f}")
        rows.append({"method": method, "total_seconds": total, **timings})
        del model
    return rows


def project(training_rows: list[dict], unlearning_rows: list[dict]) -> dict:
    """Project the full grid from measured per-epoch and per-run costs."""
    per_epoch = {(r["dataset"], r["architecture"]): r["seconds_per_epoch"] for r in training_rows}
    unlearn_cost = {r["method"]: r["total_seconds"] for r in unlearning_rows}
    mean_unlearn = sum(unlearn_cost[m] for m in ("usifr", "dnf")) / 2

    trainings = [
        ("cifar10", "resnet18", "converged", 3), ("cifar10", "resnet18", "paper_matched", 1),
        ("cifar10", "allcnn", "converged", 3), ("cifar10", "allcnn", "paper_matched", 1),
        ("cifar100", "resnet18", "converged", 2), ("cifar100", "mobilenetv2", "converged", 2),
        ("fashion_mnist", "resnet18", "converged", 2),
        ("cifar10", "resnet18", "gold", 5), ("cifar10", "resnet18", "gold_multi", 6),
        ("cifar10", "allcnn", "gold_multi", 6), ("cifar100", "resnet18", "gold", 3),
        ("cifar100", "mobilenetv2", "gold", 3), ("fashion_mnist", "resnet18", "gold", 4),
    ]
    training_seconds = 0.0
    breakdown = []
    for dataset, architecture, variant, count in trainings:
        epochs = TRAINING_CONFIGS[(dataset, "paper_matched" if variant == "paper_matched" else "converged")].epochs
        seconds = per_epoch[(dataset, architecture)] * epochs * count
        training_seconds += seconds
        breakdown.append({
            "dataset": dataset, "architecture": architecture, "variant": variant,
            "models": count, "epochs_each": epochs, "hours": seconds / 3600,
        })

    unlearn_runs = {"E1": 200, "E2": 840, "E3": 90, "E4": 1260, "E5": 840, "E6": 112, "E9": 126}
    total_runs = sum(unlearn_runs.values())
    unlearn_seconds = total_runs * mean_unlearn

    return {
        "training_hours": training_seconds / 3600,
        "unlearning_hours": unlearn_seconds / 3600,
        "unlearning_runs": total_runs,
        "mean_unlearn_seconds": mean_unlearn,
        "total_hours": (training_seconds + unlearn_seconds) / 3600,
        "training_breakdown": breakdown,
        "unlearn_runs_by_experiment": unlearn_runs,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="", help="comma-separated subset to measure")
    parser.add_argument("--suffix", default="", help="suffix for the output filename")
    args = parser.parse_args()

    if args.datasets:
        wanted = {d.strip() for d in args.datasets.split(",")}
        CONFIGURATIONS[:] = [c for c in CONFIGURATIONS if c[0] in wanted]
        print(f"measuring only: {[f'{d}/{a}' for d, a in CONFIGURATIONS]}")

    device = select_device()
    env = environment_record()
    print("=== Environment ===")
    for key, value in env.items():
        print(f"  {key}: {value}")
    if device.type != "cuda":
        print("\nWARNING: CUDA is not available; calibration would not reflect the real budget.")
        sys.exit(1)

    noise_rows = verify_noise_samplers(device)
    training_rows = measure_training(device)
    unlearning_rows = measure_unlearning(device)
    try:
        projection = project(training_rows, unlearning_rows)
    except KeyError as missing:
        print(f"\n(partial run: no measurement for {missing}, skipping budget projection)")
        projection = {}

    if projection:
        print("\n=== Projected budget (from measured costs) ===")
        for entry in projection["training_breakdown"]:
            print(f"  {entry['dataset']:<14}{entry['architecture']:<13}{entry['variant']:<14}"
                  f"{entry['models']:>3} x {entry['epochs_each']:>3}ep = {entry['hours']:>6.2f} h")
        print(f"\n  model training          {projection['training_hours']:>7.2f} h")
        print(f"  {projection['unlearning_runs']:,} unlearning runs  "
              f"{projection['unlearning_hours']:>7.2f} h  "
              f"(mean {projection['mean_unlearn_seconds']:.2f} s/run)")
        print(f"  TOTAL                   {projection['total_hours']:>7.2f} h")
        print("\n  Not included: E7 relearn time and E6 probes, measured separately.")

    payload = {
        "environment": env,
        "noise_verification": noise_rows,
        "training_measurements": training_rows,
        "unlearning_measurements": unlearning_rows,
        "projection": projection,
    }
    path = RESULTS_DIR / f"calibration{args.suffix}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
