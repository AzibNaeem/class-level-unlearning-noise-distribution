"""Test whether the repair budget, not the impair rate, limits recovery of retain accuracy.

At the calibrated impair rate the forget class is removed but retain accuracy falls by 26
points on CIFAR-10 and does not recover. The reference paper repairs for one epoch over a
1000-sample retain subset, which at batch 250 is four gradient steps. This sweeps the two
repair parameters with the impair rate held fixed, to establish whether the shortfall is a
property of the method or of the repair budget it was published with.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from unlearning.config import RESULTS_DIR, unlearning_config  # noqa: E402
from unlearning.environment import environment_record, select_device  # noqa: E402
from unlearning.methods import METHOD_REGISTRY  # noqa: E402
from unlearning.metrics import accuracy_battery  # noqa: E402
from unlearning.models import build_model  # noqa: E402
from unlearning.noise import NoiseSpec  # noqa: E402
from unlearning.runner import Runner  # noqa: E402
from unlearning.seeding import noise_generator, set_global_seed  # noqa: E402

OUTPUT_PATH = RESULTS_DIR / "repair_diagnostic.json"

CONFIGURATIONS = [
    ("cifar10", "resnet18", [[0], [6], [9]]),
    ("cifar10", "allcnn", [[0], [6], [9]]),
]

REPAIR_EPOCHS_GRID = [1, 2, 5, 10]
RETAIN_SUBSET_GRID = [1000, 5000]


def evaluate(runner: Runner, architecture: str, config, forget_sets, device) -> dict[str, float]:
    base, _ = runner.get_model(architecture, "converged", 0)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    totals = {"test_forget_accuracy": 0.0, "test_retain_accuracy": 0.0}
    for forget in forget_sets:
        model = build_model(architecture, runner.spec.num_classes, runner.spec.channels).to(device)
        model.load_state_dict(base_state)
        retain_sub = runner.data.retain_subset(
            forget, 0, config.retain_subset_size, config.retain_per_class)
        set_global_seed(0)
        batch_gen = torch.Generator(device=device)
        batch_gen.manual_seed(0)
        METHOD_REGISTRY["dnf"](model, runner.data, retain_sub, forget,
                               NoiseSpec("gaussian", 1.0), config,
                               noise_generator(0, device), batch_gen, device)
        result = accuracy_battery(model, runner.data, forget)
        for key in totals:
            totals[key] += result[key] / len(forget_sets)
        del model
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="")
    args = parser.parse_args()

    device = select_device()
    if device.type != "cuda":
        print("ERROR: CUDA required.")
        sys.exit(1)

    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None
    configurations = [c for c in CONFIGURATIONS if wanted is None or c[0] in wanted]

    table: dict[str, dict] = {}
    for dataset, architecture, forget_sets in configurations:
        key = f"{dataset}/{architecture}"
        runner = Runner(dataset, device, verbose=True)
        _, meta = runner.get_model(architecture, "converged", 0)
        original = meta["test_accuracy"]
        calibrated = unlearning_config(dataset, architecture)

        print(f"\n{'=' * 78}\n{key}  impair_lr {calibrated.impair_lr} held fixed, "
              f"base test {original:.2f}%\n{'=' * 78}")
        print(f"{'retain n':>10}{'repair ep':>11}{'steps':>8}{'test Acc_f':>12}"
              f"{'test Acc_r':>12}{'recovered':>11}")

        rows = []
        for subset_size in RETAIN_SUBSET_GRID:
            for epochs in REPAIR_EPOCHS_GRID:
                config = dataclasses.replace(
                    calibrated, repair_epochs=epochs, retain_subset_size=subset_size)
                result = evaluate(runner, architecture, config, forget_sets, device)
                steps = epochs * max(1, subset_size // config.batch_size)
                recovered = result["test_retain_accuracy"] - original
                rows.append({"retain_subset_size": subset_size, "repair_epochs": epochs,
                             "repair_steps": steps, "retain_gap": round(recovered, 2),
                             **{k: round(v, 2) for k, v in result.items()}})
                print(f"{subset_size:>10}{epochs:>11}{steps:>8}"
                      f"{result['test_forget_accuracy']:>12.2f}"
                      f"{result['test_retain_accuracy']:>12.2f}{recovered:>11.2f}")

        table[key] = {
            "impair_lr": calibrated.impair_lr,
            "paper_repair_epochs": unlearning_config(dataset, architecture, calibrated=False).repair_epochs,
            "paper_retain_subset_size": unlearning_config(dataset, architecture, calibrated=False).retain_subset_size,
            "original_test_accuracy": round(original, 2),
            "forget_sets_used": forget_sets,
            "sweep": rows,
            "environment": environment_record(),
        }
        OUTPUT_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")
        del runner
        torch.cuda.empty_cache()

    print(f"\nWrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
