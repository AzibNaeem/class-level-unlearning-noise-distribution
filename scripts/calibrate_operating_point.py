"""Calibrate the impair rate and the repair budget jointly for each dataset/architecture.

Calibrating the impair rate against the reference paper's repair budget understates what
the method can do: that budget is four gradient steps over a 1000-sample retain subset, and
it leaves retain accuracy far below the original model no matter how the impair rate is
set. The two parameters interact, so they are searched together.

The selected operating point is the one that reaches the paper's own target of near-zero
test forget accuracy at the highest test retain accuracy, with ties broken towards fewer
gradient steps. It is held fixed across every noise family and magnitude, so the sampling
distribution remains the only variable in the study. Calibration runs on the converged base
model at seed 0 and on forget classes that are NOT reused as evaluation subsets elsewhere,
so the operating point is not tuned on the data it is later judged on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from unlearning.config import (  # noqa: E402
    RESULTS_DIR,
    CALIBRATION_RETAIN_TOLERANCE,
    CALIBRATION_TARGET_FORGET_ACCURACY,
    OPERATING_POINT_PATH,
    unlearning_config,
)
from unlearning.environment import environment_record, select_device  # noqa: E402
from unlearning.methods import METHOD_REGISTRY  # noqa: E402
from unlearning.metrics import accuracy_battery  # noqa: E402
from unlearning.models import build_model  # noqa: E402
from unlearning.noise import NoiseSpec  # noqa: E402
from unlearning.runner import Runner  # noqa: E402
from unlearning.seeding import noise_generator, set_global_seed  # noqa: E402

# Repair sets are sized per class so the budget means the same thing on a 10-class and a
# 100-class problem. The forget classes are disjoint from every evaluation subset.
CONFIGURATIONS = [
    ("cifar10", "resnet18", [[0], [6], [9]], [100, 500]),
    ("cifar10", "allcnn", [[0], [6], [9]], [100, 500]),
    ("cifar100", "resnet18", [[7], [33], [91]], [20, 100]),
    ("cifar100", "mobilenetv2", [[7], [33], [91]], [20, 100]),
    ("fashion_mnist", "resnet18", [[0], [6], [9]], [100, 500]),
]

IMPAIR_GRID = [0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
REPAIR_EPOCHS_GRID = [1, 2, 5, 10]

COLLAPSE_RETAIN_FRACTION = 0.5


def evaluate_point(runner: Runner, architecture: str, config, forget_sets, device) -> dict[str, float]:
    base, _ = runner.get_model(architecture, "converged", 0)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    totals = {"test_forget_accuracy": 0.0, "test_retain_accuracy": 0.0,
              "forget_accuracy": 0.0, "retain_accuracy": 0.0}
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
    # Redirected stdout is block-buffered by default, which hides progress from the
    # monitoring dashboard until the process exits.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="")
    parser.add_argument("--target", type=float, default=CALIBRATION_TARGET_FORGET_ACCURACY)
    args = parser.parse_args()

    device = select_device()
    if device.type != "cuda":
        print("ERROR: CUDA required.")
        sys.exit(1)

    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None
    configurations = [c for c in CONFIGURATIONS if wanted is None or c[0] in wanted]

    table: dict[str, dict] = {}
    if OPERATING_POINT_PATH.exists():
        table = json.loads(OPERATING_POINT_PATH.read_text(encoding="utf-8"))

    for dataset, architecture, forget_sets, per_class_grid in configurations:
        key = f"{dataset}/{architecture}"
        started = time.perf_counter()
        runner = Runner(dataset, device, verbose=True)
        _, meta = runner.get_model(architecture, "converged", 0)
        original = meta["test_accuracy"]
        paper = unlearning_config(dataset, architecture, calibrated=False)
        collapse_floor = COLLAPSE_RETAIN_FRACTION * original

        print(f"\n{'=' * 78}\n{key}  (target: test Acc_f <= {args.target}, "
              f"base test {original:.2f}%)\n{'=' * 78}")
        print(f"{'impair lr':>10}{'retain/cls':>12}{'repair ep':>11}{'steps':>8}"
              f"{'test Acc_f':>12}{'test Acc_r':>12}{'gap':>9}")

        sweep = []

        def measure(impair_lr: float, per_class: int, epochs: int) -> dict:
            for row in sweep:
                if (row["impair_lr"], row["retain_per_class"], row["repair_epochs"]) \
                        == (impair_lr, per_class, epochs):
                    return row
            config = dataclasses.replace(
                paper, impair_lr=impair_lr, repair_epochs=epochs,
                retain_subset_size=None, retain_per_class=per_class)
            result = evaluate_point(runner, architecture, config, forget_sets, device)
            gap = result["test_retain_accuracy"] - original
            steps = epochs * max(1, (per_class * runner.spec.num_classes) // config.batch_size)
            row = {
                "impair_lr": impair_lr, "retain_per_class": per_class,
                "repair_epochs": epochs, "repair_steps": steps,
                "retain_gap": round(gap, 2),
                "collapsed": result["test_retain_accuracy"] < collapse_floor,
                **{k: round(v, 2) for k, v in result.items()},
            }
            sweep.append(row)
            print(f"{impair_lr:>10}{per_class:>12}{epochs:>11}{steps:>8}"
                  f"{result['test_forget_accuracy']:>12.2f}"
                  f"{result['test_retain_accuracy']:>12.2f}{gap:>9.2f}")
            return row

        def pick(rows: list[dict]) -> tuple[dict, str, bool]:
            usable = [r for r in rows if not r["collapsed"]]
            on_target = [r for r in usable if r["test_forget_accuracy"] <= args.target]
            if on_target:
                return (max(on_target, key=lambda r: (r["test_retain_accuracy"], -r["repair_steps"])),
                        "max_retain_on_target", True)
            if usable:
                return (min(usable, key=lambda r: (r["test_forget_accuracy"], -r["test_retain_accuracy"])),
                        "min_forget_without_collapse", False)
            return rows[0], "no_usable_point", False

        # Coordinate descent rather than a full factorial. The impair rate is selected first
        # at the most generous repair budget: selecting it against a weak budget is exactly
        # the error that made four configurations look as though they had no operating point
        # at all. The budget is then minimised at the chosen rate.
        generous_per_class, generous_epochs = per_class_grid[-1], REPAIR_EPOCHS_GRID[-1]
        print(f"  stage A: impair rate at {generous_per_class}/class x {generous_epochs} epochs")
        stage_a = [measure(lr, generous_per_class, generous_epochs) for lr in IMPAIR_GRID]
        chosen_impair = pick(stage_a)[0]["impair_lr"]

        print(f"  stage B: repair budget at impair_lr {chosen_impair}")
        stage_b = [measure(chosen_impair, per_class, epochs)
                   for per_class in per_class_grid for epochs in REPAIR_EPOCHS_GRID]
        selected, rule, target_reached = pick(stage_b)

        within_tolerance = selected["retain_gap"] >= -CALIBRATION_RETAIN_TOLERANCE
        print(f"\n  selected by {rule}: impair_lr {selected['impair_lr']}, "
              f"{selected['retain_per_class']}/class x {selected['repair_epochs']} epochs "
              f"({selected['repair_steps']} steps)")
        print(f"  test Acc_f {selected['test_forget_accuracy']:.2f}, "
              f"test Acc_r {selected['test_retain_accuracy']:.2f} "
              f"(gap {selected['retain_gap']:+.2f} vs original)")
        if not target_reached:
            print(f"  the target Acc_f <= {args.target} is not reachable on this configuration")

        table[key] = {
            "impair_lr": selected["impair_lr"],
            "repair_epochs": selected["repair_epochs"],
            "retain_per_class": selected["retain_per_class"],
            "retain_subset_size": None,
            "repair_steps": selected["repair_steps"],
            "selection_rule": rule,
            "search": "coordinate_descent",
            "target_reached": target_reached,
            "retain_within_tolerance": within_tolerance,
            "retain_tolerance": CALIBRATION_RETAIN_TOLERANCE,
            "selected_test_forget_accuracy": selected["test_forget_accuracy"],
            "selected_test_retain_accuracy": selected["test_retain_accuracy"],
            "selected_retain_gap": selected["retain_gap"],
            "target_forget_accuracy": args.target,
            "collapse_retain_floor": round(collapse_floor, 2),
            "original_test_accuracy": round(original, 2),
            "paper_impair_lr": paper.impair_lr,
            "paper_repair_epochs": paper.repair_epochs,
            "paper_retain_subset_size": paper.retain_subset_size,
            "paper_retain_per_class": paper.retain_per_class,
            "forget_sets_used": forget_sets,
            "calibration_seconds": round(time.perf_counter() - started, 1),
            "sweep": sweep,
            "environment": environment_record(),
        }
        OPERATING_POINT_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")
        del runner
        torch.cuda.empty_cache()

    total_seconds = sum(e.get("calibration_seconds", 0.0) for e in table.values())
    timings_path = RESULTS_DIR / "stage_timings.json"
    try:
        timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}
    except (OSError, ValueError):
        timings = {}
    timings["CAL"] = {"runs": len(table), "hours": round(total_seconds / 3600.0, 3)}
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

    print(f"\nWrote {OPERATING_POINT_PATH}")
    for key, entry in table.items():
        status = "on target" if entry["target_reached"] else "TARGET NOT REACHABLE"
        print(f"  {key:<30} impair {entry['impair_lr']:<5} "
              f"{entry['retain_per_class']}/class x {entry['repair_epochs']}ep  "
              f"Acc_f {entry['selected_test_forget_accuracy']:>5.2f}  "
              f"Acc_r {entry['selected_test_retain_accuracy']:>5.2f} "
              f"({entry['selected_retain_gap']:+.2f})  ({status})")


if __name__ == "__main__":
    main()
