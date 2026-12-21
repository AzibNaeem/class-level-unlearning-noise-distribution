"""Calibrate the impair learning rate for each dataset/architecture pair.

The reference paper's published impair rates produce no forgetting on properly trained base
models. This finds, for each configuration, the smallest rate on a geometric grid that
drives test forget accuracy to the paper's own target of approximately zero, using Gaussian
noise at sigma = 1.0 so that the calibration is anchored to the baseline family.

The chosen rate is then held fixed across every noise family and magnitude, so the sampling
distribution remains the only variable in the study. Calibration runs on the converged base
model at seed 0 and on forget classes that are NOT reused as evaluation subsets elsewhere,
so the rate is not tuned on the data it is later judged on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from unlearning.config import (  # noqa: E402
    CALIBRATION_TARGET_FORGET_ACCURACY,
    IMPAIR_CALIBRATION_PATH,
    unlearning_config,
)
from unlearning.environment import environment_record, select_device  # noqa: E402
from unlearning.methods import METHOD_REGISTRY  # noqa: E402
from unlearning.metrics import accuracy_battery  # noqa: E402
from unlearning.models import build_model  # noqa: E402
from unlearning.noise import NoiseSpec  # noqa: E402
from unlearning.runner import Runner  # noqa: E402
from unlearning.seeding import noise_generator, set_global_seed  # noqa: E402

CONFIGURATIONS = [
    ("cifar10", "resnet18", [[0], [6], [9]]),
    ("cifar10", "allcnn", [[0], [6], [9]]),
    ("cifar100", "resnet18", [[7], [33], [91]]),
    ("cifar100", "mobilenetv2", [[7], [33], [91]]),
    ("fashion_mnist", "resnet18", [[0], [6], [9]]),
]

RATE_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]

# Past a certain impair rate the network stops being a classifier: retain accuracy falls to
# the class prior and the model emits a single label for every input. Forget accuracy is
# then not a measure of forgetting at all, and it rises again whenever the collapsed label
# happens to be the forgotten one (AllCNN reaches Acc_f = 97.2% at a retain accuracy of
# 0.3%). Rates below this fraction of the original test accuracy are therefore excluded
# from selection regardless of the forget accuracy they report.
COLLAPSE_RETAIN_FRACTION = 0.5


def evaluate_rate(runner: Runner, architecture: str, impair_lr: float,
                  forget_sets: list[list[int]], device: torch.device) -> dict[str, float]:
    base_config = unlearning_config(runner.dataset, architecture, calibrated=False)
    config = dataclasses.replace(base_config, impair_lr=impair_lr)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="", help="comma-separated subset to calibrate")
    parser.add_argument("--target", type=float, default=CALIBRATION_TARGET_FORGET_ACCURACY)
    args = parser.parse_args()

    device = select_device()
    if device.type != "cuda":
        print("ERROR: CUDA required.")
        sys.exit(1)

    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None
    configurations = [c for c in CONFIGURATIONS if wanted is None or c[0] in wanted]

    table: dict[str, dict] = {}
    if IMPAIR_CALIBRATION_PATH.exists():
        table = json.loads(IMPAIR_CALIBRATION_PATH.read_text(encoding="utf-8"))

    for dataset, architecture, forget_sets in configurations:
        key = f"{dataset}/{architecture}"
        print(f"\n{'=' * 78}\n{key}  (target: test Acc_f <= {args.target})\n{'=' * 78}")
        runner = Runner(dataset, device, verbose=True)
        _, meta = runner.get_model(architecture, "converged", 0)
        original = meta["test_accuracy"]
        print(f"base test accuracy {original:.2f}%")
        print(f"{'impair lr':>10}{'test Acc_f':>12}{'test Acc_r':>12}{'retain drop':>13}")

        collapse_floor = COLLAPSE_RETAIN_FRACTION * original
        sweep = []
        for rate in RATE_GRID:
            result = evaluate_rate(runner, architecture, rate, forget_sets, device)
            drop = original - result["test_retain_accuracy"]
            collapsed = result["test_retain_accuracy"] < collapse_floor
            sweep.append({"impair_lr": rate, "retain_drop": round(drop, 2), "collapsed": collapsed,
                          **{k: round(v, 2) for k, v in result.items()}})
            print(f"{rate:>10}{result['test_forget_accuracy']:>12.2f}"
                  f"{result['test_retain_accuracy']:>12.2f}{drop:>13.2f}"
                  f"{'  collapsed' if collapsed else ''}")

        # The whole grid is swept rather than stopped at the first hit, because the
        # forgetting-utility trade-off curve is itself reported.
        usable = [row for row in sweep if not row["collapsed"]]
        on_target = [row for row in usable if row["test_forget_accuracy"] <= args.target]
        if on_target:
            selected = min(on_target, key=lambda row: row["impair_lr"])
            rule = "smallest_rate_on_target"
        elif usable:
            # No rate reaches the reference paper's target without destroying the model.
            # The operating point is then the rate that forgets most among those the model
            # survives, and the failure to reach the target is reported as a result.
            selected = min(usable, key=lambda row: (row["test_forget_accuracy"], row["impair_lr"]))
            rule = "min_forget_without_collapse"
        else:
            selected = sweep[0]
            rule = "no_usable_rate"

        chosen = selected["impair_lr"]
        target_reached = bool(on_target)
        print(f"  selected impair_lr {chosen} by {rule}: "
              f"test Acc_f {selected['test_forget_accuracy']:.2f}, "
              f"test Acc_r {selected['test_retain_accuracy']:.2f}")
        if not target_reached:
            print(f"  the target Acc_f <= {args.target} is not reachable on this configuration "
                  f"at any rate the model survives")

        table[key] = {
            "impair_lr": chosen,
            "selection_rule": rule,
            "target_reached": target_reached,
            "selected_test_forget_accuracy": selected["test_forget_accuracy"],
            "selected_test_retain_accuracy": selected["test_retain_accuracy"],
            "target_forget_accuracy": args.target,
            "collapse_retain_floor": round(collapse_floor, 2),
            "original_test_accuracy": round(original, 2),
            "paper_impair_lr": unlearning_config(dataset, architecture, calibrated=False).impair_lr,
            "forget_sets_used": forget_sets,
            "sweep": sweep,
            "environment": environment_record(),
        }
        IMPAIR_CALIBRATION_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")
        del runner
        torch.cuda.empty_cache()

    print(f"\nWrote {IMPAIR_CALIBRATION_PATH}")
    for key, entry in table.items():
        status = "on target" if entry.get("target_reached") else "TARGET NOT REACHABLE"
        print(f"  {key:<30} paper {entry['paper_impair_lr']:<8} -> calibrated "
              f"{entry['impair_lr']:<6} ({status})")


if __name__ == "__main__":
    main()
