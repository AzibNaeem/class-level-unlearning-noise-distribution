"""Output-level metrics: forgetting, utility, robustness and the composite ranking score."""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from .config import RELEARN_EPOCH_CAP, RELEARN_SAMPLE_SIZE, UnlearningConfig
from .data import DataModule, Subset
from .train import evaluate


def weight_distance(state_a: dict, state_b: dict) -> float:
    """L2 norm of the parameter difference, over floating-point tensors only."""
    total = 0.0
    for key, value in state_a.items():
        if not torch.is_floating_point(value):
            continue
        total += (value.float() - state_b[key].float()).pow(2).sum().item()
    return total**0.5


def layerwise_weight_distance(state_a: dict, state_b: dict) -> dict[str, float]:
    distances = {}
    for key, value in state_a.items():
        if not torch.is_floating_point(value) or value.dim() == 0:
            continue
        distances[key] = (value.float() - state_b[key].float()).norm().item()
    return distances


def composite_score(retain_accuracy: float, forget_accuracy: float, mia_score: float) -> float:
    """The ranking score of Kodge et al., always reported alongside its components."""
    return retain_accuracy * (100.0 - forget_accuracy) * mia_score / 10000.0


def accuracy_battery(
    model: nn.Module,
    data: DataModule,
    forget_classes: list[int],
) -> dict[str, float]:
    forget_train, retain_train = data.partition(data.train, forget_classes)
    forget_test, retain_test = data.partition(data.test, forget_classes)
    return {
        "forget_accuracy": evaluate(model, data, forget_train),
        "retain_accuracy": evaluate(model, data, retain_train),
        "test_forget_accuracy": evaluate(model, data, forget_test),
        "test_retain_accuracy": evaluate(model, data, retain_test),
        "val_accuracy": evaluate(model, data, data.val),
    }


@torch.no_grad()
def inference_benchmark(
    model: nn.Module,
    data: DataModule,
    subset: Subset,
    batch_size: int = 512,
    warmup_batches: int = 3,
    repeats: int = 3,
) -> dict[str, float]:
    """Forward-pass cost, measured after warm-up so CUDA initialisation is excluded.

    Reported per image and per batch, since unlearning changes the weights but not the
    architecture: any difference between an original and an unlearned model here reflects
    measurement noise rather than a real cost, which is itself worth showing.
    """
    model.eval()
    device = subset.images.device

    for start in range(0, min(warmup_batches * batch_size, len(subset)), batch_size):
        model(data.normalise(subset.images[start : start + batch_size]))
    if device.type == "cuda":
        torch.cuda.synchronize()

    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        for start in range(0, len(subset), batch_size):
            model(data.normalise(subset.images[start : start + batch_size]))
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)

    best = min(durations)
    return {
        "inference_seconds_total": best,
        "inference_ms_per_image": 1000.0 * best / max(1, len(subset)),
        "inference_images_per_second": len(subset) / best if best > 0 else float("nan"),
        "inference_samples": len(subset),
        "inference_batch_size": batch_size,
    }


def relearn_time(
    model: nn.Module,
    data: DataModule,
    forget_classes: list[int],
    target_accuracy: float,
    config: UnlearningConfig,
    seed: int,
    epoch_cap: int = RELEARN_EPOCH_CAP,
    sample_size: int = RELEARN_SAMPLE_SIZE,
) -> dict[str, float | bool]:
    """Epochs of fine-tuning on the forget data needed to regain the original forget accuracy.

    Right-censored at ``epoch_cap``: runs that do not reach the target are reported as
    censored rather than as a numeric value, which matches how the reference paper reports
    its own ">110" entries. Relearning uses a fixed-size subsample of the forget data so
    that the cost does not scale with the number of forget classes.
    """
    forget_train, _ = data.partition(data.train, forget_classes)
    generator = torch.Generator(device=forget_train.images.device)
    generator.manual_seed(seed * 101 + 7)

    take = min(sample_size, len(forget_train))
    indices = torch.randperm(len(forget_train), generator=generator, device=forget_train.images.device)[:take]
    subset = Subset(forget_train.images[indices], forget_train.labels[indices])

    relearn_model = model
    optimiser = torch.optim.SGD(relearn_model.parameters(), lr=config.repair_lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    started = time.perf_counter()

    for epoch in range(1, epoch_cap + 1):
        relearn_model.train()
        order = torch.randperm(len(subset), generator=generator, device=subset.images.device)
        for start in range(0, len(subset), config.batch_size):
            idx = order[start : start + config.batch_size]
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(relearn_model(data.normalise(subset.images[idx])), subset.labels[idx])
            loss.backward()
            optimiser.step()
        if evaluate(relearn_model, data, forget_train) >= target_accuracy:
            return {
                "relearn_epochs": epoch,
                "relearn_censored": False,
                "relearn_seconds": time.perf_counter() - started,
            }

    return {
        "relearn_epochs": epoch_cap,
        "relearn_censored": True,
        "relearn_seconds": time.perf_counter() - started,
    }
