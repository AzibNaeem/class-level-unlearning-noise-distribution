"""S1 (original) and S2 (gold-standard) training, plus the evaluation primitives.

S1 and S2 share this code path exactly, so any difference between an original model and
its retrained gold standard comes from the removed class rather than from the recipe.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import RESULTS_DIR, TrainingConfig
from .data import DataModule, Subset, iterate_batches

HEARTBEAT_PATH = RESULTS_DIR / "heartbeat.json"
_heartbeat_label = ""


def set_heartbeat_label(label: str) -> None:
    """Name the model currently training, so a monitor can show progress between runs."""
    global _heartbeat_label
    _heartbeat_label = label


def _write_heartbeat(epoch: int, total: int, val_accuracy: float, elapsed: float) -> None:
    if not _heartbeat_label:
        return
    try:
        HEARTBEAT_PATH.write_text(json.dumps({
            "label": _heartbeat_label,
            "epoch": epoch,
            "totalEpochs": total,
            "valAccuracy": val_accuracy,
            "elapsedSeconds": round(elapsed, 1),
            "etaSeconds": round(elapsed / max(epoch, 1) * (total - epoch), 1),
            "at": time.time(),
        }), encoding="utf-8")
    except OSError:
        pass


def clear_heartbeat() -> None:
    global _heartbeat_label
    _heartbeat_label = ""
    try:
        HEARTBEAT_PATH.unlink(missing_ok=True)
    except OSError:
        pass


@dataclass
class TrainingOutcome:
    best_val_accuracy: float
    final_val_accuracy: float
    epochs_run: int
    seconds: float
    history: list[dict[str, float]]


def _lr_at(epoch: int, config: TrainingConfig) -> float:
    if config.warmup_epochs and epoch < config.warmup_epochs:
        return config.learning_rate * (epoch + 1) / config.warmup_epochs
    progress = (epoch - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
    return 0.5 * config.learning_rate * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model: nn.Module, data: DataModule, subset: Subset, batch_size: int = 512) -> float:
    if len(subset) == 0:
        return float("nan")
    model.eval()
    correct = 0
    for start in range(0, len(subset), batch_size):
        images = data.normalise(subset.images[start : start + batch_size])
        labels = subset.labels[start : start + batch_size]
        correct += (model(images).argmax(1) == labels).sum().item()
    return 100.0 * correct / len(subset)


@torch.no_grad()
def per_class_accuracy(
    model: nn.Module, data: DataModule, subset: Subset, num_classes: int, batch_size: int = 512
) -> dict[int, float]:
    model.eval()
    correct = torch.zeros(num_classes, device=subset.labels.device)
    total = torch.zeros(num_classes, device=subset.labels.device)
    for start in range(0, len(subset), batch_size):
        images = data.normalise(subset.images[start : start + batch_size])
        labels = subset.labels[start : start + batch_size]
        predictions = model(images).argmax(1)
        for cls in labels.unique():
            mask = labels == cls
            correct[cls] += (predictions[mask] == cls).sum()
            total[cls] += mask.sum()
    return {
        int(c): (100.0 * correct[c] / total[c]).item()
        for c in range(num_classes)
        if total[c] > 0
    }


@torch.no_grad()
def confusion_matrix(
    model: nn.Module, data: DataModule, subset: Subset, num_classes: int, batch_size: int = 512
) -> list[list[int]]:
    model.eval()
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long, device=subset.labels.device)
    for start in range(0, len(subset), batch_size):
        images = data.normalise(subset.images[start : start + batch_size])
        labels = subset.labels[start : start + batch_size]
        predictions = model(images).argmax(1)
        indices = labels * num_classes + predictions
        matrix.view(-1).scatter_add_(0, indices, torch.ones_like(indices))
    return matrix.cpu().tolist()


def train_model(
    model: nn.Module,
    data: DataModule,
    train_subset: Subset,
    config: TrainingConfig,
    seed: int,
    device: torch.device,
    val_subset: Subset | None = None,
    track_best: bool = True,
    progress: bool = False,
) -> TrainingOutcome:
    """Train with SGD + Nesterov momentum under cosine annealing with warm-up.

    Validation accuracy is checked each epoch and the best checkpoint retained, which gives
    the effect of early stopping without truncating the schedule.
    """
    val_subset = val_subset if val_subset is not None else data.val
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    optimiser = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        nesterov=config.nesterov,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_accuracy = -1.0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        lr = _lr_at(epoch, config)
        for group in optimiser.param_groups:
            group["lr"] = lr

        epoch_loss, seen = 0.0, 0
        for images_uint8, labels in iterate_batches(train_subset, config.batch_size, generator):
            images = data.augment(images_uint8, generator)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=config.amp and device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            if config.grad_clip is not None:
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimiser)
            scaler.update()
            epoch_loss += loss.item() * labels.numel()
            seen += labels.numel()

        val_accuracy = evaluate(model, data, val_subset)
        history.append({"epoch": epoch, "lr": lr, "train_loss": epoch_loss / max(1, seen), "val_accuracy": val_accuracy})
        _write_heartbeat(epoch + 1, config.epochs, val_accuracy, time.perf_counter() - started)

        if track_best and val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if progress and (epoch % 10 == 0 or epoch == config.epochs - 1):
            print(f"  epoch {epoch + 1:3d}/{config.epochs}  loss {epoch_loss / max(1, seen):.4f}  val {val_accuracy:.2f}%")

    final_accuracy = history[-1]["val_accuracy"] if history else float("nan")
    if track_best and best_state is not None:
        model.load_state_dict(best_state)

    if device.type == "cuda":
        torch.cuda.synchronize()

    return TrainingOutcome(
        best_val_accuracy=best_accuracy if track_best else final_accuracy,
        final_val_accuracy=final_accuracy,
        epochs_run=config.epochs,
        seconds=time.perf_counter() - started,
        history=history,
    )
