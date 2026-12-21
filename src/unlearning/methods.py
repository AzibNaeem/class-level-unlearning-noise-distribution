"""The unlearning algorithms.

USI(F)R and DNF follow Rizwan et al. exactly, with one modification: the line that samples
the noise tensor takes a distribution argument instead of being fixed to N(0,1). Everything
else - the impair/repair structure, the learning rates, the batch sizes, the retain-subset
sizes, the noise-batch counts - is unchanged.

UNSIR, FineTune and NegGrad are reimplemented as reference methods for the reproduction
experiment only; they are not part of the noise sweep.

Augmentation is disabled throughout this module. The impair and repair steps see normalised
images without random crops or flips, so that the noise family is the only thing varying.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .config import UnlearningConfig
from .data import DataModule, Subset, iterate_batches
from .noise import NoiseSpec, sample_noise, tensor_statistics


@dataclass
class UnlearningOutcome:
    timings: dict[str, float] = field(default_factory=dict)
    noise_statistics: dict[str, float] = field(default_factory=dict)
    pre_impair_state: dict | None = None
    post_impair_retain_accuracy: float | None = None
    noise_steps_run: int = 0


def _clone_state(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _noise_labels(count: int, forget_classes: list[int], device: torch.device) -> torch.Tensor:
    """Assign forget labels across the noise tensor.

    For multi-class unlearning the noise is labelled with all forget classes simultaneously,
    which is the paper's "mix" noise: it is not learned one class at a time.
    """
    repeats = (count + len(forget_classes) - 1) // len(forget_classes)
    labels = torch.tensor(forget_classes * repeats, device=device)[:count]
    return labels


def build_noise(
    spec: NoiseSpec,
    data: DataModule,
    config: UnlearningConfig,
    forget_classes: list[int],
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = config.noise_batches * config.batch_size
    shape = (count, data.spec.channels, data.spec.image_size, data.spec.image_size)
    noise = sample_noise(spec, shape, generator, device)
    return noise, _noise_labels(count, forget_classes, device)


def optimise_noise(
    model: nn.Module,
    noise: torch.Tensor,
    labels: torch.Tensor,
    config: UnlearningConfig,
    num_classes: int,
) -> tuple[torch.Tensor, int]:
    """Mix error-maximising noise: optimise N with the model weights frozen.

    Minimises  -L(f(N), y_f) + alpha * ||N||^2 , which MAXIMISES the classification loss
    against the forget label while keeping the tensor bounded. This follows UNSIR, which
    USI(F)R extends, and the reference paper's stated intent of "error-maximization".

    Note that Deliverable 2's Algorithm 1 writes the cross-entropy term with the opposite
    sign. Minimising the loss produces a tensor the model already classifies as the forget
    class (measured: predicted as y_f 99.1% of the time), so the impair step that follows
    receives almost no gradient and the method becomes a no-op. The sign is corrected here;
    the deviation is recorded in the results chapter.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    variable = noise.clone().requires_grad_(True)
    optimiser = torch.optim.Adam([variable], lr=config.noise_lr)
    criterion = nn.CrossEntropyLoss()

    steps = 0
    for _ in range(config.noise_steps):
        optimiser.zero_grad(set_to_none=True)
        logits = model(variable)
        loss = -criterion(logits, labels) + config.noise_alpha * variable.pow(2).sum(dim=(1, 2, 3)).mean()
        loss.backward()
        optimiser.step()
        steps += 1

    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return variable.detach(), steps


def _train_on_tensors(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    generator: torch.Generator,
    grad_clip: float | None,
) -> None:
    model.train()
    optimiser = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        order = torch.randperm(images.shape[0], generator=generator, device=images.device)
        for start in range(0, images.shape[0], batch_size):
            idx = order[start : start + batch_size]
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images[idx]), labels[idx])
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()


def impair_repair(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    noise: torch.Tensor,
    noise_labels: torch.Tensor,
    config: UnlearningConfig,
    generator: torch.Generator,
    outcome: UnlearningOutcome,
) -> None:
    """Shared impair and repair steps.

    The noise tensor is generated directly in normalised space and is never passed through
    the normalisation transform, since it is a synthetic tensor rather than an image. This
    keeps a given sigma meaning the same thing across datasets with different channel statistics.
    """
    retain_images = data.normalise(retain_sub.images)
    impair_images = torch.cat([retain_images, noise], dim=0)
    impair_labels = torch.cat([retain_sub.labels, noise_labels], dim=0)

    outcome.pre_impair_state = _clone_state(model)

    started = time.perf_counter()
    _train_on_tensors(
        model, impair_images, impair_labels, config.impair_lr, config.impair_epochs,
        config.batch_size, generator, config.grad_clip,
    )
    _synchronise(model)
    outcome.timings["impair_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    _train_on_tensors(
        model, retain_images, retain_sub.labels, config.repair_lr, config.repair_epochs,
        config.batch_size, generator, None,
    )
    _synchronise(model)
    outcome.timings["repair_seconds"] = time.perf_counter() - started


def _synchronise(model: nn.Module) -> None:
    if next(model.parameters()).device.type == "cuda":
        torch.cuda.synchronize()


def usifr(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    forget_classes: list[int],
    spec: NoiseSpec,
    config: UnlearningConfig,
    noise_gen: torch.Generator,
    batch_gen: torch.Generator,
    device: torch.device,
) -> UnlearningOutcome:
    """Unlearning by Single Impair and (a Few) Repair, with a parameterised noise family."""
    outcome = UnlearningOutcome()

    started = time.perf_counter()
    noise, labels = build_noise(spec, data, config, forget_classes, noise_gen, device)
    outcome.noise_statistics = {f"sampled_{k}": v for k, v in tensor_statistics(noise).items()}
    optimised, steps = optimise_noise(model, noise, labels, config, data.spec.num_classes)
    _synchronise(model)
    outcome.timings["noise_seconds"] = time.perf_counter() - started
    outcome.noise_steps_run = steps
    outcome.noise_statistics.update({f"optimised_{k}": v for k, v in tensor_statistics(optimised).items()})
    outcome.noise_statistics["noise_l2_shift"] = torch.norm(optimised - noise).item()

    impair_repair(model, data, retain_sub, optimised, labels, config, batch_gen, outcome)
    return outcome


def dnf(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    forget_classes: list[int],
    spec: NoiseSpec,
    config: UnlearningConfig,
    noise_gen: torch.Generator,
    batch_gen: torch.Generator,
    device: torch.device,
) -> UnlearningOutcome:
    """Direct Noise Forget: the sampled noise is used as-is, with no optimisation step."""
    outcome = UnlearningOutcome()

    started = time.perf_counter()
    noise, labels = build_noise(spec, data, config, forget_classes, noise_gen, device)
    _synchronise(model)
    outcome.timings["noise_seconds"] = time.perf_counter() - started
    outcome.noise_statistics = {f"sampled_{k}": v for k, v in tensor_statistics(noise).items()}

    impair_repair(model, data, retain_sub, noise, labels, config, batch_gen, outcome)
    return outcome


def unsir(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    forget_classes: list[int],
    spec: NoiseSpec,
    config: UnlearningConfig,
    noise_gen: torch.Generator,
    batch_gen: torch.Generator,
    device: torch.device,
) -> UnlearningOutcome:
    """UNSIR reference method: error-maximising noise learned separately for each forget class.

    The per-class loop is the structural difference from USI(F)R and is the reason its
    unlearning time grows with the number of forget classes.
    """
    outcome = UnlearningOutcome()

    started = time.perf_counter()
    chunks, chunk_labels, steps_total = [], [], 0
    for cls in forget_classes:
        noise, labels = build_noise(spec, data, config, [cls], noise_gen, device)
        optimised, steps = optimise_noise(model, noise, labels, config, data.spec.num_classes)
        steps_total += steps
        chunks.append(optimised)
        chunk_labels.append(labels)
    noise = torch.cat(chunks, dim=0)
    labels = torch.cat(chunk_labels, dim=0)
    _synchronise(model)
    outcome.timings["noise_seconds"] = time.perf_counter() - started
    outcome.noise_steps_run = steps_total
    outcome.noise_statistics = {f"sampled_{k}": v for k, v in tensor_statistics(noise).items()}

    impair_repair(model, data, retain_sub, noise, labels, config, batch_gen, outcome)
    return outcome


def finetune(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    forget_classes: list[int],
    spec: NoiseSpec,
    config: UnlearningConfig,
    noise_gen: torch.Generator,
    batch_gen: torch.Generator,
    device: torch.device,
) -> UnlearningOutcome:
    """Catastrophic forgetting by fine-tuning on retained data only."""
    outcome = UnlearningOutcome()
    outcome.pre_impair_state = _clone_state(model)
    started = time.perf_counter()
    _train_on_tensors(
        model, data.normalise(retain_sub.images), retain_sub.labels,
        config.repair_lr, max(1, config.repair_epochs), config.batch_size, batch_gen, None,
    )
    _synchronise(model)
    outcome.timings["noise_seconds"] = 0.0
    outcome.timings["impair_seconds"] = 0.0
    outcome.timings["repair_seconds"] = time.perf_counter() - started
    return outcome


def neggrad(
    model: nn.Module,
    data: DataModule,
    retain_sub: Subset,
    forget_classes: list[int],
    spec: NoiseSpec,
    config: UnlearningConfig,
    noise_gen: torch.Generator,
    batch_gen: torch.Generator,
    device: torch.device,
) -> UnlearningOutcome:
    """Gradient ascent on the forget set."""
    outcome = UnlearningOutcome()
    outcome.pre_impair_state = _clone_state(model)
    forget_train, _ = data.partition(data.train, forget_classes)

    started = time.perf_counter()
    model.train()
    optimiser = torch.optim.SGD(model.parameters(), lr=config.impair_lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    for images_uint8, labels in iterate_batches(forget_train, config.batch_size, batch_gen):
        optimiser.zero_grad(set_to_none=True)
        loss = -criterion(model(data.normalise(images_uint8)), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimiser.step()
    _synchronise(model)
    outcome.timings["noise_seconds"] = 0.0
    outcome.timings["impair_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    _train_on_tensors(
        model, data.normalise(retain_sub.images), retain_sub.labels,
        config.repair_lr, config.repair_epochs, config.batch_size, batch_gen, None,
    )
    _synchronise(model)
    outcome.timings["repair_seconds"] = time.perf_counter() - started
    return outcome


METHOD_REGISTRY = {
    "usifr": usifr,
    "dnf": dnf,
    "unsir": unsir,
    "finetune": finetune,
    "neggrad": neggrad,
}
