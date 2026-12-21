"""Qualitative evidence: prediction examples, Grad-CAM attention and failure cases.

The reference paper uses Grad-CAM to argue that its unlearned models stop attending to the
forget class while keeping their attention on retained classes. The same visualisation is
reproduced here per noise family, which turns a claim about one model into a comparison
across the variable under study.

Examples are selected by a fixed rule rather than by eye - highest-confidence, lowest-
confidence and most-changed - so that successful and unsuccessful cases both appear and the
selection cannot be tuned to flatter a family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DataModule, Subset


@dataclass
class PredictionExample:
    index: int
    true_label: int
    predicted_before: int
    predicted_after: int
    confidence_before: float
    confidence_after: float
    forget_confidence_before: float
    forget_confidence_after: float


def _last_conv_layer(model: nn.Module) -> nn.Module:
    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no convolutional layer for Grad-CAM")
    return conv_layers[-1]


def grad_cam(model: nn.Module, images: torch.Tensor, target_classes: torch.Tensor) -> np.ndarray:
    """Grad-CAM heat maps for the given target classes, normalised per image to [0, 1]."""
    model.eval()
    layer = _last_conv_layer(model)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    forward_handle = layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    backward_handle = layer.register_full_backward_hook(
        lambda _m, _gi, grad_out: gradients.append(grad_out[0])
    )

    try:
        logits = model(images)
        selected = logits.gather(1, target_classes.view(-1, 1)).sum()
        model.zero_grad(set_to_none=True)
        selected.backward()

        activation = activations[0]
        gradient = gradients[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        flat = cam.flatten(1)
        minimum = flat.min(dim=1, keepdim=True).values.view(-1, 1, 1)
        maximum = flat.max(dim=1, keepdim=True).values.view(-1, 1, 1)
        cam = (cam - minimum) / (maximum - minimum + 1e-8)
        return cam.detach().cpu().numpy()
    finally:
        forward_handle.remove()
        backward_handle.remove()


@torch.no_grad()
def _probabilities(model: nn.Module, data: DataModule, subset: Subset, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    chunks = []
    for start in range(0, len(subset), batch_size):
        images = data.normalise(subset.images[start : start + batch_size])
        chunks.append(torch.softmax(model(images).float(), dim=1))
    return torch.cat(chunks)


def collect_examples(
    model_before: nn.Module,
    model_after: nn.Module,
    data: DataModule,
    subset: Subset,
    forget_class: int,
    per_category: int = 3,
) -> dict[str, list[PredictionExample]]:
    """Select examples by a fixed rule: most-changed, least-changed, and newly misclassified.

    Returning the least-changed and the newly-misclassified cases alongside the headline
    ones is what keeps the qualitative section honest: a family that leaves some forget
    samples confidently predicted will show them here.
    """
    before = _probabilities(model_before, data, subset)
    after = _probabilities(model_after, data, subset)

    predicted_before = before.argmax(1)
    predicted_after = after.argmax(1)
    forget_before = before[:, forget_class]
    forget_after = after[:, forget_class]
    drop = forget_before - forget_after

    def build(indices: torch.Tensor) -> list[PredictionExample]:
        examples = []
        for i in indices.tolist():
            examples.append(PredictionExample(
                index=i,
                true_label=int(subset.labels[i].item()),
                predicted_before=int(predicted_before[i].item()),
                predicted_after=int(predicted_after[i].item()),
                confidence_before=float(before[i].max().item()),
                confidence_after=float(after[i].max().item()),
                forget_confidence_before=float(forget_before[i].item()),
                forget_confidence_after=float(forget_after[i].item()),
            ))
        return examples

    still_predicted = torch.nonzero(predicted_after == forget_class, as_tuple=True)[0]
    categories = {
        "largest_confidence_drop": build(torch.argsort(drop, descending=True)[:per_category]),
        "smallest_confidence_drop": build(torch.argsort(drop)[:per_category]),
        "still_predicted_as_forget": build(still_predicted[:per_category]),
    }
    return categories


def retain_class_damage(
    model_before: nn.Module,
    model_after: nn.Module,
    data: DataModule,
    forget_classes: list[int],
    num_classes: int,
) -> dict[int, float]:
    """Per-retained-class accuracy change, to expose collateral damage to confusable classes."""
    from .train import per_class_accuracy

    _, retain_test = data.partition(data.test, forget_classes)
    before = per_class_accuracy(model_before, data, retain_test, num_classes)
    after = per_class_accuracy(model_after, data, retain_test, num_classes)
    return {cls: after[cls] - before[cls] for cls in before if cls in after}
