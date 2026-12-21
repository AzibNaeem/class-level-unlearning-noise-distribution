"""Privacy and residual-information probes.

These are the metrics the reference paper does not report, and they are what distinguish a
class that has been removed from one that has merely been suppressed at the output layer.

Three families of probe are implemented:

1. Membership inference. The confidence-based SVM attack of Kodge et al.: a classifier is
   trained to separate members (retained training data) from non-members (held-out test
   data) using only the output distribution, then applied to the forget-set samples. The
   score is the percentage of forget samples called non-members, so a value close to the
   retrained gold standard indicates the forget data no longer looks like training data.

2. Classification-head bias. Zheng et al. show that lowering the forget class's final-layer
   bias alone satisfies the usual accuracy metrics. Two quantities are recorded: the raw
   shift in that bias, and - more directly - what happens to forget accuracy when the
   original bias is restored into the unlearned model. If accuracy returns, the forgetting
   was a head-bias effect rather than a representational one.

3. Representation probes. A linear probe and a k-means clustering attack on penultimate
   features, following Hatami et al. and Le et al., test whether the forgotten class is
   still decodable from the representation even when the output layer no longer predicts it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import DataModule, Subset
from .train import evaluate


@torch.no_grad()
def _extract(model: nn.Module, data: DataModule, subset: Subset, batch_size: int = 512):
    model.eval()
    features, probabilities = [], []
    for start in range(0, len(subset), batch_size):
        images = data.normalise(subset.images[start : start + batch_size])
        feats = model.features(images)
        logits = model.classifier(feats)
        features.append(feats.float().cpu())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
    if not features:
        return np.empty((0, model.feature_dim)), np.empty((0, 0))
    return torch.cat(features).numpy(), torch.cat(probabilities).numpy()


def _attack_features(probabilities: np.ndarray) -> np.ndarray:
    """Sorted class probabilities plus entropy, which is label-agnostic by construction."""
    if probabilities.size == 0:
        return np.empty((0, 1))
    sorted_probs = -np.sort(-probabilities, axis=1)
    entropy = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1, keepdims=True)
    return np.concatenate([sorted_probs, entropy], axis=1)


def membership_inference(
    model: nn.Module,
    data: DataModule,
    forget_classes: list[int],
    seed: int,
    sample_size: int = 2000,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    forget_train, retain_train = data.partition(data.train, forget_classes)
    _, retain_test = data.partition(data.test, forget_classes)

    def subsample(subset: Subset, size: int) -> Subset:
        if len(subset) <= size:
            return subset
        idx = torch.from_numpy(rng.choice(len(subset), size=size, replace=False)).to(subset.images.device)
        return Subset(subset.images[idx], subset.labels[idx])

    _, member_probs = _extract(model, data, subsample(retain_train, sample_size))
    _, nonmember_probs = _extract(model, data, subsample(retain_test, sample_size))
    _, forget_probs = _extract(model, data, subsample(forget_train, sample_size))

    if min(len(member_probs), len(nonmember_probs), len(forget_probs)) == 0:
        return {"mia_score": float("nan"), "mia_attack_accuracy": float("nan")}

    x = np.concatenate([_attack_features(member_probs), _attack_features(nonmember_probs)])
    y = np.concatenate([np.ones(len(member_probs)), np.zeros(len(nonmember_probs))])

    scaler = StandardScaler().fit(x)
    attack = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
    attack.fit(scaler.transform(x), y)

    attack_accuracy = 100.0 * attack.score(scaler.transform(x), y)
    forget_predictions = attack.predict(scaler.transform(_attack_features(forget_probs)))
    return {
        "mia_score": 100.0 * float((forget_predictions == 0).mean()),
        "mia_attack_accuracy": float(attack_accuracy),
    }


def head_bias_diagnostics(
    model: nn.Module,
    data: DataModule,
    forget_classes: list[int],
    original_state: dict,
) -> dict[str, float]:
    """Separate genuine removal from the classification-head bias shortcut.

    ``bias_stability_coefficient`` expresses the forget-class bias as a z-score within the
    distribution of retained-class biases; a strongly negative value means the forget class
    has been pushed out at the head. ``bias_restored_forget_accuracy`` re-inserts the
    original bias value and re-measures forget accuracy, which tests the shortcut directly.
    """
    bias = model.classifier.bias.detach()
    original_bias = original_state["classifier.bias"].detach().to(bias.device)
    forget_idx = torch.tensor(forget_classes, device=bias.device)

    retain_mask = torch.ones_like(bias, dtype=torch.bool)
    retain_mask[forget_idx] = False
    retain_biases = bias[retain_mask]

    forget_bias = bias[forget_idx].mean()
    shift = (bias[forget_idx] - original_bias[forget_idx]).mean()
    spread = retain_biases.std()
    bsc = ((forget_bias - retain_biases.mean()) / spread).item() if spread > 0 else float("nan")

    forget_train, _ = data.partition(data.train, forget_classes)
    with torch.no_grad():
        saved = bias.clone()
        model.classifier.bias.copy_(torch.where(retain_mask, bias, original_bias))
        restored_accuracy = evaluate(model, data, forget_train)
        model.classifier.bias.copy_(saved)

    return {
        "forget_bias_mean": forget_bias.item(),
        "forget_bias_shift": shift.item(),
        "retain_bias_mean": retain_biases.mean().item(),
        "bias_stability_coefficient": bsc,
        "bias_restored_forget_accuracy": restored_accuracy,
    }


def feature_embedding(
    model: nn.Module,
    data: DataModule,
    seed: int,
    sample_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """2-D t-SNE embedding of penultimate features, for the qualitative feature-space figure.

    Returns the coordinates and the true labels, so the forget class can be highlighted
    against the retained classes. This is the visual counterpart of the k-means purity
    number: purity says how separable the class is, the embedding shows what that looks like.
    """
    from sklearn.manifold import TSNE

    rng = np.random.default_rng(seed)
    subset = data.test
    if len(subset) > sample_size:
        idx = torch.from_numpy(rng.choice(len(subset), size=sample_size, replace=False))
        idx = idx.to(subset.images.device)
        subset = Subset(subset.images[idx], subset.labels[idx])

    features, _ = _extract(model, data, subset)
    scaled = StandardScaler().fit_transform(features)
    embedding = TSNE(n_components=2, init="pca", perplexity=30,
                     random_state=seed).fit_transform(scaled)
    return embedding, subset.labels.cpu().numpy()


def representation_probes(
    model: nn.Module,
    data: DataModule,
    forget_classes: list[int],
    seed: int,
    sample_size: int = 4000,
) -> dict[str, float]:
    """Linear probe and k-means attack on penultimate-layer features.

    The linear probe is fitted on held-out validation features and evaluated on test
    features, so probe accuracy reflects decodable structure rather than memorisation of
    the probe's own training set. Chance level is 100/num_classes for the probe and the
    class prior for cluster purity.
    """
    rng = np.random.default_rng(seed)
    num_classes = data.spec.num_classes

    def subsample(subset: Subset, size: int) -> Subset:
        if len(subset) <= size:
            return subset
        idx = torch.from_numpy(rng.choice(len(subset), size=size, replace=False)).to(subset.images.device)
        return Subset(subset.images[idx], subset.labels[idx])

    fit_subset = subsample(data.val, sample_size)
    eval_subset = subsample(data.test, sample_size)

    fit_features, _ = _extract(model, data, fit_subset)
    eval_features, _ = _extract(model, data, eval_subset)
    fit_labels = fit_subset.labels.cpu().numpy()
    eval_labels = eval_subset.labels.cpu().numpy()

    scaler = StandardScaler().fit(fit_features)
    probe = LogisticRegression(max_iter=2000, random_state=seed)
    probe.fit(scaler.transform(fit_features), fit_labels)
    predictions = probe.predict(scaler.transform(eval_features))

    forget_mask = np.isin(eval_labels, forget_classes)
    probe_forget = 100.0 * float((predictions[forget_mask] == eval_labels[forget_mask]).mean()) if forget_mask.any() else float("nan")
    probe_retain = 100.0 * float((predictions[~forget_mask] == eval_labels[~forget_mask]).mean()) if (~forget_mask).any() else float("nan")

    kmeans = KMeans(n_clusters=num_classes, n_init=10, random_state=seed)
    clusters = kmeans.fit_predict(scaler.transform(eval_features))
    nmi = float(normalized_mutual_info_score(eval_labels, clusters))

    purity = float("nan")
    if forget_mask.any():
        best = 0.0
        for cluster_id in np.unique(clusters):
            members = clusters == cluster_id
            if members.sum() == 0:
                continue
            best = max(best, float(forget_mask[members].mean()))
        purity = 100.0 * best

    return {
        "probe_forget_accuracy": probe_forget,
        "probe_retain_accuracy": probe_retain,
        "probe_chance_level": 100.0 / num_classes,
        "kmeans_nmi": nmi,
        "kmeans_forget_cluster_purity": purity,
        "kmeans_forget_prior": 100.0 * float(forget_mask.mean()),
    }
