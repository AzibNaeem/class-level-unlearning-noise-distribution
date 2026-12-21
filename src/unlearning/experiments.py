"""Definitions of the ten experiments, E1 to E10.

Each function is independent and idempotent: a run whose JSON record already exists is
skipped, so an interrupted sweep resumes rather than restarting. The grid follows the
tiered design of the methodology chapter, with the forget protocol of Rizwan et al.:
five class subsets per multi-class setting, and five different forget classes in the
single-class setting so that a noise effect can be separated from a class effect.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict

import torch

from .config import (
    DEFAULT_SIGMA,
    NOISE_FAMILIES,
    RESULTS_DIR,
    SIGMA_GRID,
    SPARSE_IMPULSE_P_GRID,
    RunRecord,
    unlearning_config,
)
from .data import forget_class_subsets
from .environment import environment_record, select_device
from .metrics import relearn_time
from .models import build_model
from .noise import NoiseSpec, radial_spectrum, sample_noise, tensor_statistics
from .probes import head_bias_diagnostics, membership_inference, representation_probes
from .runner import Runner
from .seeding import noise_generator, set_global_seed

SEEDS_PRIMARY = [0, 1, 2]
SEEDS_SECONDARY = [0, 1]
SUBSETS_PRIMARY = 5
SUBSETS_SECONDARY = 3


def _specs(sigma: float) -> list[NoiseSpec]:
    return [NoiseSpec(family, sigma) for family in NOISE_FAMILIES]


def experiment_1_reproduction(runner: Runner, architectures: list[str]) -> int:
    """E1: reproduce the reference paper's CIFAR-10 table on paper-matched base models.

    Runs USI(F)R and DNF alongside FineTune, NegGrad and UNSIR with Gaussian noise at the
    reference setting, so that our numbers can be placed beside the published ones.
    """
    count = 0
    spec = NoiseSpec("gaussian", DEFAULT_SIGMA)
    for architecture in architectures:
        for forget_count in (1, 2, 3, 6):
            subsets = forget_class_subsets(runner.spec.num_classes, forget_count, SUBSETS_PRIMARY, seed=0)
            for subset_index, forget_classes in enumerate(subsets):
                for method in ("finetune", "neggrad", "unsir", "usifr", "dnf"):
                    noise_spec = spec if method in ("unsir", "usifr", "dnf") else None
                    runner.run_unlearning(
                        "E1_reproduction", architecture, method, forget_classes,
                        seed=0, subset_index=subset_index,
                        noise_spec=noise_spec, base_variant="paper_matched",
                        calibrated=False,
                    )
                    count += 1
    return count


def experiment_2_core_sweep(runner: Runner, architecture: str = "resnet18") -> int:
    """E2: the core noise sweep. 7 families x 4 magnitudes x 2 methods x 5 classes x 3 seeds."""
    count = 0
    for seed in SEEDS_PRIMARY:
        subsets = forget_class_subsets(runner.spec.num_classes, 1, SUBSETS_PRIMARY, seed)
        gold_cache = {}
        for subset_index, forget_classes in enumerate(subsets):
            if seed == 0:
                key = tuple(forget_classes)
                if key not in gold_cache:
                    gold_cache[key] = runner.gold_standard(architecture, "converged", 0, forget_classes)
            gold_meta = gold_cache.get(tuple(forget_classes))
            for sigma, family, method in itertools.product(SIGMA_GRID, NOISE_FAMILIES, ("usifr", "dnf")):
                runner.run_unlearning(
                    "E2_core_sweep", architecture, method, forget_classes,
                    seed=seed, subset_index=subset_index,
                    noise_spec=NoiseSpec(family, sigma), gold_meta=gold_meta,
                )
                count += 1
    return count


def experiment_3_sparsity(runner: Runner, architecture: str = "resnet18", sigma: float = DEFAULT_SIGMA) -> int:
    """E3: sparsity sub-ablation for the sparse-impulse family."""
    count = 0
    for seed in SEEDS_PRIMARY:
        subsets = forget_class_subsets(runner.spec.num_classes, 1, SUBSETS_PRIMARY, seed)
        for subset_index, forget_classes in enumerate(subsets):
            for p, method in itertools.product(SPARSE_IMPULSE_P_GRID, ("usifr", "dnf")):
                runner.run_unlearning(
                    "E3_sparsity", architecture, method, forget_classes,
                    seed=seed, subset_index=subset_index,
                    noise_spec=NoiseSpec("sparse_impulse", sigma, sparse_p=p),
                )
                count += 1
    return count


def experiment_4_multiclass(runner: Runner, architectures: list[str], sigma: float) -> int:
    """E4: multi-class forgetting across two architectures at the best magnitude."""
    count = 0
    for architecture in architectures:
        for seed in SEEDS_PRIMARY:
            for forget_count in (2, 3, 6):
                # E4 is a robustness check on E2's finding rather than the finding itself,
                # so it uses the secondary subset count, and one retrained reference per
                # (architecture, forget-set size) rather than two: the gap to gold is
                # reported as a mean over families, and a second reference costs a full
                # training run for a second decimal place.
                subsets = forget_class_subsets(runner.spec.num_classes, forget_count, SUBSETS_SECONDARY, seed)
                for subset_index, forget_classes in enumerate(subsets):
                    gold_meta = (
                        runner.gold_standard(architecture, "converged", 0, forget_classes)
                        if seed == 0 and subset_index == 0
                        else None
                    )
                    for family, method in itertools.product(NOISE_FAMILIES, ("usifr", "dnf")):
                        runner.run_unlearning(
                            "E4_multiclass", architecture, method, forget_classes,
                            seed=seed, subset_index=subset_index,
                            noise_spec=NoiseSpec(family, sigma), gold_meta=gold_meta,
                        )
                        count += 1
    return count


def experiment_5_cross_dataset(
    runner: Runner, architectures: list[str], forget_counts: tuple[int, ...], sigma: float
) -> int:
    """E5: generalisation to other datasets and architectures."""
    count = 0
    for architecture in architectures:
        for seed in SEEDS_SECONDARY:
            for forget_count in forget_counts:
                subsets = forget_class_subsets(runner.spec.num_classes, forget_count, SUBSETS_SECONDARY, seed)
                for subset_index, forget_classes in enumerate(subsets):
                    gold_meta = (
                        runner.gold_standard(architecture, "converged", 0, forget_classes)
                        if seed == 0 and subset_index == 0
                        else None
                    )
                    for family, method in itertools.product(NOISE_FAMILIES, ("usifr", "dnf")):
                        runner.run_unlearning(
                            "E5_cross_dataset", architecture, method, forget_classes,
                            seed=seed, subset_index=subset_index,
                            noise_spec=NoiseSpec(family, sigma), gold_meta=gold_meta,
                        )
                        count += 1
    return count


def experiment_6_residual_information(
    runner: Runner,
    architecture: str,
    sigma: float,
    forget_counts: tuple[int, ...] = (1, 6),
    seeds: list[int] | None = None,
) -> int:
    """E6: privacy and residual-information probes on the unlearned models.

    Each configuration is re-executed so the probes see the actual unlearned weights, and
    the same probes are run on the original model and the gold standard for reference.
    """
    seeds = seeds or [0]
    count = 0
    config = unlearning_config(runner.dataset, architecture)

    for seed in seeds:
        for forget_count in forget_counts:
            subsets = forget_class_subsets(runner.spec.num_classes, forget_count, SUBSETS_SECONDARY, seed)
            for subset_index, forget_classes in enumerate(subsets):
                original_model, _ = runner.get_model(architecture, "converged", seed)
                original_state = {k: v.clone() for k, v in original_model.state_dict().items()}

                reference = {
                    "original": {
                        **membership_inference(original_model, runner.data, forget_classes, seed),
                        **representation_probes(original_model, runner.data, forget_classes, seed),
                    }
                }
                if seed == 0 and subset_index == 0:
                    gold_meta = runner.gold_standard(architecture, "converged", 0, forget_classes)
                    gold_model, _ = runner.get_model(architecture, "converged", 0, forget_classes)
                    reference["gold"] = {
                        **membership_inference(gold_model, runner.data, forget_classes, seed),
                        **representation_probes(gold_model, runner.data, forget_classes, seed),
                    }
                    del gold_meta, gold_model

                for family, method in itertools.product(NOISE_FAMILIES, ("usifr", "dnf")):
                    spec = NoiseSpec(family, sigma)
                    record = RunRecord(
                        experiment="E6_residual_information",
                        dataset=runner.dataset, architecture=architecture, method=method,
                        noise_family=spec.label, sigma=sigma, forget_classes=forget_classes,
                        seed=seed, subset_index=subset_index, base_variant="converged",
                    )
                    if (RESULTS_DIR / f"{record.run_id}.json").exists():
                        continue

                    model = build_model(architecture, runner.spec.num_classes, runner.spec.channels).to(runner.device)
                    model.load_state_dict(original_state)
                    retain_sub = runner.data.retain_subset(
                        forget_classes, seed, config.retain_subset_size, config.retain_per_class
                    )
                    set_global_seed(seed)
                    noise_gen = noise_generator(seed + 1000 * subset_index, runner.device)
                    batch_gen = torch.Generator(device=runner.device)
                    batch_gen.manual_seed(seed * 13 + subset_index)

                    from .methods import METHOD_REGISTRY

                    METHOD_REGISTRY[method](
                        model, runner.data, retain_sub, forget_classes, spec, config,
                        noise_gen, batch_gen, runner.device,
                    )

                    record.config = {"noise": asdict(spec), "reference_probes": reference}
                    record.metrics = {
                        **membership_inference(model, runner.data, forget_classes, seed),
                        **head_bias_diagnostics(model, runner.data, forget_classes, original_state),
                        **representation_probes(model, runner.data, forget_classes, seed),
                    }
                    record.environment = environment_record()
                    record.save()
                    count += 1
    return count


def experiment_7_relearn_time(
    runner: Runner, architectures: list[str], sigma: float, forget_count: int = 1, seed: int = 0
) -> int:
    """E7: epochs of fine-tuning needed to recover the forgotten class, right-censored."""
    count = 0
    config_subsets = SUBSETS_SECONDARY
    for architecture in architectures:
        config = unlearning_config(runner.dataset, architecture)
        subsets = forget_class_subsets(runner.spec.num_classes, forget_count, config_subsets, seed)
        for subset_index, forget_classes in enumerate(subsets):
            original_model, _ = runner.get_model(architecture, "converged", seed)
            original_state = {k: v.clone() for k, v in original_model.state_dict().items()}
            from .metrics import accuracy_battery

            target = accuracy_battery(original_model, runner.data, forget_classes)["forget_accuracy"]

            for family, method in itertools.product(NOISE_FAMILIES, ("usifr", "dnf")):
                spec = NoiseSpec(family, sigma)
                record = RunRecord(
                    experiment="E7_relearn_time", dataset=runner.dataset, architecture=architecture,
                    method=method, noise_family=spec.label, sigma=sigma,
                    forget_classes=forget_classes, seed=seed, subset_index=subset_index,
                    base_variant="converged",
                )
                if (RESULTS_DIR / f"{record.run_id}.json").exists():
                    continue

                model = build_model(architecture, runner.spec.num_classes, runner.spec.channels).to(runner.device)
                model.load_state_dict(original_state)
                retain_sub = runner.data.retain_subset(
                    forget_classes, seed, config.retain_subset_size, config.retain_per_class
                )
                set_global_seed(seed)
                noise_gen = noise_generator(seed + 1000 * subset_index, runner.device)
                batch_gen = torch.Generator(device=runner.device)
                batch_gen.manual_seed(seed * 13 + subset_index)

                from .methods import METHOD_REGISTRY

                METHOD_REGISTRY[method](
                    model, runner.data, retain_sub, forget_classes, spec, config,
                    noise_gen, batch_gen, runner.device,
                )
                post = accuracy_battery(model, runner.data, forget_classes)
                record.metrics = {
                    **post,
                    "relearn_target_accuracy": target,
                    **relearn_time(model, runner.data, forget_classes, target, config, seed),
                }
                record.config = {"noise": asdict(spec)}
                record.environment = environment_record()
                record.save()
                count += 1
    return count


def experiment_8_noise_diagnostics(runner: Runner, architecture: str = "resnet18", sigma: float = DEFAULT_SIGMA) -> dict:
    """E8: statistics of the sampled tensor, and of the tensor after USI(F)R optimises it.

    Tests the reference paper's observation that learned and random noise look alike: if
    optimisation erases the distributional differences, that explains any method asymmetry.
    """
    from .methods import build_noise, optimise_noise

    device = runner.device
    config = unlearning_config(runner.dataset, architecture)
    model, _ = runner.get_model(architecture, "converged", 0)
    forget_classes = [0]
    diagnostics = {}

    for family in NOISE_FAMILIES:
        spec = NoiseSpec(family, sigma)
        generator = noise_generator(0, device)
        noise, labels = build_noise(spec, runner.data, config, forget_classes, generator, device)
        optimised, _ = optimise_noise(model, noise, labels, config, runner.spec.num_classes)
        diagnostics[spec.label] = {
            "sampled": tensor_statistics(noise),
            "optimised": tensor_statistics(optimised),
            "sampled_spectrum": radial_spectrum(noise),
            "optimised_spectrum": radial_spectrum(optimised),
            "l2_shift": torch.norm(optimised - noise).item(),
            "relative_l2_shift": (torch.norm(optimised - noise) / torch.norm(noise)).item(),
        }

    path = RESULTS_DIR / f"E8_noise_diagnostics__{runner.dataset}__{architecture}__sig{sigma}.json"
    path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def experiment_9_alpha_sensitivity(
    runner: Runner, architecture: str = "resnet18", sigma: float = DEFAULT_SIGMA
) -> int:
    """E9: sensitivity of USI(F)R to the noise regularisation weight alpha.

    The reference paper's Appendix C reports this sweep for Gaussian noise; here it is run
    for every family, to check that the fixed alpha is not favouring one of them.
    """
    import dataclasses

    from .methods import METHOD_REGISTRY

    count = 0
    base_config = unlearning_config(runner.dataset, architecture)
    subsets = forget_class_subsets(runner.spec.num_classes, 1, SUBSETS_SECONDARY, seed=0)

    for alpha in (10.0, 1.0, 0.1, 0.01, 0.001, 0.0):
        config = dataclasses.replace(base_config, noise_alpha=alpha)
        for subset_index, forget_classes in enumerate(subsets):
            for family in NOISE_FAMILIES:
                spec = NoiseSpec(family, sigma)
                record = RunRecord(
                    experiment=f"E9_alpha{alpha}", dataset=runner.dataset, architecture=architecture,
                    method="usifr", noise_family=spec.label, sigma=sigma,
                    forget_classes=forget_classes, seed=0, subset_index=subset_index,
                    base_variant="converged",
                )
                if (RESULTS_DIR / f"{record.run_id}.json").exists():
                    continue

                original_model, _ = runner.get_model(architecture, "converged", 0)
                model = build_model(architecture, runner.spec.num_classes, runner.spec.channels).to(runner.device)
                model.load_state_dict(original_model.state_dict())
                retain_sub = runner.data.retain_subset(
                    forget_classes, 0, config.retain_subset_size, config.retain_per_class
                )
                set_global_seed(0)
                noise_gen = noise_generator(1000 * subset_index, runner.device)
                batch_gen = torch.Generator(device=runner.device)
                batch_gen.manual_seed(subset_index)

                METHOD_REGISTRY["usifr"](
                    model, runner.data, retain_sub, forget_classes, spec, config,
                    noise_gen, batch_gen, runner.device,
                )
                from .metrics import accuracy_battery

                record.metrics = accuracy_battery(model, runner.data, forget_classes)
                record.config = {"noise": asdict(spec), "noise_alpha": alpha}
                record.environment = environment_record()
                record.save()
                count += 1
    return count


def experiment_10_qualitative(
    runner: Runner,
    architecture: str = "resnet18",
    sigma: float = DEFAULT_SIGMA,
    forget_class: int = 3,
    families: tuple[str, ...] = ("gaussian", "structured_lowfreq"),
) -> int:
    """E10: the qualitative and inference-cost artefacts.

    Produces what the accuracy tables cannot: where the forgotten images are sent once the
    class is gone, whether the class survives in the representation after it has vanished
    from the predictions, which individual predictions changed and which did not, and
    whether unlearning alters inference cost. Each artefact is written as a JSON payload so
    the figures are built from recorded data like every other figure in the report.
    """
    from .methods import METHOD_REGISTRY
    from .metrics import accuracy_battery, inference_benchmark
    from .probes import feature_embedding
    from .qualitative import collect_examples, retain_class_damage
    from .train import confusion_matrix

    config = unlearning_config(runner.dataset, architecture)
    forget_classes = [forget_class]
    num_classes = runner.spec.num_classes
    count = 0

    original_model, original_meta = runner.get_model(architecture, "converged", 0)
    original_state = {k: v.clone() for k, v in original_model.state_dict().items()}

    payload = {
        "dataset": runner.dataset,
        "architecture": architecture,
        "forget_classes": forget_classes,
        "sigma": sigma,
        "parameters": original_meta["parameters"],
        "original": {
            "metrics": accuracy_battery(original_model, runner.data, forget_classes),
            "confusion": confusion_matrix(original_model, runner.data, runner.data.test, num_classes),
            "inference": inference_benchmark(original_model, runner.data, runner.data.test),
        },
        "variants": {},
        "environment": environment_record(),
    }

    coordinates, labels = feature_embedding(original_model, runner.data, seed=0)
    payload["original"]["embedding"] = {
        "coordinates": coordinates.tolist(), "labels": labels.tolist()
    }

    for method in ("dnf", "usifr"):
        for family in families:
            spec = NoiseSpec(family, sigma)
            model = build_model(architecture, num_classes, runner.spec.channels).to(runner.device)
            model.load_state_dict(original_state)
            retain_sub = runner.data.retain_subset(
                forget_classes, 0, config.retain_subset_size, config.retain_per_class)
            set_global_seed(0)
            batch_gen = torch.Generator(device=runner.device)
            batch_gen.manual_seed(0)
            METHOD_REGISTRY[method](
                model, runner.data, retain_sub, forget_classes, spec, config,
                noise_generator(0, runner.device), batch_gen, runner.device,
            )

            forget_test, _ = runner.data.partition(runner.data.test, forget_classes)
            examples = collect_examples(
                original_model, model, runner.data, forget_test, forget_class)
            coordinates, labels = feature_embedding(model, runner.data, seed=0)

            payload["variants"][f"{method}/{spec.label}"] = {
                "method": method,
                "noise_family": spec.label,
                "metrics": accuracy_battery(model, runner.data, forget_classes),
                "confusion": confusion_matrix(model, runner.data, runner.data.test, num_classes),
                "inference": inference_benchmark(model, runner.data, runner.data.test),
                "embedding": {"coordinates": coordinates.tolist(), "labels": labels.tolist()},
                "examples": {
                    category: [asdict(example) for example in items]
                    for category, items in examples.items()
                },
                "retain_damage": retain_class_damage(
                    original_model, model, runner.data, forget_classes, num_classes),
            }
            del model
            count += 1

    path = RESULTS_DIR / f"E10_qualitative__{runner.dataset}__{architecture}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return count
