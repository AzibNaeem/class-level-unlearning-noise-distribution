"""Experiment orchestration.

Base models and gold standards are trained once and cached on disk, then reused across
every noise family, method and magnitude. Each unlearning run writes a JSON record holding
its full configuration and every metric it produced; all tables and figures are built from
those records rather than from values carried in memory.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch

from .config import (
    CHECKPOINTS_DIR,
    DATASETS,
    DIVERGENCE_RETAIN_FRACTION,
    RESULTS_DIR,
    TRAINING_CONFIGS,
    RunRecord,
    unlearning_config,
)
from .data import DataModule, Subset
from .environment import environment_record, gpu_memory_snapshot, reset_gpu_memory_stats
from .methods import METHOD_REGISTRY
from .metrics import accuracy_battery, composite_score, layerwise_weight_distance, weight_distance
from .models import build_model, count_parameters
from .noise import NoiseSpec
from .seeding import noise_generator, set_global_seed
from .train import TrainingOutcome, clear_heartbeat, evaluate, set_heartbeat_label, train_model


class Runner:
    """Holds one dataset on-device and manages the model cache for it."""

    def __init__(self, dataset: str, device: torch.device, split_seed: int = 0, verbose: bool = True):
        self.dataset = dataset
        self.device = device
        self.verbose = verbose
        self.data = DataModule(dataset, device, split_seed)
        self.spec = DATASETS[dataset]
        self._cache: dict[str, dict] = {}
        self._original_metrics: dict[tuple, dict[str, float]] = {}

    def log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def _checkpoint_path(self, architecture: str, variant: str, seed: int, forget_classes: list[int] | None) -> Path:
        if forget_classes is None:
            name = f"{self.dataset}__{architecture}__{variant}__s{seed}__original.pt"
        else:
            classes = "-".join(str(c) for c in forget_classes)
            name = f"{self.dataset}__{architecture}__{variant}__s{seed}__gold__cls{classes}.pt"
        return CHECKPOINTS_DIR / name

    def _new_model(self, architecture: str) -> torch.nn.Module:
        return build_model(architecture, self.spec.num_classes, self.spec.channels).to(self.device)

    def get_model(
        self,
        architecture: str,
        variant: str,
        seed: int,
        forget_classes: list[int] | None = None,
        force_retrain: bool = False,
    ) -> tuple[torch.nn.Module, dict]:
        """Return a trained model, training it only if no checkpoint exists.

        ``forget_classes=None`` gives the S1 original model; otherwise the S2 gold standard
        retrained from scratch on the retain split, using the identical training recipe.
        """
        path = self._checkpoint_path(architecture, variant, seed, forget_classes)
        cache_key = str(path)
        if cache_key in self._cache and not force_retrain:
            model = self._new_model(architecture)
            model.load_state_dict(self._cache[cache_key]["state"])
            return model, self._cache[cache_key]["meta"]

        if path.exists() and not force_retrain:
            payload = torch.load(path, map_location=self.device, weights_only=False)
            model = self._new_model(architecture)
            model.load_state_dict(payload["state"])
            self._cache[cache_key] = payload
            return model, payload["meta"]

        config = TRAINING_CONFIGS[(self.dataset, variant)]
        set_global_seed(seed)
        model = self._new_model(architecture)

        if forget_classes is None:
            train_subset = self.data.train
            val_subset = self.data.val
        else:
            _, train_subset = self.data.partition(self.data.train, forget_classes)
            # A gold standard is scored on retained classes only: leaving the forgotten
            # class in the validation split would dilute its reported accuracy by the
            # class prior and make it look worse than the model it is the reference for.
            _, val_subset = self.data.partition(self.data.val, forget_classes)

        kind = "original" if forget_classes is None else f"gold(forget={forget_classes})"
        self.log(f"[train] {self.dataset}/{architecture}/{variant} seed={seed} {kind} "
                 f"-- {config.epochs} epochs on {len(train_subset)} samples")

        reset_gpu_memory_stats()
        set_heartbeat_label(
            f"{self.dataset} / {architecture} / {variant} seed {seed} — "
            + ("original" if forget_classes is None else f"gold, forgetting {forget_classes}")
        )
        try:
            outcome: TrainingOutcome = train_model(
                model, self.data, train_subset, config, seed, self.device,
                val_subset=val_subset, progress=self.verbose,
            )
        finally:
            clear_heartbeat()

        meta = {
            "dataset": self.dataset,
            "architecture": architecture,
            "variant": variant,
            "seed": seed,
            "forget_classes": forget_classes,
            "training_config": asdict(config),
            "parameters": count_parameters(model),
            "training": {
                "best_val_accuracy": outcome.best_val_accuracy,
                "final_val_accuracy": outcome.final_val_accuracy,
                "seconds": outcome.seconds,
                "epochs": outcome.epochs_run,
            },
            "test_accuracy": evaluate(model, self.data, self.data.test),
            "environment": environment_record(),
            **gpu_memory_snapshot(),
        }
        meta["history"] = outcome.history

        payload = {"state": {k: v.cpu() for k, v in model.state_dict().items()}, "meta": meta}
        torch.save(payload, path)
        self._cache[cache_key] = payload
        self.log(f"[train] done in {outcome.seconds / 60:.1f} min -- "
                 f"val {outcome.best_val_accuracy:.2f}%  test {meta['test_accuracy']:.2f}%")
        return model, meta

    def run_unlearning(
        self,
        experiment: str,
        architecture: str,
        method: str,
        forget_classes: list[int],
        seed: int,
        subset_index: int,
        noise_spec: NoiseSpec | None = None,
        base_variant: str = "converged",
        gold_meta: dict | None = None,
        overwrite: bool = False,
        calibrated: bool = True,
    ) -> RunRecord:
        """Execute one unlearning run and persist its record."""
        config = unlearning_config(self.dataset, architecture, calibrated)
        spec = noise_spec or NoiseSpec("gaussian", 1.0)

        record = RunRecord(
            experiment=experiment,
            dataset=self.dataset,
            architecture=architecture,
            method=method,
            noise_family=spec.label if noise_spec is not None else None,
            sigma=spec.sigma if noise_spec is not None else None,
            forget_classes=forget_classes,
            seed=seed,
            subset_index=subset_index,
            base_variant=base_variant,
        )
        destination = RESULTS_DIR / f"{record.run_id}.json"
        if destination.exists() and not overwrite:
            return record

        original_model, original_meta = self.get_model(architecture, base_variant, seed)
        original_state = {k: v.clone() for k, v in original_model.state_dict().items()}

        # The original model's accuracies depend only on (architecture, variant, seed,
        # forget set), not on the noise family, method or magnitude. Evaluating the full
        # battery costs about as much as the unlearning run itself, so it is computed once
        # per configuration and reused across every run that shares it.
        metrics_key = (architecture, base_variant, seed, tuple(forget_classes))
        if metrics_key not in self._original_metrics:
            self._original_metrics[metrics_key] = accuracy_battery(
                original_model, self.data, forget_classes
            )
        original_metrics = self._original_metrics[metrics_key]

        model = self._new_model(architecture)
        model.load_state_dict(original_state)

        retain_sub: Subset = self.data.retain_subset(
            forget_classes, seed, config.retain_subset_size, config.retain_per_class
        )

        set_global_seed(seed)
        noise_gen = noise_generator(seed + 1000 * subset_index, self.device)
        batch_gen = torch.Generator(device=self.device)
        batch_gen.manual_seed(seed * 13 + subset_index)

        reset_gpu_memory_stats()
        started = time.perf_counter()
        try:
            outcome = METHOD_REGISTRY[method](
                model, self.data, retain_sub, forget_classes, spec, config, noise_gen, batch_gen, self.device
            )
        except (RuntimeError, ValueError) as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            record.save()
            return record
        total_seconds = time.perf_counter() - started

        unlearned_metrics = accuracy_battery(model, self.data, forget_classes)
        unlearned_state = model.state_dict()

        record.config = {
            "unlearning": asdict(config),
            "noise": asdict(spec) if noise_spec is not None else None,
            "calibrated_impair_lr": calibrated,
            "retain_subset_size": len(retain_sub),
            "num_forget_classes": len(forget_classes),
            "original_test_accuracy": original_meta["test_accuracy"],
            "parameters": original_meta["parameters"],
        }
        record.timings = {
            **outcome.timings,
            "total_unlearn_seconds": total_seconds,
            "original_training_seconds": original_meta["training"]["seconds"],
        }
        if gold_meta is not None:
            record.timings["gold_training_seconds"] = gold_meta["training"]["seconds"]
            record.timings["speedup_over_retraining"] = gold_meta["training"]["seconds"] / max(total_seconds, 1e-9)

        record.metrics = {
            **{f"original_{k}": v for k, v in original_metrics.items()},
            **unlearned_metrics,
            "weight_distance": weight_distance(original_state, unlearned_state),
            "noise_steps": outcome.noise_steps_run,
            **outcome.noise_statistics,
        }
        record.metrics["retain_accuracy_drop"] = (
            original_metrics["retain_accuracy"] - unlearned_metrics["retain_accuracy"]
        )

        if gold_meta is not None:
            record.metrics["gold_retain_accuracy"] = gold_meta["gold_metrics"]["retain_accuracy"]
            record.metrics["gold_forget_accuracy"] = gold_meta["gold_metrics"]["forget_accuracy"]
            record.metrics["gap_to_gold_retain"] = (
                unlearned_metrics["retain_accuracy"] - gold_meta["gold_metrics"]["retain_accuracy"]
            )
            record.metrics["gap_to_gold_test_retain"] = (
                unlearned_metrics["test_retain_accuracy"] - gold_meta["gold_metrics"]["test_retain_accuracy"]
            )

        record.diverged = (
            unlearned_metrics["retain_accuracy"]
            < DIVERGENCE_RETAIN_FRACTION * original_metrics["retain_accuracy"]
        )
        record.environment = {**environment_record(), **gpu_memory_snapshot()}
        record.config["layerwise_weight_distance"] = layerwise_weight_distance(
            original_state, unlearned_state
        )
        record.save()
        return record

    def gold_standard(
        self, architecture: str, variant: str, seed: int, forget_classes: list[int]
    ) -> dict:
        """Train (or load) the retrained reference model and attach its metrics."""
        model, meta = self.get_model(architecture, variant, seed, forget_classes)
        if "gold_metrics" not in meta:
            meta["gold_metrics"] = accuracy_battery(model, self.data, forget_classes)
            path = self._checkpoint_path(architecture, variant, seed, forget_classes)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            payload["meta"] = meta
            torch.save(payload, path)
            self._cache[str(path)] = payload
        return meta
