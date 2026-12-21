"""Generate the experiments-and-results notebook.

The notebook is written from this script so that it can be regenerated deterministically and
kept under version control as source rather than as JSON with embedded outputs. Executing it
with nbconvert produces the delivered artefact, with every output coming from a real run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks" / "experiments_and_results.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Does the Noise Matter?
## Class-Level Machine Unlearning Under Different Noise Distributions

This notebook is the executable record of the experimental phase. It reproduces the two
unlearning methods of Rizwan et al. (2026) — USI(F)R and DNF — with the sampling
distribution of the noise tensor exposed as a controlled variable, and evaluates seven
variance-matched noise families across three datasets and three architectures.

The experimental logic lives in the `unlearning` package under `src/`; this notebook
configures it, runs it, and turns the resulting records into the tables and figures that
appear in the report. Keeping the logic in modules rather than in cells is what lets the
same code path be used by the notebook, the command-line driver and the report builder.

**Reproducibility.** Every run writes a JSON record containing its full configuration, its
metrics and the hardware it ran on. Training checkpoints are cached, so re-executing this
notebook reuses the models rather than retraining them. Set `RUN_FULL_GRID = True` in
Section 10 to re-execute the sweep from scratch; on the hardware reported in Section 1 that
takes the better part of a day, which is why the cached path is the default.
""")

md("## 1. Environment and dependency setup")

code(r"""
import sys, subprocess
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print("project root:", PROJECT_ROOT)
print("python:", sys.version.split()[0])
""")

code(r"""
from unlearning.environment import environment_record, select_device

DEVICE = select_device()
ENVIRONMENT = environment_record()

for key, value in ENVIRONMENT.items():
    print(f"{key:>18}: {value}")

assert DEVICE.type == "cuda", "A CUDA device is required to reproduce the reported timings."
""")

md("## 2. Imports and configuration")

code(r"""
import itertools, json, time
import numpy as np
import pandas as pd
import torch

from unlearning import analysis, viz
from unlearning.config import (
    DATASETS, NOISE_FAMILIES, SIGMA_GRID, DEFAULT_SIGMA, SPARSE_IMPULSE_P_GRID,
    TRAINING_CONFIGS, UNLEARNING_CONFIGS, unlearning_config, RELEARN_EPOCH_CAP,
    RESULTS_DIR, FIGURES_DIR, TABLES_DIR, CHECKPOINTS_DIR,
)
from unlearning.data import DataModule, forget_class_subsets
from unlearning.models import build_model, count_parameters
from unlearning.noise import NoiseSpec, sample_noise, tensor_statistics, radial_spectrum, EXCESS_KURTOSIS
from unlearning.runner import Runner
from unlearning.seeding import set_global_seed, noise_generator

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
viz.apply_style()

SEEDS = [0, 1, 2]
PRIMARY_DATASET = "cifar10"
PRIMARY_ARCHITECTURE = "resnet18"

print("noise families:", NOISE_FAMILIES)
print("magnitude grid:", SIGMA_GRID)
print("seeds:", SEEDS)
""")

md(r"""
### Unlearning hyperparameters

These are taken from the reference paper and are **not re-tuned per noise family**. Tuning
each family separately would confound the shape of the distribution with the quality of its
tuning; the question being asked is what happens when the Gaussian sampler is replaced inside
an existing, already-tuned pipeline.
""")

code(r"""
rows = []
for (dataset, architecture), cfg in UNLEARNING_CONFIGS.items():
    calibrated = unlearning_config(dataset, architecture)
    rows.append({
        "dataset": dataset, "architecture": architecture,
        "paper impair lr": cfg.impair_lr, "calibrated impair lr": calibrated.impair_lr,
        "repair lr": cfg.repair_lr,
        "batch": cfg.batch_size, "repair epochs": cfg.repair_epochs,
        "noise batches": cfg.noise_batches,
        "retain subset": cfg.retain_subset_size or f"{cfg.retain_per_class}/class",
    })
pd.DataFrame(rows)
""")

md("## 3. Dataset loading")

code(r"""
data = DataModule(PRIMARY_DATASET, DEVICE)
print(f"{PRIMARY_DATASET}:  train {len(data.train):,}  val {len(data.val):,}  test {len(data.test):,}")
print(f"normalisation mean: {data.mean.flatten().tolist()}")
print(f"normalisation std:  {data.std.flatten().tolist()}")
print("\nStatistics are computed on the training split only, so no test information reaches training.")
""")

md("## 4. Dataset inspection")

code(r"""
summary = []
for name, spec in DATASETS.items():
    module = data if name == PRIMARY_DATASET else DataModule(name, DEVICE)
    counts = torch.bincount(module.train.labels, minlength=spec.num_classes)
    summary.append({
        "dataset": name, "classes": spec.num_classes, "channels": spec.channels,
        "image": f"{spec.image_size}x{spec.image_size}",
        "train": len(module.train), "val": len(module.val), "test": len(module.test),
        "min/class": int(counts.min()), "max/class": int(counts.max()),
    })
    if name != PRIMARY_DATASET:
        del module
        torch.cuda.empty_cache()
pd.DataFrame(summary)
""")

md(r"""
The `min/class` and `max/class` columns confirm the splits stay class-balanced after the
stratified validation carve-out. Balance matters here because it guarantees that forgetting
class 0 and forgetting class 7 remove the same amount of data, so any difference between
noise families cannot be attributed to forget-set size.
""")

code(r"""
import matplotlib.pyplot as plt

CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
fig, axes = plt.subplots(2, 5, figsize=(9, 3.8))
for cls, ax in enumerate(axes.flatten()):
    idx = (data.train.labels == cls).nonzero()[0].item()
    ax.imshow(data.train.images[idx].permute(1, 2, 0).cpu().numpy())
    ax.set_title(CIFAR10_CLASSES[cls], fontsize=8)
    ax.axis("off")
fig.suptitle("CIFAR-10: one training example per class", y=1.02)
plt.tight_layout(); plt.show()
""")

md("## 5. Data preparation: forget/retain partitions and the repair subset")

code(r"""
cfg = unlearning_config(PRIMARY_DATASET, PRIMARY_ARCHITECTURE)
example_forget = [3]

forget_train, retain_train = data.partition(data.train, example_forget)
forget_test, retain_test = data.partition(data.test, example_forget)
retain_sub = data.retain_subset(example_forget, seed=0,
                                total_size=cfg.retain_subset_size,
                                per_class=cfg.retain_per_class)

print(f"forget class       : {example_forget} ({CIFAR10_CLASSES[example_forget[0]]})")
print(f"D_forget (train)   : {len(forget_train):,}")
print(f"D_retain (train)   : {len(retain_train):,}")
print(f"D_retain_sub       : {len(retain_sub):,}  <- used by impair and repair")
print(f"D_test,f / D_test,r: {len(forget_test):,} / {len(retain_test):,}")
print(f"\nretain-subset class histogram: {torch.bincount(retain_sub.labels, minlength=10).tolist()}")
""")

md(r"""
The retain subset is fixed per seed and reused across every noise family, so the repair step
is identical between families. This matters because repair is shared by both methods and
would otherwise be a second, uncontrolled source of variation.

### Forget-set protocol

Following the reference paper, multi-class settings draw five random class subsets and report
their mean. The single-class case is extended to five *different* forget classes rather than
one, since a single class would leave a noise effect inseparable from a class effect.
""")

code(r"""
protocol = []
for count in (1, 2, 3, 6):
    for seed in SEEDS:
        protocol.append({"forget count": count, "seed": seed,
                         "subsets": forget_class_subsets(10, count, 5, seed)})
pd.DataFrame(protocol).head(12)
""")

md("## 6. Noise families: definition and verification")

md(r"""
Seven families are compared. All are zero-mean with standard deviation matched to $\sigma$,
expressed in normalised input units so the same value means the same thing on colour and
grayscale data. The families span three properties of the sampled tensor: **tail weight**,
**sparsity**, and **spatial correlation**.

Two families cannot meet the target variance analytically and are rescaled empirically after
construction: `student_t`, because clipping at $\pm4\sigma$ removes tail mass and lowers the
variance, and `structured_lowfreq`, because bilinear upsampling correlates neighbouring
pixels and shrinks the variance by a resolution-dependent amount.
""")

code(r"""
generator = noise_generator(0, DEVICE)
verification = []
for family in NOISE_FAMILIES:
    spec = NoiseSpec(family, 1.0)
    tensor = sample_noise(spec, (256, 3, 32, 32), generator, DEVICE)
    stats = tensor_statistics(tensor)
    expected = EXCESS_KURTOSIS.get(family, 1.0 / spec.sparse_p - 3.0)
    verification.append({
        "family": spec.label,
        "realised sigma": round(stats["std"], 4),
        "realised mean": round(stats["mean"], 5),
        "measured kurtosis": round(stats["excess_kurtosis"], 3),
        "theoretical": expected,
        "zero fraction": round(stats["fraction_zero"], 4),
    })
pd.DataFrame(verification)
""")

md(r"""
Every family hits the target $\sigma = 1.0$ to four decimal places, and the measured excess
kurtosis matches theory for all but Student-$t$. That gap is a direct consequence of the
$\pm4\sigma$ clip the methodology mandates: clipping removes exactly the tail mass that
produces Student-$t$'s high kurtosis. The realised value, not the theoretical one, describes
the tensor the model actually sees, so the realised value is what is reported.
""")

code(r"""
for family in ("gaussian", "structured_lowfreq", "rademacher"):
    tensor = sample_noise(NoiseSpec(family, 1.0), (64, 3, 32, 32), generator, DEVICE)
    profile = radial_spectrum(tensor, bins=8)
    share = profile[0] / sum(profile)
    print(f"{family:<22} lowest-frequency band carries {share:6.1%} of spectral power")
""")

code(r"""
samples = {}
for family in NOISE_FAMILIES:
    spec = NoiseSpec(family, 1.0)
    samples[spec.label] = sample_noise(spec, (8, 3, 32, 32), noise_generator(0, DEVICE), DEVICE).cpu().numpy()
viz.plot_noise_exemplars(samples)
plt.show()
""")

md("## 7. Model and baseline initialisation")

code(r"""
architecture_summary = []
for architecture in ("resnet18", "allcnn", "mobilenetv2"):
    model = build_model(architecture, 10, 3).to(DEVICE)
    params = count_parameters(model)
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 32, device=DEVICE))
        features = model.features(torch.randn(2, 3, 32, 32, device=DEVICE))
    architecture_summary.append({
        "architecture": architecture,
        "parameters": f"{params['total']:,}",
        "feature dim": features.shape[1],
        "output dim": logits.shape[1],
    })
    del model
torch.cuda.empty_cache()
pd.DataFrame(architecture_summary)
""")

md("## 8. Experimental configuration")

md(r"""
The grid is tiered: depth on the primary configuration, breadth elsewhere. Unlearning runs
take seconds each, so the cost is dominated by training the original models and the retrained
gold standards.
""")

code(r"""
grid = pd.DataFrame([
    {"experiment": "E1 reproduction",   "configuration": "CIFAR-10, ResNet-18 + AllCNN (paper-matched)",
     "varied": "5 methods x 4 forget counts x 5 subsets", "runs": 200},
    {"experiment": "E2 core sweep",     "configuration": "CIFAR-10, ResNet-18",
     "varied": "7 noises x 4 sigmas x 2 methods x 5 classes x 3 seeds", "runs": 840},
    {"experiment": "E3 sparsity",       "configuration": "CIFAR-10, ResNet-18",
     "varied": "3 sparsity levels x 2 methods x 5 classes x 3 seeds", "runs": 90},
    {"experiment": "E4 multi-class",    "configuration": "CIFAR-10, ResNet-18 + AllCNN",
     "varied": "7 noises x 2 methods x 3 counts x 5 subsets x 3 seeds x 2 archs", "runs": 1260},
    {"experiment": "E5 cross-dataset",  "configuration": "CIFAR-100 (R18, MNetV2), F-MNIST (R18)",
     "varied": "7 noises x 2 methods x counts x 3 subsets x 2 seeds", "runs": 840},
    {"experiment": "E6 residual info",  "configuration": "CIFAR-10, ResNet-18",
     "varied": "7 noises x 2 methods x 2 forget counts", "runs": 112},
    {"experiment": "E7 relearn time",   "configuration": "CIFAR-10, ResNet-18 + AllCNN",
     "varied": "7 noises x 2 methods x 3 classes x 2 archs", "runs": 84},
    {"experiment": "E8 noise diagnostics", "configuration": "CIFAR-10, ResNet-18",
     "varied": "7 noises, sampled vs optimised", "runs": 7},
    {"experiment": "E9 alpha sensitivity", "configuration": "CIFAR-10, ResNet-18",
     "varied": "6 alphas x 7 noises x 3 classes", "runs": 126},
])
grid
""")

md("## 9. Training the original models and gold standards")

md(r"""
S1 trains each architecture on the full training split. S2 retrains from scratch on the
retain split only, using an **identical** recipe and seed, so that any difference between an
original model and its gold standard comes from the removed class rather than from the
training configuration.

Gold standards are shared across every noise family and method, and are trained at seed 0
only. The *gap to gold standard* metric is therefore measured against a single-seed
reference; this is stated explicitly rather than implying a seed-matched comparison.
""")

code(r"""
runner = Runner(PRIMARY_DATASET, DEVICE, verbose=True)
original_model, original_meta = runner.get_model(PRIMARY_ARCHITECTURE, "converged", seed=0)

print(f"test accuracy      : {original_meta['test_accuracy']:.2f}%")
print(f"best val accuracy  : {original_meta['training']['best_val_accuracy']:.2f}%")
print(f"training time      : {original_meta['training']['seconds'] / 60:.1f} min")
print(f"trainable parameters: {original_meta['parameters']['trainable']:,}")
""")

code(r"""
histories = {}
for seed in SEEDS:
    _, meta = runner.get_model(PRIMARY_ARCHITECTURE, "converged", seed=seed)
    histories[f"seed {seed}"] = meta["history"]
viz.plot_training_curves(histories, "fig_training_curves",
                         "Original model training (CIFAR-10 / ResNet-18)")
plt.show()
""")

md("## 10. The unlearning procedures")

md(r"""
Both algorithms follow the reference paper exactly. The only modification is that the line
sampling the noise tensor takes a distribution argument instead of being fixed to
$\mathcal{N}(0,1)$. The cell below runs one configuration of each method so the mechanism is
visible before the full sweep.
""")

code(r"""
from unlearning.methods import METHOD_REGISTRY
from unlearning.metrics import accuracy_battery, weight_distance

demo_forget = [3]
demo_spec = NoiseSpec("gaussian", DEFAULT_SIGMA)
base_state = {k: v.clone() for k, v in original_model.state_dict().items()}
before = accuracy_battery(original_model, data, demo_forget)
print(f"original model   ->  Acc_f {before['forget_accuracy']:6.2f}%   Acc_r {before['retain_accuracy']:6.2f}%\n")

demo_rows = []
for method in ("usifr", "dnf"):
    model = build_model(PRIMARY_ARCHITECTURE, 10, 3).to(DEVICE)
    model.load_state_dict(base_state)
    sub = data.retain_subset(demo_forget, 0, cfg.retain_subset_size, cfg.retain_per_class)
    set_global_seed(0)
    batch_gen = torch.Generator(device=DEVICE); batch_gen.manual_seed(0)
    outcome = METHOD_REGISTRY[method](model, data, sub, demo_forget, demo_spec, cfg,
                                      noise_generator(0, DEVICE), batch_gen, DEVICE)
    after = accuracy_battery(model, data, demo_forget)
    demo_rows.append({
        "method": method, "Acc_f": round(after["forget_accuracy"], 2),
        "Acc_r": round(after["retain_accuracy"], 2),
        "test Acc_r": round(after["test_retain_accuracy"], 2),
        "W_D": round(weight_distance(base_state, model.state_dict()), 2),
        "noise s": round(outcome.timings["noise_seconds"], 3),
        "impair s": round(outcome.timings["impair_seconds"], 3),
        "repair s": round(outcome.timings["repair_seconds"], 3),
    })
pd.DataFrame(demo_rows)
""")

md(r"""
The `noise s` column is the structural difference between the two methods: USI(F)R pays for
optimising the noise tensor, DNF does not. Everything downstream of that step is identical.

### Executing the full grid

The sweep is driven from `scripts/run_experiments.py`, which is the same code path this
notebook uses. Runs are idempotent — a configuration whose JSON record already exists is
skipped — so an interrupted sweep resumes rather than restarting.
""")

code(r"""
RUN_FULL_GRID = False   # set True to re-execute the sweep from scratch (hours of GPU time)

if RUN_FULL_GRID:
    import subprocess
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiments.py"),
                    "--stage", "all"], check=True)
else:
    print(f"Using cached records in {RESULTS_DIR}")

records = analysis.load_records()
records["family_base"] = records["noise_family"].fillna("none").str.split("(").str[0]
print(f"{len(records):,} run records loaded")
print(records.groupby('experiment').size().to_string())
""")

md("## 11. Evaluation: reproduction against the published results")

code(r"""
e1 = records[records["experiment"].str.startswith("E1")]
reproduction = analysis.aggregate(
    e1, ["architecture", "num_forget_classes", "method"],
    ["retain_accuracy", "forget_accuracy", "total_unlearn_seconds"])
reproduction.round(2)
""")

md("## 12. Quantitative results: the core noise sweep")

code(r"""
e2 = records[records["experiment"].str.startswith("E2")]
sweep = analysis.aggregate(e2, ["method", "family_base", "sigma"],
                           ["forget_accuracy", "retain_accuracy", "test_retain_accuracy",
                            "weight_distance", "total_unlearn_seconds"])
sweep.round(2)
""")

code(r"""
viz.plot_sigma_sweep(sweep, "retain_accuracy", "retain accuracy (%)", "fig_sigma_retain",
                     "Retained-class accuracy against noise magnitude, by family and method")
plt.show()
viz.plot_sigma_sweep(sweep, "forget_accuracy", "forget accuracy (%)", "fig_sigma_forget",
                     "Forget-class accuracy against noise magnitude, by family and method")
plt.show()
""")

md("## 13. Comparative analysis and statistical testing")

md(r"""
Each family is compared to the Gaussian baseline with a Wilcoxon signed-rank test on matched
(seed, forget class) pairs, so two families are always compared on identical forget sets and
retain subsets. Effect size is the matched-pairs rank-biserial correlation, reported alongside
the $p$-value rather than instead of it, and a Holm correction is applied across the six
families within each method.
""")

code(r"""
best_sigma = (sweep[sweep["forget_accuracy_mean"] < 1.0]
              .groupby("sigma")["retain_accuracy_mean"].mean().idxmax())
print(f"best magnitude by retain accuracy among configurations reaching Acc_f < 1%: sigma = {best_sigma}")

panel = e2[e2["sigma"] == best_sigma].copy()
panel["noise_family"] = panel["family_base"]
stats = analysis.paired_comparison(panel, "retain_accuracy", baseline="gaussian",
                                   group_columns=["method"])
stats.round(4)
""")

code(r"""
grouped = analysis.aggregate(panel, ["method", "family_base"],
                             ["forget_accuracy", "retain_accuracy", "weight_distance",
                              "total_unlearn_seconds", "noise_seconds", "impair_seconds",
                              "repair_seconds"])
viz.plot_family_bars(grouped, "retain_accuracy", "retain accuracy (%)", "fig_family_retain",
                     f"Retained-class accuracy by noise family (sigma={best_sigma})",
                     reference_value=float(e2["original_retain_accuracy"].mean()),
                     reference_label="original model")
plt.show()
viz.plot_tradeoff(grouped, "fig_tradeoff", f"Forgetting against utility (sigma={best_sigma})")
plt.show()
""")

md("## 14. Residual information: does the class survive the output layer?")

code(r"""
e6 = records[records["experiment"].str.startswith("E6")]
residual = analysis.aggregate(e6, ["method", "family_base"],
                              ["mia_score", "probe_forget_accuracy", "kmeans_forget_cluster_purity",
                               "forget_bias_shift", "bias_stability_coefficient",
                               "bias_restored_forget_accuracy"])
residual.round(2)
""")

code(r"""
viz.plot_residual_information(residual, "fig_residual_information",
                              "Residual class information after unlearning",
                              chance_probe=10.0, prior=10.0)
plt.show()
""")

md("## 15. Qualitative evaluation")

code(r"""
from unlearning.qualitative import collect_examples, grad_cam, retain_class_damage

unlearned = build_model(PRIMARY_ARCHITECTURE, 10, 3).to(DEVICE)
unlearned.load_state_dict(base_state)
sub = data.retain_subset(demo_forget, 0, cfg.retain_subset_size, cfg.retain_per_class)
set_global_seed(0)
bg = torch.Generator(device=DEVICE); bg.manual_seed(0)
METHOD_REGISTRY["dnf"](unlearned, data, sub, demo_forget, demo_spec, cfg,
                       noise_generator(0, DEVICE), bg, DEVICE)

examples = collect_examples(original_model, unlearned, data, forget_test, demo_forget[0])
for category, items in examples.items():
    print(f"\n{category}  ({len(items)} shown)")
    for e in items:
        print(f"  idx {e.index:5d}  pred {CIFAR10_CLASSES[e.predicted_before]:>10s} -> "
              f"{CIFAR10_CLASSES[e.predicted_after]:<10s}  "
              f"p(forget) {e.forget_confidence_before:.3f} -> {e.forget_confidence_after:.3f}")
""")

md(r"""
The three categories are selected by a fixed rule — largest confidence drop, smallest
confidence drop, and any sample still predicted as the forget class — so that unsuccessful
cases appear alongside successful ones and the selection cannot be tuned to flatter a family.
""")

code(r"""
damage = retain_class_damage(original_model, unlearned, data, demo_forget, 10)
pd.DataFrame([{"class": CIFAR10_CLASSES[c], "accuracy change (pp)": round(v, 2)}
              for c, v in sorted(damage.items(), key=lambda kv: kv[1])])
""")

md("## 16. Computational performance")

code(r"""
timing = analysis.aggregate(panel, ["method", "family_base"],
                            ["noise_seconds", "impair_seconds", "repair_seconds",
                             "total_unlearn_seconds", "speedup_over_retraining"])
timing["label"] = timing["method"].map(viz.METHOD_LABELS) + "\n" + timing["family_base"].map(viz.FAMILY_LABELS)
viz.plot_timing_breakdown(timing, "fig_timing", "Unlearning cost by stage, noise family and method")
plt.show()
timing.round(3)
""")

md("## 17. Results summary")

code(r"""
summary_rows = []
for method in ("usifr", "dnf"):
    block = grouped[grouped["method"] == method]
    best = block.loc[block["retain_accuracy_mean"].idxmax()]
    worst = block.loc[block["retain_accuracy_mean"].idxmin()]
    summary_rows.append({
        "method": viz.METHOD_LABELS[method],
        "best family": viz.FAMILY_LABELS[best["family_base"]],
        "best Acc_r": round(best["retain_accuracy_mean"], 2),
        "worst family": viz.FAMILY_LABELS[worst["family_base"]],
        "worst Acc_r": round(worst["retain_accuracy_mean"], 2),
        "spread (pp)": round(best["retain_accuracy_mean"] - worst["retain_accuracy_mean"], 2),
        "families differing from Gaussian": int(
            stats[(stats["method"] == method)]["significant"].sum()) if not stats.empty else 0,
    })
pd.DataFrame(summary_rows)
""")

code(r"""
print(f"Records analysed : {len(records):,}")
print(f"Diverged runs    : {int(records['diverged'].sum())} "
      f"({100 * records['diverged'].mean():.2f}% of all runs)")
print(f"Failed runs      : {int(records['error'].notna().sum())}")
print(f"Hardware         : {ENVIRONMENT['gpu_name']}")
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]},
}

DESTINATION.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, str(DESTINATION))
print(f"wrote {DESTINATION}  ({len(cells)} cells)")
