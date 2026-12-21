"""Build every table and figure in the results chapter from the saved run records.

No number in the report is entered by hand: this script is the only producer of the
LaTeX table fragments under report/tables and the figures under experiments/figures.
Each builder is guarded, so the script runs against a partial result set and simply
reports which artefacts it could not yet produce.
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlearning import analysis, viz  # noqa: E402
from unlearning.config import (  # noqa: E402
    DEFAULT_SIGMA,
    FIGURES_DIR,
    NOISE_FAMILIES,
    RESULTS_DIR,
    TABLES_DIR,
    DATASETS,
)
from unlearning.noise import NoiseSpec, sample_noise  # noqa: E402
from unlearning.seeding import noise_generator  # noqa: E402

REPORT_TABLES = Path(__file__).resolve().parents[1] / "report" / "tables"
REPORT_TABLES.mkdir(parents=True, exist_ok=True)

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

CHEAP_METRICS = [
    "forget_accuracy", "retain_accuracy", "test_forget_accuracy", "test_retain_accuracy",
    "weight_distance", "total_unlearn_seconds", "noise_seconds", "impair_seconds",
    "repair_seconds", "retain_accuracy_drop", "gap_to_gold_retain", "speedup_over_retraining",
]
PROBE_METRICS = [
    "mia_score", "probe_forget_accuracy", "probe_retain_accuracy",
    "kmeans_forget_cluster_purity", "kmeans_nmi", "bias_stability_coefficient",
    "forget_bias_shift", "bias_restored_forget_accuracy",
]

built: list[str] = []
skipped: list[str] = []


def _record(name: str, ok: bool) -> None:
    (built if ok else skipped).append(name)


def _with_family_base(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["family_base"] = frame["noise_family"].fillna("none").str.split("(").str[0]
    return frame


def _save_table(text: str, filename: str) -> None:
    (REPORT_TABLES / filename).write_text(text, encoding="utf-8")


def _calibration_payload() -> dict | None:
    """The calibration record, whether or not the sweep ran to completion.

    Three tables draw the hardware fingerprint, the noise verification and the measured
    training costs from this file. Requiring the complete record drops all three from the
    report when the partial one holds exactly the same fields.
    """
    for name in ("calibration.json", "calibration_partial.json"):
        path = RESULTS_DIR / name
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
    return None


def table_environment() -> bool:
    payload = _calibration_payload()
    if not payload:
        return False
    env = payload["environment"]
    rows = [
        ("GPU", f"{env.get('gpu_name')} ({env.get('gpu_memory_gb')} GB)"),
        ("GPU driver", env.get("driver_version") or "--"),
        ("CPU", env.get("processor") or "--"),
        ("Operating system", env.get("platform")),
        ("Python", env.get("python")),
        ("PyTorch / torchvision", f"{env.get('torch')} / {env.get('torchvision')}"),
        ("CUDA / cuDNN", f"{env.get('cuda_version')} / {env.get('cudnn_version')}"),
    ]
    frame = pd.DataFrame(rows, columns=["Component", "Specification"])
    _save_table(analysis.latex_table(
        frame, "Hardware and software environment in which every reported measurement was taken.",
        "tab:environment", column_format="ll"), "environment.tex")
    return True


def table_noise_verification() -> bool:
    payload = _calibration_payload()
    if not payload:
        return False
    rows = []
    for entry in payload["noise_verification"]:
        family_base = entry["family"].split("(")[0]
        rows.append({
            "Noise family": viz.FAMILY_LABELS.get(family_base, entry["family"]),
            "Realised $\\sigma$": entry["std"],
            "Realised mean": entry["mean"],
            "Exc. kurtosis": entry["excess_kurtosis"],
            "Theoretical": entry["expected_excess_kurtosis"],
            "Zero frac.": entry["fraction_zero"],
        })
    frame = pd.DataFrame(rows)
    note = ("Measured on a $256\\times3\\times32\\times32$ draw at target $\\sigma=1.0$; "
            "theoretical excess kurtosis is the unclipped value. Student-$t$ departs because "
            "the $\\pm4\\sigma$ clip removes the tail mass that generates it, and the clipped "
            "value is the one used throughout this chapter. Structured low-frequency noise "
            "shows a smaller residual, consistent with a single draw of spatially correlated "
            "noise having fewer effective independent samples than an i.i.d.\\ family of the "
            "same size.")
    _save_table(analysis.latex_table(
        frame, "Verification of the variance-matched noise samplers.",
        "tab:noise_verification", column_format="lrrrrr", precision=3, note=note),
        "noise_verification.tex")
    return True


def table_training_cost() -> bool:
    payload = _calibration_payload()
    if not payload:
        return False
    rows = []
    for entry in payload["training_measurements"]:
        rows.append({
            "Dataset": entry["dataset"].replace("_", "-"),
            "Architecture": entry["architecture"],
            "Parameters": f"{entry['parameters']:,}",
            "s / epoch": entry["seconds_per_epoch"],
            "Epochs": entry["converged_epochs"],
            "Total (min)": entry["converged_minutes"],
        })
    frame = pd.DataFrame(rows)
    _save_table(analysis.latex_table(
        frame, "Measured training cost per model on the hardware of Table~\\ref{tab:environment}.",
        "tab:training_cost", column_format="llrrrr"), "training_cost.tex")
    return True


def _format_rate(value: float) -> str:
    """Impair rates span 6.5e-4 to 0.5, so a fixed precision loses the small ones entirely."""
    number = float(value)
    if number == 0:
        return "0"
    if number < 0.01:
        return f"{number:.5f}".rstrip("0")
    return f"{number:g}"


def table_operating_point() -> bool:
    """The calibrated impair rate and repair budget beside the published settings."""
    path = RESULTS_DIR / "operating_point.json"
    if not path.exists():
        return False
    entries = json.loads(path.read_text(encoding="utf-8"))

    rows = []
    for key, entry in entries.items():
        dataset, architecture = key.split("/")
        published = entry["paper_retain_subset_size"] or f"{entry['paper_retain_per_class']}/class"
        rows.append({
            "Dataset": dataset,
            "Architecture": architecture,
            "Published $\\eta_i$": _format_rate(entry["paper_impair_lr"]),
            "Published repair": f"{published}, {entry['paper_repair_epochs']} ep",
            "Calibrated $\\eta_i$": entry["impair_lr"],
            "Calibrated repair": f"{entry['retain_per_class']}/class, {entry['repair_epochs']} ep",
            "Steps": entry["repair_steps"],
            "$Acc_f$": f"{entry['selected_test_forget_accuracy']:.2f}",
            "$Acc_r$": f"{entry['selected_test_retain_accuracy']:.2f}",
            "$\\Delta$ orig.": f"{entry['selected_retain_gap']:+.2f}",
        })
    table = pd.DataFrame(rows)
    unreached = [k for k, e in entries.items() if not e["target_reached"]]
    note = ("Selected on the Gaussian baseline at $\\sigma=1$ over a grid of six impair rates, "
            "two repair-set sizes and four repair-epoch counts, on forget classes disjoint from "
            "every evaluation subset. $Acc_f$ and $Acc_r$ are test-split accuracies at the "
            "selected point and $\\Delta$ orig.\\ is the retained-accuracy gap to the original "
            "model.")
    if unreached:
        note += (" The target was not reachable on " + ", ".join(unreached)
                 + "; those rows report the point of minimum forget accuracy at which the "
                   "network still classifies.")
    _save_table(analysis.latex_table(
        table, "Calibrated unlearning operating points beside the published settings.",
        "tab:operating", column_format="ll" + "r" * (len(table.columns) - 2), note=note),
        "operating_point.tex")
    return True


def table_reproduction() -> bool:
    frame = _with_family_base(analysis.load_records("E1"))
    if frame.empty:
        return False
    grouped = analysis.aggregate(
        frame, ["architecture", "num_forget_classes", "method"],
        ["test_retain_accuracy", "test_forget_accuracy", "total_unlearn_seconds"])

    rows = []
    for (architecture, count), block in grouped.groupby(["architecture", "num_forget_classes"]):
        indexed = block.set_index("method")
        row = {"Architecture": architecture, "$|\\mathcal{Y}_f|$": int(count)}
        for method, label in (("finetune", "FineTune"), ("neggrad", "NegGrad"),
                              ("unsir", "UNSIR"), ("usifr", "USI(F)R"), ("dnf", "DNF")):
            if method in indexed.index:
                r = indexed.loc[method, "test_retain_accuracy_mean"]
                f = indexed.loc[method, "test_forget_accuracy_mean"]
                row[f"{label} $Acc_r$"] = r
                row[f"{label} $Acc_f$"] = f
        rows.append(row)
    table = pd.DataFrame(rows)
    note = ("Mean over five class subsets on paper-matched base models. Accuracies are measured "
            "on the held-out test split, which is the quantity Rizwan et al. report, so that the "
            "numbers are directly comparable with their Table~1.")
    _save_table(analysis.latex_table(
        table, "Reproduction of the reference results on CIFAR-10 (E1).",
        "tab:reproduction", column_format="lr" + "r" * (len(table.columns) - 2), note=note),
        "reproduction.tex")
    return True


def table_core_sweep(experiment: str = "E2", slug: str = "core_sweep",
                     label: str = "tab:core_sweep", tag: str = "E2") -> bool:
    frame = _with_family_base(analysis.load_records(experiment))
    if frame.empty:
        return False

    best_sigma = _best_sigma(frame)
    panel = frame[frame["sigma"] == best_sigma]
    grouped = analysis.aggregate(panel, ["method", "family_base"], CHEAP_METRICS)

    rows = []
    for method in ("usifr", "dnf"):
        block = grouped[grouped["method"] == method].set_index("family_base")
        for family in NOISE_FAMILIES:
            if family not in block.index:
                continue
            entry = block.loc[family]
            rows.append({
                "Method": viz.METHOD_LABELS[method],
                "Noise family": viz.FAMILY_LABELS[family],
                "Test $Acc_f$ (\\%)": f"{entry['test_forget_accuracy_mean']:.2f} $\\pm$ {np.nan_to_num(entry['test_forget_accuracy_std']):.2f}",
                "Train $Acc_f$ (\\%)": f"{entry['forget_accuracy_mean']:.2f} $\\pm$ {np.nan_to_num(entry['forget_accuracy_std']):.2f}",
                "Test $Acc_r$ (\\%)": f"{entry['test_retain_accuracy_mean']:.2f} $\\pm$ {np.nan_to_num(entry['test_retain_accuracy_std']):.2f}",
                "$W_D$": f"{entry['weight_distance_mean']:.2f} $\\pm$ {np.nan_to_num(entry['weight_distance_std']):.2f}",
                "Time (s)": f"{entry['total_unlearn_seconds_mean']:.2f}",
                "Div.\\ rate": f"{entry['divergence_rate']:.2f}",
            })
    table = pd.DataFrame(rows)

    # Bolding the highest retain accuracy marks the row that forgets least: a family
    # that barely perturbs the network keeps the most retain accuracy. The lowest forget
    # accuracy within each method is the quantity this study is actually about.
    bold = []
    if not table.empty:
        forget = np.array([float(v.split("$")[0]) for v in table["Test $Acc_f$ (\\%)"]])
        methods = table["Method"].to_numpy()
        for method in np.unique(methods):
            index = np.where(methods == method)[0]
            bold.append(int(index[np.argmin(forget[index])]))
    note = (f"CIFAR-10 / ResNet-18, $|\\mathcal{{Y}}_f|=1$, $\\sigma={best_sigma}$, the "
            "magnitude at which every subsequent experiment is run. Mean $\\pm$ standard "
            "deviation over three seeds and five forget classes (15 runs per row). Lowest "
            "forget accuracy within each method in bold.")
    _save_table(analysis.latex_table(
        table, f"Noise families at the operating magnitude ($\\sigma={best_sigma}$), "
               f"CIFAR-10 / ResNet-18 ({tag}).",
        label, column_format="llrrrrrr", bold_rows=bold, note=note), f"{slug}.tex")
    return True


def table_statistics(experiment: str = "E2", slug: str = "statistics",
                     label: str = "tab:statistics", tag: str = "E2",
                     marginal: bool = False) -> bool:
    """Wilcoxon tests of each family against Gaussian.

    With ``marginal`` the magnitude is folded into the pairing key instead of being held
    fixed, which raises the matched-pair count from 15 to 60 and tests the family main
    effect rather than its effect at one magnitude.
    """
    frame = _with_family_base(analysis.load_records(experiment))
    if frame.empty:
        return False
    best_sigma = _best_sigma(frame)
    panel = (frame if marginal else frame[frame["sigma"] == best_sigma]).rename(
        columns={"family_base": "fam"})
    panel["noise_family"] = panel["fam"]
    pair_columns = ["seed", "subset_index", "forget_key"] + (["sigma"] if marginal else [])

    blocks = []
    for metric, metric_label in (("test_retain_accuracy", "Test $Acc_r$"),
                                 ("test_forget_accuracy", "Test $Acc_f$"),
                                 ("weight_distance", "$W_D$")):
        result = analysis.paired_comparison(panel, metric, baseline="gaussian",
                                            group_columns=["method"],
                                            pair_columns=pair_columns)
        if result.empty:
            continue
        result["metric_label"] = metric_label
        blocks.append(result)
    if not blocks:
        return False

    combined = pd.concat(blocks, ignore_index=True)
    table = pd.DataFrame({
        "Method": combined["method"].map(viz.METHOD_LABELS),
        "Metric": combined["metric_label"],
        "Noise family": combined["noise_family"].map(viz.FAMILY_LABELS),
        "$n$": combined["n_pairs"],
        "Gaussian": combined["baseline_mean"],
        "Family": combined["family_mean"],
        "$\\Delta$": combined["difference"],
        "$r$": combined["rank_biserial"],
        "$p_{\\text{holm}}$": combined["p_holm"].map(lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}"),
        "Sig.": combined["significant"].map({True: "yes", False: "no"}),
    })
    if marginal:
        scope = ("matched (seed, forget class, magnitude) pairs, so the test addresses the "
                 "family main effect rather than its effect at one magnitude")
        caption = (f"Paired comparison of each noise family against the Gaussian baseline, "
                   f"pooled over magnitude ({tag}).")
    else:
        scope = (f"matched (seed, forget class) pairs at $\\sigma={best_sigma}$")
        caption = (f"Paired comparison of each noise family against the Gaussian baseline "
                   f"at $\\sigma={best_sigma}$ ({tag}).")
    note = (f"Wilcoxon signed-rank test against the Gaussian baseline on {scope}; "
            "$r$ is the matched-pairs rank-biserial correlation. Holm correction is applied "
            "across the six families within each method and metric.")
    _save_table(analysis.latex_table(
        table, caption, label, column_format="lllrrrrrrl", note=note), f"{slug}.tex")
    return True


def table_residual_information() -> bool:
    frame = _with_family_base(analysis.load_records("E6"))
    if frame.empty:
        return False
    grouped = analysis.aggregate(frame, ["method", "family_base"], PROBE_METRICS)
    rows = []
    for method in ("usifr", "dnf"):
        block = grouped[grouped["method"] == method].set_index("family_base")
        for family in NOISE_FAMILIES:
            if family not in block.index:
                continue
            entry = block.loc[family]
            rows.append({
                "Method": viz.METHOD_LABELS[method],
                "Noise family": viz.FAMILY_LABELS[family],
                "MIA (\\%)": entry.get("mia_score_mean", np.nan),
                "Probe $Acc_f$ (\\%)": entry.get("probe_forget_accuracy_mean", np.nan),
                "$k$-means purity (\\%)": entry.get("kmeans_forget_cluster_purity_mean", np.nan),
                "Bias shift": entry.get("forget_bias_shift_mean", np.nan),
                "BSC": entry.get("bias_stability_coefficient_mean", np.nan),
                "Bias-restored $Acc_f$": entry.get("bias_restored_forget_accuracy_mean", np.nan),
            })
    table = pd.DataFrame(rows)
    note = ("MIA is the percentage of forget samples the attack calls non-members; a retrained "
            "model is the target. Probe accuracy is a linear classifier on penultimate features "
            "(chance $=10$\\%). Bias-restored $Acc_f$ re-inserts the original forget-class head "
            "bias into the unlearned model: a high value means the forgetting was a head-bias effect.")
    _save_table(analysis.latex_table(
        table, "Privacy and residual-information probes (E6).",
        "tab:residual", column_format="llrrrrrr", note=note), "residual_information.tex")
    return True


def table_relearn() -> bool:
    frame = _with_family_base(analysis.load_records("E7"))
    if frame.empty:
        return False
    grouped = frame.groupby(["architecture", "method", "family_base"]).agg(
        epochs_mean=("relearn_epochs", "mean"),
        epochs_std=("relearn_epochs", "std"),
        censored=("relearn_censored", "mean"),
        runs=("relearn_epochs", "count"),
    ).reset_index()

    rows = []
    for _, entry in grouped.iterrows():
        value = (f"$>${entry['epochs_mean']:.0f}" if entry["censored"] >= 1.0
                 else f"{entry['epochs_mean']:.1f} $\\pm$ {np.nan_to_num(entry['epochs_std']):.1f}")
        rows.append({
            "Architecture": entry["architecture"],
            "Method": viz.METHOD_LABELS[entry["method"]],
            "Noise family": viz.FAMILY_LABELS.get(entry["family_base"], entry["family_base"]),
            "Relearn epochs $R_t$": value,
            "Censored": f"{entry['censored'] * 100:.0f}\\%",
            "Runs": int(entry["runs"]),
        })
    table = pd.DataFrame(rows)
    note = ("Epochs of fine-tuning on the forget data needed to regain the original model's "
            "forget accuracy, right-censored at 110 epochs. A censored entry is shown as "
            "$>$110, matching how the reference paper reports its own ceiling.")
    _save_table(analysis.latex_table(
        table, "Relearn time by noise family (E7).", "tab:relearn",
        column_format="lllrrr", note=note), "relearn.tex")
    return True


DATASET_NAMES = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fashion_mnist': 'Fashion-MNIST'}


def table_cross_dataset() -> bool:
    frame = _with_family_base(analysis.load_records("E5"))
    if frame.empty:
        return False

    # The forget-set size must stay a dimension of the table rather than be averaged
    # over. On Fashion-MNIST a single forgotten class is driven to 0.05 per cent while
    # six are driven only to 23 per cent, so a mean over both describes neither
    # condition and would read as a moderate failure where there are in fact one clean
    # success and one clear limitation.
    frame = frame.copy()
    frame["n_forget"] = frame["forget_classes"].map(len)

    # retain_accuracy_drop is recorded on the training split, and placing it beside two
    # test-split columns under one heading would silently mix the two conventions. The
    # drop is therefore recomputed on the test split, which is what the neighbouring
    # columns report.
    frame["test_retain_drop"] = (
        frame["original_test_retain_accuracy"] - frame["test_retain_accuracy"])

    keys = ["dataset", "n_forget", "method", "family_base"]
    grouped = analysis.aggregate(
        frame, keys,
        ["test_forget_accuracy", "test_retain_accuracy", "test_retain_drop"])
    counts = frame.groupby(keys).size().rename("n").reset_index()
    grouped = grouped.merge(counts, on=keys)

    rows = []
    for _, entry in grouped.iterrows():
        rows.append({
            "Dataset": DATASET_NAMES.get(entry["dataset"], entry["dataset"]),
            "$|\\mathcal{Y}_f|$": int(entry["n_forget"]),
            "Method": viz.METHOD_LABELS[entry["method"]],
            "Noise family": viz.FAMILY_LABELS.get(entry["family_base"], entry["family_base"]),
            "$n$": int(entry["n"]),
            "Test $Acc_f$ (\\%)": entry["test_forget_accuracy_mean"],
            "Test $Acc_r$ (\\%)": entry["test_retain_accuracy_mean"],
            "$\\Delta Acc_r$": entry["test_retain_drop_mean"],
        })
    table = pd.DataFrame(rows)

    # The caption must describe what the table contains rather than what the experiment
    # was designed to contain: an interrupted E5 leaves a subset of the datasets, and a
    # caption promising cross-dataset generalisation over a single dataset misleads.
    datasets = sorted(frame["dataset"].unique())
    names = ", ".join(DATASET_NAMES.get(d, d) for d in datasets)
    scope = "Cross-dataset generalisation (E5)" if len(datasets) > 1 else (
        f"Noise families on {names} (E5)")
    note = ("ResNet-18 at the calibrated operating point of each dataset. Each cell is a "
            "mean over two seeds and three disjoint forget-class subsets, so a complete "
            "cell holds six runs; $n$ reports how many are present. "
            f"{len(frame)} of 252 planned runs are included. "
            "$\\Delta Acc_r$ is the test-split retain accuracy of the original model "
            "minus that of the unlearned model, so a larger value is a larger loss of "
            "utility on the classes that were kept.")
    _save_table(analysis.latex_table(
        table, scope, "tab:cross_dataset", column_format="lrllrrrr", note=note),
        "cross_dataset.tex")
    return True


def _best_sigma(frame: pd.DataFrame) -> float:
    """The operating magnitude that the single-magnitude tables are reported at.

    This is the magnitude every stage after E2 runs at, so the headline table and the
    downstream experiments describe one configuration rather than two. It is deliberately
    a fixed choice and not a selection over outcomes: choosing the magnitude that most
    flatters a table and then reporting that table as the result would make the sweep a
    selection effect. The dependence on magnitude is reported over the full grid in the
    RQ3 figures instead.
    """
    available = sorted(float(value) for value in frame["sigma"].unique())
    if not available:
        return float(DEFAULT_SIGMA)
    return min(available, key=lambda value: abs(value - DEFAULT_SIGMA))


def figure_noise_exemplars() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = noise_generator(0, device)
    samples = {}
    for family in NOISE_FAMILIES:
        spec = NoiseSpec(family, 1.0)
        tensor = sample_noise(spec, (8, 3, 32, 32), generator, device)
        samples[spec.label] = tensor.cpu().numpy()
    viz.plot_noise_exemplars(samples)
    return True


def figure_sigma_sweep() -> bool:
    frame = _with_family_base(analysis.load_records("E2"))
    if frame.empty:
        return False
    grouped = analysis.aggregate(frame, ["method", "family_base", "sigma"],
                                 ["forget_accuracy", "retain_accuracy", "weight_distance"])
    viz.plot_sigma_sweep(grouped, "retain_accuracy", "retain accuracy (%)",
                         "fig_sigma_retain",
                         "Retained-class accuracy against noise magnitude, by family and method")
    viz.plot_sigma_sweep(grouped, "forget_accuracy", "forget accuracy (%)",
                         "fig_sigma_forget",
                         "Forget-class accuracy against noise magnitude, by family and method")
    return True


def figure_family_comparison() -> bool:
    frame = _with_family_base(analysis.load_records("E2"))
    if frame.empty:
        return False
    best_sigma = _best_sigma(frame)
    panel = frame[frame["sigma"] == best_sigma]
    grouped = analysis.aggregate(panel, ["method", "family_base"], CHEAP_METRICS)
    original = frame["original_retain_accuracy"].mean() if "original_retain_accuracy" in frame else None

    viz.plot_family_bars(grouped, "retain_accuracy", "retain accuracy (%)",
                         "fig_family_retain",
                         f"Retained-class accuracy by noise family ($\\sigma={best_sigma}$)",
                         reference_value=original, reference_label="original model")
    viz.plot_family_bars(grouped, "weight_distance", "weight distance $W_D$",
                         "fig_family_weight_distance",
                         f"Parameter movement by noise family ($\\sigma={best_sigma}$)")
    viz.plot_tradeoff(grouped, "fig_tradeoff",
                      f"Forgetting against utility ($\\sigma={best_sigma}$)")
    return True


def figure_residual() -> bool:
    frame = _with_family_base(analysis.load_records("E6"))
    if frame.empty:
        return False
    grouped = analysis.aggregate(frame, ["method", "family_base"], PROBE_METRICS)
    num_classes = DATASETS["cifar10"].num_classes
    prior = 100.0 / num_classes
    viz.plot_residual_information(grouped, "fig_residual_information",
                                  "Residual class information after unlearning",
                                  chance_probe=100.0 / num_classes, prior=prior)
    return True


CLASS_NAMES = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"],
    "fashion_mnist": ["t-shirt", "trouser", "pullover", "dress", "coat",
                      "sandal", "shirt", "sneaker", "bag", "ankle boot"],
}


def _qualitative_payload() -> dict | None:
    matches = sorted(RESULTS_DIR.glob("E10_qualitative__*.json"))
    if not matches:
        return None
    return json.loads(matches[0].read_text(encoding="utf-8"))


def figure_confusion() -> bool:
    payload = _qualitative_payload()
    if not payload:
        return False
    names = CLASS_NAMES.get(payload["dataset"]) or [
        str(i) for i in range(len(payload["original"]["confusion"]))]
    matrices = {"Original model": payload["original"]["confusion"]}
    for key, variant in payload["variants"].items():
        matrices[f"{viz.METHOD_LABELS[variant['method']]}, {viz.FAMILY_LABELS.get(variant['noise_family'], variant['noise_family'])}"] = \
            variant["confusion"]
    forget = ", ".join(names[c] for c in payload["forget_classes"])
    viz.plot_confusion_matrices(
        matrices, names, "fig_confusion",
        f"Where the forgotten class goes: confusion before and after unlearning ({forget})")
    return True


def figure_feature_space() -> bool:
    payload = _qualitative_payload()
    if not payload:
        return False
    names = CLASS_NAMES.get(payload["dataset"]) or [
        str(i) for i in range(DATASETS[payload["dataset"]].num_classes)]

    def unpack(entry: dict) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(entry["coordinates"], dtype=float),
                np.asarray(entry["labels"], dtype=int))

    embeddings = {"Original model": unpack(payload["original"]["embedding"])}
    for variant in payload["variants"].values():
        label = f"{viz.METHOD_LABELS[variant['method']]}, {viz.FAMILY_LABELS.get(variant['noise_family'], variant['noise_family'])}"
        embeddings[label] = unpack(variant["embedding"])
    viz.plot_feature_space(
        embeddings, payload["forget_classes"], names, "fig_feature_space",
        "Penultimate-layer representation before and after unlearning")
    return True


def table_inference_cost() -> bool:
    payload = _qualitative_payload()
    if not payload:
        return False

    def cells(name: str, block: dict) -> dict:
        inference = block["inference"]
        return {
            "Model": name,
            "Parameters": f"{payload['parameters']['total']:,}",
            "$\\mu$s / image": f"{inference['inference_ms_per_image'] * 1000:.1f}",
            "Images / s": f"{inference['inference_images_per_second']:,.0f}",
        }

    rows = [cells("Original", payload["original"])]
    for variant in payload["variants"].values():
        rows.append(cells(
            f"{viz.METHOD_LABELS[variant['method']]}, {viz.FAMILY_LABELS.get(variant['noise_family'], variant['noise_family'])}", variant))

    batch = payload["original"]["inference"]["inference_batch_size"]
    samples = payload["original"]["inference"]["inference_samples"]
    note = (f"Forward-pass cost over the full {samples:,}-image test split at batch size "
            f"{batch}, measured after warm-up. Unlearning modifies weights only, so the "
            "architecture and parameter count are unchanged by construction and any "
            "difference between rows is measurement noise.")
    _save_table(analysis.latex_table(
        pd.DataFrame(rows), "Inference cost and model size before and after unlearning.",
        "tab:inference", column_format="lrrr", note=note), "inference_cost.tex")
    return True


def figure_timing() -> bool:
    frame = _with_family_base(analysis.load_records("E2"))
    if frame.empty:
        return False
    best_sigma = _best_sigma(frame)
    panel = frame[frame["sigma"] == best_sigma]
    grouped = analysis.aggregate(panel, ["method", "family_base"],
                                 ["noise_seconds", "impair_seconds", "repair_seconds"])
    grouped["label"] = (grouped["method"].map(viz.METHOD_LABELS) + "\n"
                        + grouped["family_base"].map(viz.FAMILY_LABELS))
    viz.plot_timing_breakdown(grouped, "fig_timing",
                              "Unlearning cost by stage, noise family and method")
    return True


def main() -> None:
    viz.apply_style()
    builders = [
        ("environment table", table_environment),
        ("noise verification table", table_noise_verification),
        ("training cost table", table_training_cost),
        ("operating point table", table_operating_point),
        ("reproduction table", table_reproduction),
        ("core sweep table", table_core_sweep),
        ("statistics table", table_statistics),
        ("marginal statistics table",
         partial(table_statistics, slug="statistics_marginal",
                 label="tab:statistics_marginal", marginal=True)),
        ("published-budget sweep table",
         partial(table_core_sweep, experiment="P1", slug="core_sweep_published",
                 label="tab:core_sweep_published", tag="P1")),
        ("published-budget statistics table",
         partial(table_statistics, experiment="P1", slug="statistics_published",
                 label="tab:statistics_published", tag="P1", marginal=True)),
        ("residual information table", table_residual_information),
        ("relearn table", table_relearn),
        ("cross-dataset table", table_cross_dataset),
        ("noise exemplar figure", figure_noise_exemplars),
        ("sigma sweep figures", figure_sigma_sweep),
        ("family comparison figures", figure_family_comparison),
        ("residual information figure", figure_residual),
        ("confusion matrix figure", figure_confusion),
        ("feature space figure", figure_feature_space),
        ("inference cost table", table_inference_cost),
        ("timing figure", figure_timing),
    ]
    for name, builder in builders:
        try:
            _record(name, bool(builder()))
        except Exception as exc:  # noqa: BLE001 - report, do not abort the whole build
            skipped.append(f"{name} [{type(exc).__name__}: {exc}]")

    print("built:")
    for name in built:
        print(f"  + {name}")
    if skipped:
        print("not yet available:")
        for name in skipped:
            print(f"  - {name}")
    print(f"\ntables -> {REPORT_TABLES}\nfigures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
