"""Publication figures, generated from the saved run records.

Colour policy. The seven noise families use a fixed categorical order that was validated
for colour-vision deficiency on the adjacent-pair list, which is the list that applies to
grouped bars. That same palette does not clear the all-pairs floors, so any form where a
reader compares arbitrary pairs - line charts over sigma, scatter plots - is either
split into small multiples with two series per panel, or carries a distinct marker shape
per family so that identity never rests on colour alone. Every figure has a companion
table in the report carrying the same numbers, which supplies the required relief for the
three palette slots that sit below 3:1 contrast on a white surface.

Figures are written as PDF (vector, for LaTeX) and PNG (for the notebook).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR, NOISE_FAMILIES

FAMILY_COLORS = {
    "gaussian": "#2a78d6",
    "uniform": "#eb6834",
    "rademacher": "#1baf7a",
    "laplacian": "#eda100",
    "student_t": "#e87ba4",
    "sparse_impulse": "#008300",
    "structured_lowfreq": "#6250d6",
}

FAMILY_MARKERS = {
    "gaussian": "o",
    "uniform": "s",
    "rademacher": "^",
    "laplacian": "D",
    "student_t": "v",
    "sparse_impulse": "P",
    "structured_lowfreq": "X",
}

FAMILY_LABELS = {
    "gaussian": "Gaussian",
    "uniform": "Uniform",
    "rademacher": "Rademacher",
    "laplacian": "Laplacian",
    "student_t": "Student-$t$",
    "sparse_impulse": "Sparse impulse",
    "structured_lowfreq": "Structured LF",
}

METHOD_COLORS = {"usifr": "#2a78d6", "dnf": "#eb6834", "unsir": "#1baf7a"}
METHOD_LABELS = {"usifr": "USI(F)R", "dnf": "DNF", "unsir": "UNSIR",
                 "finetune": "FineTune", "neggrad": "NegGrad"}

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#d8d7d2"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
    })


def _base_family(label: str) -> str:
    return label.split("(")[0]


def save(fig: plt.Figure, name: str, directory: Path | None = None) -> Path:
    directory = directory or FIGURES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    pdf_path = directory / f"{name}.pdf"
    fig.savefig(pdf_path)
    fig.savefig(directory / f"{name}.png")
    return pdf_path


def plot_noise_exemplars(samples: dict[str, np.ndarray], name: str = "fig_noise_exemplars") -> Path:
    """One sampled tensor per family, with its marginal distribution underneath."""
    apply_style()
    families = list(samples.keys())
    fig, axes = plt.subplots(2, len(families), figsize=(1.55 * len(families), 3.6),
                             gridspec_kw={"height_ratios": [1.3, 1]})
    if len(families) == 1:
        axes = axes.reshape(2, 1)

    for column, family in enumerate(families):
        tensor = samples[family]
        image = tensor[0]
        image = image.transpose(1, 2, 0) if image.shape[0] in (1, 3) else image
        if image.shape[-1] == 1:
            image = image[:, :, 0]
        limit = float(np.abs(tensor).max()) or 1.0
        display = np.clip((image / (2 * limit)) + 0.5, 0, 1)

        top = axes[0, column]
        top.imshow(display, cmap="gray" if display.ndim == 2 else None, interpolation="nearest")
        top.set_xticks([])
        top.set_yticks([])
        top.grid(False)
        top.set_title(FAMILY_LABELS.get(_base_family(family), family), fontsize=8, color=TEXT_PRIMARY)
        for spine in top.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID_COLOR)

        bottom = axes[1, column]
        flat = tensor.flatten()
        bottom.hist(flat, bins=60, color=FAMILY_COLORS.get(_base_family(family), "#2a78d6"),
                    edgecolor="none", density=True)
        bottom.set_yticks([])
        bottom.set_xlim(-3.2, 3.2)
        bottom.tick_params(axis="x", labelsize=6.5)
        bottom.grid(False)
        if column == 0:
            bottom.set_ylabel("density", fontsize=7.5)

    fig.suptitle("Sampled noise tensors and their marginal distributions, matched to $\\sigma=1$",
                 fontsize=9.5, color=TEXT_PRIMARY, y=1.02)
    return save(fig, name)


def plot_sigma_sweep(
    frame: pd.DataFrame,
    metric: str,
    ylabel: str,
    name: str,
    title: str,
) -> Path:
    """Small multiples over sigma: one panel per family, two method series per panel.

    Faceting is what makes this readable and colour-safe: inside a panel only two series
    share the axes, so the pair comfortably clears the all-pairs separation floors.
    """
    apply_style()
    families = [f for f in NOISE_FAMILIES if f in set(frame["family_base"])]
    columns = min(4, len(families))
    rows = int(np.ceil(len(families) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.5 * columns, 2.2 * rows),
                             sharex=True, sharey=True, squeeze=False)

    for index, family in enumerate(families):
        ax = axes[index // columns][index % columns]
        panel = frame[frame["family_base"] == family]
        for method in ("usifr", "dnf"):
            series = panel[panel["method"] == method].sort_values("sigma")
            if series.empty:
                continue
            mean = series[f"{metric}_mean"]
            std = series[f"{metric}_std"].fillna(0)
            ax.errorbar(series["sigma"], mean, yerr=std, marker="o" if method == "usifr" else "s",
                        color=METHOD_COLORS[method], label=METHOD_LABELS[method],
                        capsize=2.5, elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(FAMILY_LABELS.get(family, family), fontsize=8.5, color=TEXT_PRIMARY)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(frame["sigma"].unique()))
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())

    for index in range(len(families), rows * columns):
        axes[index // columns][index % columns].set_visible(False)

    for r in range(rows):
        axes[r][0].set_ylabel(ylabel)
    for c in range(columns):
        axes[rows - 1][c].set_xlabel("noise magnitude $\\sigma$")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.0)
    fig.tight_layout()
    return save(fig, name)


def _reference_line(ax, value, label):
    """Draw a reference line, returning a handle so the caller can put it in a legend.

    Earlier versions wrote the label inside the axes, first beside the line and then in
    the headroom above it. Both collided with the per-bar value labels, because a
    reference level in these charts sits only a point or two above the bars and the
    value labels occupy exactly that band. A legend outside the plotting area cannot
    collide with anything the data does, so the label is handed back rather than drawn.
    """
    return ax.axhline(value, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0,
                      label=label)


def plot_family_bars(
    frame: pd.DataFrame,
    metric: str,
    ylabel: str,
    name: str,
    title: str,
    reference_value: float | None = None,
    reference_label: str | None = None,
) -> Path:
    """Grouped bars across families, split by method. Adjacent pairs, so the full palette applies."""
    apply_style()
    families = [f for f in NOISE_FAMILIES if f in set(frame["family_base"])]
    methods = [m for m in ("usifr", "dnf") if m in set(frame["method"])]
    fig, axes = plt.subplots(1, len(methods), figsize=(4.0 * len(methods), 3.0),
                             sharey=True, squeeze=False)

    for position, method in enumerate(methods):
        ax = axes[0][position]
        panel = frame[frame["method"] == method].set_index("family_base")
        values = [panel[f"{metric}_mean"].get(f, np.nan) for f in families]
        errors = [np.nan_to_num(panel[f"{metric}_std"].get(f, 0.0)) for f in families]
        colors = [FAMILY_COLORS[f] for f in families]
        positions = np.arange(len(families))

        ax.bar(positions, values, yerr=errors, color=colors, width=0.74,
               capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": TEXT_SECONDARY},
               edgecolor="white", linewidth=1.0)

        finite = [v for v in values if v == v]
        if finite:
            # The axis must leave room above the tallest mark for its own value label and
            # for the reference line, which often sits just above the bars. Without the
            # headroom the three collide in a band a few points wide.
            top = max(finite + ([reference_value] if reference_value is not None else []))
            errs = [e for e in errors if e == e]
            top += max(errs) if errs else 0.0
            ax.set_ylim(0, top * 1.10)

            span = max(finite) - min(min(finite), 0)
            for x, value, error in zip(positions, values, errors):
                if value == value:
                    ax.text(x, value + (error if error == error else 0.0)
                            + 0.02 * max(span, 1e-6), f"{value:.1f}",
                            ha="center", va="bottom", fontsize=6.8, color=TEXT_SECONDARY)

        if reference_value is not None:
            handle = _reference_line(ax, reference_value, reference_label or "reference")

        ax.set_xticks(positions)
        ax.set_xticklabels([FAMILY_LABELS.get(f, f) for f in families], rotation=38,
                           ha="right", fontsize=7.5)
        ax.set_title(METHOD_LABELS[method], fontsize=9, color=TEXT_PRIMARY)
        ax.grid(axis="x", visible=False)
        if position == 0:
            ax.set_ylabel(ylabel)

    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.02)
    fig.tight_layout()
    if reference_value is not None:
        fig.legend(handles=[handle], loc="lower center", ncol=1, frameon=False,
                   fontsize=7, bbox_to_anchor=(0.5, -0.02))
    return save(fig, name)


def plot_tradeoff(frame: pd.DataFrame, name: str, title: str) -> Path:
    """Forgetting against utility. Marker shape carries identity so colour is not the only cue."""
    apply_style()
    methods = [m for m in ("usifr", "dnf") if m in set(frame["method"])]
    fig, axes = plt.subplots(1, len(methods), figsize=(3.9 * len(methods), 3.3),
                             sharex=True, sharey=True, squeeze=False)

    for position, method in enumerate(methods):
        ax = axes[0][position]
        panel = frame[frame["method"] == method]
        for _, row in panel.iterrows():
            family = row["family_base"]
            ax.errorbar(
                row["forget_accuracy_mean"], row["retain_accuracy_mean"],
                xerr=np.nan_to_num(row.get("forget_accuracy_std", 0)),
                yerr=np.nan_to_num(row.get("retain_accuracy_std", 0)),
                marker=FAMILY_MARKERS.get(family, "o"), color=FAMILY_COLORS.get(family, "#2a78d6"),
                markersize=7, markeredgecolor="white", markeredgewidth=0.7,
                elinewidth=0.8, capsize=2, label=FAMILY_LABELS.get(family, family),
            )
        ax.set_xlabel("forget accuracy $Acc_f$ (%)  $\\downarrow$")
        ax.set_title(METHOD_LABELS[method], fontsize=9, color=TEXT_PRIMARY)
        if position == 0:
            ax.set_ylabel("retain accuracy $Acc_r$ (%)  $\\uparrow$")

    handles, labels = axes[0][0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.10))
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.0)
    fig.tight_layout()
    return save(fig, name)


def plot_residual_information(frame: pd.DataFrame, name: str, title: str,
                              chance_probe: float, prior: float) -> Path:
    """Probe accuracy, cluster purity and MIA side by side, each against its own null level."""
    apply_style()
    panels = [
        ("probe_forget_accuracy_mean", "linear probe on forget class (%)", chance_probe, "chance"),
        ("kmeans_forget_cluster_purity_mean", "$k$-means cluster purity (%)", prior, "class prior"),
        ("mia_score_mean", "MIA: forget called non-member (%)", 50.0, "coin flip"),
    ]
    families = [f for f in NOISE_FAMILIES if f in set(frame["family_base"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.1), squeeze=False)

    for position, (metric, ylabel, null_value, null_label) in enumerate(panels):
        ax = axes[0][position]
        if metric not in frame.columns:
            ax.set_visible(False)
            continue
        width = 0.38
        for offset, method in enumerate(("usifr", "dnf")):
            panel = frame[frame["method"] == method].set_index("family_base")
            values = [panel[metric].get(f, np.nan) for f in families]
            positions = np.arange(len(families)) + (offset - 0.5) * width
            ax.bar(positions, values, width=width * 0.92,
                   color=METHOD_COLORS[method], label=METHOD_LABELS[method],
                   edgecolor="white", linewidth=0.8)
        # Each panel has its own null level, so the label belongs to the panel rather
        # than to a shared legend. It goes above the axes, where the bars cannot reach
        # it: these bars span most of the plotting area, leaving no interior corner a
        # legend box could occupy without covering data.
        _reference_line(ax, null_value, null_label)
        ax.set_title(f"dashed: {null_label} = {null_value:.0f}%",
                     fontsize=6.8, color=TEXT_SECONDARY)
        ax.set_xticks(np.arange(len(families)))
        ax.set_xticklabels([FAMILY_LABELS.get(f, f) for f in families], rotation=38,
                           ha="right", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="x", visible=False)

    # Only the two methods belong in the shared legend. Collecting every labelled artist
    # pulled the first panel's reference line in as well, which then read as though the
    # whole figure shared one null level when each panel has its own.
    handles, labels = axes[0][0].get_legend_handles_labels()
    methods = {label: handle for handle, label in zip(handles, labels)
               if label in set(METHOD_LABELS.values())}
    fig.legend(methods.values(), methods.keys(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.0)
    fig.tight_layout()
    return save(fig, name)


def plot_confusion_matrices(matrices: dict[str, list[list[int]]], class_names: list[str],
                            name: str, title: str) -> Path:
    """Row-normalised confusion matrices on a single-hue sequential ramp."""
    apply_style()
    cmap = mpl.colors.LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)
    keys = list(matrices.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0), squeeze=False)

    for position, key in enumerate(keys):
        ax = axes[0][position]
        matrix = np.asarray(matrices[key], dtype=float)
        totals = matrix.sum(axis=1, keepdims=True)
        normalised = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
        image = ax.imshow(normalised, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(key, fontsize=8.5, color=TEXT_PRIMARY)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6)
        ax.set_yticklabels(class_names, fontsize=6)
        ax.grid(False)
        if position == 0:
            ax.set_ylabel("true class", fontsize=8)
        ax.set_xlabel("predicted", fontsize=8)

    fig.colorbar(image, ax=axes[0].tolist(), fraction=0.025, pad=0.02,
                 label="fraction of true class")
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.02)
    return save(fig, name)


def plot_feature_space(
    embeddings: dict[str, tuple[np.ndarray, np.ndarray]],
    forget_classes: list[int],
    class_names: list[str],
    name: str,
    title: str,
) -> Path:
    """t-SNE of penultimate features, with the forget class separated from the rest.

    Retained classes are drawn in a recessive grey so that the forget class is the only
    thing carrying colour: the question these panels answer is whether the forgotten class
    still forms its own cluster, not how the retained classes are arranged. Showing all ten
    classes in distinct hues would also exceed what the categorical palette can separate.
    """
    apply_style()
    keys = list(embeddings.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.4), squeeze=False)

    for position, key in enumerate(keys):
        ax = axes[0][position]
        coordinates, labels = embeddings[key]
        forget_mask = np.isin(labels, forget_classes)

        ax.scatter(coordinates[~forget_mask, 0], coordinates[~forget_mask, 1],
                   s=3, c="#c9c8c3", linewidths=0, label="retained classes", rasterized=True)
        ax.scatter(coordinates[forget_mask, 0], coordinates[forget_mask, 1],
                   s=7, c=FAMILY_COLORS["gaussian"], linewidths=0,
                   label=f"forget: {', '.join(class_names[c] for c in forget_classes)}",
                   rasterized=True)

        ax.set_title(key, fontsize=9, color=TEXT_PRIMARY)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID_COLOR)

    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08),
               markerscale=2.5)
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, y=1.0)
    fig.tight_layout()
    return save(fig, name)


def plot_timing_breakdown(frame: pd.DataFrame, name: str, title: str) -> Path:
    """Stacked unlearning cost: noise construction, impair, repair."""
    apply_style()
    stages = [("noise_seconds_mean", "noise", SEQUENTIAL_BLUE[2]),
              ("impair_seconds_mean", "impair", SEQUENTIAL_BLUE[4]),
              ("repair_seconds_mean", "repair", SEQUENTIAL_BLUE[6])]
    labels = frame["label"].tolist()
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(5.0, 0.55 * len(labels)), 3.2))

    bottom = np.zeros(len(labels))
    for metric, stage_label, color in stages:
        values = frame[metric].fillna(0).to_numpy() if metric in frame.columns else np.zeros(len(labels))
        ax.bar(positions, values, bottom=bottom, width=0.72, label=stage_label,
               color=color, edgecolor="white", linewidth=1.0)
        bottom += values

    for x, total in zip(positions, bottom):
        ax.text(x, total * 1.02, f"{total:.2f}s", ha="center", va="bottom",
                fontsize=7, color=TEXT_SECONDARY)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    ax.set_ylabel("time to unlearn (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left")
    ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    fig.tight_layout()
    return save(fig, name)


def plot_training_curves(histories: dict[str, list[dict]], name: str, title: str) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    for index, (label, history) in enumerate(histories.items()):
        epochs = [h["epoch"] + 1 for h in history]
        accuracy = [h["val_accuracy"] for h in history]
        ax.plot(epochs, accuracy, color=palette[index % len(palette)], label=label)
        ax.annotate(f"{accuracy[-1]:.1f}%", (epochs[-1], accuracy[-1]), fontsize=7,
                    color=TEXT_SECONDARY, xytext=(3, 0), textcoords="offset points", va="center")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    ax.legend()
    fig.tight_layout()
    return save(fig, name)
