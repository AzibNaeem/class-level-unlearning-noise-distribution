"""Aggregation, paired statistical testing and publication-quality LaTeX tables.

Every table in the report is produced by this module from the JSON run records, so no
number in the document is entered by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import RESULTS_DIR, TABLES_DIR

PAIR_KEYS = ["dataset", "architecture", "method", "seed", "subset_index", "forget_key", "sigma"]


def load_records(experiment: str | None = None, directory: Path | None = None) -> pd.DataFrame:
    """Flatten the JSON run records into a single table."""
    directory = directory or RESULTS_DIR
    rows = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("E8_noise_diagnostics"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if experiment is not None and not payload.get("experiment", "").startswith(experiment):
            continue
        row = {
            "experiment": payload.get("experiment"),
            "dataset": payload.get("dataset"),
            "architecture": payload.get("architecture"),
            "method": payload.get("method"),
            "noise_family": payload.get("noise_family"),
            "sigma": payload.get("sigma"),
            "seed": payload.get("seed"),
            "subset_index": payload.get("subset_index"),
            "base_variant": payload.get("base_variant"),
            "forget_classes": payload.get("forget_classes"),
            "num_forget_classes": len(payload.get("forget_classes") or []),
            "diverged": payload.get("diverged", False),
            "error": payload.get("error"),
        }
        row["forget_key"] = "-".join(str(c) for c in (payload.get("forget_classes") or []))
        row.update({k: v for k, v in (payload.get("metrics") or {}).items() if not isinstance(v, (dict, list))})
        row.update({k: v for k, v in (payload.get("timings") or {}).items()})
        env = payload.get("environment") or {}
        row["gpu_name"] = env.get("gpu_name")
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(
    frame: pd.DataFrame, group_columns: list[str], metrics: list[str], exclude_diverged: bool = False
) -> pd.DataFrame:
    """Mean and standard deviation over repeated runs, with the run count retained."""
    working = frame[~frame["diverged"]] if exclude_diverged else frame
    present = [m for m in metrics if m in working.columns]
    grouped = working.groupby(group_columns, dropna=False)[present].agg(["mean", "std", "count"])
    grouped.columns = [f"{metric}_{statistic}" for metric, statistic in grouped.columns]
    divergence = frame.groupby(group_columns, dropna=False)["diverged"].mean().rename("divergence_rate")
    return grouped.join(divergence).reset_index()


def paired_comparison(
    frame: pd.DataFrame,
    metric: str,
    baseline: str = "gaussian",
    family_column: str = "noise_family",
    group_columns: list[str] | None = None,
    pair_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Wilcoxon signed-rank test of each family against the Gaussian baseline.

    Runs are paired on matched (seed, class subset) combinations so that two families are
    always compared on identical forget sets and retain subsets. Effect size is the
    matched-pairs rank-biserial correlation; p-values carry a Holm correction across the
    families compared within each group.
    """
    group_columns = group_columns or ["dataset", "architecture", "method", "sigma"]
    # Any experimental factor not held fixed by group_columns must appear here, or the
    # pairing index repeats and two families are no longer matched run for run.
    pair_columns = pair_columns or ["seed", "subset_index", "forget_key"]
    results = []

    for group_values, group in frame.groupby(group_columns, dropna=False):
        reference = group[group[family_column] == baseline].set_index(pair_columns)[metric]
        if reference.empty:
            continue
        for family, family_group in group.groupby(family_column):
            if family == baseline:
                continue
            candidate = family_group.set_index(pair_columns)[metric]
            common = reference.index.intersection(candidate.index)
            if len(common) < 5:
                continue
            a = reference.loc[common].to_numpy(dtype=float)
            b = candidate.loc[common].to_numpy(dtype=float)
            differences = b - a
            if np.allclose(differences, 0):
                statistic, p_value, effect = np.nan, 1.0, 0.0
            else:
                statistic, p_value = wilcoxon(b, a, zero_method="wilcox", alternative="two-sided")
                ranks = pd.Series(np.abs(differences[differences != 0])).rank().to_numpy()
                signs = np.sign(differences[differences != 0])
                positive = ranks[signs > 0].sum()
                negative = ranks[signs < 0].sum()
                effect = (positive - negative) / (positive + negative)

            entry = dict(zip(group_columns, group_values if isinstance(group_values, tuple) else (group_values,)))
            entry.update({
                "noise_family": family,
                "metric": metric,
                "n_pairs": int(len(common)),
                "baseline_mean": float(a.mean()),
                "family_mean": float(b.mean()),
                "difference": float(b.mean() - a.mean()),
                "statistic": float(statistic) if statistic == statistic else np.nan,
                "p_value": float(p_value),
                "rank_biserial": float(effect),
            })
            results.append(entry)

    table = pd.DataFrame(results)
    if table.empty:
        return table

    table["p_holm"] = np.nan
    for _, positions in table.groupby(group_columns, dropna=False).groups.items():
        block = table.loc[positions, "p_value"].to_numpy()
        order = block.argsort()
        m = len(block)
        adjusted = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * block[idx]))
            adjusted[idx] = running
        table.loc[positions, "p_holm"] = adjusted

    table["significant"] = table["p_holm"] < 0.05
    return table.reset_index(drop=True)


def _escape_outside_math(text: str, char: str, replacement: str) -> str:
    """Substitute a character only in the parts of a string that are not mathematics."""
    parts = text.split("$")
    # Splitting on the delimiter alternates: even segments are prose, odd are maths.
    return "$".join(
        segment.replace(char, replacement) if index % 2 == 0 else segment
        for index, segment in enumerate(parts))


def _format_cell(value, precision: int) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "--"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    # A cell is escaped the same way a header is, and for the same reason: an
    # underscore in prose is a literal character that LaTeX would read as a subscript
    # operator, while an underscore inside $...$ is the subscript the author wrote.
    # The Metric column of the statistics tables carries values such as $Acc_r$ and
    # $W_D$, and escaping those produced a literal underscore glyph in the compiled
    # table where a subscript was intended.
    return _escape_outside_math(str(value), "_", r"\_")


def mean_std_column(frame: pd.DataFrame, metric: str, precision: int = 2) -> pd.Series:
    mean = frame.get(f"{metric}_mean")
    std = frame.get(f"{metric}_std")
    if mean is None:
        return pd.Series(["--"] * len(frame), index=frame.index)
    if std is None:
        return mean.map(lambda v: _format_cell(v, precision))
    return pd.Series(
        [
            "--" if m != m else (f"{m:.{precision}f}" if s != s else f"{m:.{precision}f} $\\pm$ {s:.{precision}f}")
            for m, s in zip(mean, std)
        ],
        index=frame.index,
    )


def _header(column) -> str:
    """Render a column name as a LaTeX header, leaving its mathematics intact.

    A column name is written for a reader, so an underscore in the prose part is a
    word separator and must not reach LaTeX, where it is a subscript operator. The
    same character inside $...$ is exactly the subscript it looks like, and the
    headers of this report are full of them: $Acc_f$, $W_D$, $p_{\\text{Holm}}$.
    Replacing underscores everywhere turned every one of those into a stray space in
    the compiled tables, so the substitution is applied only to the segments that sit
    outside mathematics.
    """
    return _escape_outside_math(str(column), "_", " ")


def latex_table(
    frame: pd.DataFrame,
    caption: str,
    label: str,
    column_format: str | None = None,
    precision: int = 2,
    bold_rows: list[int] | None = None,
    filename: str | None = None,
    note: str | None = None,
) -> str:
    """Render a booktabs table, optionally emphasising the best-performing row."""
    columns = list(frame.columns)
    column_format = column_format or ("l" * 1 + "r" * (len(columns) - 1))
    bold_rows = bold_rows or []

    # A table wider than the text block silently runs off the page rather than failing, so
    # the wide ones are scaled to the margin. Counting the column specification is enough:
    # the letters are the columns, and the decorations between them are not.
    column_count = sum(1 for c in column_format if c in "lrcp")
    scaled = column_count >= 8

    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
    ]
    if scaled:
        # Scaling to the text width unconditionally would also magnify a table that is
        # narrower than the margin, setting it in a larger type than the body text. The
        # width is therefore clamped rather than set: shrink when too wide, leave alone
        # otherwise.
        lines.append(
            r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%")
    lines += [
        f"\\begin{{tabular}}{{{column_format}}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{_header(c)}}}" for c in columns) + r" \\",
        r"\midrule",
    ]
    for position, (_, row) in enumerate(frame.iterrows()):
        cells = [_format_cell(row[c], precision) for c in columns]
        if position in bold_rows:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if scaled:
        lines.append("}")
    if note:
        lines.append(f"\\par\\vspace{{2pt}}\\footnotesize{{{note}}}")
    lines.append(r"\end{table}")

    rendered = "\n".join(lines)
    if filename:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        (TABLES_DIR / filename).write_text(rendered, encoding="utf-8")
    return rendered


def best_configuration(frame: pd.DataFrame, metric: str, maximise: bool = True) -> int:
    column = f"{metric}_mean" if f"{metric}_mean" in frame.columns else metric
    series = frame[column]
    if series.isna().all():
        return -1
    return int(series.idxmax() if maximise else series.idxmin())
