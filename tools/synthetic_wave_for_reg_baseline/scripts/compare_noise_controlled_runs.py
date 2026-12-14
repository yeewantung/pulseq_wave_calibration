"""Compare lambda-NRMSE curves of noise-controlled sweeps run at different alpha.

The noise-controlled GRE sweep (`gre_synthetic_wave_sweep.py`, config format 4)
and the noise-controlled MPRAGE sweep (`mprage_noise_controlled_sweep.py`) write
one run per recorrupted-split alpha. Each run evaluates the same
reconstructions against the independent-noise reference (`primary`) and the
historical shared-noise reference. This script reads the finished evaluation
tables of several runs, plots NRMSE versus Wavelet lambda for every case and
reference kind, and tabulates the grid minimum, a log-parabola refined
minimum, and the NRMSE penalties of an earlier lambda choice and of the
unregularized lambda-zero control. It only reads run outputs and never selects
a parameter.

Inputs per run (``--run LABEL ROOT``) and evaluation stem (``--evaluation-stem
STEM``, repeatable, default ``coarse``), relative to ROOT:
    evaluation/<STEM>_shared_lambda/metrics.csv                      pooled, primary
    evaluation/<STEM>/metrics.csv                                    per echo, primary
    evaluation/<STEM>_shared_noise_reference_shared_lambda/metrics.csv
    evaluation/<STEM>_shared_noise_reference/metrics.csv
Several stems combine the cases of a base sweep and of case extensions (for
example ``coarse`` and ``coarse_r3x2_cases``); a case may occur in one stem only.
Single-volume runs (MPRAGE) have no ``*_shared_lambda`` tables. Their curves come
from the per-volume table, which must then hold exactly one volume per case, and
their minima rows carry the pooling label ``single_volume``. All compared runs
must share one table layout.

Outputs per ``--output-root`` (``--name`` defaults to ``alpha_comparison``):
    figures/<name>/lambda_nrmse_curves.png             headline: unbiased complex metric
    figures/<name>/lambda_nrmse_curves_all_panels.png  both references, both metrics
    evaluation/<name>/lambda_minima.csv
    evaluation/<name>/lambda_minima.json
    evaluation/<name>/comparison_manifest.json   input hashes and provenance

Existing output directories are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_io import write_json_atomic  # noqa: E402
from dataset_manifest import sha256_file  # noqa: E402

# Evaluation directory suffix for each reference kind and its figure label.
REFERENCE_KINDS = {
    "primary": ("", "independent reference b"),
    "shared-noise": ("_shared_noise_reference", "shared-noise reference (old design)"),
}
DEFAULT_EVALUATION_STEM = "coarse"
# Cases in display order; unknown cases follow in table order.
CASE_DISPLAY_ORDER = ("native_r3x1", "native_r3x2", "lin_low_resolution_r3x2", "native_r3x3")
# Method name of the unregularized control reconstruction (FISTA, lambda 0).
LAMBDA0_METHOD = "fista_lambda0"
# Pooled metric columns; the complex column differs by reference kind because
# only the independent reference has a known, removable noise energy.
POOLED_METRICS = {
    "magnitude": {
        "primary": "global_magnitude_nrmse_brain",
        "shared-noise": "global_magnitude_nrmse_brain",
        "label": "pooled magnitude NRMSE (brain)",
    },
    "complex": {
        "primary": "global_complex_nrmse_brain_reference_noise_removed",
        "shared-noise": "global_complex_nrmse_brain",
        "label": "pooled complex NRMSE (brain)",
    },
}
# Table layouts: multi-echo runs (GRE) have pooled shared-lambda tables;
# single-volume runs (MPRAGE) have only per-volume tables.
POOLED_LAYOUT = "pooled"
SINGLE_VOLUME_LAYOUT = "single_volume"
# For a single-volume run the per-volume column equals the pooled quantity, so
# its rows are relabelled with the pooled column names for the curves.
SINGLE_VOLUME_POOLED_COLUMNS = {
    "global_magnitude_nrmse_brain": "nrmse_brain",
    "global_complex_nrmse_brain": "complex_nrmse_brain",
    "global_complex_nrmse_brain_reference_noise_removed": "complex_nrmse_brain_reference_noise_removed",
}
# Per-echo metric columns; only the independent reference has a removable
# reference-noise energy.
PER_VOLUME_METRICS = {
    "primary": ("nrmse_brain", "complex_nrmse_brain", "complex_nrmse_brain_reference_noise_removed"),
    "shared-noise": ("nrmse_brain", "complex_nrmse_brain"),
}
# Categorical series colors in fixed order (blue, orange, green); identity is
# also carried by the marker shape, the legend and the minimum labels.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
SERIES_MARKERS = ("o", "s", "^")
# Headline figure (unbiased complex metric only) and the full panel set.
FIGURE_NAME = "lambda_nrmse_curves.png"
ALL_PANELS_FIGURE_NAME = "lambda_nrmse_curves_all_panels.png"


def read_metrics(path: Path) -> list[dict[str, str]]:
    """Read one evaluation metrics CSV.

    Args:
        path: Path of a ``metrics.csv`` written by the sweep evaluation.

    Returns:
        Rows as string dictionaries.

    Raises:
        FileNotFoundError: If the table does not exist.
    """

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def wavelet_curve(
    rows: Sequence[dict[str, str]],
    case_id: str,
    metric: str,
    echo_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract one positive-lambda Wavelet curve sorted by lambda.

    Args:
        rows: Metric rows of one evaluation table.
        case_id: Case identifier, for example ``native_r3x1``.
        metric: Metric column name.
        echo_id: Echo filter for per-echo tables; ``None`` for pooled tables.

    Returns:
        Lambda values and the matching metric values (both 1-D float arrays).
    """

    selected = [
        row
        for row in rows
        if row["case_id"] == case_id
        and row["method"] == "wavelet"
        and (echo_id is None or row.get("echo_id") == echo_id)
        and row.get(metric, "") != ""
    ]
    selected.sort(key=lambda row: float(row["lambda"]))
    return (
        np.array([float(row["lambda"]) for row in selected]),
        np.array([float(row[metric]) for row in selected]),
    )


def control_value(
    rows: Sequence[dict[str, str]],
    case_id: str,
    metric: str,
    echo_id: str | None = None,
) -> float | None:
    """Return the metric of the lambda-zero control reconstruction.

    Args:
        rows: Metric rows of one evaluation table.
        case_id: Case identifier.
        metric: Metric column name.
        echo_id: Echo filter for per-echo tables; ``None`` for pooled tables.

    Returns:
        The control value, or ``None`` when the table has no control row.

    Raises:
        ValueError: If the table holds more than one matching control row.
    """

    selected = [
        float(row[metric])
        for row in rows
        if row["case_id"] == case_id
        and row["method"] == LAMBDA0_METHOD
        and (echo_id is None or row.get("echo_id") == echo_id)
        and row.get(metric, "") != ""
    ]
    if len(selected) > 1:
        raise ValueError(f"Several {LAMBDA0_METHOD} rows for {case_id} {echo_id or 'pooled'} {metric}.")
    return selected[0] if selected else None


def penalties(
    lambdas: np.ndarray,
    values: np.ndarray,
    grid_min: float,
    previous_lambda: float | None,
    lambda0_value: float | None,
) -> dict[str, float | None]:
    """Return the NRMSE penalties of an earlier choice and of the lambda-0 control.

    Penalties are measured against the grid minimum (a measured value; the
    log-parabola only refines the location). The earlier choice is reported
    only when it lies on the evaluated grid.

    Args:
        lambdas: Increasing positive lambda grid.
        values: Metric values on that grid.
        grid_min: Minimum of ``values``.
        previous_lambda: Earlier lambda choice, or ``None``.
        lambda0_value: Metric of the lambda-zero control, or ``None``.

    Returns:
        ``previous_lambda``, ``value_at_previous_lambda``,
        ``previous_lambda_penalty`` (absolute), ``previous_lambda_relative_penalty``
        (fraction of the minimum), and the same three ``lambda0_*`` fields;
        unavailable fields are ``None``.
    """

    result: dict[str, float | None] = {
        "previous_lambda": previous_lambda,
        "value_at_previous_lambda": None,
        "previous_lambda_penalty": None,
        "previous_lambda_relative_penalty": None,
        "lambda0_value": lambda0_value,
        "lambda0_penalty": None,
        "lambda0_relative_penalty": None,
    }
    if previous_lambda is not None:
        on_grid = np.flatnonzero(np.isclose(lambdas, previous_lambda, rtol=1e-9, atol=0.0))
        if on_grid.size:
            value = float(values[on_grid[0]])
            result["value_at_previous_lambda"] = value
            result["previous_lambda_penalty"] = value - grid_min
            result["previous_lambda_relative_penalty"] = (value - grid_min) / grid_min
    if lambda0_value is not None:
        result["lambda0_penalty"] = lambda0_value - grid_min
        result["lambda0_relative_penalty"] = (lambda0_value - grid_min) / grid_min
    return result


def refined_minimum(lambdas: np.ndarray, values: np.ndarray) -> dict[str, float | bool]:
    """Locate the grid minimum and refine it with a parabola in log(lambda).

    The parabola through the minimum and its two neighbours gives a sub-grid
    estimate; it is clipped to the neighbour interval. At a grid edge, or when
    the three points are not convex, the refined value equals the grid value.

    Args:
        lambdas: Increasing positive lambda grid.
        values: Metric values on that grid.

    Returns:
        ``grid_argmin``, ``grid_min``, ``at_grid_edge`` and ``refined_argmin``.

    Raises:
        ValueError: If the curve is empty.
    """

    if lambdas.size == 0:
        raise ValueError("Cannot locate the minimum of an empty curve.")
    index = int(np.argmin(values))
    result: dict[str, float | bool] = {
        "grid_argmin": float(lambdas[index]),
        "grid_min": float(values[index]),
        "at_grid_edge": index in (0, lambdas.size - 1),
        "refined_argmin": float(lambdas[index]),
    }
    if not result["at_grid_edge"]:
        x = np.log(lambdas[index - 1 : index + 2])
        curvature, slope, _ = np.polyfit(x, values[index - 1 : index + 2], 2)
        if curvature > 0:
            result["refined_argmin"] = float(np.exp(np.clip(-slope / (2 * curvature), x[0], x[2])))
    return result


def validate_stems(stems: Sequence[str]) -> list[str]:
    """Check the evaluation stems given on the command line.

    Args:
        stems: Evaluation directory stems, for example ``coarse``.

    Returns:
        The stems as a list, in the given order.

    Raises:
        ValueError: If the list is empty, repeats a stem, or a stem is not a
            plain directory name.
    """

    stems = list(stems)
    if not stems:
        raise ValueError("At least one evaluation stem is required.")
    if len(set(stems)) != len(stems):
        raise ValueError(f"Evaluation stems must be unique: {stems}")
    for stem in stems:
        if not stem or Path(stem).name != stem or stem in (".", ".."):
            raise ValueError(f"Evaluation stem must be a plain directory name: {stem!r}")
    return stems


def run_tables(
    root: Path,
    stems: Sequence[str] = (DEFAULT_EVALUATION_STEM,),
) -> dict[str, dict[str, dict[str, Path]]]:
    """Return the pooled and per-volume table paths of one run.

    Args:
        root: Run output root.
        stems: Evaluation stems to read, for example ``("coarse",)``.

    Returns:
        ``{stem: {reference_kind: {"pooled": path, "per_volume": path}}}``;
        the ``pooled`` entry is absent for a single-volume run.

    Raises:
        FileNotFoundError: If a per-volume table is missing.
        ValueError: If pooled tables exist for only some stems or reference
            kinds, so that the run has no single table layout.
    """

    tables: dict[str, dict[str, dict[str, Path]]] = {}
    pooled_present: list[bool] = []
    for stem in validate_stems(stems):
        tables[stem] = {}
        for kind, (suffix, _) in REFERENCE_KINDS.items():
            per_volume = root / "evaluation" / f"{stem}{suffix}" / "metrics.csv"
            if not per_volume.is_file():
                raise FileNotFoundError(f"Missing evaluation table: {per_volume}")
            tables[stem][kind] = {"per_volume": per_volume}
            pooled = root / "evaluation" / f"{stem}{suffix}_shared_lambda" / "metrics.csv"
            pooled_present.append(pooled.is_file())
            if pooled.is_file():
                tables[stem][kind]["pooled"] = pooled
    if any(pooled_present) and not all(pooled_present):
        raise ValueError(f"Run {root} has pooled shared-lambda tables for only some stems or references.")
    return tables


def table_layout(tables: dict[str, dict[str, dict[str, Path]]]) -> str:
    """Return the table layout of one run.

    Args:
        tables: Table paths from :func:`run_tables`.

    Returns:
        :data:`POOLED_LAYOUT` when pooled tables exist, else
        :data:`SINGLE_VOLUME_LAYOUT`.
    """

    first_kind = next(iter(next(iter(tables.values())).values()))
    return POOLED_LAYOUT if "pooled" in first_kind else SINGLE_VOLUME_LAYOUT


def single_volume_as_pooled(rows: Sequence[dict[str, str]], path: Path) -> list[dict[str, str]]:
    """Relabel the rows of a single-volume table with the pooled column names.

    With one volume per case the per-volume metric is the pooled metric, so
    the curves and penalties can use the pooled code path unchanged.

    Args:
        rows: Rows of one per-volume ``metrics.csv``.
        path: The table path, for error messages.

    Returns:
        Copies of the rows with the :data:`SINGLE_VOLUME_POOLED_COLUMNS`
        pooled columns added.

    Raises:
        ValueError: If a case holds more than one volume (for example two
            echoes without a pooled table).
    """

    volumes: dict[str, set[str]] = {}
    for row in rows:
        volumes.setdefault(row["case_id"], set()).add(row.get("echo_id", ""))
    several = {case_id: sorted(ids) for case_id, ids in volumes.items() if len(ids) > 1}
    if several:
        raise ValueError(f"{path} has no pooled shared-lambda table but several volumes per case: {several}")
    relabelled = []
    for row in rows:
        copy = dict(row)
        for pooled_column, volume_column in SINGLE_VOLUME_POOLED_COLUMNS.items():
            if volume_column in row:
                copy[pooled_column] = row[volume_column]
        relabelled.append(copy)
    return relabelled


def order_cases(case_ids: Sequence[str]) -> list[str]:
    """Sort case ids into the display order.

    Args:
        case_ids: Case identifiers in table order.

    Returns:
        Known cases in :data:`CASE_DISPLAY_ORDER`, then the others in their
        given order.
    """

    unique = list(dict.fromkeys(case_ids))
    known = [case_id for case_id in CASE_DISPLAY_ORDER if case_id in unique]
    return known + [case_id for case_id in unique if case_id not in CASE_DISPLAY_ORDER]


def _minimum_row(
    label: str,
    kind: str,
    stem: str,
    case_id: str,
    pooling: str,
    metric: str,
    lambdas: np.ndarray,
    values: np.ndarray,
    previous_lambda: float | None,
    lambda0_value: float | None,
) -> dict[str, Any]:
    """Build one minima table row.

    Args:
        label: Run label.
        kind: Reference kind.
        stem: Evaluation stem that holds the case.
        case_id: Case identifier.
        pooling: ``pooled`` or an echo id.
        metric: Metric column name.
        lambdas: Increasing positive lambda grid.
        values: Metric values on that grid.
        previous_lambda: Earlier lambda choice, or ``None``.
        lambda0_value: Lambda-zero control metric, or ``None``.

    Returns:
        Row with identity fields, the refined minimum, and the penalties.
    """

    found = refined_minimum(lambdas, values)
    return {"run": label, "reference": kind, "evaluation_stem": stem, "case_id": case_id,
            "pooling": pooling, "metric": metric, **found,
            **penalties(lambdas, values, float(found["grid_min"]), previous_lambda, lambda0_value)}


def collect_minima(
    runs: Sequence[tuple[str, Path]],
    stems: Sequence[str] = (DEFAULT_EVALUATION_STEM,),
    previous_lambda: float | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[dict[str, str]]], list[str]]:
    """Read every run and compute pooled and per-echo minima.

    The cases of all stems are combined per run and reference kind; each case
    must come from exactly one stem. For single-volume runs the curves come
    from the per-volume table (see :func:`single_volume_as_pooled`), every
    per-volume metric is tabulated once with pooling ``single_volume``, and no
    separate per-echo rows are written.

    Args:
        runs: ``(label, root)`` pairs.
        stems: Evaluation stems to combine.
        previous_lambda: Earlier lambda choice whose penalty is tabulated.

    Returns:
        Minima rows, pooled rows keyed by ``(label, kind)`` (all stems
        combined), and the case ids of the first run's primary tables in
        display order.

    Raises:
        ValueError: If a case occurs in more than one stem, or the runs do not
            share one table layout.
    """

    pooled: dict[tuple[str, str], list[dict[str, str]]] = {}
    minima: list[dict[str, Any]] = []
    case_ids: list[str] = []
    layout = shared_table_layout(runs, stems)
    for label, root in runs:
        tables = run_tables(root, stems)
        for kind in REFERENCE_KINDS:
            # Combine the stems and remember which stem holds each case.
            case_stem: dict[str, str] = {}
            per_volume_by_stem: dict[str, list[dict[str, str]]] = {}
            combined: list[dict[str, str]] = []
            for stem, by_kind in tables.items():
                per_volume_rows = read_metrics(by_kind[kind]["per_volume"])
                if layout == POOLED_LAYOUT:
                    rows = read_metrics(by_kind[kind]["pooled"])
                else:
                    rows = single_volume_as_pooled(per_volume_rows, by_kind[kind]["per_volume"])
                for case_id in dict.fromkeys(row["case_id"] for row in rows):
                    if case_id in case_stem:
                        raise ValueError(f"Case {case_id} of run {label!r} occurs in evaluation stems "
                                         f"{case_stem[case_id]!r} and {stem!r}.")
                    case_stem[case_id] = stem
                combined.extend(rows)
                per_volume_by_stem[stem] = per_volume_rows
            pooled[(label, kind)] = combined
            if not case_ids:
                case_ids = order_cases(list(case_stem))
            for case_id in order_cases(list(case_stem)):
                stem = case_stem[case_id]
                if layout == SINGLE_VOLUME_LAYOUT:
                    # One volume: tabulate every per-volume metric once.
                    rows = per_volume_by_stem[stem]
                    for metric in PER_VOLUME_METRICS[kind]:
                        lambdas, values = wavelet_curve(rows, case_id, metric)
                        if lambdas.size:
                            minima.append(_minimum_row(label, kind, stem, case_id, SINGLE_VOLUME_LAYOUT, metric,
                                                       lambdas, values, previous_lambda,
                                                       control_value(rows, case_id, metric)))
                    continue
                for metric in POOLED_METRICS.values():
                    lambdas, values = wavelet_curve(combined, case_id, metric[kind])
                    if lambdas.size:
                        minima.append(_minimum_row(label, kind, stem, case_id, "pooled", metric[kind],
                                                   lambdas, values, previous_lambda,
                                                   control_value(combined, case_id, metric[kind])))
                per_volume = per_volume_by_stem[stem]
                echo_ids = sorted({row["echo_id"] for row in per_volume
                                   if row.get("echo_id") and row["case_id"] == case_id})
                for echo_id in echo_ids:
                    for metric in PER_VOLUME_METRICS[kind]:
                        lambdas, values = wavelet_curve(per_volume, case_id, metric, echo_id)
                        if lambdas.size:
                            minima.append(_minimum_row(label, kind, stem, case_id, echo_id, metric,
                                                       lambdas, values, previous_lambda,
                                                       control_value(per_volume, case_id, metric, echo_id)))
    return minima, pooled, case_ids


def shared_table_layout(
    runs: Sequence[tuple[str, Path]],
    stems: Sequence[str] = (DEFAULT_EVALUATION_STEM,),
) -> str:
    """Return the table layout shared by all runs.

    Args:
        runs: ``(label, root)`` pairs.
        stems: Evaluation stems to read.

    Returns:
        :data:`POOLED_LAYOUT` or :data:`SINGLE_VOLUME_LAYOUT`.

    Raises:
        ValueError: If the runs mix layouts (for example GRE and MPRAGE).
    """

    layouts = {label: table_layout(run_tables(root, stems)) for label, root in runs}
    if len(set(layouts.values())) != 1:
        raise ValueError(f"Runs mix pooled and single-volume table layouts: {layouts}")
    return next(iter(layouts.values()))


def focused_panels(case_ids: Sequence[str]) -> list[list[tuple[str, str, str]]]:
    """Return the headline panel layout: one panel per case.

    Each panel shows the pooled complex NRMSE against the independent
    reference with its expected reference-noise energy removed, the only
    metric that is both unbiased in its minimum and on an absolute error scale.
    Up to three cases sit side by side; more cases fill two rows (four cases
    give a 2 x 2 grid).

    Args:
        case_ids: Cases in display order.

    Returns:
        Rows of ``(case_id, reference_kind, metric_key)`` panel specs.
    """

    panels = [(case_id, "primary", "complex") for case_id in case_ids]
    n_columns = len(panels) if len(panels) <= 3 else -(-len(panels) // 2)
    return [panels[start:start + n_columns] for start in range(0, len(panels), max(n_columns, 1))]


def all_panels(case_ids: Sequence[str]) -> list[list[tuple[str, str, str]]]:
    """Return the full panel layout: case x reference rows, metric columns.

    Args:
        case_ids: Cases in display order.

    Returns:
        Rows of ``(case_id, reference_kind, metric_key)`` panel specs.
    """

    return [[(case_id, kind, metric) for metric in POOLED_METRICS]
            for case_id in case_ids for kind in REFERENCE_KINDS]


def plot_curves(
    runs: Sequence[tuple[str, Path]],
    pooled: dict[tuple[str, str], list[dict[str, str]]],
    panel_grid: Sequence[Sequence[tuple[str, str, str]]],
    previous_lambda: float | None,
    title: str,
    path: Path,
    single_volume: bool = False,
) -> None:
    """Plot pooled NRMSE versus lambda on a grid of panels.

    Each run is one series with its own color and marker; an open circle marks
    its grid minimum and the label gives the refined minimum.

    Args:
        runs: ``(label, root)`` pairs in series order (at most three).
        pooled: Pooled rows keyed by ``(label, kind)``.
        panel_grid: Rows of ``(case_id, reference_kind, metric_key)`` specs,
            for example from :func:`focused_panels` or :func:`all_panels`.
        previous_lambda: Optional earlier choice drawn as a dashed reference.
        title: Figure title.
        path: PNG path to write.
        single_volume: Label the metrics as single-volume (no echo pooling).

    Raises:
        ValueError: If more runs are given than fixed series styles exist.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(runs) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} runs can be compared in one figure.")
    n_rows, n_columns = len(panel_grid), max(len(row) for row in panel_grid)
    height = 3.1 * n_rows + 0.6
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(5.5 * n_columns, height), sharex=True, squeeze=False)
    for row_index, panel_row in enumerate(panel_grid):
        for column_index, (case_id, kind, metric_key) in enumerate(panel_row):
            metric = POOLED_METRICS[metric_key]
            axis = axes[row_index, column_index]
            for series_index, (label, _) in enumerate(runs):
                color = SERIES_COLORS[series_index]
                lambdas, values = wavelet_curve(pooled[(label, kind)], case_id, metric[kind])
                if not lambdas.size:
                    continue
                axis.plot(lambdas, values, color=color, linewidth=2, marker=SERIES_MARKERS[series_index],
                          markersize=4, label=label)
                found = refined_minimum(lambdas, values)
                axis.plot(found["grid_argmin"], found["grid_min"], marker="o", markersize=10,
                          markerfacecolor="none", markeredgecolor=color, markeredgewidth=2)
                axis.annotate(f"{found['refined_argmin']:.3g}", (found["grid_argmin"], found["grid_min"]),
                              textcoords="offset points", xytext=(0, -16 if series_index % 2 == 0 else 10),
                              ha="center", fontsize=9, color="#191919")
            axis.set_xscale("log")
            # Vertical padding keeps the minimum labels inside the panel.
            axis.margins(y=0.15)
            if previous_lambda is not None:
                axis.axvline(previous_lambda, color="#8c8c8c", linestyle="--", linewidth=1)
                if row_index == 0 and column_index == n_columns - 1:
                    axis.text(previous_lambda, axis.get_ylim()[1], f" previous choice {previous_lambda:g}",
                              fontsize=8, color="#666666", va="top")
            axis.grid(True, color="#e5e5e5", linewidth=0.8)
            axis.set_axisbelow(True)
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
            metric_label = metric["label"].removeprefix("pooled ") if single_volume else metric["label"]
            if metric[kind].endswith("reference_noise_removed"):
                metric_label += ", reference noise removed"
            axis.set_title(f"{case_id} | {REFERENCE_KINDS[kind][1]}\n{metric_label}", fontsize=9.5)
            if row_index == n_rows - 1:
                axis.set_xlabel("Wavelet lambda" if single_volume else "Wavelet lambda (shared across echoes)")
        for column_index in range(len(panel_row), n_columns):
            axes[row_index, column_index].set_visible(False)
    axes[0, 0].legend(title="test noise", fontsize=9, frameon=False)
    figure.suptitle(f"{title}: NRMSE vs lambda (circle = grid minimum, label = refined minimum)", fontsize=11)
    # Reserve a fixed band (in inches) for the title, whatever the panel count.
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.45 / height))
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _git_revision() -> str | None:
    """Return the git commit of this script, or ``None`` outside git.

    Returns:
        Hex commit id with a ``+dirty`` suffix when this script differs from
        the commit or is untracked.
    """

    script = Path(__file__).resolve()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=script.parent, check=True,
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", script.name],
                               cwd=script.parent, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("+dirty" if dirty else "")


def write_comparison(
    runs: Sequence[tuple[str, Path]],
    output_roots: Sequence[Path],
    name: str,
    previous_lambda: float | None,
    title: str,
    stems: Sequence[str] = (DEFAULT_EVALUATION_STEM,),
) -> list[dict[str, Any]]:
    """Build the comparison once and install it under every output root.

    The figure and tables are first written to a temporary directory and then
    copied, so all output roots receive identical files.

    Args:
        runs: ``(label, root)`` pairs.
        output_roots: Run roots that receive ``figures/<name>`` and
            ``evaluation/<name>``.
        name: Output subdirectory name.
        previous_lambda: Optional earlier choice shown in the figure and
            tabulated as a penalty.
        title: Figure title.
        stems: Evaluation stems whose cases are combined.

    Returns:
        The minima rows.

    Raises:
        FileExistsError: If any target subdirectory already exists.
        ValueError: If labels or stems are duplicated, a case occurs in two
            stems, or no minima are found.
    """

    labels = [label for label, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Run labels must be unique: {labels}")
    stems = validate_stems(stems)
    targets = [(root / "figures" / name, root / "evaluation" / name) for root in output_roots]
    for directory in (path for pair in targets for path in pair):
        if directory.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {directory}")

    layout = shared_table_layout(runs, stems)
    minima, pooled, case_ids = collect_minima(runs, stems, previous_lambda)
    if not minima:
        raise ValueError("No Wavelet curves were found in the evaluation tables.")
    inputs = {
        label: {stem: {kind: {role: {"path": str(path), "sha256": sha256_file(path)}
                              for role, path in paths.items()}
                       for kind, paths in by_kind.items()}
                for stem, by_kind in run_tables(root, stems).items()}
        for label, root in runs
    }
    with tempfile.TemporaryDirectory() as scratch:
        staging = Path(scratch)
        single_volume = layout == SINGLE_VOLUME_LAYOUT
        plot_curves(runs, pooled, focused_panels(case_ids), previous_lambda, title, staging / FIGURE_NAME,
                    single_volume)
        plot_curves(runs, pooled, all_panels(case_ids), previous_lambda, title,
                    staging / ALL_PANELS_FIGURE_NAME, single_volume)
        (staging / "lambda_minima.json").write_text(json.dumps(minima, indent=2) + "\n", encoding="utf-8")
        with (staging / "lambda_minima.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(minima[0]))
            writer.writeheader()
            writer.writerows(minima)
        outputs = {filename: sha256_file(staging / filename)
                   for filename in (FIGURE_NAME, ALL_PANELS_FIGURE_NAME, "lambda_minima.csv", "lambda_minima.json")}
        manifest = {
            "purpose": "Compare noise-controlled sweep runs across recorrupted-split alpha; no parameter is selected.",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": Path(__file__).name,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "tool_git_revision": _git_revision(),
            "runs": [{"label": label, "root": str(root)} for label, root in runs],
            "evaluation_stems": stems,
            "table_layout": layout,
            "case_order": case_ids,
            "inputs": inputs,
            "previous_lambda": previous_lambda,
            "refinement": "parabola in log(lambda) through the grid minimum and its neighbours",
            "penalties": ("metric minus the grid minimum (absolute) and that difference divided by the grid "
                          f"minimum (relative), for previous_lambda when on the grid and for the {LAMBDA0_METHOD} "
                          "control when the table holds it (per-echo tables)"),
            "outputs": {"figure": f"figures/{name}/{FIGURE_NAME}",
                        "figure_all_panels": f"figures/{name}/{ALL_PANELS_FIGURE_NAME}",
                        "tables": [f"evaluation/{name}/lambda_minima.csv", f"evaluation/{name}/lambda_minima.json"],
                        "sha256": outputs},
            "installed_under": [str(root) for root in output_roots],
        }
        for figure_dir, table_dir in targets:
            figure_dir.mkdir(parents=True)
            table_dir.mkdir(parents=True)
            for filename in (FIGURE_NAME, ALL_PANELS_FIGURE_NAME):
                shutil.copyfile(staging / filename, figure_dir / filename)
            for filename in ("lambda_minima.csv", "lambda_minima.json"):
                shutil.copyfile(staging / filename, table_dir / filename)
            write_json_atomic(table_dir / "comparison_manifest.json", manifest)
    return minima


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and write the comparison.

    Args:
        argv: Optional argument list; ``None`` uses ``sys.argv``.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", nargs=2, metavar=("LABEL", "ROOT"), required=True,
                        help="Series label and run root; repeat for each run (at most three).")
    parser.add_argument("--output-root", action="append", type=Path, required=True,
                        help="Run root that receives figures/<name> and evaluation/<name>; repeatable.")
    parser.add_argument("--name", default="alpha_comparison", help="Output subdirectory name.")
    parser.add_argument("--previous-lambda", type=float, default=None,
                        help="Earlier lambda choice drawn as a dashed reference line.")
    parser.add_argument("--title", default="Noise-controlled synthetic-Wave sweep", help="Figure title prefix.")
    parser.add_argument("--evaluation-stem", action="append", default=None, metavar="STEM",
                        help=f"Evaluation stem to read; repeat to combine a sweep with case extensions "
                             f"(default {DEFAULT_EVALUATION_STEM}).")
    args = parser.parse_args(argv)
    runs = [(label, Path(root)) for label, root in args.run]
    stems = args.evaluation_stem or [DEFAULT_EVALUATION_STEM]
    minima = write_comparison(runs, args.output_root, args.name, args.previous_lambda, args.title, stems)
    for row in minima:
        if row["pooling"] in (POOLED_LAYOUT, SINGLE_VOLUME_LAYOUT):
            penalty = row["previous_lambda_relative_penalty"]
            print(f"{row['run']:>10} {row['reference']:>12} {row['case_id']:>24} {row['metric']:<52} "
                  f"grid {row['grid_argmin']:.4g} refined {row['refined_argmin']:.4g}"
                  f"{' EDGE' if row['at_grid_edge'] else ''}"
                  f"{'' if penalty is None else f' previous +{100 * penalty:.2f}%'}")


if __name__ == "__main__":
    main()
