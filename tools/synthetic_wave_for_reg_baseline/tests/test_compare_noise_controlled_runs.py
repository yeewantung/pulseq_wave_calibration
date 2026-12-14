"""Tests for the cross-alpha comparison of noise-controlled sweep runs."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from compare_noise_controlled_runs import (  # noqa: E402
    collect_minima,
    focused_panels,
    main,
    penalties,
    refined_minimum,
    wavelet_curve,
    write_comparison,
)

LAMBDAS = (0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05)


def _write_table(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows as a metrics CSV.

    Args:
        path: CSV path; parent directories are created.
        rows: Row dictionaries sharing the same keys.
    """

    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


LAMBDA0_VALUE = 0.03


def _make_run(
    root: Path,
    optimum: float,
    stem: str = "coarse",
    case_ids: tuple[str, ...] = ("native_r3x1", "native_r3x3"),
) -> None:
    """Create the four evaluation tables of a fake run with a known optimum.

    Every curve is an exact parabola in log(lambda) with its minimum at
    ``optimum``; a lambda-zero control row checks that non-Wavelet rows are
    ignored by the curves and enter only the lambda-zero penalty.

    Args:
        root: Run root to populate.
        optimum: Lambda at which every curve is minimal.
        stem: Evaluation stem of the tables.
        case_ids: Cases written into the tables.
    """

    def value(lam: float) -> float:
        """Return the synthetic metric at ``lam``."""
        return 0.02 + 0.001 * (np.log(lam) - np.log(optimum)) ** 2

    for directory in (stem, f"{stem}_shared_noise_reference"):
        pooled, per_echo = [], []
        for case_id in case_ids:
            pooled.append({"case_id": case_id, "method": "fista_lambda0", "lambda": 0.0,
                           "global_magnitude_nrmse_brain": 0.001, "global_complex_nrmse_brain": 0.001,
                           "global_complex_nrmse_brain_reference_noise_removed": 0.001})
            for echo_id in ("echo-01", "echo-02"):
                per_echo.append({"case_id": case_id, "echo_id": echo_id, "method": "fista_lambda0",
                                 "lambda": 0.0, "nrmse_brain": LAMBDA0_VALUE,
                                 "complex_nrmse_brain": LAMBDA0_VALUE})
            for lam in LAMBDAS:
                pooled.append({"case_id": case_id, "method": "wavelet", "lambda": lam,
                               "global_magnitude_nrmse_brain": value(lam),
                               "global_complex_nrmse_brain": value(lam),
                               "global_complex_nrmse_brain_reference_noise_removed": value(lam)})
                for echo_id in ("echo-01", "echo-02"):
                    per_echo.append({"case_id": case_id, "echo_id": echo_id, "method": "wavelet",
                                     "lambda": lam, "nrmse_brain": value(lam), "complex_nrmse_brain": value(lam)})
        _write_table(root / "evaluation" / f"{directory}_shared_lambda" / "metrics.csv", pooled)
        _write_table(root / "evaluation" / directory / "metrics.csv", per_echo)


def _make_single_volume_run(root: Path, optimum: float, echo_ids: tuple[str, ...] = ("echo-01",)) -> None:
    """Create the per-volume tables of a fake single-volume (MPRAGE-like) run.

    No ``*_shared_lambda`` table is written. Every curve is an exact parabola
    in log(lambda) with its minimum at ``optimum``.

    Args:
        root: Run root to populate.
        optimum: Lambda at which every curve is minimal.
        echo_ids: Volume ids per case; more than one makes the table invalid
            for the single-volume layout.
    """

    def value(lam: float) -> float:
        """Return the synthetic metric at ``lam``."""
        return 0.04 + 0.002 * (np.log(lam) - np.log(optimum)) ** 2

    for directory, columns in (("coarse", ("nrmse_brain", "complex_nrmse_brain",
                                           "complex_nrmse_brain_reference_noise_removed")),
                               ("coarse_shared_noise_reference", ("nrmse_brain", "complex_nrmse_brain"))):
        rows = []
        for case_id in ("native_r3x1", "native_r3x3"):
            for echo_id in echo_ids:
                rows.append({"case_id": case_id, "echo_id": echo_id, "method": "fista_lambda0", "lambda": 0.0,
                             **{column: LAMBDA0_VALUE * 2 for column in columns}})
                for lam in LAMBDAS:
                    rows.append({"case_id": case_id, "echo_id": echo_id, "method": "wavelet", "lambda": lam,
                                 **{column: value(lam) for column in columns}})
        _write_table(root / "evaluation" / directory / "metrics.csv", rows)


class RefinedMinimumTest(unittest.TestCase):
    """Grid and log-parabola minimum location."""

    def test_exact_log_parabola_is_recovered(self) -> None:
        """An off-grid optimum of an exact log-parabola is found exactly."""
        lambdas = np.array(LAMBDAS)
        values = (np.log(lambdas) - np.log(0.013)) ** 2
        found = refined_minimum(lambdas, values)
        self.assertEqual(found["grid_argmin"], 0.0125)
        self.assertFalse(found["at_grid_edge"])
        self.assertAlmostEqual(found["refined_argmin"], 0.013, places=10)

    def test_edge_minimum_is_flagged_and_not_refined(self) -> None:
        """A monotone curve reports its edge minimum without extrapolation."""
        lambdas = np.array(LAMBDAS)
        found = refined_minimum(lambdas, lambdas.copy())
        self.assertTrue(found["at_grid_edge"])
        self.assertEqual(found["refined_argmin"], LAMBDAS[0])

    def test_empty_curve_is_rejected(self) -> None:
        """An empty curve raises instead of returning a fake minimum."""
        with self.assertRaises(ValueError):
            refined_minimum(np.array([]), np.array([]))

    def test_curve_ignores_other_methods_and_sorts(self) -> None:
        """Only Wavelet rows of the requested case enter the curve, sorted by lambda."""
        rows = [
            {"case_id": "a", "method": "wavelet", "lambda": "0.02", "m": "2"},
            {"case_id": "a", "method": "fista_lambda0", "lambda": "0", "m": "9"},
            {"case_id": "a", "method": "wavelet", "lambda": "0.01", "m": "1"},
            {"case_id": "b", "method": "wavelet", "lambda": "0.01", "m": "5"},
        ]
        lambdas, values = wavelet_curve(rows, "a", "m")
        np.testing.assert_array_equal(lambdas, [0.01, 0.02])
        np.testing.assert_array_equal(values, [1.0, 2.0])


class WriteComparisonTest(unittest.TestCase):
    """End-to-end comparison on fake run roots."""

    def test_identical_outputs_in_every_root_and_no_overwrite(self) -> None:
        """Both roots receive identical files, a manifest, and a second run is refused."""
        with tempfile.TemporaryDirectory() as scratch:
            first, second = Path(scratch) / "run_a", Path(scratch) / "run_b"
            _make_run(first, 0.014)
            _make_run(second, 0.02)
            minima = write_comparison([("alpha 0.6", first), ("alpha 1.2", second)], [first, second],
                                      "alpha_comparison", 0.015, "Test sweep")

            pooled = {(row["run"], row["reference"], row["case_id"], row["metric"]): row["refined_argmin"]
                      for row in minima if row["pooling"] == "pooled"}
            self.assertEqual(len(pooled), 2 * 2 * 2 * 2)
            for (label, _, _, _), refined in pooled.items():
                self.assertAlmostEqual(refined, 0.014 if label == "alpha 0.6" else 0.02, places=8)
            self.assertEqual({row["pooling"] for row in minima}, {"pooled", "echo-01", "echo-02"})

            for name in ("lambda_minima.csv", "lambda_minima.json", "comparison_manifest.json"):
                self.assertEqual((first / "evaluation/alpha_comparison" / name).read_bytes(),
                                 (second / "evaluation/alpha_comparison" / name).read_bytes())
            for name in ("lambda_nrmse_curves.png", "lambda_nrmse_curves_all_panels.png"):
                self.assertEqual((first / "figures/alpha_comparison" / name).read_bytes(),
                                 (second / "figures/alpha_comparison" / name).read_bytes())
            manifest = json.loads((first / "evaluation/alpha_comparison/comparison_manifest.json").read_text())
            self.assertEqual([run["label"] for run in manifest["runs"]], ["alpha 0.6", "alpha 1.2"])
            self.assertEqual(len(manifest["inputs"]["alpha 0.6"]["coarse"]["primary"]["pooled"]["sha256"]), 64)
            self.assertEqual(manifest["evaluation_stems"], ["coarse"])

            with self.assertRaises(FileExistsError):
                write_comparison([("alpha 0.6", first)], [first], "alpha_comparison", None, "Test sweep")

    def test_extension_stems_are_combined_in_display_order(self) -> None:
        """A base sweep and a case extension give one four-case comparison."""
        with tempfile.TemporaryDirectory() as scratch:
            first, second = Path(scratch) / "run_a", Path(scratch) / "run_b"
            for root, optimum in ((first, 0.014), (second, 0.02)):
                _make_run(root, optimum)
                _make_run(root, optimum, "coarse_r3x2_cases", ("native_r3x2", "lin_low_resolution_r3x2"))
            minima = write_comparison([("alpha 0.6", first), ("alpha 1.2", second)], [first, second],
                                      "alpha_comparison_all_cases", 0.015, "Test sweep",
                                      ["coarse", "coarse_r3x2_cases"])

            expected = ["native_r3x1", "native_r3x2", "lin_low_resolution_r3x2", "native_r3x3"]
            pooled = [row for row in minima if row["pooling"] == "pooled"]
            self.assertEqual(list(dict.fromkeys(row["case_id"] for row in pooled)), expected)
            stems = {row["case_id"]: row["evaluation_stem"] for row in minima}
            self.assertEqual(stems["lin_low_resolution_r3x2"], "coarse_r3x2_cases")
            self.assertEqual(stems["native_r3x3"], "coarse")
            for row in pooled:
                self.assertAlmostEqual(row["refined_argmin"], 0.014 if row["run"] == "alpha 0.6" else 0.02,
                                       places=8)
            manifest = json.loads((second / "evaluation/alpha_comparison_all_cases/comparison_manifest.json")
                                  .read_text())
            self.assertEqual(manifest["case_order"], expected)
            self.assertEqual(set(manifest["inputs"]["alpha 1.2"]), {"coarse", "coarse_r3x2_cases"})
            self.assertTrue((first / "figures/alpha_comparison_all_cases/lambda_nrmse_curves.png").is_file())

    def test_case_in_two_stems_is_rejected(self) -> None:
        """A case evaluated under two stems would be ambiguous and is refused."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "run"
            _make_run(root, 0.01)
            _make_run(root, 0.01, "coarse_r3x2_cases", ("native_r3x1",))
            with self.assertRaisesRegex(ValueError, "native_r3x1"):
                collect_minima([("alpha 0.6", root)], ["coarse", "coarse_r3x2_cases"])
            self.assertFalse((root / "evaluation" / "cmp").exists())

    def test_penalties_of_previous_choice_and_lambda_zero(self) -> None:
        """Penalties are measured against the grid minimum, per echo for lambda 0."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "run"
            _make_run(root, 0.01)
            minima, _, _ = collect_minima([("alpha 0.6", root)], ["coarse"], previous_lambda=0.015)
        expected_previous = 0.001 * np.log(1.5) ** 2
        for row in minima:
            self.assertAlmostEqual(row["grid_min"], 0.02, places=12)
            self.assertAlmostEqual(row["previous_lambda_penalty"], expected_previous, places=12)
            self.assertAlmostEqual(row["previous_lambda_relative_penalty"], expected_previous / 0.02, places=10)
            if row["pooling"] == "pooled":
                # Pooled tables carry a lambda-0 row in this fake run, below the minimum.
                self.assertAlmostEqual(row["lambda0_penalty"], 0.001 - 0.02, places=12)
            else:
                self.assertAlmostEqual(row["lambda0_value"], LAMBDA0_VALUE, places=12)
                self.assertAlmostEqual(row["lambda0_relative_penalty"], (LAMBDA0_VALUE - 0.02) / 0.02, places=10)

    def test_off_grid_previous_choice_reports_no_penalty(self) -> None:
        """A previous lambda that is not on the grid is not interpolated."""
        lambdas = np.array(LAMBDAS)
        result = penalties(lambdas, lambdas.copy(), 0.005, 0.016, None)
        self.assertIsNone(result["value_at_previous_lambda"])
        self.assertIsNone(result["previous_lambda_penalty"])
        self.assertIsNone(result["lambda0_penalty"])

    def test_four_cases_give_a_two_by_two_headline(self) -> None:
        """Up to three cases share a row; four cases fill a 2 x 2 grid."""
        self.assertEqual([len(row) for row in focused_panels(["a", "b", "c"])], [3])
        self.assertEqual([len(row) for row in focused_panels(["a", "b", "c", "d"])], [2, 2])
        self.assertEqual([len(row) for row in focused_panels(["a", "b", "c", "d", "e"])], [3, 2])

    def test_command_line_repeats_evaluation_stem(self) -> None:
        """The CLI combines repeated --evaluation-stem values and refuses repeats."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "run"
            _make_run(root, 0.01)
            _make_run(root, 0.01, "coarse_r3x2_cases", ("native_r3x2",))
            with redirect_stdout(io.StringIO()):
                main(["--run", "alpha 0.6", str(root), "--output-root", str(root), "--name", "all_cases",
                      "--evaluation-stem", "coarse", "--evaluation-stem", "coarse_r3x2_cases"])
            manifest = json.loads((root / "evaluation/all_cases/comparison_manifest.json").read_text())
            self.assertEqual(manifest["evaluation_stems"], ["coarse", "coarse_r3x2_cases"])
            with self.assertRaises(ValueError):
                write_comparison([("alpha 0.6", root)], [root], "other", None, "Test", ["coarse", "coarse"])
            with self.assertRaises(ValueError):
                write_comparison([("alpha 0.6", root)], [root], "other", None, "Test", ["../coarse"])
            self.assertFalse((root / "evaluation/other").exists())

    def test_duplicate_labels_are_rejected(self) -> None:
        """Series labels must identify runs uniquely."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "run"
            _make_run(root, 0.01)
            with self.assertRaises(ValueError):
                write_comparison([("same", root), ("same", root)], [root], "cmp", None, "Test sweep")


class SingleVolumeLayoutTest(unittest.TestCase):
    """Runs without pooled tables (one volume per case, as in MPRAGE)."""

    def test_single_volume_runs_are_compared(self) -> None:
        """Per-volume tables give single_volume minima, figures and a layout record."""
        with tempfile.TemporaryDirectory() as scratch:
            first, second = Path(scratch) / "run_a", Path(scratch) / "run_b"
            _make_single_volume_run(first, 0.013)
            _make_single_volume_run(second, 0.021)
            minima = write_comparison([("alpha 0.6", first), ("alpha 1.2", second)], [first, second],
                                      "alpha_comparison", 0.03, "Test MPRAGE sweep")

            self.assertEqual({row["pooling"] for row in minima}, {"single_volume"})
            # Three primary metrics and two shared-noise metrics per case and run.
            self.assertEqual(len(minima), 2 * 2 * (3 + 2))
            for row in minima:
                self.assertAlmostEqual(row["refined_argmin"], 0.013 if row["run"] == "alpha 0.6" else 0.021,
                                       places=8)
                self.assertIsNotNone(row["lambda0_relative_penalty"])
            manifest = json.loads((first / "evaluation/alpha_comparison/comparison_manifest.json").read_text())
            self.assertEqual(manifest["table_layout"], "single_volume")
            self.assertEqual(set(manifest["inputs"]["alpha 0.6"]["coarse"]["primary"]), {"per_volume"})
            self.assertTrue((second / "figures/alpha_comparison/lambda_nrmse_curves.png").is_file())

    def test_several_volumes_without_pooled_table_are_rejected(self) -> None:
        """A two-echo run without pooled tables cannot pass as single-volume."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "run"
            _make_single_volume_run(root, 0.02, echo_ids=("echo-01", "echo-02"))
            with self.assertRaises(ValueError):
                write_comparison([("alpha 0.6", root)], [root], "cmp", None, "Test")
            self.assertFalse((root / "evaluation/cmp").exists())

    def test_mixed_layouts_are_rejected(self) -> None:
        """A pooled (GRE-like) run and a single-volume run are not compared together."""
        with tempfile.TemporaryDirectory() as scratch:
            pooled_root, volume_root = Path(scratch) / "gre", Path(scratch) / "mprage"
            _make_run(pooled_root, 0.015)
            _make_single_volume_run(volume_root, 0.04)
            with self.assertRaises(ValueError):
                write_comparison([("gre", pooled_root), ("mprage", volume_root)], [pooled_root], "cmp", None,
                                 "Test")
            self.assertFalse((pooled_root / "evaluation/cmp").exists())


if __name__ == "__main__":
    unittest.main()
