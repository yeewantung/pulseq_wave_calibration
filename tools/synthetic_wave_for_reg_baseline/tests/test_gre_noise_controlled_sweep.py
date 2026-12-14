"""Contracts for the format-version-4 noise-controlled GRE Wavelet sweep."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = TOOL_ROOT / "scripts"
CONFIG_ROOT = TOOL_ROOT / "configs"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from gre_synthetic_wave import validate_config_document  # noqa: E402
from gre_synthetic_wave_sweep import (  # noqa: E402
    _choose_synthstrip_orientation,
    _complex_fidelity_metrics,
    _evaluation_name,
    _operator_cases,
    _pooled_complex_metrics,
)


LAMBDAS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06]


def noise_controlled_config(output_parent: Path) -> dict:
    """Build a minimal valid format-version-4 configuration.

    Args:
        output_parent: Existing directory used as the output parent.

    Returns:
        Configuration dictionary accepted by ``validate_config_document``.
    """

    return {
        "format_version": 4,
        "workflow": "synthetic_wave_gre_regularization_sweep",
        "output_parent": str(output_parent),
        "run_name": "gre_noise_controlled_alpha0p6",
        "case_ids": ["native_r3x1", "native_r3x3"],
        "noise": {
            "prewhitening": True,
            "independent_reference": {"alpha": 0.6, "seed": 20261212},
        },
        "geometry": {
            "source_matrix_ro_lin_par": [256, 256, 72],
            "native_matrix_ro_lin_par": [250, 250, 72],
            "fov_mm_ro_lin_par": [220.0, 220.0, 180.0],
            "extended_wave_readout": 1000,
            "low_resolution_matrix_ro_lin_par": [250, 148, 72],
        },
        "sampling": {"mask_kind": "pure_cartesian_image_lattice", "residue_lin_par": [2, 0]},
        "coil_compression": {
            "physical_coils": 44,
            "virtual_coils": 24,
            "partition_chunk": 4,
            "readout_step": 4,
            "covariance": "trace_balanced_across_two_echoes",
        },
        "csm": {
            "calibration_echo": 1,
            "calibration_size_ro_lin_par": [250, 32, 32],
            "ecalib_maps": 1,
            "ecalib_crop": 0.6,
            "shared_across_echoes": True,
        },
        "brain_mask": {
            "method": "synthstrip",
            "source_case": "native_r3x1",
            "source_echo": 1,
            "freesurfer_home": "/opt/freesurfer",
            "border_mm": 1.0,
            "threads": 8,
        },
        "sweep": {
            "mode": "wavelet_only",
            "wavelet_lambdas": list(LAMBDAS),
            "iterations": 100,
            "tolerance": 1e-6,
        },
        "runtime": {"backend": "gpu", "bart": "bart", "fft_workers": 4},
    }


def validate(config: dict) -> dict:
    """Validate a configuration after adding the hash field ``load_config`` adds.

    Args:
        config: Configuration dictionary.

    Returns:
        Resolved configuration metadata.
    """

    return {**validate_config_document(config), "config_sha256": "0" * 64}


class NoiseControlledConfigTests(unittest.TestCase):
    """Validate the version-4 schema and its rejection rules."""

    def setUp(self) -> None:
        """Create a temporary output parent and a valid configuration."""

        self.temporary = tempfile.TemporaryDirectory()
        self.config = noise_controlled_config(Path(self.temporary.name))

    def tearDown(self) -> None:
        """Remove the temporary output parent."""

        self.temporary.cleanup()

    def test_accepts_split_with_both_native_cases(self) -> None:
        """Record split factors, SynthStrip settings, and a wider lambda grid."""

        validated = validate(self.config)
        self.assertEqual(validated["format_version"], 4)
        self.assertEqual(validated["case_ids"], ["native_r3x1", "native_r3x3"])
        split = validated["noise"]["independent_reference"]
        self.assertAlmostEqual(split["test_noise_variance_factor"], 1.36)
        self.assertAlmostEqual(split["reference_noise_variance_factor"], 1.0 + 1.0 / 0.36)
        self.assertEqual(validated["noise"]["air_noise_profile"]["smoothing_positions"], 9)
        self.assertEqual(validated["brain_mask_settings"]["method"], "synthstrip")
        self.assertEqual(validated["wavelet_lambdas"], LAMBDAS)
        self.assertEqual(validated["coarse_jobs_per_group"], len(LAMBDAS) + 1)
        self.assertEqual(validated["coarse_job_count"], 2 * 2 * (len(LAMBDAS) + 1))

    def test_accepts_shared_noise_design_without_split(self) -> None:
        """Allow a prewhitened run whose reference is the source itself."""

        self.config["noise"]["independent_reference"] = None
        self.config["case_ids"] = ["native_r3x1"]
        validated = validate(self.config)
        self.assertIsNone(validated["noise"]["independent_reference"])
        self.assertEqual(list(_operator_cases(validated)), ["native_r3x1"])

    def test_rejects_invalid_noise_protocols(self) -> None:
        """Reject unwhitened runs, invalid alpha/seed, and unknown estimator keys."""

        edits = (
            lambda c: c["noise"].update(prewhitening=False),
            lambda c: c["noise"]["independent_reference"].update(alpha=0.0),
            lambda c: c["noise"]["independent_reference"].update(alpha=float("nan")),
            lambda c: c["noise"]["independent_reference"].update(seed=-1),
            lambda c: c["noise"]["independent_reference"].update(seed=True),
            lambda c: c["noise"].update(air_noise_profile={"unknown": 1}),
            lambda c: c["noise"].update(air_noise_profile={"threshold_fraction": 1.5}),
        )
        for edit in edits:
            config = copy.deepcopy(self.config)
            edit(config)
            with self.assertRaises(ValueError):
                validate(config)

    def test_rejects_historical_cases_masks_and_reuse(self) -> None:
        """Keep version 4 on native cases with its own SynthStrip mask."""

        edits = (
            lambda c: c.update(case_ids=["native_r3x1", "native_r3x1"]),
            lambda c: c.update(case_ids=["lowres_r3x1"]),
            lambda c: c.update(case_ids=["native_r3x3"]),
            lambda c: c.update(case_ids=[]),
            lambda c: c.update(reused_brain_mask={"path": "/x", "sha256": "0" * 64}),
            lambda c: c["brain_mask"].update(method="bet"),
            lambda c: c["brain_mask"].update(freesurfer_home="relative/freesurfer"),
            lambda c: c["brain_mask"].update(threads=0),
            lambda c: c["coil_compression"].update(virtual_coils=20),
        )
        for edit in edits:
            config = copy.deepcopy(self.config)
            edit(config)
            with self.assertRaises(ValueError):
                validate(config)

    def test_tracked_example_config_matches_schema(self) -> None:
        """Keep the tracked example valid once its placeholder parent exists."""

        document = json.loads(
            (CONFIG_ROOT / "gre_noise_controlled_wavelet_sweep.example.json").read_text(encoding="utf-8")
        )
        document["output_parent"] = self.temporary.name
        validated = validate(document)
        self.assertEqual(validated["format_version"], 4)
        self.assertIsNotNone(validated["noise"]["independent_reference"])


class ComplexFidelityMetricTests(unittest.TestCase):
    """Check complex NRMSE and its reference-noise-removed estimate."""

    def test_noise_removed_nrmse_recovers_truth_error(self) -> None:
        """Subtracting the independent reference-noise energy removes its bias."""

        rng = np.random.default_rng(3)
        shape = (40, 40, 40)
        truth = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 5.0
        candidate_error = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 0.5
        reference_noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1.0
        brain = np.zeros(shape, dtype=bool)
        brain[5:35, 5:35, 5:35] = True
        noise_energy = 2.0 * 1.0**2 * float(brain.sum())
        metrics = _complex_fidelity_metrics(
            truth + reference_noise, truth + candidate_error, brain, noise_energy
        )
        true_nrmse = math.sqrt(
            np.sum(np.abs(candidate_error[brain]) ** 2) / np.sum(np.abs(truth[brain]) ** 2)
        )
        self.assertGreater(metrics["complex_nrmse_brain"], 1.5 * true_nrmse)
        self.assertAlmostEqual(
            metrics["complex_nrmse_brain_reference_noise_removed"], true_nrmse, delta=0.05 * true_nrmse
        )
        without = _complex_fidelity_metrics(truth + reference_noise, truth + candidate_error, brain, None)
        self.assertNotIn("complex_nrmse_brain_reference_noise_removed", without)

    def test_pooling_sums_energies_across_echoes(self) -> None:
        """Pool energies, not per-echo ratios, and require noise for every echo."""

        first = {
            "complex_error_energy_brain": 4.0,
            "complex_reference_energy_brain": 100.0,
            "expected_reference_noise_energy_brain": 1.0,
        }
        second = {
            "complex_error_energy_brain": 12.0,
            "complex_reference_energy_brain": 300.0,
            "expected_reference_noise_energy_brain": 3.0,
        }
        pooled = _pooled_complex_metrics([first, second])
        self.assertAlmostEqual(pooled["global_complex_nrmse_brain"], math.sqrt(16.0 / 400.0))
        self.assertAlmostEqual(
            pooled["global_complex_nrmse_brain_reference_noise_removed"], math.sqrt(12.0 / 396.0)
        )
        partial = {key: value for key, value in second.items() if "noise" not in key}
        self.assertNotIn(
            "global_complex_nrmse_brain_reference_noise_removed", _pooled_complex_metrics([first, partial])
        )
        self.assertEqual(_pooled_complex_metrics([{"nrmse_brain": 0.1}]), {})

    def test_evaluation_names_keep_reference_kinds_apart(self) -> None:
        """Write shared-noise evaluations beside, never over, primary ones."""

        self.assertEqual(_evaluation_name("coarse", "primary"), "coarse")
        self.assertEqual(_evaluation_name("coarse", "shared-noise"), "coarse_shared_noise_reference")
        with self.assertRaises(ValueError):
            _evaluation_name("coarse", "other")


class SynthStripOrientationTests(unittest.TestCase):
    """Choose the SynthStrip input orientation from the scanner DICOM."""

    def test_point_inverted_reference_is_detected(self) -> None:
        """Pick reversal for a point-inverted copy and keep a correct copy as is."""

        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(9)
        volume = gaussian_filter(rng.standard_normal((40, 36, 20)), 3.0).astype(np.float32)
        volume[:20, :12, :8] += 2.0  # asymmetric structure
        affine = np.diag([1.0, 1.0, 2.0, 1.0])
        affine[:3, 3] = [-20.0, -18.0, -20.0]
        inverted = _choose_synthstrip_orientation(volume[::-1, ::-1, ::-1].copy(), affine, volume, affine)
        self.assertTrue(inverted["reverse_all_axes"])
        self.assertGreater(inverted["dicom_ncc_all_axes_reversed"], 0.99)
        upright = _choose_synthstrip_orientation(volume, affine, volume, affine)
        self.assertFalse(upright["reverse_all_axes"])
        with self.assertRaises(ValueError):
            _choose_synthstrip_orientation(
                rng.standard_normal(volume.shape).astype(np.float32), affine, volume, affine
            )


class NoiseControlledLauncherTests(unittest.TestCase):
    """Check the tracked launcher and its private-path-free example."""

    def test_launcher_pauses_for_mask_and_evaluates_both_references(self) -> None:
        """Stop for mask approval, then evaluate both references without selection."""

        source = (SCRIPT_ROOT / "run_gre_noise_controlled_wavelet_sweep.sh").read_text(encoding="utf-8")
        self.assertIn("format_version\") != 4", source)
        self.assertIn("prepare-brain-mask", source)
        self.assertIn("approve-brain-mask", source)
        self.assertLess(source.index("prepare-brain-mask"), source.index("run_entry prepare-cases"))
        self.assertNotIn("reuse-brain-mask", source)
        self.assertIn('evaluate --sweep coarse --reference "$1"', source)
        self.assertIn('plot-shared-lambda --sweep coarse --reference "$1"', source)
        self.assertIn("evaluate_reference primary", source)
        self.assertIn("evaluate_reference shared-noise", source)
        self.assertIn("No parameter winner was selected", source)
        self.assertNotIn("record-selection", source)

    def test_tracked_examples_are_private_path_free(self) -> None:
        """Keep server paths exclusively in ignored local files."""

        paths = (
            SCRIPT_ROOT / "run_gre_noise_controlled_wavelet_sweep.example.sh",
            SCRIPT_ROOT / "run_gre_noise_controlled_wavelet_sweep.sh",
            CONFIG_ROOT / "gre_noise_controlled_wavelet_sweep.example.json",
        )
        forbidden = ("/autofs/", "/homes/", "yd918", "MID00", "FID", "daisy")
        for path in paths:
            source = path.read_text(encoding="utf-8")
            self.assertFalse(any(value in source for value in forbidden), path)


if __name__ == "__main__":
    unittest.main()
