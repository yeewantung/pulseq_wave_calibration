"""Contracts for the noise-controlled synthetic-Wave MPRAGE Wavelet sweep."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = TOOL_ROOT / "scripts"
CONFIG_ROOT = TOOL_ROOT / "configs"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import mprage_noise_controlled_sweep as sweep  # noqa: E402
from gre_synthetic_wave import bart_wave_restoration_factor  # noqa: E402

# Global phase of GPU BART ``wave -r 0`` relative to the synthesis convention,
# measured on full-sampling toy problems (RO, LIN, PAR, EXT) -> phase.
MEASURED_BART_WAVE_PHASES = {
    (64, 32, 32, 256): 1,
    (62, 30, 24, 248): 1j,
    (64, 30, 32, 256): -1,
    (62, 32, 24, 248): -1j,
    (60, 32, 32, 240): -1,
    (58, 32, 32, 232): 1j,
    (64, 28, 32, 256): 1,
    (64, 32, 30, 256): -1,
    (64, 32, 28, 256): 1,
    (64, 32, 32, 252): -1,
    (64, 32, 32, 260): -1,
    (250, 250, 72, 1000): -1j,
    (256, 256, 256, 1024): 1,
}


def example_config(output_parent: Path) -> dict:
    """Load the tracked example configuration with a usable output parent.

    Args:
        output_parent: Existing directory substituted for the placeholder.

    Returns:
        Configuration dictionary.
    """

    document = json.loads((CONFIG_ROOT / "mprage_noise_controlled_wavelet_sweep.example.json").read_text(encoding="utf-8"))
    document["output_parent"] = str(output_parent)
    document["brain_mask"]["freesurfer_home"] = "/opt/freesurfer"
    return document


class ConfigValidationTest(unittest.TestCase):
    """Accept the example configuration and reject contract violations."""

    def setUp(self) -> None:
        """Create a temporary output parent."""

        self.temporary = tempfile.TemporaryDirectory()
        self.parent = Path(self.temporary.name)

    def tearDown(self) -> None:
        """Remove the temporary output parent."""

        self.temporary.cleanup()

    def test_example_config_is_valid(self) -> None:
        """The example yields 2 cases x (15 Wavelet + FISTA-r0) = 32 jobs."""

        validated = sweep.validate_config_document(example_config(self.parent))
        self.assertEqual(validated["case_ids"], ["native_r3x1", "native_r3x3"])
        self.assertEqual(validated["job_count"], 32)
        self.assertEqual(validated["candidate_settings"][0]["method"], "fista_lambda0")
        self.assertEqual(validated["csm"]["calibration_size_ro_lin_par"], [32, 32, 32])
        split = validated["noise"]["independent_reference"]
        self.assertAlmostEqual(split["test_noise_variance_factor"], 1.36)
        self.assertAlmostEqual(split["reference_noise_variance_factor"], 1.0 + 1.0 / 0.36)
        self.assertEqual(validated["run_root"], str(self.parent / "mprage_noise_controlled_alpha0p6"))

    def test_lambda_grid_brackets_previous_mprage_selections(self) -> None:
        """The example grid extends well beyond 0.03-0.045 on both sides."""

        lambdas = example_config(self.parent)["sweep"]["wavelet_lambdas"]
        self.assertEqual(len(lambdas), 15)
        self.assertLessEqual(lambdas[0], 0.03 / 2.5)
        self.assertGreaterEqual(lambdas[-1], 0.045 * 3)

    def test_rejections(self) -> None:
        """Reject edits that would break the workflow contract."""

        edits = {
            "workflow": lambda d: d.update(workflow="synthetic_wave_gre_regularization_sweep"),
            "format": lambda d: d.update(format_version=4),
            "cases_without_r3x1": lambda d: d.update(case_ids=["native_r3x3"]),
            "unknown_case": lambda d: d.update(case_ids=["native_r3x1", "native_r3x2"]),
            "full_readout_calibration": lambda d: d["csm"].update(calibration_size_ro_lin_par=[256, 32, 32]),
            "crop": lambda d: d["csm"].update(ecalib_crop=1.5),
            "cpu": lambda d: d["runtime"].update(backend="cpu"),
            "no_prewhitening": lambda d: d["noise"].update(prewhitening=False),
            "negative_alpha": lambda d: d["noise"]["independent_reference"].update(alpha=-1.0),
            "geometry": lambda d: d["geometry"].update(extended_wave_readout=1000),
            "coils": lambda d: d["coil_compression"].update(virtual_coils=12),
            "llr": lambda d: d["sweep"].update(llr_lambdas=[0.01]),
            "unsorted": lambda d: d["sweep"].update(wavelet_lambdas=[0.02, 0.01]),
            "iterations": lambda d: d["sweep"].update(iterations=50),
            "bet_mask": lambda d: d["brain_mask"].update(method="bet"),
            "extra_input": lambda d: d["inputs"].update(measured_wave_twix="/x.dat"),
            "missing_parent": lambda d: d.update(output_parent=str(self.parent / "missing")),
        }
        for label, edit in edits.items():
            document = copy.deepcopy(example_config(self.parent))
            edit(document)
            with self.subTest(label=label), self.assertRaises(ValueError):
                sweep.validate_config_document(document)

    def test_shared_noise_design_is_accepted(self) -> None:
        """A null split reproduces the historical shared-noise reference design."""

        document = example_config(self.parent)
        document["noise"]["independent_reference"] = None
        validated = sweep.validate_config_document(document)
        self.assertIsNone(validated["noise"]["independent_reference"])


class RestorationTest(unittest.TestCase):
    """BART Wave restoration on MPRAGE and GRE grids."""

    def test_phase_matches_measured_bart_grids(self) -> None:
        """The closed-form phase reproduces all thirteen measured toy grids."""

        for (ro, lin, par, ext), expected in MEASURED_BART_WAVE_PHASES.items():
            with self.subTest(grid=(ro, lin, par, ext)):
                phase = sweep.bart_wave_fftmod_phase((ro, lin, par), (ext, lin, par))
                self.assertAlmostEqual(phase, complex(expected))

    def test_gre_grid_agrees_with_gre_restoration(self) -> None:
        """On the GRE grid the general phase equals the GRE-specific formula."""

        gre = bart_wave_restoration_factor((250, 250, 72), 2.0, (1000, 250, 72))
        general = sweep.mprage_restoration_factor((250, 250, 72), 2.0, (1000, 250, 72))
        self.assertAlmostEqual(abs(gre - general) / abs(gre), 0.0, places=12)

    def test_mprage_grid_has_unit_phase_and_gre_formula_differs(self) -> None:
        """On 256^3 / EXT 1024 the phase is +1, where the GRE formula gives +i."""

        factor = sweep.mprage_restoration_factor((256, 256, 256), 3.0, (1024, 256, 256))
        self.assertAlmostEqual(factor.imag, 0.0)
        self.assertAlmostEqual(factor.real, 3.0 * math.sqrt(1024 * 256 * 256))
        gre = bart_wave_restoration_factor((256, 256, 256), 3.0, (1024, 256, 256))
        self.assertAlmostEqual(gre / abs(gre), 1j)

    def test_odd_or_incompatible_shapes_are_rejected(self) -> None:
        """Only validated even, LIN/PAR-matched grids are accepted."""

        with self.assertRaises(ValueError):
            sweep.bart_wave_fftmod_phase((255, 256, 256), (1024, 256, 256))
        with self.assertRaises(ValueError):
            sweep.bart_wave_fftmod_phase((256, 256, 256), (1024, 256, 128))

    def test_restoration_check_detects_wrong_phase(self) -> None:
        """A +/-i global phase error on the FISTA control fails loudly."""

        rng = np.random.default_rng(0)
        reference = (rng.standard_normal((8, 8, 8)) + 1j * rng.standard_normal((8, 8, 8))).astype(np.complex64)
        brain = np.ones(reference.shape, dtype=bool)
        record = sweep.restoration_check(reference, reference * np.complex64(1.01), brain)
        self.assertAlmostEqual(record["least_squares_scale_phase_rad"], 0.0, places=5)
        with self.assertRaises(ValueError):
            sweep.restoration_check(reference, reference * np.complex64(1j), brain)


class SamplingTest(unittest.TestCase):
    """Pure-lattice masks equal those of the earlier MPRAGE sweeps."""

    def test_case_masks(self) -> None:
        """R3x1 keeps 85 x 256 and R3x3 85 x 85 phase-encoding positions."""

        expected = {"native_r3x1": 85 * 256, "native_r3x3": 85 * 85}
        for case_id, count in expected.items():
            mask, metadata = sweep.case_mask(case_id)
            self.assertEqual(mask.shape, (256, 256))
            self.assertEqual(int(mask.sum()), count)
            self.assertEqual(metadata["logical_sha256"], sweep.MPRAGE_CASES[case_id]["expected_mask_logical_sha256"])


class GeometryTest(unittest.TestCase):
    """The folded logical affine reproduces the historical MPRAGE export."""

    def test_folded_axis_reversal_matches_historical_canonicalization(self) -> None:
        """Logical-array transform equals reversing axis 0 and canonicalizing."""

        from run_no_wave_sense import canonicalize_to_ras

        # Affine of the physically reversed array as measured on the source TWIX.
        reversed_affine = np.array(
            [[0.0, 0.0, -1.0, 127.5], [0.0, 1.0, 0.0, -140.2], [-1.0, 0.0, 0.0, 150.3], [0.0, 0.0, 0.0, 1.0]]
        )
        fake = types.ModuleType("utils.nifti_export_twix")
        fake.make_nifti_affine_from_twix = lambda **kwargs: (reversed_affine, (1.0, 1.0, 1.0), {"fake": True})
        package = types.ModuleType("utils")
        package.nifti_export_twix = fake
        shape = (6, 5, 4)
        with mock.patch.dict(sys.modules, {"utils": package, "utils.nifti_export_twix": fake}):
            geometry = sweep.mprage_nifti_geometry(Path("source.dat"), 1, shape)
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        historical, historical_affine, _ = canonicalize_to_ras(values[::-1], reversed_affine)
        folded = sweep._apply_orientation(values, geometry["logical_to_canonical_ras_transform"])
        np.testing.assert_array_equal(folded, historical)
        np.testing.assert_allclose(np.asarray(geometry["canonical_ras_affine"]), historical_affine)
        back = sweep._apply_orientation(folded, geometry["canonical_ras_to_logical_transform"])
        np.testing.assert_array_equal(back, values)


class LauncherTest(unittest.TestCase):
    """Runner and tracked-file contracts."""

    def test_runner_locks_memory_heavy_stages_and_pauses_for_mask(self) -> None:
        """prepare-source and prepare-csm take BART_ECALIB_LOCK; the mask gate precedes cases."""

        source = (SCRIPT_ROOT / "run_mprage_noise_controlled_wavelet_sweep.sh").read_text(encoding="utf-8")
        self.assertIn('flock "$BART_ECALIB_LOCK"', source)
        self.assertIn("run_stage locked prepare-source prepare-source", source)
        self.assertIn("run_stage locked prepare-csm prepare-csm", source)
        self.assertIn("stage_resources.tsv", source)
        self.assertIn("--new-run", source)
        self.assertIn("approve-brain-mask", source)
        self.assertLess(source.index("prepare-brain-mask prepare-brain-mask"), source.index("prepare-cases prepare-cases"))
        self.assertIn("evaluate_reference primary", source)
        self.assertIn("evaluate_reference shared-noise", source)

    def test_tracked_files_are_private_path_free(self) -> None:
        """Keep server paths and acquisition identifiers in ignored local files only."""

        paths = (
            SCRIPT_ROOT / "mprage_noise_controlled_sweep.py",
            SCRIPT_ROOT / "run_mprage_noise_controlled_wavelet_sweep.sh",
            SCRIPT_ROOT / "run_mprage_noise_controlled_wavelet_sweep.example.sh",
            CONFIG_ROOT / "mprage_noise_controlled_wavelet_sweep.example.json",
            TOOL_ROOT / "docs" / "synthetic_mprage_noise_controlled_sweep.md",
        )
        forbidden = ("/autofs/", "/homes/", "yd918", "MID0", "FID", "daisy")
        for path in paths:
            source = path.read_text(encoding="utf-8")
            hits = [value for value in forbidden if value in source]
            self.assertFalse(hits, f"{path}: {hits}")


if __name__ == "__main__":
    unittest.main()
