"""Contracts for the opt-in, DICOM-verified GRE NIfTI array-axis convention.

The legacy convention must keep producing the historical geometry record
byte-for-byte; the product AdjGre convention must yield the point inversion of
the legacy canonical-RAS image on the same voxel grid, be verified against the
scanner DICOM, and never mix with outputs written under the other convention.
"""

from __future__ import annotations

import importlib.util
import json
import shlex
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
REPOSITORY_ROOT = TOOL_ROOT.parents[1]
UPSTREAM_TWIX_AFFINE = REPOSITORY_ROOT / "external" / "wave-gre-flow-comp" / "recon" / "utils" / "nifti_export_twix.py"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

import gre_synthetic_wave_sweep as sweep  # noqa: E402
from gre_synthetic_wave import (  # noqa: E402
    LEGACY_NIFTI_ARRAY_AXIS_CONVENTION,
    NIFTI_ARRAY_AXIS_CONVENTION_FIELD,
    PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION,
    WORKFLOW_NAME,
    json_sha256,
    validate_config_document,
)
from test_gre_noise_controlled_sweep import noise_controlled_config  # noqa: E402

LEGACY = LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
PRODUCT = PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION
# Keys of the historical (pre-convention) GRE geometry record. Export
# signatures hash this record, so the legacy key set must never change.
HISTORICAL_GEOMETRY_KEYS = {
    "orientation_policy_version",
    "sequence_family",
    "compatibility_scope",
    "logical_axis_roles",
    "affine_axis_flips",
    "logical_shape",
    "canonical_ras_shape",
    "logical_affine",
    "canonical_ras_affine",
    "logical_orientation_codes",
    "canonical_orientation_codes",
    "logical_to_canonical_ras_transform",
    "canonical_ras_to_logical_transform",
    "voxel_size_mm_logical_axes",
    "twix_geometry",
    "validation",
}
HISTORICAL_VALIDATION = {
    "basis": "GRE source DICOM comparison",
    "opposite_all_three_physical_directions_rejected": True,
    "interpolation_during_orientation_transform": False,
}


def asymmetric_volume(shape: tuple[int, int, int] = (40, 36, 20), seed: int = 9) -> np.ndarray:
    """Build a smooth, positive test volume without any mirror symmetry.

    Args:
        shape: Array shape.
        seed: Random-number seed.

    Returns:
        Float32 volume with one bright off-centre block.
    """

    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    volume = gaussian_filter(rng.standard_normal(shape), 3.0).astype(np.float32)
    volume[: shape[0] // 2, : shape[1] // 3, : shape[2] // 3] += 2.0
    return volume - volume.min() + 0.1


def reference_affine() -> np.ndarray:
    """Return a RAS affine with anisotropic voxels for the test volumes.

    Returns:
        Four-by-four voxel-to-world affine.
    """

    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    affine[:3, 3] = [-20.0, -18.0, -20.0]
    return affine


class FakeTwixScan:
    """Minimal mapVBVD-like scan exposing a transverse, rotated slab header."""

    def __init__(self) -> None:
        """Create a header with a 90-degree in-plane rotation and an offset centre."""

        slab = ("sSliceArray", "asSlice", "0")
        self.hdr = {
            "Meas": {"dInPlaneRot": 1.5707963267948966},
            "Protocol": {},
            "MeasYaps": {
                (*slab, "dReadoutFOV"): 220.0,
                (*slab, "dPhaseFOV"): 220.0,
                (*slab, "dThickness"): 180.0,
                (*slab, "sNormal", "dTra"): 1.0,
                (*slab, "sPosition", "dSag"): 3.0,
                (*slab, "sPosition", "dCor"): 12.0,
                (*slab, "sPosition", "dTra"): 20.0,
            },
        }


@unittest.skipUnless(UPSTREAM_TWIX_AFFINE.is_file(), "pinned wave-gre-flow-comp submodule is not checked out")
class GeometryConventionTests(unittest.TestCase):
    """Build legacy and product geometry from one fake TWIX header."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the pinned upstream affine helper without its package context."""

        spec = importlib.util.spec_from_file_location("pinned_nifti_export_twix", UPSTREAM_TWIX_AFFINE)
        cls.upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.upstream)

    def geometry(self, convention: str | None) -> tuple[np.ndarray, dict]:
        """Run ``_gre_nifti_geometry`` with the upstream helper on a fake header.

        Args:
            convention: Convention keyword, or ``None`` to use the default.

        Returns:
            Canonical-RAS affine and geometry record for a 6x5x4 logical grid.
        """

        def affine_from_fake_header(**kwargs):
            """Replace the TWIX file with the fake in-memory scan."""

            kwargs.pop("twix_file")
            return self.upstream.make_nifti_affine_from_twix(twix_obj=FakeTwixScan(), **kwargs)

        package = types.ModuleType("utils")
        module = types.ModuleType("utils.nifti_export_twix")
        module.make_nifti_affine_from_twix = affine_from_fake_header
        package.nifti_export_twix = module
        config = {"inputs": {"measured_wave_twix": "/nonexistent/measured_wave.dat"}}
        keyword = {} if convention is None else {"convention": convention}
        with (
            mock.patch.object(sweep, "_load_upstream_gre_module", return_value=None),
            mock.patch.dict(sys.modules, {"utils": package, "utils.nifti_export_twix": module}),
        ):
            _, canonical_affine, record = sweep._gre_nifti_geometry(config, (6, 5, 4), **keyword)
        return canonical_affine, record

    def test_default_is_the_unchanged_legacy_record(self) -> None:
        """Keep the historical key set, flips, and validation claim verbatim."""

        _, default = self.geometry(None)
        _, explicit = self.geometry(LEGACY)
        self.assertEqual(json_sha256(default), json_sha256(explicit))
        self.assertEqual(set(default), HISTORICAL_GEOMETRY_KEYS)
        self.assertNotIn("array_axis_convention", default)
        self.assertEqual(default["affine_axis_flips"], [False, True, False])
        self.assertEqual(default["validation"], HISTORICAL_VALIDATION)
        self.assertEqual(default["orientation_policy_version"], sweep.GRE_ORIENTATION_POLICY_VERSION)

    def test_product_convention_is_the_point_inversion_on_the_same_grid(self) -> None:
        """Reverse all three canonical axes without moving the voxel grid."""

        legacy_affine, legacy = self.geometry(LEGACY)
        product_affine, product = self.geometry(PRODUCT)
        self.assertEqual(product["array_axis_convention"], PRODUCT)
        self.assertEqual(product["affine_axis_flips"], [True, False, True])
        self.assertEqual(product["canonical_ras_shape"], legacy["canonical_ras_shape"])
        self.assertEqual(product["canonical_orientation_codes"], ["R", "A", "S"])
        np.testing.assert_allclose(product_affine, legacy_affine, atol=1e-9)
        self.assertNotIn("opposite_all_three_physical_directions_rejected", product["validation"])
        logical = np.random.default_rng(3).standard_normal((6, 5, 4))
        legacy_ras = sweep._apply_orientation(logical, legacy["logical_to_canonical_ras_transform"])
        product_ras = sweep._apply_orientation(logical, product["logical_to_canonical_ras_transform"])
        np.testing.assert_array_equal(product_ras, legacy_ras[::-1, ::-1, ::-1])
        restored = sweep._apply_orientation(product_ras, product["canonical_ras_to_logical_transform"])
        np.testing.assert_array_equal(restored, logical)

    def test_unknown_convention_is_rejected(self) -> None:
        """Refuse a convention without a recorded flip table."""

        with self.assertRaisesRegex(ValueError, "Unknown GRE NIfTI array-axis convention"):
            self.geometry("measured_wave")


class ConfigConventionTests(unittest.TestCase):
    """Validate the optional configuration field."""

    def setUp(self) -> None:
        """Create a temporary output parent and a valid format-4 configuration."""

        self.temporary = tempfile.TemporaryDirectory()
        self.config = noise_controlled_config(Path(self.temporary.name))

    def tearDown(self) -> None:
        """Remove the temporary output parent."""

        self.temporary.cleanup()

    def test_absent_field_resolves_to_legacy(self) -> None:
        """Keep every existing configuration on the legacy geometry."""

        self.assertNotIn(NIFTI_ARRAY_AXIS_CONVENTION_FIELD, self.config)
        validated = validate_config_document(self.config)
        self.assertEqual(validated[NIFTI_ARRAY_AXIS_CONVENTION_FIELD], LEGACY)

    def test_format_four_accepts_both_named_conventions(self) -> None:
        """Accept the product convention and an explicit legacy choice."""

        for value in (PRODUCT, LEGACY):
            self.config[NIFTI_ARRAY_AXIS_CONVENTION_FIELD] = value
            self.assertEqual(validate_config_document(self.config)[NIFTI_ARRAY_AXIS_CONVENTION_FIELD], value)

    def test_unknown_value_is_rejected(self) -> None:
        """Reject a misspelled convention instead of silently using legacy."""

        self.config[NIFTI_ARRAY_AXIS_CONVENTION_FIELD] = "product"
        with self.assertRaisesRegex(ValueError, "must be one of"):
            validate_config_document(self.config)

    def test_historical_formats_reject_the_field(self) -> None:
        """Keep formats 1-3, which reuse legacy-geometry artifacts, frozen."""

        for format_version in (1, 2, 3):
            config = {
                "format_version": format_version,
                "workflow": WORKFLOW_NAME,
                NIFTI_ARRAY_AXIS_CONVENTION_FIELD: PRODUCT,
            }
            with self.assertRaisesRegex(ValueError, "only accepted by format_version 4"):
                validate_config_document(config)

    def test_tracked_example_opts_into_the_product_convention(self) -> None:
        """New runs copied from the example get the DICOM-verified geometry."""

        example = json.loads(
            (CONFIG_ROOT / "gre_noise_controlled_wavelet_sweep.example.json").read_text(encoding="utf-8")
        )
        self.assertEqual(example[NIFTI_ARRAY_AXIS_CONVENTION_FIELD], PRODUCT)


class RecordedConventionTests(unittest.TestCase):
    """Never mix outputs of different conventions in one run root."""

    def test_records_without_the_key_are_legacy(self) -> None:
        """Read historical records as legacy and new records by their key."""

        self.assertEqual(sweep._recorded_array_axis_convention({}), LEGACY)
        self.assertEqual(sweep._recorded_array_axis_convention({"array_axis_convention": PRODUCT}), PRODUCT)
        self.assertEqual(sweep._configured_array_axis_convention({}), LEGACY)

    def test_mismatch_is_refused_in_both_directions(self) -> None:
        """Raise a clear error naming both conventions."""

        legacy_validated = {NIFTI_ARRAY_AXIS_CONVENTION_FIELD: LEGACY}
        product_validated = {NIFTI_ARRAY_AXIS_CONVENTION_FIELD: PRODUCT}
        sweep._require_array_axis_convention({}, legacy_validated, context="x")
        sweep._require_array_axis_convention({"array_axis_convention": PRODUCT}, product_validated, context="x")
        with self.assertRaisesRegex(ValueError, f"'{LEGACY}'.*'{PRODUCT}'"):
            sweep._require_array_axis_convention({}, product_validated, context="x")
        with self.assertRaisesRegex(ValueError, f"'{PRODUCT}'.*'{LEGACY}'"):
            sweep._require_array_axis_convention({"array_axis_convention": PRODUCT}, legacy_validated, context="x")

    def test_references_stage_refuses_to_resume_another_convention(self) -> None:
        """Stop before reuse or recomputation when the root's convention differs."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for operation in ("source", "csm"):
                path = sweep.stage_manifest_path(root, operation)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"status": "complete"}), encoding="utf-8")
            references = sweep.stage_manifest_path(root, "references")
            references.parent.mkdir(parents=True)
            legacy_policy = {"affine_axis_flips": [False, True, False], "sequence_family": "GRE"}
            references.write_text(json.dumps({"status": "complete", "orientation_policy": legacy_policy}))
            validated = {"config_sha256": "0" * 64, NIFTI_ARRAY_AXIS_CONVENTION_FIELD: PRODUCT}
            with self.assertRaisesRegex(ValueError, "Existing outputs are never re-oriented"):
                sweep.prepare_references({}, validated, root)
            product_policy = {**legacy_policy, "array_axis_convention": PRODUCT}
            references.write_text(json.dumps({"status": "complete", "orientation_policy": product_policy}))
            validated[NIFTI_ARRAY_AXIS_CONVENTION_FIELD] = LEGACY
            with self.assertRaisesRegex(ValueError, "Existing outputs are never re-oriented"):
                sweep.prepare_references({}, validated, root)

    def test_export_requires_matching_convention_and_passing_dicom_check(self) -> None:
        """Gate candidate NIfTI export on the recorded reference geometry."""

        def cases(orientation: dict, check: dict | None) -> dict:
            """Build one prepared-case mapping with the given reference record."""

            reference = {"nifti_orientation": orientation}
            if check is not None:
                reference["dicom_orientation_check"] = check
            return {("native_r3x1", "echo-01"): {"manifest": {"direct_fft_reference": reference}}}

        legacy_validated = {NIFTI_ARRAY_AXIS_CONVENTION_FIELD: LEGACY}
        product_validated = {NIFTI_ARRAY_AXIS_CONVENTION_FIELD: PRODUCT}
        product_orientation = {"array_axis_convention": PRODUCT}
        sweep._require_exportable_case_geometry(cases({}, None), legacy_validated)
        sweep._require_exportable_case_geometry(cases(product_orientation, {"passed": True}), product_validated)
        with self.assertRaisesRegex(ValueError, "no passing scanner-DICOM orientation check"):
            sweep._require_exportable_case_geometry(cases(product_orientation, None), product_validated)
        with self.assertRaisesRegex(ValueError, "never re-oriented"):
            sweep._require_exportable_case_geometry(cases({}, None), product_validated)


class DicomOrientationCheckTests(unittest.TestCase):
    """Accept only the stored orientation that best matches the scanner DICOM."""

    def setUp(self) -> None:
        """Create an asymmetric DICOM stand-in on a RAS grid."""

        self.volume = asymmetric_volume()
        self.affine = reference_affine()

    def test_matching_reference_passes_with_all_reversals_recorded(self) -> None:
        """Record all eight reversal correlations and the closest alternative."""

        record = sweep._dicom_orientation_check(self.volume, self.affine, self.volume, self.affine)
        self.assertTrue(record["passed"])
        self.assertEqual(
            set(record["ncc_by_canonical_axis_reversal"]), {"none", "x", "y", "z", "xy", "xz", "yz", "xyz"}
        )
        self.assertGreater(record["dicom_ncc_as_stored"], 0.99)
        self.assertNotEqual(record["closest_alternative_reversal"], "none")
        json.dumps(record)

    def test_point_inverted_or_single_axis_reversed_reference_is_refused(self) -> None:
        """Refuse the legacy failure mode and a left-right error alike."""

        for view in (self.volume[::-1, ::-1, ::-1], self.volume[::-1, :, :]):
            with self.assertRaisesRegex(ValueError, "does not match the scanner DICOM"):
                sweep._dicom_orientation_check(np.ascontiguousarray(view), self.affine, self.volume, self.affine)

    def test_unrelated_reference_is_refused(self) -> None:
        """Refuse a reference that matches no orientation convincingly."""

        noise = np.random.default_rng(4).standard_normal(self.volume.shape).astype(np.float32)
        with self.assertRaises(ValueError):
            sweep._dicom_orientation_check(noise, self.affine, self.volume, self.affine)


class ProductReferencesStageTests(unittest.TestCase):
    """Verify product-convention references against the DICOM before writing."""

    def run_stage(self, dicom: np.ndarray) -> tuple[Path, dict | ValueError]:
        """Run ``prepare_references`` on a temporary root with stubbed numerics.

        Args:
            dicom: Stand-in scanner DICOM volume returned for both echoes.

        Returns:
            Temporary run root and the completed manifest, or the raised error.
        """

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        truth = asymmetric_volume()
        echoes = []
        for echo in (1, 2):
            path = root / f"source_echo{echo}.npy"
            np.save(path, truth.astype(np.complex64))
            echoes.append({"path": str(path)})
        for operation, payload in (
            ("source", {"status": "complete", "echoes": echoes}),
            ("csm", {"status": "complete", "native": {"base": str(root / "maps")}}),
        ):
            path = sweep.stage_manifest_path(root, operation)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        geometry = {
            "array_axis_convention": PRODUCT,
            "logical_to_canonical_ras_transform": [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
        }
        validated = {
            "config_sha256": "0" * 64,
            "case_ids": ["native_r3x1"],
            NIFTI_ARRAY_AXIS_CONVENTION_FIELD: PRODUCT,
        }
        dicom_path = root / "dicom.dcm"
        dicom_path.write_bytes(b"stand-in")
        with (
            mock.patch.object(sweep, "_gre_nifti_geometry", return_value=(None, reference_affine(), geometry)),
            mock.patch.object(sweep, "crop_native_for_case", side_effect=lambda values, case: values),
            mock.patch.object(
                sweep, "_sense_direct_reference", side_effect=lambda values, maps, workers: np.asarray(values)
            ),
            mock.patch.object(
                sweep, "_echo_dicom_reference", return_value=(dicom_path, dicom, reference_affine())
            ),
        ):
            try:
                return root, sweep.prepare_references({"runtime": {"fft_workers": 1}}, validated, root)
            except ValueError as error:
                return root, error

    def test_verified_references_record_the_dicom_check_per_echo(self) -> None:
        """Record the check per echo and the convention in the policy."""

        root, manifest = self.run_stage(asymmetric_volume())
        self.assertIsInstance(manifest, dict, manifest)
        self.assertEqual(manifest["orientation_policy"]["array_axis_convention"], PRODUCT)
        self.assertEqual(manifest["orientation_policy"]["affine_axis_flips"], [True, False, True])
        for echo_id in ("echo-01", "echo-02"):
            record = manifest["cases"]["native_r3x1"]["echoes"][echo_id]
            self.assertTrue(record["dicom_orientation_check"]["passed"])
            self.assertEqual(record["nifti_orientation"]["array_axis_convention"], PRODUCT)
            self.assertTrue(Path(record["magnitude_nifti"]["path"]).is_file())

    def test_mis_oriented_reference_is_refused_before_any_nifti_is_written(self) -> None:
        """Write no reference NIfTI and no manifest when the DICOM disagrees."""

        root, error = self.run_stage(np.ascontiguousarray(asymmetric_volume()[::-1, ::-1, ::-1]))
        self.assertIsInstance(error, ValueError)
        self.assertIn("does not match the scanner DICOM", str(error))
        references = root / "preparation" / "references"
        self.assertEqual(list(references.rglob("*.nii.gz")), [])
        self.assertFalse((references / "manifest.json").exists())


class SynthStripConventionTests(unittest.TestCase):
    """Run the SynthStrip stage with a fake ``mri_synthstrip`` for both conventions."""

    def run_stage(self, *, convention: str, stored: np.ndarray) -> tuple[dict, list[str]]:
        """Run ``prepare_synthstrip_brain_mask_candidate`` on a temporary root.

        Args:
            convention: Convention recorded in the references and configured.
            stored: Canonical-RAS reference magnitude written as the input NIfTI.

        Returns:
            Candidate manifest and the input paths passed to the fake SynthStrip.
        """

        import nibabel as nib

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        affine = reference_affine()
        reference_path = root / "preparation" / "references" / "native_r3x1" / "echo-01" / "magnitude.nii.gz"
        reference_path.parent.mkdir(parents=True)
        nib.save(nib.Nifti1Image(np.ascontiguousarray(stored), affine), reference_path)
        geometry = {"logical_shape": list(stored.shape)}
        if convention != LEGACY:
            geometry["array_axis_convention"] = convention
        references = {
            "status": "complete",
            "cases": {
                "native_r3x1": {
                    "nifti_geometry": geometry,
                    "echoes": {"echo-01": {"magnitude_nifti": {"path": str(reference_path)}}},
                }
            },
        }
        sweep.stage_manifest_path(root, "references").write_text(json.dumps(references), encoding="utf-8")
        dicom_path = root / "dicom_echo1.dcm"
        dicom_path.write_bytes(b"stand-in")
        synthstrip_inputs: list[str] = []

        def fake_synthstrip(command: list[str], log_path: Path) -> dict:
            """Threshold the SynthStrip input into a mask on the same grid."""

            arguments = shlex.split(command[-1].rsplit("; ", 1)[-1])
            input_path = arguments[arguments.index("-i") + 1]
            mask_path = arguments[arguments.index("-m") + 1]
            synthstrip_inputs.append(input_path)
            image = nib.load(input_path)
            values = np.asarray(image.dataobj)
            nib.save(nib.Nifti1Image((values > np.median(values)).astype(np.uint8), image.affine), mask_path)
            return {"returncode": 0}

        def fake_qc(reference: np.ndarray, mask: np.ndarray, output_path: Path) -> dict:
            """Write a stand-in QC figure."""

            output_path.write_bytes(b"png")
            return {"planes": 3}

        validated = {
            "config_sha256": "0" * 64,
            NIFTI_ARRAY_AXIS_CONVENTION_FIELD: convention,
            "brain_mask_settings": {"freesurfer_home": "/opt/freesurfer", "border_mm": 1.0, "threads": 1},
        }
        with (
            mock.patch.object(
                sweep, "_echo_dicom_reference", return_value=(dicom_path, asymmetric_volume(), affine)
            ),
            mock.patch.object(sweep, "_run_logged", side_effect=fake_synthstrip),
            mock.patch("prepare_reference_brain_mask.make_mask_qc", side_effect=fake_qc),
        ):
            manifest = sweep.prepare_synthstrip_brain_mask_candidate({}, validated, root)
        self.expected_mask = stored > np.median(stored)
        mask_record = manifest["candidates"]["synthstrip"]["candidate_mask"]
        self.mask = np.asarray(nib.load(mask_record["path"]).dataobj) > 0
        return manifest, synthstrip_inputs

    def test_legacy_convention_keeps_the_reversal_workaround(self) -> None:
        """Run SynthStrip on the point-inverted copy and reverse the mask back."""

        truth = asymmetric_volume()
        manifest, inputs = self.run_stage(convention=LEGACY, stored=truth[::-1, ::-1, ::-1])
        check = manifest["candidate_method"]["input_orientation_check"]
        self.assertTrue(check["reverse_all_axes"])
        self.assertTrue(inputs[0].endswith("synthstrip_input_point_inverted_ras.nii.gz"))
        np.testing.assert_array_equal(self.mask, self.expected_mask)
        self.assertNotIn("array_axis_convention", manifest["orientation"])

    def test_product_convention_runs_synthstrip_on_the_reference_as_stored(self) -> None:
        """Find the verified reference correct as stored and skip the workaround."""

        manifest, inputs = self.run_stage(convention=PRODUCT, stored=asymmetric_volume())
        check = manifest["candidate_method"]["input_orientation_check"]
        self.assertFalse(check["reverse_all_axes"])
        self.assertTrue(inputs[0].endswith("magnitude.nii.gz"))
        np.testing.assert_array_equal(self.mask, self.expected_mask)
        self.assertEqual(manifest["orientation"]["array_axis_convention"], PRODUCT)

    def test_product_convention_refuses_the_workaround(self) -> None:
        """Treat a point-inverted product-convention reference as a geometry error."""

        truth = asymmetric_volume()
        with self.assertRaisesRegex(ValueError, "reserved for the legacy convention"):
            self.run_stage(convention=PRODUCT, stored=np.ascontiguousarray(truth[::-1, ::-1, ::-1]))


if __name__ == "__main__":
    unittest.main()
