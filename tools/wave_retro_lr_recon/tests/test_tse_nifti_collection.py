"""Tests for the unmasked Wave-TSE magnitude/phase NIfTI collection."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = TOOL_ROOT / "scripts"
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.bart_io import sha256_file  # noqa: E402
from wave_retro_lr.tse import (  # noqa: E402
    LOW_RESOLUTION_GRID,
    NATIVE_GRID,
    RETRO_CASE_REPORT,
    TSE_RETRO_CASE_SPECS,
    pe_index_map,
    plan_tse_retro_case,
)
from wave_retro_lr.tse_nifti_collection import (  # noqa: E402
    COLLECTION_BUILDER,
    build_tse_nifti_collection,
    collection_stem,
    collection_suffix,
)

NX, NY, NSLICES = 6, 16, 4
VOXEL_MM = [0.5, 0.5, 3.0]
FOV_Y_MM = NY * VOXEL_MM[1]
TAG = "lambda0_crop0p8"
INPUTS = {
    "twix": {"path": "scan.dat", "bytes": 10, "mtime_ns": 1, "sha256": None},
    "seq": {"path": "scan.seq", "bytes": 5, "mtime_ns": 2, "sha256": "aa"},
    "peorder": {"path": "scan_PEorder.mat", "bytes": 7, "mtime_ns": 3, "sha256": "bb"},
}


def _native_affine() -> np.ndarray:
    """Return an oblique scanner-geometry affine of the native grid."""

    affine = np.eye(4)
    affine[:3, :3] = np.array([[0.0, 0.5, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.0, 3.0]])
    affine[:3, 3] = [-3.0, 4.0, -5.0]
    return affine


def _write_solution(
    case_dir: Path, tag: str, shape: tuple[int, int, int], voxel_mm: list[float],
    affine: np.ndarray, *, espirit_crop: float | None, seed: int,
    crop_in_completion: bool = True,
) -> None:
    """Write the reports, arrays and NIfTIs of one completed solution.

    Args:
        case_dir: Normal or retrospective case folder.
        tag: File tag of the solution.
        shape: Volume shape (readout, PE, slice).
        voxel_mm: Voxel size [mm].
        affine: NIfTI affine of the export.
        espirit_crop: Crop recorded for the solution, if any.
        seed: Seed of the synthetic image.
        crop_in_completion: Whether the completion record states the crop, as
            for a plain solution; L1 and water/fat solutions of the pinned
            implementation state it only in their settings record.

    Returns:
        None.
    """

    for name in ("arrays", "nifti", "reports"):
        (case_dir / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    image = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    volume = case_dir / "arrays" / f"{tag}_complex_physical_slices.npy"
    np.save(volume, image)
    for part, values in (("magnitude", np.abs(image)), ("phase", np.angle(image))):
        nifti = nib.Nifti1Image(values.astype(np.float32), affine)
        nifti.set_qform(affine, 1)
        nifti.set_sform(affine, 1)
        nib.save(nifti, case_dir / "nifti" / f"{tag}_{part}.nii.gz")
    completed = {
        "groups": shape[2] // 2,
        "shape": list(shape),
        "voxel_size_mm": voxel_mm,
        "volume_sha256": sha256_file(volume),
        "relative_data_residual_min_median_max": [0.1, 0.2, 0.3],
        "nifti": {"magnitude": f"nifti/{tag}_magnitude.nii.gz", "phase": f"nifti/{tag}_phase.nii.gz"},
    }
    if espirit_crop is not None:
        if crop_in_completion:
            completed["espirit_crop"] = espirit_crop
        (case_dir / "reports" / f"{tag}_settings.json").write_text(
            json.dumps({"espirit_crop": espirit_crop}), encoding="utf-8"
        )
    (case_dir / "reports" / f"{tag}_completed.json").write_text(
        json.dumps(completed), encoding="utf-8"
    )
    (case_dir / "reports" / f"{tag}_nifti_geometry.json").write_text(
        json.dumps(
            {
                "affine_ras": affine.tolist(),
                "voxel_size_mm": voxel_mm,
                "axis_codes": list(nib.aff2axcodes(affine)),
                "readback_exact": True,
            }
        ),
        encoding="utf-8",
    )


def _write_normal(variant: Path, *, virtual_coils: int = 20) -> None:
    """Write a completed normal MB2 x R1 Wave-TSE folder.

    Args:
        variant: ``OUTPUT_ROOT/vccN`` folder.
        virtual_coils: Coil count recorded in the input manifest.

    Returns:
        None.
    """

    normal = variant / "normal"
    (normal / "reports").mkdir(parents=True)
    (normal / "calibration" / "cache").mkdir(parents=True)
    np.save(normal / "calibration" / "cache" / "global_coil_basis.npy", np.eye(4, dtype=np.complex64))
    (normal / "reports" / "input_manifest.json").write_text(
        json.dumps(
            {
                "tse": INPUTS,
                "calibration_settings": {
                    "virtual_coils": virtual_coils,
                    "espirit_calib_width": 24,
                    "espirit_crop": 0,
                    "source": "appended to the TSE",
                },
            }
        ),
        encoding="utf-8",
    )
    (normal / "reports" / "acquisition_audit.json").write_text(
        json.dumps(
            {
                "MB": 2, "Ry": 1, "wave": True, "wave_y": True, "wave_z": True,
                "matrix": [NX, NY, NSLICES], "voxel_mm": VOXEL_MM, "physical_coils": 4,
                "esp_s": 0.0153, "te_s": 0.107, "tr_s": 7.5,
            }
        ),
        encoding="utf-8",
    )
    _write_solution(
        normal, TAG, (NX, NY, NSLICES), VOXEL_MM, _native_affine(), espirit_crop=0.8, seed=1
    )


def _write_retro_case(
    variant: Path, grid: str, acceleration: int, *, completed: bool = True, seed: int = 2
) -> Path:
    """Write one retrospective case folder beside the normal one.

    Args:
        variant: ``OUTPUT_ROOT/vccN`` folder.
        grid: ``native`` or ``lin-low-resolution``.
        acceleration: Retrospective PE acceleration.
        completed: Whether a solution is written after the case report.
        seed: Seed of the synthetic image.

    Returns:
        The case folder.
    """

    case = plan_tse_retro_case(
        grid, acceleration, multiband=2, ny=NY, fov_y_mm=FOV_Y_MM, lr_pe_resolution_mm=1.0
    )
    case_dir = variant / "retro" / case.case_id
    (case_dir / "reports").mkdir(parents=True)
    scale, offset = pe_index_map(NY, case.target_ny)
    index_map = np.eye(4)
    index_map[1, 1], index_map[1, 3] = scale, offset
    affine = _native_affine() @ index_map
    voxel_mm = [VOXEL_MM[0], case.pe_resolution_mm, VOXEL_MM[2]]
    shape = (NX, case.target_ny, NSLICES)
    report = {
        "format_version": 1,
        "tool": "wave_retro_lr.tse",
        "case": case.to_json(),
        "source": {"tse": INPUTS, "measured_multiband": 2, "measured_ry": 1, "wave": True},
        "normal_calibration": {
            "virtual_coils": 20,
            "coil_basis_sha256": sha256_file(
                variant / "normal" / "calibration" / "cache" / "global_coil_basis.npy"
            ),
        },
        "sampling": {
            "mask_kind": "regular_pe_line_lattice",
            "retained_line_count": int(case.target_lines.size),
            "full_grid_line_count": case.target_ny,
            "mask_sha256": "cc",
        },
        "inter_band_phase": {"bands": 2, "shift_fraction_of_aliased_fov": 0.0},
        "geometry": {"matrix": list(shape), "voxel_mm": voxel_mm},
    }
    (case_dir / "reports" / RETRO_CASE_REPORT).write_text(json.dumps(report), encoding="utf-8")
    if completed:
        _write_solution(case_dir, TAG, shape, voxel_mm, affine, espirit_crop=0.8, seed=seed)
    return case_dir


def _write_complete_source(root: Path) -> Path:
    """Write a normal folder, the default batch and the optional low-resolution case.

    Args:
        root: Reconstruction root to create.

    Returns:
        The ``vcc20`` folder.
    """

    variant = root / "vcc20"
    _write_normal(variant)
    cases = (*TSE_RETRO_CASE_SPECS, (LOW_RESOLUTION_GRID, 2))
    for seed, (grid, acceleration) in enumerate(cases, start=2):
        _write_retro_case(variant, grid, acceleration, seed=seed)
    return variant


class TseNiftiCollectionTests(unittest.TestCase):
    """Verify complete, hash-identical collection without mask products."""

    def test_file_names_state_case_part_and_branch(self) -> None:
        """Build collection file stems from the case and the solver tag.

        Returns:
            None.
        """

        self.assertEqual(collection_suffix("lambda0"), "WaveTSELambda0")
        self.assertEqual(collection_suffix(TAG), "WaveTSELambda0Crop0p8")
        self.assertEqual(
            collection_stem("native_mb2xr3", True, "mag", TAG),
            "sub-native_mb2xr3_acq-wave_part-mag_WaveTSELambda0Crop0p8",
        )
        self.assertIn("acq-cartesian", collection_stem("native_mb1xr1", False, "phase", "lambda0"))
        with self.assertRaises(ValueError):
            collection_suffix("__")

    def test_complete_collection_copies_every_case_without_masking(self) -> None:
        """Collect the normal and four retrospective cases byte for byte.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            variant = _write_complete_source(root)
            manifest = build_tse_nifti_collection(root, require_retro=True)
            collection = root / "nifti_collection"
            self.assertEqual(manifest["builder"], COLLECTION_BUILDER)
            self.assertEqual(manifest["case_branch_count"], 5)
            self.assertEqual(manifest["nifti_count"], 10)
            self.assertEqual(manifest["synchronization"]["mode"], "initial_build")
            self.assertFalse(manifest["scientific_scope"]["masking_applied"])
            self.assertEqual(
                sorted(case["geometry_id"] for case in manifest["cases"]),
                ["lr_pe_1mm_mb2xr2", "native_mb2xr1", "native_mb2xr2", "native_mb2xr3", "native_mb2xr4"],
            )
            branch = collection / "vcc20" / "original_nifti" / TAG
            normal = branch / "normal" / "sub-native_mb2xr1_acq-wave_part-mag_WaveTSELambda0Crop0p8.nii.gz"
            low = (
                branch / "retro" / "lr_pe_1mm_mb2xr2"
                / "sub-lr_pe_1mm_mb2xr2_acq-wave_part-phase_WaveTSELambda0Crop0p8.nii.gz"
            )
            self.assertEqual(
                sha256_file(normal), sha256_file(variant / "normal" / "nifti" / f"{TAG}_magnitude.nii.gz")
            )
            self.assertEqual(
                sha256_file(low),
                sha256_file(variant / "retro" / "lr_pe_1mm_mb2xr2" / "nifti" / f"{TAG}_phase.nii.gz"),
            )
            self.assertEqual(nib.load(str(low)).shape, (NX, NY // 2, NSLICES))
            sidecar = json.loads(low.with_name(low.name.replace(".nii.gz", ".json")).read_text())
            self.assertEqual(sidecar["geometry_id"], "lr_pe_1mm_mb2xr2")
            self.assertEqual(sidecar["image_part"], "phase")
            self.assertEqual(sidecar["units"], "rad")
            self.assertEqual(sidecar["multiband"], 2)
            self.assertEqual(sidecar["pe_acceleration"], 2)
            self.assertEqual(sidecar["measured_pe_acceleration"], 1)
            self.assertTrue(sidecar["retrospective"])
            self.assertEqual(sidecar["voxel_size_mm"], [0.5, 1.0, 3.0])
            self.assertEqual(sidecar["espirit_crop"], 0.8)
            self.assertEqual(sidecar["retrospective_case"]["grid"], LOW_RESOLUTION_GRID)
            self.assertTrue(sidecar["complex_volume_sha256_verified"])
            self.assertFalse(Path(sidecar["source_nifti"]).is_absolute())
            normal_sidecar = json.loads(
                normal.with_name(normal.name.replace(".nii.gz", ".json")).read_text()
            )
            self.assertFalse(normal_sidecar["retrospective"])
            self.assertNotIn("retrospective_case", normal_sidecar)
            self.assertEqual(normal_sidecar["echo_time_s"], 0.107)
            # Every file of the collection is covered by the owned-file hashes.
            files = {
                str(path.relative_to(collection))
                for path in collection.rglob("*")
                if path.is_file()
            }
            self.assertEqual(files, {"manifest.json", *manifest["owned_files"]})
            self.assertEqual(len(files), 1 + 1 + 20)
            self.assertTrue((collection / "vcc20" / "manifest.json").is_file())
            self.assertFalse(any("mask" in name for name in files))
            self.assertFalse(list(root.glob(".nifti_collection-*")))

    def test_collection_command_reports_the_nifti_count(self) -> None:
        """Run the sample launcher on a complete source tree.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            _write_complete_source(root)
            result = subprocess.run(
                ["bash", str(SCRIPTS / "sample_tse_nifti_collection.sh"), str(root), "--require-retro"],
                capture_output=True,
                text=True,
                env=dict(
                    os.environ,
                    PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
                ),
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("10 NIfTIs; no masking", result.stdout)
            self.assertTrue((root / "nifti_collection" / "manifest.json").is_file())

    def test_require_retro_names_the_missing_cases(self) -> None:
        """Collect a normal-only tree unless the retrospective batch is required.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            variant = root / "vcc20"
            _write_normal(variant)
            _write_retro_case(variant, NATIVE_GRID, 2)
            started = _write_retro_case(variant, NATIVE_GRID, 3, completed=False)
            with self.assertRaisesRegex(FileNotFoundError, "no completed"):
                build_tse_nifti_collection(root, require_retro=True)
            shutil.rmtree(started)
            with self.assertRaisesRegex(FileNotFoundError, "native R3"):
                build_tse_nifti_collection(root, require_retro=True)
            self.assertFalse((root / "nifti_collection").exists())
            _write_retro_case(variant, NATIVE_GRID, 3, completed=False)
            manifest = build_tse_nifti_collection(root)
            self.assertEqual(manifest["case_branch_count"], 2)
            # The default batch is native R 2, 3 and 4: no low-resolution case is required.
            shutil.rmtree(variant / "retro")
            for acceleration in (2, 3, 4):
                _write_retro_case(variant, NATIVE_GRID, acceleration, seed=acceleration)
            required = build_tse_nifti_collection(root, require_retro=True)
            self.assertEqual(required["case_branch_count"], 4)

    def test_refresh_adds_new_branches_and_keeps_collected_groups(self) -> None:
        """Synchronize atomically and refuse to drop a collected group.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            variant = root / "vcc20"
            _write_normal(variant)
            case_dir = _write_retro_case(variant, NATIVE_GRID, 2)
            first = build_tse_nifti_collection(root)
            self.assertEqual(first["nifti_count"], 4)
            _write_solution(
                variant / "normal", "lambda0", (NX, NY, NSLICES), VOXEL_MM, _native_affine(),
                espirit_crop=None, seed=9,
            )
            second = build_tse_nifti_collection(root)
            self.assertEqual(second["synchronization"]["mode"], "atomic_source_sync")
            self.assertEqual(
                second["synchronization"]["added_case_groups"], ["vcc20:lambda0:native_mb2xr1"]
            )
            self.assertEqual(second["nifti_count"], 6)
            plain = json.loads(
                (
                    root / "nifti_collection" / "vcc20" / "original_nifti" / "lambda0" / "normal"
                    / "sub-native_mb2xr1_acq-wave_part-mag_WaveTSELambda0.json"
                ).read_text()
            )
            self.assertEqual(plain["espirit_crop"], 0.0)
            # L1 layout of the pinned implementation: the crop is stated only
            # in the settings record of the tag.
            l1_tag = "l1c0p5_lev2_crop0p8"
            _write_solution(
                variant / "normal", l1_tag, (NX, NY, NSLICES), VOXEL_MM, _native_affine(),
                espirit_crop=0.8, seed=11, crop_in_completion=False,
            )
            third = build_tse_nifti_collection(root)
            self.assertEqual(third["nifti_count"], 8)
            l1_sidecar = json.loads(
                (
                    root / "nifti_collection" / "vcc20" / "original_nifti" / l1_tag / "normal"
                    / f"sub-native_mb2xr1_acq-wave_part-mag_{collection_suffix(l1_tag)}.json"
                ).read_text()
            )
            self.assertEqual(l1_sidecar["espirit_crop"], 0.8)
            shutil.rmtree(case_dir)
            with self.assertRaisesRegex(FileNotFoundError, "no longer discoverable"):
                build_tse_nifti_collection(root)
            self.assertEqual(
                json.loads((root / "nifti_collection" / "manifest.json").read_text())["nifti_count"], 8
            )

    def test_installed_collection_survives_a_backup_that_cannot_be_removed(self) -> None:
        """Warn, and keep the new collection, when the old tree stays behind.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            variant = root / "vcc20"
            _write_normal(variant)
            build_tse_nifti_collection(root)
            _write_retro_case(variant, NATIVE_GRID, 2)
            with mock.patch(
                "wave_retro_lr.tse_nifti_collection.shutil.rmtree", side_effect=OSError("busy")
            ):
                with self.assertWarnsRegex(RuntimeWarning, "could not be removed"):
                    manifest = build_tse_nifti_collection(root)
            self.assertEqual(manifest["nifti_count"], 4)
            self.assertEqual(
                json.loads((root / "nifti_collection" / "manifest.json").read_text())["nifti_count"], 4
            )
            leftovers = [path for path in root.iterdir() if "backup" in path.name]
            self.assertEqual(len(leftovers), 1)
            shutil.rmtree(leftovers[0])
            # The leftover is gone and the installed collection is still owned.
            self.assertEqual(build_tse_nifti_collection(root)["nifti_count"], 4)

    def test_changed_or_foreign_collections_are_not_replaced(self) -> None:
        """Refuse a collection that was edited or built by another tool.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            _write_normal(root / "vcc20")
            manifest = build_tse_nifti_collection(root)
            collection = root / "nifti_collection"
            sidecar = collection / next(
                name for name in manifest["owned_files"] if name.endswith("part-mag_WaveTSELambda0Crop0p8.json")
            )
            original = sidecar.read_text(encoding="utf-8")
            sidecar.write_text(original + " ", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "changed since its manifest"):
                build_tse_nifti_collection(root)
            sidecar.write_text(original, encoding="utf-8")
            (collection / "notes.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "added or missing"):
                build_tse_nifti_collection(root)
            (collection / "notes.txt").unlink()
            top = json.loads((collection / "manifest.json").read_text())
            top["builder"] = "another.builder"
            (collection / "manifest.json").write_text(json.dumps(top), encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "different builder"):
                build_tse_nifti_collection(root)
            # A linked manifest does not make a folder an owned collection.
            real_manifest = Path(folder) / "manifest_elsewhere.json"
            os.replace(collection / "manifest.json", real_manifest)
            os.symlink(real_manifest, collection / "manifest.json")
            with self.assertRaisesRegex(FileExistsError, "not owned"):
                build_tse_nifti_collection(root)

    def test_inconsistent_sources_are_rejected(self) -> None:
        """Reject foreign, unregistered, altered and miscounted sources.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            temporary = Path(folder)

            # A retrospective case of another measured scan.
            root = temporary / "other_inputs"
            case_dir = _write_retro_case_after_normal(root, LOW_RESOLUTION_GRID, 2)
            report_path = case_dir / "reports" / RETRO_CASE_REPORT
            report = json.loads(report_path.read_text())
            report["source"]["tse"] = dict(INPUTS, seq={"path": "other.seq"})
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "other inputs"):
                build_tse_nifti_collection(root)

            # A low-resolution export that is not registered to the normal one.
            root = temporary / "unregistered"
            case_dir = _write_retro_case_after_normal(root, LOW_RESOLUTION_GRID, 2)
            shifted = _native_affine()
            shifted[:3, 1] *= 2
            _rewrite_solution_affine(case_dir, shifted)
            with self.assertRaisesRegex(ValueError, "not registered"):
                build_tse_nifti_collection(root)

            # A complex volume that changed after its completion record.
            root = temporary / "changed_volume"
            _write_normal(root / "vcc20")
            volume = root / "vcc20" / "normal" / "arrays" / f"{TAG}_complex_physical_slices.npy"
            np.save(volume, np.zeros((NX, NY, NSLICES), np.complex64))
            with self.assertRaisesRegex(ValueError, "complex volume changed"):
                build_tse_nifti_collection(root)
            volume.unlink()
            manifest = build_tse_nifti_collection(root)
            self.assertEqual(manifest["nifti_count"], 2)

            # A tree whose folder name disagrees with its calibration.
            root = temporary / "other_count"
            _write_normal(root / "vcc18", virtual_coils=20)
            with self.assertRaisesRegex(ValueError, "virtual coils"):
                build_tse_nifti_collection(root)

            # A normal folder without a completed reconstruction.
            root = temporary / "calibration_only"
            _write_normal(root / "vcc20")
            (root / "vcc20" / "normal" / "reports" / f"{TAG}_completed.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "No completed normal"):
                build_tse_nifti_collection(root)

            # A root without any vccN tree.
            (temporary / "empty").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "No vccN"):
                build_tse_nifti_collection(temporary / "empty")


def _write_retro_case_after_normal(root: Path, grid: str, acceleration: int) -> Path:
    """Write a normal folder and one retrospective case into a new root.

    Args:
        root: Reconstruction root to create.
        grid: Grid of the retrospective case.
        acceleration: Retrospective PE acceleration.

    Returns:
        The retrospective case folder.
    """

    _write_normal(root / "vcc20")
    return _write_retro_case(root / "vcc20", grid, acceleration)


def _rewrite_solution_affine(case_dir: Path, affine: np.ndarray) -> None:
    """Replace the affine of a written solution consistently in every file.

    Args:
        case_dir: Case folder with a completed solution.
        affine: New affine with the voxel size of the case.

    Returns:
        None.
    """

    for part in ("magnitude", "phase"):
        path = case_dir / "nifti" / f"{TAG}_{part}.nii.gz"
        values = np.asarray(nib.load(str(path)).dataobj)
        nifti = nib.Nifti1Image(values, affine)
        nifti.set_qform(affine, 1)
        nifti.set_sform(affine, 1)
        nib.save(nifti, path)
    geometry_path = case_dir / "reports" / f"{TAG}_nifti_geometry.json"
    geometry = json.loads(geometry_path.read_text())
    geometry["affine_ras"] = affine.tolist()
    geometry_path.write_text(json.dumps(geometry), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
