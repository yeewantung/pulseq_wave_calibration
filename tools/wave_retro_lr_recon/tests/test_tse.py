"""Tests for the measured Wave-TSE retrospective cases and their launchers."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = TOOL_ROOT / "scripts"
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.tse import (  # noqa: E402
    LOW_RESOLUTION_GRID,
    NATIVE_GRID,
    TSE_RETRO_CASE_SPECS,
    format_resolution_mm,
    inter_band_phase_pattern,
    low_resolution_calibration_meta,
    low_resolution_pe_matrix,
    low_resolution_stack_center,
    make_retro_group_loader,
    native_pe_index_map,
    normal_geometry_id,
    pe_index_map,
    plan_tse_retro_case,
    retro_case_id,
    retro_encoding,
    retro_group_loader,
    wave_tse_recon_script,
)


def _measured_encoding(groups: int, ny: int, bands: int = 2) -> dict[str, np.ndarray]:
    """Build the encoding tables of a fully sampled blipped-CAIPI scan.

    Args:
        groups: Number of slice groups.
        ny: Measured PE matrix size.
        bands: SMS factor; band 1 alternates its sign from line to line.

    Returns:
        ``phase``, ``mask``, ``mapping`` and ``pairs`` in the pinned format.
    """

    phase = np.ones((groups, bands, ny), np.complex64)
    if bands > 1:
        phase[:, 1, :] = np.exp(1j * np.pi * np.arange(ny))
    return {
        "phase": phase,
        "mask": np.ones((groups, ny), np.float32),
        "mapping": np.arange(groups)[::-1].copy(),
        "pairs": np.stack([np.arange(groups), np.arange(groups) + groups], axis=1),
    }


class TseCasePlanningTests(unittest.TestCase):
    """Verify case names, PE grids and retained-line lattices."""

    def test_case_names_follow_grid_multiband_and_acceleration(self) -> None:
        """Name native and low-resolution cases and the normal geometry.

        Returns:
            None.
        """

        self.assertEqual(normal_geometry_id(2, 1), "native_mb2xr1")
        self.assertEqual(retro_case_id(NATIVE_GRID, 2, 3), "native_mb2xr3")
        self.assertEqual(retro_case_id(LOW_RESOLUTION_GRID, 2, 2), "lr_pe_1mm_mb2xr2")
        self.assertEqual(retro_case_id(LOW_RESOLUTION_GRID, 1, 2, 1.5), "lr_pe_1p5mm_mb1xr2")
        self.assertEqual(format_resolution_mm(0.75), "0p75")
        with self.assertRaises(ValueError):
            retro_case_id("fine", 2, 2)
        # The PE-low-resolution case is not part of the default batch.
        self.assertEqual(
            TSE_RETRO_CASE_SPECS, ((NATIVE_GRID, 2), (NATIVE_GRID, 3), (NATIVE_GRID, 4))
        )

    def test_native_lattices_keep_the_center_line(self) -> None:
        """Retain ky = 0 for every native acceleration of a 440-line scan.

        Returns:
            None.
        """

        for acceleration, expected_count in ((2, 220), (3, 147), (4, 110)):
            case = plan_tse_retro_case(
                NATIVE_GRID, acceleration, multiband=2, ny=440, fov_y_mm=220.0
            )
            self.assertEqual(case.target_ny, 440)
            self.assertEqual(case.crop_start, 0)
            self.assertIn(220, case.target_lines)
            self.assertEqual(case.target_lines.size, expected_count)
            self.assertTrue(np.all(np.diff(case.target_lines) == acceleration))
            self.assertTrue(np.array_equal(case.source_lines, case.target_lines))
            self.assertAlmostEqual(case.pe_resolution_mm, 0.5)
            self.assertIsNone(case.requested_pe_resolution_mm)

    def test_low_resolution_case_is_a_centered_crop_with_a_lattice(self) -> None:
        """Halve a 0.5 mm PE grid to 1 mm and keep every second central line.

        Returns:
            None.
        """

        case = plan_tse_retro_case(
            LOW_RESOLUTION_GRID, 2, multiband=2, ny=440, fov_y_mm=220.0, lr_pe_resolution_mm=1.0
        )
        self.assertEqual(case.case_id, "lr_pe_1mm_mb2xr2")
        self.assertEqual((case.target_ny, case.crop_start, case.crop_stop), (220, 110, 330))
        self.assertAlmostEqual(case.pe_resolution_mm, 1.0)
        self.assertEqual(case.target_lines.size, 110)
        # The measured ky = 0 line (LIN 220) is index 110 of the case grid.
        self.assertIn(110, case.target_lines)
        self.assertIn(220, case.source_lines)
        self.assertTrue(np.all(np.diff(case.source_lines) == 2))
        self.assertEqual(case.to_json()["source_lin_crop"], [110, 330])

    def test_low_resolution_matrix_is_validated(self) -> None:
        """Round to a multiple of four and reject grids that are not coarser.

        Returns:
            None.
        """

        self.assertEqual(low_resolution_pe_matrix(440, 220.0, 1.0), 220)
        self.assertEqual(low_resolution_pe_matrix(220, 220.0, 2.0), 112)
        with self.assertRaises(ValueError):
            low_resolution_pe_matrix(220, 220.0, 1.0)
        with self.assertRaises(ValueError):
            low_resolution_pe_matrix(440, 220.0, 0.0)
        with self.assertRaises(ValueError):
            plan_tse_retro_case(NATIVE_GRID, 1, multiband=2, ny=440, fov_y_mm=220.0)
        with self.assertRaises(ValueError):
            plan_tse_retro_case(NATIVE_GRID, 2.5, multiband=2, ny=440, fov_y_mm=220.0)


class TseRetroEncodingTests(unittest.TestCase):
    """Verify the derived encoding tables and their CAIPI description."""

    def test_encoding_is_cropped_and_masked_on_the_case_grid(self) -> None:
        """Keep the measured slice phases and mark only the lattice.

        Returns:
            None.
        """

        encoding = _measured_encoding(groups=3, ny=16)
        case = plan_tse_retro_case(
            LOW_RESOLUTION_GRID, 2, multiband=2, ny=16, fov_y_mm=16.0, lr_pe_resolution_mm=2.0
        )
        derived = retro_encoding(encoding, case)
        self.assertEqual(derived["phase"].shape, (3, 2, 8))
        self.assertTrue(np.array_equal(derived["phase"], encoding["phase"][..., 4:12]))
        self.assertEqual(derived["mask"].shape, (3, 8))
        self.assertTrue(np.array_equal(np.flatnonzero(derived["mask"][1]), case.target_lines))
        self.assertTrue(np.array_equal(derived["mapping"], encoding["mapping"]))
        self.assertTrue(np.array_equal(derived["pairs"], encoding["pairs"]))

    def test_undersampled_source_is_rejected(self) -> None:
        """Refuse a measured mask with an unsampled line.

        Returns:
            None.
        """

        encoding = _measured_encoding(groups=2, ny=16)
        encoding["mask"][1, 5] = 0
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=2, ny=16, fov_y_mm=16.0)
        with self.assertRaisesRegex(ValueError, "fully sampled"):
            retro_encoding(encoding, case)

    def test_inter_band_phase_of_an_alternating_blip_pattern(self) -> None:
        """Report no shift for even factors and half the aliased FOV for R 3.

        Returns:
            None.
        """

        encoding = _measured_encoding(groups=2, ny=24)
        steps = {}
        for acceleration in (2, 3, 4):
            case = plan_tse_retro_case(NATIVE_GRID, acceleration, multiband=2, ny=24, fov_y_mm=24.0)
            pattern = inter_band_phase_pattern(
                retro_encoding(encoding, case)["phase"], case.target_lines
            )
            self.assertLess(pattern["max_deviation_rad"], 1e-5)
            steps[acceleration] = pattern
        self.assertAlmostEqual(steps[2]["shift_fraction_of_aliased_fov"], 0.0, places=6)
        self.assertAlmostEqual(steps[4]["shift_fraction_of_aliased_fov"], 0.0, places=6)
        self.assertAlmostEqual(steps[3]["shift_fraction_of_aliased_fov"], 0.5, places=6)
        # Reported values are rounded, so a rerun writes an identical report.
        self.assertEqual(steps[3]["inter_band_phase_step_rad"], 3.141593)
        self.assertEqual(steps[2]["inter_band_phase_step_rad"], 0.0)
        self.assertIn("no CAIPI shift", steps[2]["summary"])
        self.assertIn("0.500", steps[3]["summary"])
        single = inter_band_phase_pattern(np.ones((2, 1, 24), np.complex64), [0, 2, 4])
        self.assertEqual(single["bands"], 1)

    def test_calibration_lines_move_with_the_crop(self) -> None:
        """Shift the one-based ACS ky indices by the crop start.

        Returns:
            None.
        """

        case = plan_tse_retro_case(
            LOW_RESOLUTION_GRID, 2, multiband=2, ny=440, fov_y_mm=220.0
        )
        meta = {"Ny": 440, "Nx": 440, "acsKyIndices": np.arange(205, 237)}
        derived = low_resolution_calibration_meta(meta, case)
        self.assertEqual(derived["Ny"], 220)
        self.assertEqual(derived["Nx"], 440)
        self.assertTrue(np.array_equal(derived["acsKyIndices"], np.arange(95, 127)))
        self.assertEqual(meta["Ny"], 440)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            low_resolution_calibration_meta({"Ny": 440, "acsKyIndices": np.arange(100, 132)}, case)


class TseRetroLoaderTests(unittest.TestCase):
    """Verify that a case reads only its retained measured lines."""

    def _fake_scan(self, groups: int, ny: int, nx_os: int, coils: int):
        """Build a stream whose samples encode their slice, line and coil.

        Args:
            groups: Number of slice groups (raw slice counters).
            ny: Measured PE matrix size.
            nx_os: Oversampled readout size.
            coils: Physical coil count.

        Returns:
            ``(scan, up, requested)``: the fake measurement, a fake pinned
            module and the list that records every requested record index.
        """

        sli = np.repeat(np.arange(groups), ny)
        lin = np.tile(np.random.default_rng(3).permutation(ny), groups)
        stream = SimpleNamespace(Sli=sli, Lin=lin)
        requested: list[np.ndarray] = []

        def read_records(source, indices):
            """Return (sample, record, coil) values 100 * slice + line + coil / 10."""

            indices = np.asarray(indices)
            requested.append(indices)
            base = 100.0 * source.Sli[indices] + source.Lin[indices]
            values = base[None, :, None] + np.arange(coils)[None, None, :] / 10.0
            return np.broadcast_to(values, (nx_os, indices.size, coils)).astype(np.complex64)

        return SimpleNamespace(image=stream), SimpleNamespace(read_records=read_records), requested

    def test_loader_places_retained_lines_on_the_case_grid(self) -> None:
        """Read the lattice lines only and zero every other line of the grid.

        Returns:
            None.
        """

        groups, ny, nx_os, coils = 3, 16, 6, 4
        scan, up, requested = self._fake_scan(groups, ny, nx_os, coils)
        case = plan_tse_retro_case(
            LOW_RESOLUTION_GRID, 2, multiband=2, ny=ny, fov_y_mm=16.0, lr_pe_resolution_mm=2.0
        )
        encoding = retro_encoding(_measured_encoding(groups, ny), case)
        basis = np.eye(coils, 2, dtype=np.complex64)
        loader = make_retro_group_loader(up, case)
        group = 1
        data, raw_sli = loader(scan, group, basis, encoding, nx_os, case.target_ny)
        expected_sli = int(np.flatnonzero(encoding["mapping"] == group)[0])
        self.assertEqual(raw_sli, expected_sli)
        self.assertEqual(data.shape, (2, nx_os, case.target_ny))
        self.assertEqual(requested[0].size, case.target_lines.size)
        retained = np.zeros(case.target_ny, bool)
        retained[case.target_lines] = True
        self.assertFalse(np.any(data[:, :, ~retained]))
        for target, source in zip(case.target_lines, case.source_lines):
            self.assertAlmostEqual(
                float(data[0, 0, target].real), 100.0 * expected_sli + source, places=3
            )
            self.assertAlmostEqual(
                float(data[1, 2, target].real), 100.0 * expected_sli + source + 0.1, places=3
            )
        with self.assertRaisesRegex(ValueError, "grid"):
            loader(scan, group, basis, encoding, nx_os, ny)

    def test_loader_requires_every_lattice_line(self) -> None:
        """Reject a measured stream that lacks a retained line.

        Returns:
            None.
        """

        groups, ny, nx_os, coils = 2, 16, 4, 3
        scan, up, _ = self._fake_scan(groups, ny, nx_os, coils)
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=2, ny=ny, fov_y_mm=16.0)
        encoding = retro_encoding(_measured_encoding(groups, ny), case)
        missing = (scan.image.Sli == 0) & (scan.image.Lin == int(case.source_lines[1]))
        scan.image.Sli = scan.image.Sli[~missing]
        scan.image.Lin = scan.image.Lin[~missing]
        group = int(encoding["mapping"][0])
        with self.assertRaisesRegex(ValueError, "do not cover"):
            make_retro_group_loader(up, case)(
                scan, group, np.eye(coils, dtype=np.complex64), encoding, nx_os, ny
            )

    def test_pinned_loader_is_restored_after_an_error(self) -> None:
        """Replace the loader only inside the context, also when it fails.

        Returns:
            None.
        """

        measured = object()
        up = SimpleNamespace(load_group_data=measured, read_records=None)
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=2, ny=16, fov_y_mm=16.0)
        with self.assertRaises(RuntimeError):
            with retro_group_loader(up, case):
                self.assertIsNot(up.load_group_data, measured)
                raise RuntimeError("solver failed")
        self.assertIs(up.load_group_data, measured)


class TseRegistrationTests(unittest.TestCase):
    """Verify the PE index map and the registered low-resolution export."""

    def test_index_map_of_even_centered_grids(self) -> None:
        """Map the y = 0 voxel of the case grid to that of the native grid.

        Returns:
            None.
        """

        self.assertEqual(pe_index_map(440, 220), (2.0, 1.0))
        case = plan_tse_retro_case(LOW_RESOLUTION_GRID, 2, multiband=2, ny=440, fov_y_mm=220.0)
        scale, offset = native_pe_index_map(case)
        # Exported (PE-flipped) index of the centered-FFT index N // 2.
        native_zero, case_zero = 440 - 1 - 220, 220 - 1 - 110
        self.assertAlmostEqual(scale * case_zero + offset, native_zero)
        self.assertEqual(pe_index_map(440, 440), (1.0, 0.0))

    def test_stack_center_registers_the_low_resolution_export(self) -> None:
        """Reproduce the native voxel positions with an oblique fake geometry.

        Returns:
            None.
        """

        rotation = np.array([[0.0, 0.96, 0.28], [-1.0, 0.0, 0.0], [0.0, -0.28, 0.96]])
        scanner_to_ras = np.diag([-1.0, -1.0, 1.0])

        def nifti_affine(scan, audit, shape):
            """Place the array center at the stack center, as the pinned export does."""

            affine = np.eye(4)
            affine[:3, :3] = rotation @ np.diag(audit["voxel_mm"])
            center = scanner_to_ras @ np.asarray(audit["center_sct_mm"], float)
            affine[:3, 3] = center - affine[:3, :3] @ ((np.asarray(shape) - 1) / 2)
            return affine, list(audit["voxel_mm"])

        up = SimpleNamespace(nifti_affine=nifti_affine)
        audit = {"voxel_mm": [0.5, 0.5, 3.0], "center_sct_mm": [1.5, -13.75, 14.95]}
        case = plan_tse_retro_case(LOW_RESOLUTION_GRID, 2, multiband=2, ny=440, fov_y_mm=220.0)
        center = low_resolution_stack_center(up, None, audit, (440, 440, 50), case)
        self.assertFalse(np.allclose(center, audit["center_sct_mm"]))
        native, _ = nifti_affine(None, audit, (440, 440, 50))
        derived, _ = nifti_affine(
            None, dict(audit, voxel_mm=[0.5, 1.0, 3.0], center_sct_mm=center), (440, 220, 50)
        )
        for index in ([0, 0, 0], [439, 219, 49], [17, 110, 25]):
            native_index = [index[0], 2 * index[1] + 1, index[2], 1.0]
            self.assertTrue(
                np.allclose(derived @ [*index, 1.0], native @ native_index, atol=1e-5)
            )
        # The move is a quarter of a native PE voxel along the PE direction.
        shift = np.asarray(center) - np.asarray(audit["center_sct_mm"])
        self.assertAlmostEqual(float(np.linalg.norm(shift)), 0.25, places=6)


class TsePinnedContractTests(unittest.TestCase):
    """Verify the pinned wave-tse interface that the adapter relies on."""

    def test_pinned_module_offers_the_adapter_interface(self) -> None:
        """Import the pinned module in its own process and check its interface.

        The pinned module imports a top-level ``utils`` package, so it cannot
        share a process with the other pinned implementations.

        Returns:
            None.
        """

        try:
            wave_tse_recon_script()
        except FileNotFoundError as error:
            self.skipTest(str(error))
        program = textwrap.dedent(
            """
            import inspect
            import sys
            sys.path.insert(0, sys.argv[1])
            from wave_retro_lr.tse import load_wave_tse_recon
            try:
                up = load_wave_tse_recon()
            except ImportError as error:
                print(f"missing dependency: {error}")
                raise SystemExit(77)
            names = (
                "resolve_inputs describe_inputs json_ready output_folders start_log "
                "require_free_space record_source_digest ensure_json save_npz open_twix "
                "load_appended_metadata index_appended_stream psf_tag wave_axes "
                "verify_mb1_calibration_mapping read_records load_group_data "
                "estimate_acs_maps solver_tag crop_settings reconstruct_groups "
                "export_volume nifti_affine SOLVER_TAG ARTIFACT_FOLDERS LOGGER"
            ).split()
            missing = [name for name in names if not hasattr(up, name)]
            assert not missing, missing

            def parameters(function):
                return list(inspect.signature(function).parameters)

            assert parameters(up.load_group_data) == [
                "scan", "group", "basis", "encoding", "nx_os", "ny"
            ], parameters(up.load_group_data)
            assert parameters(up.reconstruct_groups)[:10] == [
                "scan", "meta", "basis", "calibration_folders", "folders", "encoding",
                "cal_encoding", "psf_fit", "audit", "args"
            ], parameters(up.reconstruct_groups)
            assert parameters(up.estimate_acs_maps) == [
                "scan", "record_index", "meta", "basis", "folders", "device", "workers"
            ], parameters(up.estimate_acs_maps)
            assert parameters(up.export_volume) == ["image", "scan", "audit", "folders", "tag"]
            assert parameters(up.nifti_affine) == ["scan", "audit", "shape"]
            assert parameters(up.verify_mb1_calibration_mapping)[:9] == [
                "scan", "basis", "meta", "calibration_folders", "folders", "encoding",
                "cal_encoding", "psf_fit", "audit"
            ], parameters(up.verify_mb1_calibration_mapping)
            # The group solver must reach the data loader through the module
            # namespace; otherwise replacing it would have no effect.
            users = [
                name for name, function in inspect.getmembers(up, inspect.isfunction)
                if function.__module__ == up.__name__
                and "load_group_data" in function.__code__.co_names
            ]
            assert "group_terms" in users or "reconstruct_groups" in users, users
            assert up.SOLVER_TAG == "lambda0"
            assert up.solver_tag(0.0) == "lambda0" and up.solver_tag(0.8) == "lambda0_crop0p8"
            assert tuple(up.ARTIFACT_FOLDERS) == (
                "arrays", "cache", "nifti", "figures", "reports", "logs"
            )
            print("pinned interface ok")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", program, str(TOOL_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 77:
            self.skipTest(result.stdout.strip())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("pinned interface ok", result.stdout)


class TseSampleCommandTests(unittest.TestCase):
    """Verify the arguments that the sample launchers pass on."""

    def _run_with_recording_python(self, script: str, arguments: list[str]) -> list[list[str]]:
        """Run a launcher with a ``python`` that records its arguments.

        Args:
            script: Launcher file name below ``scripts``.
            arguments: Launcher arguments.

        Returns:
            One argument list per ``python`` call, in call order.
        """

        with tempfile.TemporaryDirectory() as folder:
            record = Path(folder) / "calls.txt"
            fake = Path(folder) / "python"
            fake.write_text(
                '#!/usr/bin/env bash\n{ printf "%s\\t" "$@"; printf "\\n"; } >> "$RECORD_FILE"\n',
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            environment = dict(os.environ, PATH=f"{folder}{os.pathsep}{os.environ['PATH']}")
            environment["RECORD_FILE"] = str(record)
            result = subprocess.run(
                ["bash", str(SCRIPTS / script), *arguments],
                capture_output=True,
                text=True,
                env=environment,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return [
                line.rstrip("\t").split("\t")
                for line in record.read_text(encoding="utf-8").splitlines()
            ]

    def setUp(self) -> None:
        """Skip the launcher tests when the pinned submodule is absent.

        Returns:
            None.
        """

        try:
            self.pinned = wave_tse_recon_script()
        except FileNotFoundError as error:
            self.skipTest(str(error))

    def test_normal_launcher_calls_the_pinned_command_line(self) -> None:
        """Pass the vccN/normal folder, the defaults and the extra options.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_normal_recon.sh",
            ["scan.dat", "out/", "scan.seq", "-g", "--", "--l1-threshold-multiple", "0.5"],
        )
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(Path(call[0]).resolve(), self.pinned)
        for option, value in (
            ("--tse-twix", "scan.dat"),
            ("--tse-seq", "scan.seq"),
            ("--output-dir", "out/vcc20/normal"),
            ("--virtual-coils", "20"),
            ("--espirit-crop", "0.8"),
            ("--device", "cuda"),
            ("--l1-threshold-multiple", "0.5"),
        ):
            self.assertEqual(call[call.index(option) + 1], value)
        self.assertNotIn("--stage", call)
        self.assertNotIn("--calibration-twix", call)

    def test_retro_launcher_calibrates_then_runs_the_default_cases(self) -> None:
        """Run the pinned calibration stage and one process per default case.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh",
            ["scan.dat", "out", "scan.seq", "--virtual-coils", "18", "--espirit-crop", "0.7"],
        )
        self.assertEqual(len(calls), 1 + len(TSE_RETRO_CASE_SPECS))
        calibration = calls[0]
        self.assertEqual(Path(calibration[0]).resolve(), self.pinned)
        self.assertEqual(calibration[calibration.index("--stage") + 1], "calibration")
        self.assertEqual(calibration[calibration.index("--output-dir") + 1], "out/vcc18/normal")
        self.assertNotIn("--espirit-crop", calibration)
        cases = []
        for call in calls[1:]:
            self.assertEqual(Path(call[0]).name, "tse_retro_recon.py")
            self.assertEqual(call[1:4], ["scan.dat", "out", "scan.seq"])
            self.assertEqual(call[call.index("--virtual-coils") + 1], "18")
            self.assertEqual(call[call.index("--espirit-crop") + 1], "0.7")
            self.assertEqual(call[call.index("--lr-pe-resolution-mm") + 1], "1")
            self.assertNotIn("--device", call)
            cases.append((call[call.index("--grid") + 1], int(call[call.index("--acceleration") + 1])))
        self.assertEqual(tuple(cases), TSE_RETRO_CASE_SPECS)

    def test_retro_launcher_accepts_a_case_selection(self) -> None:
        """Replace the default batch by the requested cases.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh",
            ["scan.dat", "out", "scan.seq", "-g", "--case", "lin-low-resolution:3",
             "--lr-pe-resolution-mm", "1.5"],
        )
        self.assertEqual(len(calls), 2)
        case = calls[1]
        self.assertEqual(case[case.index("--grid") + 1], LOW_RESOLUTION_GRID)
        self.assertEqual(case[case.index("--acceleration") + 1], "3")
        self.assertEqual(case[case.index("--lr-pe-resolution-mm") + 1], "1.5")
        self.assertEqual(case[case.index("--device") + 1], "cuda")

class TseLauncherInterfaceTests(unittest.TestCase):
    """Verify launcher argument checks that need no pinned submodule."""

    def test_launchers_reject_reserved_and_malformed_arguments(self) -> None:
        """Fail before any reconstruction for arguments the launchers own.

        Returns:
            None.
        """

        for script, arguments in (
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--", "--output-dir", "x"]),
            # The pinned parser also accepts "--name=value" and abbreviations.
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--", "--output-dir=x"]),
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--", "--stag", "audit"]),
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--", "--espirit-crop=0"]),
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--", "--max-iterations", "5"]),
            ("sample_tse_normal_recon.sh", ["a.dat", "out", "a.seq", "--virtual-coils", "0"]),
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out", "a.seq", "--case", "native"]),
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out", "a.seq", "--case", "native:1"]),
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out", "a.seq", "--case", "native:02"]),
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out"]),
            ("sample_tse_nifti_collection.sh", []),
        ):
            result = subprocess.run(
                ["bash", str(SCRIPTS / script), *arguments],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, f"{script} {arguments}: {result.stderr}")

    def test_public_tse_files_hold_no_absolute_path(self) -> None:
        """Keep machine-specific locations out of the tracked Wave-TSE files.

        Returns:
            None.
        """

        files = [
            SCRIPTS / "sample_tse_normal_recon.sh",
            SCRIPTS / "sample_tse_retro_lr_recon.sh",
            SCRIPTS / "sample_tse_nifti_collection.sh",
            SCRIPTS / "tse_retro_recon.py",
            SCRIPTS / "build_tse_nifti_collection.py",
            TOOL_ROOT / "wave_retro_lr" / "tse.py",
            TOOL_ROOT / "wave_retro_lr" / "tse_nifti_collection.py",
        ]
        for path in files:
            text = path.read_text(encoding="utf-8")
            for marker in ("/autofs", "/homes/", "/home/", "/Users/", "~/"):
                self.assertNotIn(marker, text, f"{path.name} contains {marker}")


if __name__ == "__main__":
    unittest.main()
