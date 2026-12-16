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

from wave_retro_lr import tse as tse_module  # noqa: E402
from wave_retro_lr.tse import (  # noqa: E402
    LOW_RESOLUTION_GRID,
    NATIVE_GRID,
    SYNTHETIC_MB2_GRID,
    TSE_DEFAULT_L1_MAX_ITERATIONS,
    TSE_DEFAULT_L1_TOLERANCE,
    TSE_DEFAULT_L1_WAVELET_LEVELS,
    TseInputCheck,
    TseInputError,
    TseL1Settings,
    add_l1_arguments,
    caipi_band_phases,
    case_encoding_tables,
    check_retro_case_source,
    check_retro_l1_case,
    check_tse_inputs,
    default_retro_case_specs,
    format_resolution_mm,
    inter_band_phase_pattern,
    l1_settings_from_arguments,
    low_resolution_calibration_meta,
    low_resolution_pe_matrix,
    low_resolution_stack_center,
    make_retro_group_loader,
    make_synthetic_mb2_group_loader,
    native_pe_index_map,
    normal_geometry_id,
    parse_retro_case_spec,
    pe_index_map,
    plan_tse_retro_case,
    reconstruct_retro_l1,
    resolve_retro_cases,
    retro_case_id,
    retro_encoding,
    retro_group_loader,
    synthetic_mb2_encoding,
    synthetic_mb2_pairs,
    wave_tse_recon_script,
)

MB1_DEFAULT_CASES = (
    (NATIVE_GRID, 2),
    (NATIVE_GRID, 3),
    (NATIVE_GRID, 4),
    (SYNTHETIC_MB2_GRID, 2),
    (SYNTHETIC_MB2_GRID, 3),
    (SYNTHETIC_MB2_GRID, 4),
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


def _single_band_encoding(slices: int, ny: int) -> dict[str, np.ndarray]:
    """Build the encoding tables of a fully sampled single-band scan.

    The groups hold the physical slices in a shuffled order, the raw slice
    counters run in reverse, and every slice carries its own small phase
    ramp (of the order of the measured residual-kz ramps), so that a wrong
    slice or group lookup changes the result.

    Args:
        slices: Number of physical slices (one per group).
        ny: Measured PE matrix size.

    Returns:
        ``phase`` (group, 1, Ny), ``mask``, ``mapping`` and ``pairs`` (group, 1).
    """

    physical = np.random.default_rng(7).permutation(slices)
    lines = np.arange(ny)
    phase = np.exp(1e-5j * (physical[:, None] + 1) * lines[None, :])[:, None, :]
    return {
        "phase": phase.astype(np.complex64),
        "mask": np.ones((slices, ny), np.float32),
        "mapping": np.arange(slices)[::-1].copy(),
        "pairs": physical[:, None].astype(np.int64),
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
        self.assertEqual(retro_case_id(SYNTHETIC_MB2_GRID, 2, 4), "synthetic_mb2xr4")
        with self.assertRaises(ValueError):
            retro_case_id("fine", 2, 2)

    def test_default_batches_follow_the_measured_multiband(self) -> None:
        """Give MB1 sources native and synthetic R 2-4, MB2 sources native R 3 and 5.

        Returns:
            None.
        """

        self.assertEqual(default_retro_case_specs(1), MB1_DEFAULT_CASES)
        self.assertEqual(default_retro_case_specs(2), ((NATIVE_GRID, 3), (NATIVE_GRID, 5)))
        # The PE-low-resolution case is in neither default batch.
        for multiband in (1, 2):
            self.assertNotIn(LOW_RESOLUTION_GRID, {grid for grid, _ in default_retro_case_specs(multiband)})
        with self.assertRaisesRegex(ValueError, "MB1 or MB2"):
            default_retro_case_specs(3)

    def test_mb2_sources_accept_only_r3_and_r5(self) -> None:
        """Reject accelerations whose retained lines lose the FOV/2 shift.

        Returns:
            None.
        """

        for acceleration in (3, 5):
            case = plan_tse_retro_case(NATIVE_GRID, acceleration, multiband=2, ny=440, fov_y_mm=220.0)
            self.assertEqual(case.case_id, f"native_mb2xr{acceleration}")
            self.assertEqual((case.multiband, case.source_multiband), (2, 2))
        low = plan_tse_retro_case(LOW_RESOLUTION_GRID, 3, multiband=2, ny=440, fov_y_mm=220.0)
        self.assertEqual(low.case_id, "lr_pe_1mm_mb2xr3")
        for grid, acceleration in ((NATIVE_GRID, 2), (NATIVE_GRID, 4), (NATIVE_GRID, 6), (LOW_RESOLUTION_GRID, 2)):
            with self.assertRaisesRegex(ValueError, "only R 3 and 5"):
                plan_tse_retro_case(grid, acceleration, multiband=2, ny=440, fov_y_mm=220.0)
        with self.assertRaisesRegex(ValueError, "MB1 or MB2"):
            plan_tse_retro_case(NATIVE_GRID, 3, multiband=3, ny=440, fov_y_mm=220.0)

    def test_synthetic_mb2_cases_need_a_single_band_source(self) -> None:
        """Plan synthetic MB2 cases on the native grid of an MB1 scan only.

        Returns:
            None.
        """

        case = plan_tse_retro_case(SYNTHETIC_MB2_GRID, 3, multiband=1, ny=440, fov_y_mm=220.0)
        self.assertTrue(case.synthetic)
        self.assertEqual(case.case_id, "synthetic_mb2xr3")
        self.assertEqual((case.multiband, case.source_multiband, case.target_ny), (2, 1, 440))
        self.assertIn(220, case.target_lines)
        definition = case.to_json()
        self.assertEqual(definition["source_multiband"], 1)
        self.assertAlmostEqual(definition["caipi_shift_fraction_of_fov"], 1 / 6, places=6)
        with self.assertRaisesRegex(ValueError, "single-band"):
            plan_tse_retro_case(SYNTHETIC_MB2_GRID, 3, multiband=2, ny=440, fov_y_mm=220.0)
        # Measured-multiband cases keep the report keys of earlier versions.
        native = plan_tse_retro_case(NATIVE_GRID, 3, multiband=1, ny=440, fov_y_mm=220.0)
        self.assertNotIn("source_multiband", native.to_json())
        self.assertFalse(native.synthetic)

    def test_case_specs_are_parsed_strictly(self) -> None:
        """Parse GRID:R requests and reject malformed ones.

        Returns:
            None.
        """

        self.assertEqual(parse_retro_case_spec("synthetic-mb2:4"), (SYNTHETIC_MB2_GRID, 4))
        self.assertEqual(parse_retro_case_spec("native:3"), (NATIVE_GRID, 3))
        for text in ("native", "native:1", "native:x", "fine:2", "native:-3"):
            with self.assertRaises(ValueError):
                parse_retro_case_spec(text)

    def test_native_lattices_keep_the_center_line(self) -> None:
        """Retain ky = 0 for every native acceleration of a 440-line scan.

        Returns:
            None.
        """

        for acceleration, expected_count in ((2, 220), (3, 147), (4, 110)):
            case = plan_tse_retro_case(
                NATIVE_GRID, acceleration, multiband=1, ny=440, fov_y_mm=220.0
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
            LOW_RESOLUTION_GRID, 2, multiband=1, ny=440, fov_y_mm=220.0, lr_pe_resolution_mm=1.0
        )
        self.assertEqual(case.case_id, "lr_pe_1mm_mb1xr2")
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
            LOW_RESOLUTION_GRID, 2, multiband=1, ny=16, fov_y_mm=16.0, lr_pe_resolution_mm=2.0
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
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=1, ny=16, fov_y_mm=16.0)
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
            lines = np.arange((24 // 2) % acceleration, 24, acceleration)
            pattern = inter_band_phase_pattern(encoding["phase"], lines)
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

    def test_mb2_cases_keep_the_half_fov_shift_of_a_fov2_source(self) -> None:
        """Accept R 3 and R 5 of a FOV/2 source and reject R 3 of a FOV/3 source.

        Returns:
            None.
        """

        encoding = _measured_encoding(groups=2, ny=440)
        for acceleration in (3, 5):
            case = plan_tse_retro_case(NATIVE_GRID, acceleration, multiband=2, ny=440, fov_y_mm=220.0)
            pattern = check_retro_case_source(case, case_encoding_tables(encoding, case))
            self.assertAlmostEqual(pattern["shift_fraction_of_aliased_fov"], 0.5, places=6)
        third = _measured_encoding(groups=2, ny=440)
        third["phase"][:, 1, :] = np.exp(2j * np.pi * np.arange(440) / 3)
        case = plan_tse_retro_case(NATIVE_GRID, 3, multiband=2, ny=440, fov_y_mm=220.0)
        with self.assertRaisesRegex(ValueError, "half-FOV shift"):
            check_retro_case_source(case, case_encoding_tables(third, case))

    def test_caipi_phases_shift_band_one_by_fov_over_2r(self) -> None:
        """Give a linear inter-band ramp of FOV/(2R) and the prospective band convention.

        Returns:
            None.
        """

        ny = 440
        lines = np.arange(ny)
        for acceleration in (1, 2, 3, 4, 5):
            phases = caipi_band_phases(ny, acceleration)
            self.assertEqual(phases.shape, (2, ny))
            self.assertTrue(np.allclose(np.abs(phases), 1.0))
            # Unshifted at ky = 0; band 1 relative to band 0 is a linear ramp.
            self.assertTrue(np.allclose(phases[:, ny // 2], 1.0))
            relative = phases[1] * np.conj(phases[0])
            ramp = np.exp(-2j * np.pi * (lines - ny // 2) / (2 * acceleration))
            self.assertTrue(np.allclose(relative, ramp, atol=1e-5))
            # Band 0 carries +phi/2 with phi in (-pi, pi], band 1 its conjugate.
            self.assertTrue(np.allclose(phases[1], np.conj(phases[0])))
            self.assertTrue(np.all(np.real(phases[0]) >= -1e-6))
            self.assertTrue(np.allclose(phases[:, : ny - 2 * acceleration], phases[:, 2 * acceleration:]))
        # R 1 reproduces the alternating FOV/2 pattern of a prospective MB2 x R1 scan.
        measured = _measured_encoding(groups=1, ny=ny)["phase"][0]
        unit = caipi_band_phases(ny, 1)
        self.assertTrue(
            np.allclose(unit[1] * np.conj(unit[0]), measured[1] * np.conj(measured[0]), atol=1e-5)
        )

    def test_synthetic_encoding_pairs_slices_and_applies_caipi(self) -> None:
        """Pair slice p with p + N/2 and multiply each measured slice phase by its band phase.

        Returns:
            None.
        """

        slices, ny = 6, 24
        encoding = _single_band_encoding(slices, ny)
        case = plan_tse_retro_case(SYNTHETIC_MB2_GRID, 3, multiband=1, ny=ny, fov_y_mm=24.0)
        derived = synthetic_mb2_encoding(encoding, case)
        self.assertTrue(np.array_equal(derived["pairs"], [[0, 3], [1, 4], [2, 5]]))
        self.assertTrue(np.array_equal(encoding["pairs"][derived["source_groups"], 0], derived["pairs"]))
        caipi = caipi_band_phases(ny, 3)
        self.assertTrue(np.array_equal(derived["caipi_phase"], caipi))
        for group, sources in enumerate(derived["source_groups"]):
            for band, source in enumerate(sources):
                expected = encoding["phase"][source, 0] * caipi[band]
                self.assertTrue(np.array_equal(derived["phase"][group, band], expected))
        self.assertEqual(derived["mask"].shape, (3, ny))
        self.assertTrue(np.array_equal(np.flatnonzero(derived["mask"][2]), case.target_lines))
        self.assertTrue(np.array_equal(derived["mapping"], encoding["mapping"]))
        pattern = check_retro_case_source(case, derived)
        self.assertAlmostEqual(pattern["shift_fraction_of_aliased_fov"], 0.5, places=3)
        self.assertTrue(np.array_equal(synthetic_mb2_pairs(4), [[0, 2], [1, 3]]))
        with self.assertRaisesRegex(ValueError, "even number"):
            synthetic_mb2_pairs(5)
        with self.assertRaisesRegex(ValueError, "single-band"):
            synthetic_mb2_encoding(_measured_encoding(groups=3, ny=ny), case)
        undersampled = _single_band_encoding(slices, ny)
        undersampled["mask"][0, 3] = 0
        with self.assertRaisesRegex(ValueError, "fully sampled"):
            synthetic_mb2_encoding(undersampled, case)

    def test_calibration_lines_move_with_the_crop(self) -> None:
        """Shift the one-based ACS ky indices by the crop start.

        Returns:
            None.
        """

        case = plan_tse_retro_case(
            LOW_RESOLUTION_GRID, 2, multiband=1, ny=440, fov_y_mm=220.0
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
            LOW_RESOLUTION_GRID, 2, multiband=1, ny=ny, fov_y_mm=16.0, lr_pe_resolution_mm=2.0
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
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=1, ny=ny, fov_y_mm=16.0)
        encoding = retro_encoding(_measured_encoding(groups, ny), case)
        missing = (scan.image.Sli == 0) & (scan.image.Lin == int(case.source_lines[1]))
        scan.image.Sli = scan.image.Sli[~missing]
        scan.image.Lin = scan.image.Lin[~missing]
        group = int(encoding["mapping"][0])
        with self.assertRaisesRegex(ValueError, "do not cover"):
            make_retro_group_loader(up, case)(
                scan, group, np.eye(coils, dtype=np.complex64), encoding, nx_os, ny
            )

    def test_synthetic_loader_adds_both_slices_with_their_caipi_phase(self) -> None:
        """Sum the retained lines of both single-band slices, each times its band phase.

        Returns:
            None.
        """

        slices, ny, nx_os, coils = 4, 16, 4, 3
        scan, up, requested = self._fake_scan(slices, ny, nx_os, coils)
        case = plan_tse_retro_case(SYNTHETIC_MB2_GRID, 2, multiband=1, ny=ny, fov_y_mm=16.0)
        encoding = synthetic_mb2_encoding(_single_band_encoding(slices, ny), case)
        basis = np.eye(coils, dtype=np.complex64)
        group = 1
        data, raw_sli = make_synthetic_mb2_group_loader(up, case)(
            scan, group, basis, encoding, nx_os, ny
        )
        raw = [
            int(np.flatnonzero(encoding["mapping"] == source)[0])
            for source in encoding["source_groups"][group]
        ]
        self.assertEqual(raw_sli, raw[0])
        self.assertEqual(sum(item.size for item in requested), 2 * case.target_lines.size)
        retained = np.zeros(ny, bool)
        retained[case.target_lines] = True
        self.assertFalse(np.any(data[:, :, ~retained]))
        caipi = encoding["caipi_phase"]
        for line in case.target_lines:
            for coil in range(coils):
                expected = sum(
                    caipi[band, line] * (100.0 * raw[band] + line + coil / 10.0) for band in range(2)
                )
                self.assertTrue(np.isclose(data[coil, 1, line], expected, atol=1e-3))
        with self.assertRaisesRegex(ValueError, "grid"):
            make_synthetic_mb2_group_loader(up, case)(scan, group, basis, encoding, nx_os, ny // 2)

    def test_pinned_loader_is_restored_after_an_error(self) -> None:
        """Replace the loader only inside the context, also when it fails.

        Returns:
            None.
        """

        measured = object()
        up = SimpleNamespace(load_group_data=measured, read_records=None)
        case = plan_tse_retro_case(NATIVE_GRID, 2, multiband=1, ny=16, fov_y_mm=16.0)
        with self.assertRaises(RuntimeError):
            with retro_group_loader(up, case):
                self.assertIsNot(up.load_group_data, measured)
                raise RuntimeError("solver failed")
        self.assertIs(up.load_group_data, measured)
        synthetic = plan_tse_retro_case(SYNTHETIC_MB2_GRID, 2, multiband=1, ny=16, fov_y_mm=16.0)
        with retro_group_loader(up, synthetic):
            self.assertIn("make_synthetic_mb2_group_loader", up.load_group_data.__qualname__)
        with retro_group_loader(up, case):
            self.assertIn("make_retro_group_loader", up.load_group_data.__qualname__)
        self.assertIs(up.load_group_data, measured)


class TseCaseResolutionTests(unittest.TestCase):
    """Verify the batch selection and checks that run before any case is written."""

    def _check(self, multiband: int, ry: int = 1) -> TseInputCheck:
        """Return an audited fake scan with a FOV/2 CAIPI source for MB2.

        Args:
            multiband: Measured SMS factor (1 or 2).
            ry: Measured PE acceleration.

        Returns:
            Input check with audit, encoding and metadata of a 440-line scan.
        """

        if multiband == 1:
            encoding = _single_band_encoding(50, 440)
        else:
            encoding = _measured_encoding(groups=25, ny=440)
        audit = {"MB": multiband, "Ry": ry, "wave": True, "wave_y": True, "wave_z": multiband == 2,
                 "matrix": [440, 440, 50], "missing_final_adcs": []}
        return TseInputCheck(
            audit=audit, encoding=encoding, meta={"Ny": 440, "fov": [0.22, 0.22]}, source="test"
        )

    def test_default_batches_resolve_for_each_source(self) -> None:
        """Resolve six MB1 cases and two MB2 cases, all with a half-FOV shift for MB2.

        Returns:
            None.
        """

        single = resolve_retro_cases(self._check(1))
        self.assertEqual([(case.grid, case.acceleration) for case, _ in single], list(MB1_DEFAULT_CASES))
        self.assertEqual(
            [case.case_id for case, _ in single],
            ["native_mb1xr2", "native_mb1xr3", "native_mb1xr4",
             "synthetic_mb2xr2", "synthetic_mb2xr3", "synthetic_mb2xr4"],
        )
        for case, pattern in single:
            self.assertEqual(pattern["bands"], 2 if case.synthetic else 1)
        double = resolve_retro_cases(self._check(2))
        self.assertEqual([case.case_id for case, _ in double], ["native_mb2xr3", "native_mb2xr5"])
        for _, pattern in double:
            self.assertAlmostEqual(pattern["shift_fraction_of_aliased_fov"], 0.5, places=6)

    def test_unsupported_requests_fail_before_any_case(self) -> None:
        """Reject the whole batch for one unsupported or duplicated case.

        Returns:
            None.
        """

        with self.assertRaisesRegex(ValueError, "only R 3 and 5"):
            resolve_retro_cases(self._check(2), [(NATIVE_GRID, 3), (NATIVE_GRID, 4)])
        with self.assertRaisesRegex(ValueError, "single-band"):
            resolve_retro_cases(self._check(2), [(SYNTHETIC_MB2_GRID, 3)])
        with self.assertRaisesRegex(ValueError, "twice"):
            resolve_retro_cases(self._check(1), [(NATIVE_GRID, 2), (NATIVE_GRID, 2)])
        with self.assertRaisesRegex(ValueError, "Ry 1"):
            resolve_retro_cases(self._check(2, ry=3))
        requested = resolve_retro_cases(self._check(1), [(LOW_RESOLUTION_GRID, 2)])
        self.assertEqual(requested[0][0].case_id, "lr_pe_1mm_mb1xr2")

    def test_l1_request_is_checked_for_every_case(self) -> None:
        """Accept L1 on native and synthetic MB2 cases and reject the whole batch otherwise.

        Returns:
            None.
        """

        single = resolve_retro_cases(self._check(1), l1_wavelet_levels=3)
        self.assertEqual(len(single), len(MB1_DEFAULT_CASES))
        self.assertEqual(len(resolve_retro_cases(self._check(2), l1_wavelet_levels=3)), 2)
        with self.assertRaisesRegex(ValueError, "native and synthetic-mb2 grids only"):
            resolve_retro_cases(
                self._check(2), [(NATIVE_GRID, 3), (LOW_RESOLUTION_GRID, 3)], l1_wavelet_levels=3
            )
        # 440 is divisible by 8 but not by 16.
        with self.assertRaisesRegex(ValueError, "does not allow 4 periodized wavelet levels"):
            resolve_retro_cases(self._check(1), l1_wavelet_levels=4)
        low = plan_tse_retro_case(LOW_RESOLUTION_GRID, 2, multiband=1, ny=440, fov_y_mm=220.0)
        with self.assertRaisesRegex(ValueError, "lin-low-resolution grid"):
            check_retro_l1_case(low, 440, 2)

    def test_summary_names_the_reconstruction_of_the_source(self) -> None:
        """Describe MB1 and MB2 scans with their Wave axes and solver.

        Returns:
            None.
        """

        self.assertIn("MB1, Ry 1, Wave y, 50 slice groups", self._check(1).summary())
        self.assertIn("single-band", self._check(1).summary())
        self.assertIn("MB2, Ry 1, Wave yz, 25 slice groups", self._check(2).summary())


class TseL1Tests(unittest.TestCase):
    """Verify the L1-wavelet options and the L1 solve of a retrospective case."""

    def test_settings_follow_the_pinned_rules(self) -> None:
        """Keep the pinned defaults and names and reject the values the pinned parser rejects.

        Returns:
            None.
        """

        settings = TseL1Settings(0.5)
        self.assertEqual(
            settings.pinned_args(),
            {
                "l1_threshold_multiple": 0.5,
                "l1_wavelet_levels": TSE_DEFAULT_L1_WAVELET_LEVELS,
                "l1_max_iterations": TSE_DEFAULT_L1_MAX_ITERATIONS,
                "l1_tolerance": TSE_DEFAULT_L1_TOLERANCE,
            },
        )
        for value in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "positive and finite"):
                TseL1Settings(value)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            TseL1Settings(0.5, wavelet_levels=0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            TseL1Settings(0.5, max_iterations=0)
        for tolerance in (0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "--l1-tolerance"):
                TseL1Settings(0.5, tolerance=tolerance)

    def test_other_options_need_the_threshold_multiple(self) -> None:
        """Return no settings without C, refuse the other options alone, fill in the defaults.

        Returns:
            None.
        """

        import argparse

        parser = argparse.ArgumentParser()
        add_l1_arguments(parser)
        self.assertIsNone(l1_settings_from_arguments(parser.parse_args([])))
        with self.assertRaisesRegex(ValueError, "--l1-wavelet-levels needs --l1-threshold-multiple"):
            l1_settings_from_arguments(parser.parse_args(["--l1-wavelet-levels", "2"]))
        settings = l1_settings_from_arguments(
            parser.parse_args(["--l1-threshold-multiple", "1", "--l1-tolerance", "1e-5"])
        )
        self.assertEqual(settings, TseL1Settings(1.0, tolerance=1e-5))

    def test_l1_solve_reads_the_case_data(self) -> None:
        """Run the pinned L1 solve under the case loader with the L1 options, then restore the loader.

        Returns:
            None.
        """

        measured = object()
        calls = []

        def reconstruct_l1(*arguments):
            """Record the loader in force and the arguments of the pinned call."""

            calls.append((up.load_group_data, arguments))
            return np.zeros((4, 4, 2), np.complex64), [{"fista": {"converged": True}}]

        up = SimpleNamespace(
            load_group_data=measured,
            read_records=None,
            reconstruct_l1=reconstruct_l1,
            l1_tag=lambda c, levels, iterations, tolerance: f"l1c{c:g}".replace(".", "p"),
            crop_suffix=lambda crop: f"_crop{crop:g}".replace(".", "p") if crop else "",
        )
        context = SimpleNamespace(scan="scan", basis="basis", cal_encoding="cal", psf_fit="psf")
        args = SimpleNamespace(espirit_crop=0.8, **TseL1Settings(0.5).pinned_args())
        for grid, loader_name in (
            (NATIVE_GRID, "make_retro_group_loader"),
            (SYNTHETIC_MB2_GRID, "make_synthetic_mb2_group_loader"),
        ):
            case = plan_tse_retro_case(grid, 2, multiband=1, ny=16, fov_y_mm=16.0)
            baseline = np.ones((4, 4, 2), np.complex64)
            tag, reports = reconstruct_retro_l1(
                up, case, context, {"Nx": 4}, {"maps": "normal"}, {"case": "folders"}, {"mask": 1},
                {"MB": case.multiband}, args, baseline,
            )
            self.assertEqual(tag, "l1c0p5_crop0p8")
            self.assertEqual(reports, [{"fista": {"converged": True}}])
            loader, arguments = calls[-1]
            self.assertIn(loader_name, loader.__qualname__)
            self.assertEqual(arguments[0], "scan")
            self.assertIs(arguments[9], args)
            self.assertIs(arguments[10], baseline)
            self.assertIs(up.load_group_data, measured)


class TseInputCheckTests(unittest.TestCase):
    """Verify that the input check writes nothing to the output root."""

    def setUp(self) -> None:
        """Replace the pinned module and its command line by small fakes.

        Returns:
            None.
        """

        from scipy.io import savemat

        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.twix = self.root / "scan.dat"
        self.twix.write_bytes(b"twix")
        self.seq = self.root / "scan.seq"
        self.seq.write_text("seq", encoding="utf-8")
        self.peorder = self.root / "scan_PEorder.mat"
        savemat(self.peorder, {"Ny": 8})
        self.pinned = self.root / "fake_pinned.py"
        self.pinned.write_text(
            textwrap.dedent(
                """
                import json, os, sys
                from pathlib import Path
                import numpy as np
                args = sys.argv[1:]
                output = Path(args[args.index("--output-dir") + 1])
                assert args[args.index("--stage") + 1] == "audit"
                assert args[args.index("--min-free-gib") + 1] == "0"
                if "--wrong" in args:
                    print("2026-12-16 Audit TSE acquisition scan.dat")
                    print("Traceback (most recent call last):")
                    print("ValueError: Recorded sequence other.seq differs from scan.seq")
                    raise SystemExit(1)
                (output / "reports").mkdir(parents=True)
                (output / "cache").mkdir()
                audit = {"MB": 1, "Ry": 1, "wave": True, "wave_y": True, "wave_z": False,
                         "matrix": [8, 8, 2], "missing_final_adcs": []}
                if "FAKE_PHYSICAL_COILS" in os.environ:
                    audit["physical_coils"] = int(os.environ["FAKE_PHYSICAL_COILS"])
                (output / "reports" / "acquisition_audit.json").write_text(json.dumps(audit))
                np.savez(output / "cache" / "encoding.npz", phase=np.ones((2, 1, 8), np.complex64),
                         mask=np.ones((2, 8), np.float32), mapping=np.array([1, 0]),
                         pairs=np.array([[0], [1]]))
                """
            ),
            encoding="utf-8",
        )

        def describe_inputs(paths):
            """Describe the inputs by name and size, as the pinned manifest does."""

            return {role: {"path": str(path), "bytes": path.stat().st_size} for role, path in paths.items()}

        fake = SimpleNamespace(
            resolve_inputs=lambda args: {
                "tse": {"twix": args.tse_twix.resolve(), "seq": args.tse_seq.resolve(), "peorder": self.peorder}
            },
            describe_inputs=describe_inputs,
            json_ready=lambda value: value,
            load_appended_metadata=lambda pe: {"Ny": 8, "fov": [0.008, 0.008]},
            open_twix=lambda path: SimpleNamespace(
                hdr={"MeasYaps": {("sWipMemBlock", "tFree"): '"sequences\\other.seq"'}}
            ),
        )
        self.saved = (tse_module.load_wave_tse_recon, tse_module.wave_tse_recon_script)
        tse_module.load_wave_tse_recon = lambda: fake
        tse_module.wave_tse_recon_script = lambda: self.pinned
        self.fake = fake

    def tearDown(self) -> None:
        """Restore the pinned module lookups and remove the temporary files.

        Returns:
            None.
        """

        tse_module.load_wave_tse_recon, tse_module.wave_tse_recon_script = self.saved
        self.folder.cleanup()

    def test_passed_audit_is_read_from_a_temporary_folder(self) -> None:
        """Return the audit and leave the output root untouched.

        Returns:
            None.
        """

        output_root = self.root / "out"
        work = self.root / "work"
        work.mkdir()
        check = check_tse_inputs(self.twix, self.seq, output_root=output_root, work_dir=work)
        self.assertEqual(check.source, "temporary audit")
        self.assertEqual(check.multiband, 1)
        self.assertEqual(check.encoding["pairs"].shape, (2, 1))
        self.assertFalse(output_root.exists())
        self.assertEqual(list(work.iterdir()), [])

    def test_rejected_inputs_raise_with_the_pinned_message(self) -> None:
        """Report the pinned error line and state that nothing was written.

        Returns:
            None.
        """

        output_root = self.root / "out"
        with self.assertRaises(TseInputError) as raised:
            check_tse_inputs(self.twix, self.seq, output_root=output_root, extra_args=["--wrong"])
        message = str(raised.exception)
        self.assertIn("ValueError: Recorded sequence other.seq differs from scan.seq", message.splitlines()[0])
        self.assertIn("nothing was written", message)
        self.assertIn("The TWIX header records the sequence other.seq, but scan.seq was given.", message)
        self.assertFalse(output_root.exists())

    def test_existing_normal_folder_must_hold_the_same_inputs(self) -> None:
        """Reuse a passed audit of the same files and refuse a folder of other files.

        Returns:
            None.
        """

        import json

        normal = self.root / "out" / "vcc24" / "normal"
        (normal / "reports").mkdir(parents=True)
        (normal / "cache").mkdir()
        inputs = self.fake.resolve_inputs(
            SimpleNamespace(tse_twix=self.twix, tse_seq=self.seq, tse_peorder=None)
        )
        manifest = {"tse": self.fake.describe_inputs(inputs["tse"])}
        (normal / "reports" / "input_manifest.json").write_text(json.dumps(manifest))
        audit = {"MB": 2, "Ry": 1, "wave": True, "matrix": [8, 8, 4], "missing_final_adcs": []}
        (normal / "reports" / "acquisition_audit.json").write_text(json.dumps(audit))
        np.savez(normal / "cache" / "encoding.npz", **_measured_encoding(groups=2, ny=8))
        check = check_tse_inputs(self.twix, self.seq, output_root=self.root / "out")
        self.assertEqual((check.source, check.multiband), ("existing normal audit", 2))
        self.seq.write_text("another sequence", encoding="utf-8")
        with self.assertRaisesRegex(TseInputError, "other TWIX, sequence or sidecar"):
            check_tse_inputs(self.twix, self.seq, output_root=self.root / "out")

    def test_moved_normal_folder_is_named_before_the_pinned_run(self) -> None:
        """Refuse a root whose reports record the calibration folder of another location.

        Returns:
            None.
        """

        import json

        normal = self.root / "out" / "vcc24" / "normal"
        (normal / "reports").mkdir(parents=True)
        (normal / "cache").mkdir()
        inputs = self.fake.resolve_inputs(
            SimpleNamespace(tse_twix=self.twix, tse_seq=self.seq, tse_peorder=None)
        )
        manifest = {
            "tse": self.fake.describe_inputs(inputs["tse"]),
            "calibration_dir": str((normal / "calibration").resolve()),
        }
        manifest_path = normal / "reports" / "input_manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        audit = {"MB": 1, "Ry": 1, "wave": True, "matrix": [8, 8, 2], "missing_final_adcs": []}
        (normal / "reports" / "acquisition_audit.json").write_text(json.dumps(audit))
        np.savez(normal / "cache" / "encoding.npz", **_measured_encoding(groups=2, ny=8))
        check = check_tse_inputs(self.twix, self.seq, output_root=self.root / "out")
        self.assertEqual(check.source, "existing normal audit")

        # A separate calibration folder given to the pinned command line is honored.
        other = self.root / "shared_calibration"
        manifest["calibration_dir"] = str(other.resolve())
        manifest_path.write_text(json.dumps(manifest))
        for extra in (["--calibration-dir", str(other)], [f"--calibration-dir={other}"]):
            check = check_tse_inputs(self.twix, self.seq, output_root=self.root / "out", extra_args=extra)
            self.assertEqual(check.source, "existing normal audit")

        manifest["calibration_dir"] = str(self.root / "old_place" / "vcc24" / "normal" / "calibration")
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(TseInputError, "moved or copied after its normal reconstruction"):
            check_tse_inputs(self.twix, self.seq, output_root=self.root / "out")


    def test_too_few_receive_channels_stop_before_writing(self) -> None:
        """Refuse more virtual coils than receive channels from either audit source.

        Returns:
            None.
        """

        import json
        import os
        from unittest import mock

        output_root = self.root / "out"
        with mock.patch.dict(os.environ, {"FAKE_PHYSICAL_COILS": "18"}):
            with self.assertRaisesRegex(TseInputError, "18 receive channels, fewer than the 24"):
                check_tse_inputs(self.twix, self.seq, output_root=output_root)
            self.assertFalse(output_root.exists())
            check = check_tse_inputs(self.twix, self.seq, output_root=output_root, virtual_coils=18)
            self.assertEqual(check.audit["physical_coils"], 18)

        normal = output_root / "vcc24" / "normal"
        (normal / "reports").mkdir(parents=True)
        (normal / "cache").mkdir()
        inputs = self.fake.resolve_inputs(
            SimpleNamespace(tse_twix=self.twix, tse_seq=self.seq, tse_peorder=None)
        )
        manifest = {"tse": self.fake.describe_inputs(inputs["tse"])}
        (normal / "reports" / "input_manifest.json").write_text(json.dumps(manifest))
        audit = {"MB": 1, "Ry": 1, "wave": True, "matrix": [8, 8, 2], "missing_final_adcs": [],
                 "physical_coils": 20}
        (normal / "reports" / "acquisition_audit.json").write_text(json.dumps(audit))
        np.savez(normal / "cache" / "encoding.npz", **_measured_encoding(groups=2, ny=8))
        with self.assertRaisesRegex(TseInputError, "pass --virtual-coils 20 or fewer"):
            check_tse_inputs(self.twix, self.seq, output_root=output_root)


class TseRegistrationTests(unittest.TestCase):
    """Verify the PE index map and the registered low-resolution export."""

    def test_index_map_of_even_centered_grids(self) -> None:
        """Map the y = 0 voxel of the case grid to that of the native grid.

        Returns:
            None.
        """

        self.assertEqual(pe_index_map(440, 220), (2.0, 1.0))
        case = plan_tse_retro_case(LOW_RESOLUTION_GRID, 2, multiband=1, ny=440, fov_y_mm=220.0)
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
        case = plan_tse_retro_case(LOW_RESOLUTION_GRID, 2, multiband=1, ny=440, fov_y_mm=220.0)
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
                "export_volume nifti_affine SOLVER_TAG ARTIFACT_FOLDERS LOGGER "
                "reconstruct_l1 estimate_noise_profile group_terms check_l1_support l1_tag "
                "l1_settings crop_suffix L1_DEFAULT_LEVELS L1_DEFAULT_MAX_ITERATIONS "
                "L1_DEFAULT_TOLERANCE"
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
            # The L1 solve reaches the data loader through group_terms only.
            assert parameters(up.reconstruct_l1) == [
                "scan", "meta", "basis", "calibration_folders", "folders", "encoding",
                "cal_encoding", "psf_fit", "audit", "args", "baseline", "water_fat"
            ], parameters(up.reconstruct_l1)
            for function in (up.reconstruct_l1, up.estimate_noise_profile):
                assert "group_terms" in function.__code__.co_names, function.__name__
            assert "load_group_data" in up.group_terms.__code__.co_names
            from wave_retro_lr.tse import (
                TSE_DEFAULT_L1_MAX_ITERATIONS, TSE_DEFAULT_L1_TOLERANCE, TSE_DEFAULT_L1_WAVELET_LEVELS
            )
            assert (up.L1_DEFAULT_LEVELS, up.L1_DEFAULT_MAX_ITERATIONS, up.L1_DEFAULT_TOLERANCE) == (
                TSE_DEFAULT_L1_WAVELET_LEVELS, TSE_DEFAULT_L1_MAX_ITERATIONS, TSE_DEFAULT_L1_TOLERANCE
            )
            up.check_l1_support({"MB": 1}, {"Nx": 440, "Ny": 440}, 3)
            up.check_l1_support({"MB": 2}, {"Nx": 440, "Ny": 440}, 3)
            assert up.l1_tag(0.5, 3, 300, 1e-4) + up.crop_suffix(0.8) == "l1c0p5_crop0p8"
            # Cropped L1 solutions must stay on the coil-map support (wave-tse 4ec967d).
            from types import SimpleNamespace
            settings = up.l1_settings(SimpleNamespace(
                l1_threshold_multiple=0.5, l1_wavelet_levels=3, l1_max_iterations=300,
                l1_tolerance=1e-4, espirit_crop=0.8
            ))
            assert "support" in settings, settings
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

    def _run_with_recording_python(
        self, script: str, arguments: list[str], cases: str = "", expected_status: int = 0
    ) -> list[list[str]]:
        """Run a launcher with a ``python`` that records its arguments.

        Args:
            script: Launcher file name below ``scripts``.
            arguments: Launcher arguments.
            cases: Lines that the fake input check prints to stdout, as the
                real one prints the resolved retrospective cases.
            expected_status: Exit status the launcher must return.

        Returns:
            One argument list per ``python`` call, in call order.
        """

        with tempfile.TemporaryDirectory() as folder:
            record = Path(folder) / "calls.txt"
            record.touch()
            fake = Path(folder) / "python"
            fake.write_text(
                '#!/usr/bin/env bash\n{ printf "%s\\t" "$@"; printf "\\n"; } >> "$RECORD_FILE"\n'
                'if [[ "$1" == *tse_input_check.py && -n "$FAKE_CASES" ]]; then printf "%s\\n" $FAKE_CASES; fi\n',
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            environment = dict(os.environ, PATH=f"{folder}{os.pathsep}{os.environ['PATH']}")
            environment["RECORD_FILE"] = str(record)
            environment["FAKE_CASES"] = cases
            result = subprocess.run(
                ["bash", str(SCRIPTS / script), *arguments],
                capture_output=True,
                text=True,
                env=environment,
                check=False,
            )
            self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)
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
        """Check the inputs, then pass the vccN/normal folder, the defaults and the extra options.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_normal_recon.sh",
            ["scan.dat", "out/", "scan.seq", "-g", "--", "--l1-threshold-multiple", "0.5"],
        )
        self.assertEqual(len(calls), 2)
        check = calls[0]
        self.assertEqual(Path(check[0]).name, "tse_input_check.py")
        self.assertEqual(check[1:3], ["scan.dat", "scan.seq"])
        self.assertEqual(check[check.index("--output-root") + 1], "out")
        self.assertEqual(check[check.index("--virtual-coils") + 1], "24")
        self.assertEqual(check[check.index("--") + 1:], ["--l1-threshold-multiple", "0.5"])
        self.assertNotIn("--retro", check)
        call = calls[1]
        self.assertEqual(Path(call[0]).resolve(), self.pinned)
        for option, value in (
            ("--tse-twix", "scan.dat"),
            ("--tse-seq", "scan.seq"),
            ("--output-dir", "out/vcc24/normal"),
            ("--virtual-coils", "24"),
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

        mb1_cases = " ".join(f"{grid}:{acceleration}" for grid, acceleration in MB1_DEFAULT_CASES)
        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh",
            ["scan.dat", "out", "scan.seq", "--virtual-coils", "18", "--espirit-crop", "0.7"],
            cases=mb1_cases,
        )
        self.assertEqual(len(calls), 2 + len(MB1_DEFAULT_CASES))
        check = calls[0]
        self.assertEqual(Path(check[0]).name, "tse_input_check.py")
        self.assertIn("--retro", check)
        self.assertNotIn("--case", check)
        self.assertEqual(check[check.index("--virtual-coils") + 1], "18")
        calibration = calls[1]
        self.assertEqual(Path(calibration[0]).resolve(), self.pinned)
        self.assertEqual(calibration[calibration.index("--stage") + 1], "calibration")
        self.assertEqual(calibration[calibration.index("--output-dir") + 1], "out/vcc18/normal")
        self.assertNotIn("--espirit-crop", calibration)
        cases = []
        for call in calls[2:]:
            self.assertEqual(Path(call[0]).name, "tse_retro_recon.py")
            self.assertEqual(call[1:4], ["scan.dat", "out", "scan.seq"])
            self.assertEqual(call[call.index("--virtual-coils") + 1], "18")
            self.assertEqual(call[call.index("--espirit-crop") + 1], "0.7")
            self.assertEqual(call[call.index("--lr-pe-resolution-mm") + 1], "1")
            self.assertNotIn("--device", call)
            cases.append((call[call.index("--grid") + 1], int(call[call.index("--acceleration") + 1])))
        # The cases are those that the input check resolved, in its order.
        self.assertEqual(tuple(cases), MB1_DEFAULT_CASES)

    def test_retro_launcher_accepts_a_case_selection(self) -> None:
        """Replace the default batch by the requested cases.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh",
            ["scan.dat", "out", "scan.seq", "-g", "--case", "lin-low-resolution:3",
             "--case", "synthetic-mb2:2", "--lr-pe-resolution-mm", "1.5"],
            cases="lin-low-resolution:3 synthetic-mb2:2",
        )
        self.assertEqual(len(calls), 4)
        check = calls[0]
        self.assertEqual(
            [check[index + 1] for index, item in enumerate(check) if item == "--case"],
            ["lin-low-resolution:3", "synthetic-mb2:2"],
        )
        self.assertEqual(check[check.index("--lr-pe-resolution-mm") + 1], "1.5")
        synthetic = calls[3]
        self.assertEqual(synthetic[synthetic.index("--grid") + 1], SYNTHETIC_MB2_GRID)
        self.assertEqual(synthetic[synthetic.index("--acceleration") + 1], "2")
        case = calls[2]
        self.assertEqual(case[case.index("--grid") + 1], LOW_RESOLUTION_GRID)
        self.assertEqual(case[case.index("--acceleration") + 1], "3")
        self.assertEqual(case[case.index("--lr-pe-resolution-mm") + 1], "1.5")
        self.assertEqual(case[case.index("--device") + 1], "cuda")

    def test_retro_launcher_passes_the_l1_options_to_the_check_and_every_case(self) -> None:
        """Forward the L1 options unchanged; omit them when none is given.

        Returns:
            None.
        """

        l1 = ["--l1-threshold-multiple", "0.5", "--l1-max-iterations", "600"]
        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh",
            ["scan.dat", "out", "scan.seq", *l1],
            cases="native:3 native:5",
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0][-len(l1):], l1)
        self.assertFalse(any(item.startswith("--l1") for item in calls[1]))
        for call in calls[2:]:
            self.assertEqual(call[call.index("--l1-threshold-multiple") + 1], "0.5")
            self.assertEqual(call[call.index("--l1-max-iterations") + 1], "600")
        plain = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh", ["scan.dat", "out", "scan.seq"], cases="native:3"
        )
        self.assertFalse(any(item.startswith("--l1") for call in plain for item in call))

    def test_retro_launcher_stops_without_resolved_cases(self) -> None:
        """Stop before the calibration when the input check resolves no case.

        Returns:
            None.
        """

        calls = self._run_with_recording_python(
            "sample_tse_retro_lr_recon.sh", ["scan.dat", "out", "scan.seq"], expected_status=2
        )
        self.assertEqual([Path(call[0]).name for call in calls], ["tse_input_check.py"])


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
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out", "a.seq", "--case", "synthetic:2"]),
            ("sample_tse_retro_lr_recon.sh", ["a.dat", "out", "a.seq", "--l1-threshold-multiple"]),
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

    def test_input_check_passes_options_after_the_separator_to_the_pinned_audit(self) -> None:
        """Keep the script's own options before ``--`` and the pinned ones after it.

        Returns:
            None.
        """

        import importlib.util

        spec = importlib.util.spec_from_file_location("tse_input_check", SCRIPTS / "tse_input_check.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        own, pinned = module.split_pinned_options(
            ["a.dat", "a.seq", "--output-root", "out", "--", "--l1-threshold-multiple", "0.5"]
        )
        self.assertEqual(own, ["a.dat", "a.seq", "--output-root", "out"])
        self.assertEqual(pinned, ["--l1-threshold-multiple", "0.5"])
        self.assertEqual(module.split_pinned_options(["a", "b", "--retro"]), (["a", "b", "--retro"], []))
        arguments = module._parser().parse_args(own + ["--retro", "--case", "native:3"])
        self.assertEqual((arguments.output_root, arguments.case), (Path("out"), ["native:3"]))
        with self.assertRaisesRegex(ValueError, "--case needs --retro"):
            module.main(["a.dat", "a.seq", "--case", "native:3"])
        # L1 options of the retrospective cases are checked before the pinned audit runs.
        with self.assertRaisesRegex(ValueError, "--l1-threshold-multiple needs --retro"):
            module.main(["a.dat", "a.seq", "--l1-threshold-multiple", "0.5"])
        with self.assertRaisesRegex(ValueError, "--l1-tolerance must lie"):
            module.main(["a.dat", "a.seq", "--retro", "--l1-threshold-multiple", "0.5", "--l1-tolerance", "2"])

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
            SCRIPTS / "tse_input_check.py",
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
