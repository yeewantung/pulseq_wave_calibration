"""Focused interface and scientific-contract tests for measured multi-echo GRE."""

from __future__ import annotations

import inspect
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = TOOL_ROOT / "scripts"
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.bart_io import create_cfl, open_cfl, read_shape  # noqa: E402
from wave_retro_lr.gre import (  # noqa: E402
    COIL_CALIBRATION_READOUT_OVERSAMPLING_REMOVAL,
    GRE_BART_ARRAY_AXIS_FLIPS,
    GRE_GEOMETRY_IDS,
    GRE_LOGICAL_AXIS_ROLES,
    GRE_NOISE_PREWHITENING_DEFAULT,
    GRE_SHARED_WAVELET_LAMBDA,
    LOW_RESOLUTION_LIN_BOUNDS,
    NORMAL_REUSE_ATTESTATION_NAME,
    WAVELET_SELECTION_BASENAME,
    WAVELET_SELECTION_SHA256,
    _crop_gre_wave_coil_in_pe,
    _evaluate_echo_psfs,
    _file_identity,
    _normalize_psf_settings,
    _normal_manifest_matches_reusable_artifact,
    _uses_alias_free_coil_calibration,
    _native_r3x3_residue,
    _case_mask,
    _read_shared_psf_coefficients,
    _resolve_gre_twix_logical_matrix,
    _shared_calibration_id,
    _validate_recoverable_retro_directory,
    _write_gre_psf_coefficient_plots,
    _write_shared_psf_coefficients,
    bart_wave_restoration_factor,
    build_gre_wave_command,
    gre_echo_ids,
    gre_cases,
    gre_wavelet_selection_provenance,
    prepare_normal_gre,
    prepare_retro_gre,
    prepare_retro_gre_r3x3,
    resolve_gre_wavelet_lambda,
    restore_bart_wave_image,
    validate_gre_echo_consistency,
    validate_gre_echo_sampling,
    validate_gre_sequence,
)
from wave_retro_lr.psf import (  # noqa: E402
    PSF_COEFFICIENT_FULL_RANGE_PLOT_NAME,
    PSF_COEFFICIENT_PLOT_NAME,
)
from wave_retro_lr.retrospective import resample_sensitivity_maps  # noqa: E402
from wave_retro_lr.sampling import pure_cartesian_image_lattice_mask  # noqa: E402
from wave_retro_lr.standard import prepared_artifact_records  # noqa: E402
from scripts.convert_gre_bart_to_nifti import _canonicalize_saved_nifti  # noqa: E402
from scripts.prepare_gre_normal import _parser as normal_parser  # noqa: E402
from scripts.prepare_gre_retro import _parser as retro_parser  # noqa: E402
from scripts.prepare_gre_retro_r3x3 import _parser as r3x3_parser  # noqa: E402


def _corrected_gre_coil_compression(
    logical_readout: int = 250, oversampling_factor: int = 4
) -> dict[str, object]:
    """Return corrected GRE coil-calibration manifest fields.

    Args:
        logical_readout: Nominal-FOV readout matrix size.
        oversampling_factor: Acquired readout oversampling factor.

    Returns:
        Coil-compression record with alias-free readout-crop provenance.
    """

    return {
        "readout_oversampling_removal": {
            **COIL_CALIBRATION_READOUT_OVERSAMPLING_REMOVAL,
            "oversampling_factor": oversampling_factor,
            "input_readout": logical_readout * oversampling_factor,
            "output_readout": logical_readout,
        }
    }


def _write_reusable_vcc1_normal_tree(
    root: Path, noise_prewhitening: dict[str, object] | None
) -> tuple[Path, Path, Path]:
    """Write a small source-bound ``vcc1`` normal GRE tree eligible for reuse.

    The tree satisfies the retrospective legacy-artifact reuse contract, so
    only its whitening record decides whether a request may reuse it.

    Args:
        root: Temporary user-selected output root.
        noise_prewhitening: Manifest ``noise_prewhitening`` record, or ``None``
            to model a historical manifest written before the field existed.

    Returns:
        TWIX path, sequence path, and the normal-input manifest path.
    """

    twix = root / "input.dat"
    sequence = root / "input.seq"
    twix.write_bytes(b"measured GRE")
    sequence.write_bytes(b"matching sequence")
    inputs = root / "vcc1" / "normal" / "bart_inputs"
    inputs.mkdir(parents=True)
    source_mask, source_sampling = pure_cartesian_image_lattice_mask(
        (12, 72), acceleration_lin_par=(3, 1), residue_lin_par=(2, 0)
    )
    np.save(inputs / "sampling_mask.npy", source_mask, allow_pickle=False)
    echoes = []
    for echo_number in (1, 2):
        echo_label = f"echo-{echo_number:02d}"
        for prefix in ("wave_kspace", "psf"):
            values = create_cfl(inputs / f"{prefix}_{echo_label}", (1000, 12, 72, 1, 1))
            values[:] = np.complex64(echo_number + 0.5j)
            values.flush()
            del values
        echoes.append(
            {
                "echo": echo_number,
                "eco_counter": echo_number - 1,
                "te_s": echo_number * 0.01,
                "wave_kspace": f"wave_kspace_{echo_label}",
                "psf": f"psf_{echo_label}",
                "shared_calibration_id": "shared-test-calibration",
            }
        )
    calibration = create_cfl(inputs / "kspace_calib", (250, 12, 72, 1))
    calibration[:] = 1
    calibration.flush()
    del calibration
    manifest: dict[str, object] = {
        "status": "measured_multi_echo_wave_gre_bart_inputs_ready",
        "standard_pca_variant": "vcc1",
        "source": {
            "twix": _file_identity(twix),
            "sequence": _file_identity(sequence, include_hash=True),
        },
        "geometry": {
            "case_id": "native_r3x1",
            "matrix_ro_lin_par": [250, 12, 72],
            "fov_mm_ro_lin_par": [220.0, 10.8, 180.0],
            "readout_oversampling_factor": 4,
        },
        "coil_compression": {
            **_corrected_gre_coil_compression(),
            "physical_coils": 4,
            "virtual_coils": 1,
            "retained_energy": 0.9,
            "basis": {
                "path": "coil_compression_basis.npy",
                "logical_sha256": "0" * 64,
                "file_sha256": "0" * 64,
            },
        },
        "sampling": {**source_sampling, "path": str(inputs / "sampling_mask.npy")},
        "psf_calibration": {
            "request": {"coefficient_processing": "sine-line"},
            "shared_calibration_id": "shared-test-calibration",
        },
        "echoes": echoes,
        "output_artifacts": prepared_artifact_records(
            inputs, ("kspace_calib",), ("sampling_mask.npy",)
        ),
    }
    if noise_prewhitening is not None:
        manifest["noise_prewhitening"] = noise_prewhitening
    manifest_path = inputs / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return twix, sequence, manifest_path


class GrePrewhiteningDefaultTests(unittest.TestCase):
    """Verify the prewhitening default, its opt-out, and tree isolation."""

    UNWHITENED_RECORDS = {
        "legacy": None,
        "disabled": {
            "version": 1,
            "status": "not_applied_disabled",
            "applied": False,
            "request": {"enabled": False, "default": False},
        },
    }
    WHITENED_RECORD = {
        "version": 1,
        "status": "applied",
        "applied": True,
        "request": {"enabled": True, "default": True},
    }

    def test_default_refuses_unwhitened_tree_without_writing(self) -> None:
        """Refuse legacy and disabled trees under the default, naming the opt-out."""

        self.assertTrue(GRE_NOISE_PREWHITENING_DEFAULT)
        for label, record in self.UNWHITENED_RECORDS.items():
            with self.subTest(record=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                twix, sequence, manifest_path = _write_reusable_vcc1_normal_tree(
                    root, record
                )
                before = {
                    path.relative_to(root): path.read_bytes()
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                }
                for prepare, options in (
                    (prepare_normal_gre, {"allow_legacy_artifact_reuse": True}),
                    (prepare_normal_gre, {"reuse": False}),
                    (prepare_retro_gre, {}),
                    (prepare_retro_gre_r3x3, {}),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        r"without noise prewhitening.*--no-noise-prewhitening.*new OUTPUT_ROOT",
                    ):
                        prepare(twix, root, sequence, virtual_coils=1, **options)
                after = {
                    path.relative_to(root): path.read_bytes()
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                }
                self.assertEqual(after, before)
                self.assertFalse((root / "vcc1" / "retro").exists())
                self.assertFalse(
                    (root / "vcc1" / "normal" / NORMAL_REUSE_ATTESTATION_NAME).exists()
                )

    def test_opt_out_reuses_unwhitened_tree_unchanged(self) -> None:
        """Reuse legacy and disabled trees byte-for-byte under the opt-out."""

        for label, record in self.UNWHITENED_RECORDS.items():
            with self.subTest(record=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                twix, sequence, manifest_path = _write_reusable_vcc1_normal_tree(
                    root, record
                )
                historical = manifest_path.read_bytes()
                manifest = prepare_normal_gre(
                    twix,
                    root,
                    sequence,
                    virtual_coils=1,
                    noise_prewhitening=False,
                    allow_legacy_artifact_reuse=True,
                )
                self.assertEqual(manifest, json.loads(historical))
                self.assertEqual(manifest_path.read_bytes(), historical)
                self.assertTrue(
                    (root / "vcc1" / "normal" / NORMAL_REUSE_ATTESTATION_NAME).is_file()
                )

    def test_prewhitened_tree_resumes_by_default_and_refuses_opt_out(self) -> None:
        """Keep a prewhitened tree closed to the unwhitened opt-out."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence, manifest_path = _write_reusable_vcc1_normal_tree(
                root, self.WHITENED_RECORD
            )
            historical = manifest_path.read_bytes()
            with self.assertRaisesRegex(
                ValueError, r"with noise prewhitening.*Omit --no-noise-prewhitening"
            ):
                prepare_normal_gre(
                    twix,
                    root,
                    sequence,
                    virtual_coils=1,
                    noise_prewhitening=False,
                    allow_legacy_artifact_reuse=True,
                )
            manifest = prepare_normal_gre(
                twix, root, sequence, virtual_coils=1, allow_legacy_artifact_reuse=True
            )
            self.assertEqual(manifest["noise_prewhitening"], self.WHITENED_RECORD)
            self.assertEqual(manifest_path.read_bytes(), historical)

    def test_malformed_whitening_record_is_never_reused(self) -> None:
        """Reject a whitening record without a boolean request flag."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence, _ = _write_reusable_vcc1_normal_tree(
                root, {"status": "applied", "applied": True}
            )
            for enabled in (True, False):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    prepare_normal_gre(
                        twix,
                        root,
                        sequence,
                        virtual_coils=1,
                        noise_prewhitening=enabled,
                        allow_legacy_artifact_reuse=True,
                    )

    def test_launchers_pass_default_and_opt_out_to_preparation(self) -> None:
        """Forward whitening by default and the legacy contract on request."""

        with tempfile.TemporaryDirectory() as folder:
            fake_bin = Path(folder) / "bin"
            fake_bin.mkdir()
            record = Path(folder) / "python_arguments.txt"
            # Stop each launcher at its first Python call and record the
            # preparation arguments; no BART command can be reached.
            (fake_bin / "python").write_text(
                '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$RECORD"\nexit 7\n',
                encoding="utf-8",
            )
            (fake_bin / "bart").write_text("#!/usr/bin/env bash\nexit 9\n", encoding="utf-8")
            for executable in fake_bin.iterdir():
                executable.chmod(0o755)
            environment = {
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "RECORD": str(record),
            }
            for name in (
                "sample_gre_normal_recon.sh",
                "sample_gre_retro_lr_recon.sh",
                "sample_gre_retro_r3x3_recon.sh",
            ):
                for extra, expected, rejected in (
                    ((), "--noise-prewhitening", "--no-noise-prewhitening"),
                    (("--no-noise-prewhitening",), "--no-noise-prewhitening", "--noise-prewhitening"),
                ):
                    with self.subTest(launcher=name, extra=extra):
                        record.unlink(missing_ok=True)
                        result = subprocess.run(
                            ["bash", str(SCRIPTS / name), "in.dat", "out", "in.seq", *extra],
                            capture_output=True,
                            text=True,
                            env=environment,
                            check=False,
                        )
                        self.assertEqual(result.returncode, 7, result.stderr)
                        arguments = record.read_text(encoding="utf-8").splitlines()
                        self.assertTrue(arguments[0].endswith(".py"))
                        self.assertIn(expected, arguments)
                        self.assertNotIn(rejected, arguments)


class GreGeometryAndEchoTests(unittest.TestCase):
    """Verify geometry, echo binding, calibration sharing, and PSFs."""

    def test_exact_geometry_crop_and_shared_lambda_defaults(self) -> None:
        """Require one shared Wavelet value per approved geometry."""

        cases = gre_cases()
        self.assertEqual(cases["native_r3x1"].matrix_ro_lin_par, (250, 250, 72))
        self.assertEqual(cases["native_r3x2"].matrix_ro_lin_par, (250, 250, 72))
        low = cases["lin_low_resolution_r3x2"]
        self.assertEqual(low.matrix_ro_lin_par, (250, 148, 72))
        self.assertEqual(low.crop_bounds_from_native[1], LOW_RESOLUTION_LIN_BOUNDS)
        self.assertEqual(tuple(cases), GRE_GEOMETRY_IDS)
        for case in cases.values():
            self.assertEqual(case.shared_wavelet_lambda, GRE_SHARED_WAVELET_LAMBDA)
            self.assertEqual(case.to_json()["shared_wavelet_lambda"], 0.015)
            self.assertNotIn("wavelet_lambda_by_echo", case.to_json())
        self.assertEqual(WAVELET_SELECTION_BASENAME, "wavelet_shared_echo_selection.json")
        self.assertEqual(
            WAVELET_SELECTION_SHA256,
            "0c43a9d31672e90ad851decfca66c253c362cbd67ca5ba97c4fd8ef1f5a61afd",
        )

        pediatric = gre_cases((250, 196, 72), (220.0, 172.0, 180.0))
        self.assertEqual(
            pediatric["native_r3x1"].matrix_ro_lin_par, (250, 196, 72)
        )
        pediatric_low = pediatric["lin_low_resolution_r3x2"]
        self.assertEqual(pediatric_low.matrix_ro_lin_par, (250, 116, 72))
        self.assertEqual(pediatric_low.crop_bounds_from_native[1], (40, 156))
        self.assertEqual(pediatric_low.residue_lin_par, (1, 0))
        self.assertAlmostEqual(pediatric_low.voxel_mm_ro_lin_par[1], 172.0 / 116)

    def test_shared_selection_rejects_invalid_echoes_values_method_and_provenance(self) -> None:
        """Hard-fail every superseded or incomplete selection representation."""

        self.assertEqual(
            resolve_gre_wavelet_lambda(
                "native_r3x1",
                echo_ids=("echo-01", "echo-02", "echo-03"),
                wavelet_lambda_by_echo={
                    "echo-01": 0.015,
                    "echo-02": 0.015,
                    "echo-03": 0.015,
                },
            ),
            0.015,
        )
        invalid_calls = (
            {"geometry_id": "unknown"},
            {"geometry_id": "native_r3x1", "echo_ids": ("echo-02",)},
            {
                "geometry_id": "native_r3x1",
                "echo_ids": ("echo-01", "echo-02"),
                "wavelet_lambda_by_echo": {"echo-01": 0.015},
            },
            {
                "geometry_id": "native_r3x1",
                "echo_ids": ("echo-01", "echo-02"),
                "wavelet_lambda_by_echo": (0.015, 0.020),
            },
            {"geometry_id": "native_r3x1", "method": "llr"},
            {
                "geometry_id": "native_r3x1",
                "selection_manifest_basename": "wavelet_selection.json",
            },
            {"geometry_id": "native_r3x1", "selection_manifest_sha256": "0" * 64},
        )
        for arguments in invalid_calls:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                resolve_gre_wavelet_lambda(**arguments)

        provenance = gre_wavelet_selection_provenance("native_r3x1", 3)
        self.assertEqual(provenance["echo_ids"], ["echo-01", "echo-02", "echo-03"])
        self.assertEqual(provenance["echo_count"], 3)
        self.assertEqual(provenance["lambda_constraint"], "shared_within_geometry")
        self.assertEqual(provenance["reconstruction_coupling"], "none; reconstruct each echo separately")
        self.assertFalse(provenance["llr_selection_recorded"])

    def test_arbitrary_echo_counts_use_identical_ordered_r3x1_lattices(self) -> None:
        """Accept single/multi-echo counters and reject a missing coordinate."""

        coordinates = [(line, par) for line in range(2, 250, 3) for par in range(72)]
        for echo_count in (1, 3):
            times = tuple(0.005 * index for index in range(1, echo_count + 1))
            lines = [value[0] for value in coordinates] * echo_count
            pars = [value[1] for value in coordinates] * echo_count
            echoes = [index for index in range(echo_count) for _ in coordinates]
            mask, metadata = validate_gre_echo_sampling(
                lines, pars, echoes, echo_times_s=times
            )
            self.assertEqual(mask.shape, (250, 72))
            self.assertEqual(int(mask.sum()), 83 * 72)
            self.assertEqual(
                [item["echo"] for item in metadata["echoes"]],
                list(range(1, echo_count + 1)),
            )
            self.assertEqual(
                [item["te_s"] for item in metadata["echoes"]], list(times)
            )
            with self.assertRaisesRegex(ValueError, f"Echo {echo_count}"):
                validate_gre_echo_sampling(
                    lines[:-1], pars[:-1], echoes[:-1], echo_times_s=times
                )

        pediatric_coordinates = [
            (line, par) for line in range(2, 196, 3) for par in range(72)
        ]
        pediatric_mask, pediatric_metadata = validate_gre_echo_sampling(
            [value[0] for value in pediatric_coordinates],
            [value[1] for value in pediatric_coordinates],
            [0] * len(pediatric_coordinates),
            echo_times_s=(0.02,),
            matrix_lin_par=(196, 72),
        )
        self.assertEqual(pediatric_mask.shape, (196, 72))
        self.assertEqual(int(pediatric_mask.sum()), 65 * 72)
        self.assertEqual(
            pediatric_metadata["echoes"][0]["acquired_coordinate_count"],
            65 * 72,
        )

    def test_native_r3x3_residue_mask_count_and_hash_follow_measured_gre(self) -> None:
        """Derive the reviewed R3x3 lattice from the measured R3x1 residue."""

        source = {
            "acceleration_lin_par": [3, 1],
            "residue_lin_par": [2, 0],
        }
        self.assertEqual(_native_r3x3_residue(source, 72), (2, 0))
        case = gre_cases()["native_r3x3"]
        mask, metadata = _case_mask(case)
        self.assertEqual(case.acceleration_lin_par, (3, 3))
        self.assertEqual(case.residue_lin_par, (2, 0))
        self.assertEqual(mask.shape, (250, 72))
        self.assertEqual(metadata["acquired_coordinate_count"], 1992)
        self.assertEqual(
            metadata["logical_sha256"],
            "e57069cd4f3cc9af4a78e70cb10f66b79ad1ceb35efac966c871df3822febefa",
        )
        with self.assertRaisesRegex(ValueError, "regular R3x1"):
            _native_r3x3_residue(
                {"acceleration_lin_par": [3, 2], "residue_lin_par": [2, 0]},
                72,
            )

    def test_legacy_normal_compatibility_is_source_bound_and_rejects_manual_fit(self) -> None:
        """Permit only source-matched retrospective reuse without manual overrides."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix = root / "input.dat"
            sequence = root / "input.seq"
            twix.write_bytes(b"twix")
            sequence.write_bytes(b"sequence")
            manifest = {
                "status": "measured_multi_echo_wave_gre_bart_inputs_ready",
                "source": {
                    "twix": _file_identity(twix),
                    "sequence": _file_identity(sequence, include_hash=True),
                },
                "geometry": {
                    "matrix_ro_lin_par": [250, 250, 72],
                    "readout_oversampling_factor": 4,
                },
                "sampling": {},
                "psf_calibration": {"request": {"coefficient_processing": "smooth"}},
                "echoes": [{"echo": 1}, {"echo": 2}],
            }
            automatic = _normalize_psf_settings("sine-line", None, None)
            self.assertFalse(
                _normal_manifest_matches_reusable_artifact(
                    manifest, twix, sequence, automatic
                )
            )
            manifest["coil_compression"] = _corrected_gre_coil_compression()
            self.assertTrue(
                _normal_manifest_matches_reusable_artifact(
                    manifest, twix, sequence, automatic
                )
            )
            self.assertTrue(
                _normal_manifest_matches_reusable_artifact(
                    manifest,
                    twix,
                    sequence,
                    automatic,
                    noise_prewhitening=False,
                )
            )
            # A manifest without a whitening record holds unwhitened inputs and
            # can never satisfy a prewhitening request.
            self.assertFalse(
                _normal_manifest_matches_reusable_artifact(
                    manifest,
                    twix,
                    sequence,
                    automatic,
                    noise_prewhitening=True,
                )
            )
            manual = _normalize_psf_settings("sine-line", 10, 900)
            self.assertFalse(
                _normal_manifest_matches_reusable_artifact(
                    manifest, twix, sequence, manual
                )
            )
            other = root / "other.dat"
            other.write_bytes(b"other")
            self.assertFalse(
                _normal_manifest_matches_reusable_artifact(
                    manifest, other, sequence, automatic
                )
            )

    def test_gre_calibration_requires_alias_free_readout_provenance(self) -> None:
        """Reject stride-derived manifests and forbid stride in preparation."""

        manifest = {
            "geometry": {
                "matrix_ro_lin_par": [250, 250, 72],
                "readout_oversampling_factor": 4,
            },
            "coil_compression": _corrected_gre_coil_compression(),
        }
        self.assertTrue(_uses_alias_free_coil_calibration(manifest))
        manifest["coil_compression"]["readout_oversampling_removal"][
            "method"
        ] = "direct-kspace-stride"
        self.assertFalse(_uses_alias_free_coil_calibration(manifest))

        source = (TOOL_ROOT / "wave_retro_lr" / "gre.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("native.remove_readout_oversampling_kspace(", source)
        self.assertNotIn("[::os_factor]", source)
        self.assertNotIn("x_step=os_factor", source)

    def test_sequence_and_twix_echo_count_and_te_must_match(self) -> None:
        """Reject count or TE disagreement before reconstruction preparation."""

        self.assertEqual(
            validate_gre_echo_consistency((0.01,), (0.01,)), (0.01,)
        )
        self.assertEqual(
            validate_gre_echo_consistency((0.01, 0.02, 0.03), (0.01, 0.02, 0.03)),
            (0.01, 0.02, 0.03),
        )
        with self.assertRaisesRegex(ValueError, "echo counts disagree"):
            validate_gre_echo_consistency((0.01,), (0.01, 0.02))
        with self.assertRaisesRegex(ValueError, "echo times disagree"):
            validate_gre_echo_consistency((0.01, 0.02), (0.01, 0.021))

    def test_stale_header_partition_count_is_not_used_as_geometry(self) -> None:
        """Accept lPartitions=1 when measured PAR exactly covers sequence Nz."""

        matrix, evidence = _resolve_gre_twix_logical_matrix(
            base_resolution=250,
            header_partition_count=1,
            mdh_partitions=np.repeat(np.arange(72), 83),
            expected_matrix_ro_lin_par=(250, 250, 72),
        )
        self.assertEqual(matrix, (250, 250, 72))
        self.assertEqual(evidence["raw_header_partition_count"], 1)
        self.assertFalse(evidence["raw_header_partition_count_used_as_geometry"])
        self.assertEqual(evidence["mdh_partition_count"], 72)
        self.assertTrue(evidence["mdh_partition_support_matches_sequence"])

        pediatric_matrix, _ = _resolve_gre_twix_logical_matrix(
            base_resolution=250,
            header_partition_count=72,
            mdh_partitions=np.repeat(np.arange(72), 65),
            expected_matrix_ro_lin_par=(250, 196, 72),
        )
        self.assertEqual(pediatric_matrix, (250, 196, 72))

        with self.assertRaisesRegex(ValueError, "MDH PAR support"):
            _resolve_gre_twix_logical_matrix(
                base_resolution=250,
                header_partition_count=72,
                mdh_partitions=np.arange(71),
                expected_matrix_ro_lin_par=(250, 250, 72),
            )

    def test_sequence_validation_allows_sequence_defined_lin_geometry(self) -> None:
        """Accept arbitrary echoes and sequence-defined LIN matrix/FOV."""

        sequence = SimpleNamespace(definitions={"FOV": [0.22, 0.22, 0.18], "TargetFOV": [9, 9, 9]})
        cfg = {
            "Nx": 250,
            "Ny": 250,
            "Nz": 72,
            "Nx_os": 1000,
            "Necho": 3,
            "orientation": "TRA",
            "Ry": 3,
            "Rz": 1,
            "Ny_meas": 83,
            "Nz_meas": 72,
            "FOVxyz_m": (0.22, 0.22, 0.18),
            "TE_s": np.asarray((0.005, 0.010, 0.015)),
        }
        native = Mock()
        native._load_sequence.return_value = sequence
        native._derive_gre_config.return_value = cfg
        native._split_adc_trajectory.return_value = (np.zeros((3, 2, 1000)), np.zeros((3, 3, 1000)))
        native._detect_image_wave_mode.return_value = "wave"
        _, received, image_lines, calibration_lines = validate_gre_sequence(native, Path("gre.seq"))
        self.assertIs(received, cfg)
        self.assertEqual(image_lines.shape[-1], 1000)
        self.assertEqual(calibration_lines.shape[-1], 1000)

        cfg.update(
            {
                "Ny": 196,
                "Ny_meas": 65,
                "FOVxyz_m": (0.22, 0.172, 0.18),
            }
        )
        sequence.definitions = {
            "FOV": [0.22, 0.172, 0.18],
            "TargetFOV": [9, 9, 9],
        }
        _, received, _, _ = validate_gre_sequence(native, Path("gre.seq"))
        self.assertEqual(received["Ny"], 196)

        sequence.definitions = {"TargetFOV": [0.22, 0.22, 0.18]}
        with self.assertRaisesRegex(ValueError, "authoritative FOV"):
            validate_gre_sequence(native, Path("gre.seq"))

    def test_shared_calibration_identity_and_echo_specific_psfs(self) -> None:
        """Reuse byte-identical a/b/c while retaining distinct echo trajectories."""

        length = 12
        coefficients = tuple(np.linspace(0, 0.1, length) for _ in range(3))
        identity = _shared_calibration_id(*coefficients)
        self.assertEqual(identity, _shared_calibration_id(*coefficients))
        trajectories = [
            (np.zeros(length), np.zeros(length)),
            (np.linspace(-1, 1, length), np.linspace(1, -1, length)),
            (np.linspace(-0.5, 0.5, length), np.linspace(0.25, -0.25, length)),
        ]
        psfs = _evaluate_echo_psfs(
            trajectories,
            coefficients,
            {"yflip": 1, "zflip": 1, "Necho": 3},
            gre_cases()["lin_low_resolution_r3x2"],
        )
        self.assertEqual(
            [value.shape for value in psfs], [(12, 148, 72)] * 3
        )
        self.assertFalse(np.array_equal(psfs[0], psfs[1]))
        self.assertFalse(np.array_equal(psfs[1], psfs[2]))
        self.assertLess(max(float(np.max(np.abs(np.abs(value) - 1))) for value in psfs), 2e-6)

        source = inspect.getsource(prepare_normal_gre)
        self.assertEqual(source.count("_fit_gre_projection_coefficients("), 1)
        self.assertIn('"coefficient_fit_count": 1', source)

    def test_shared_psf_archive_retains_raw_samples_for_scatter_plot(self) -> None:
        """Persist raw samples separately from reconstruction coefficients."""

        processed = tuple(np.linspace(index, index + 1, 8) for index in range(3))
        raw = tuple(value + 0.125 for value in processed)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shared_psf_coefficients.npz"
            _write_shared_psf_coefficients(path, processed, raw)
            loaded_processed, loaded_raw = _read_shared_psf_coefficients(path)
        self.assertIsNotNone(loaded_raw)
        for expected, observed in zip(processed, loaded_processed, strict=True):
            np.testing.assert_array_equal(observed, expected)
        for expected, observed in zip(raw, loaded_raw, strict=True):
            np.testing.assert_array_equal(observed, expected)

        source = (TOOL_ROOT / "wave_retro_lr" / "gre.py").read_text(encoding="utf-8")
        self.assertIn('"raw_coefficients": raw_coefficients', source)
        self.assertIn('"raw_coefficient_keys": ["a_raw", "b_raw", "c_raw"]', source)
        self.assertIn('"full_range_plot_relative_to_output_root"', source)


class GreCsmCommandAndOutputTests(unittest.TestCase):
    """Verify map resampling, BART commands, normalization, and orientation."""

    def test_gre_writes_fixed_and_full_range_psf_coefficient_plots(self) -> None:
        """Verify GRE mirrors the two accepted MPRAGE coefficient plots.

        Returns:
            None.
        """
        kx = np.arange(32, dtype=np.float64)
        coefficients = (np.sin(kx / 5.0), np.cos(kx / 6.0), 0.01 * kx)
        raw_coefficients = tuple(
            coefficient + 0.05 * np.sin(kx) for coefficient in coefficients
        )
        with tempfile.TemporaryDirectory() as folder:
            normal = Path(folder) / "normal"
            fixed_path, full_range_path = _write_gre_psf_coefficient_plots(
                normal,
                coefficients,
                raw_coefficients,
                {"coefficient_processing": "sine-line"},
                {"kx_range": [4, 28], "fit_range_selection": "automatic"},
            )

            self.assertEqual(
                fixed_path, (normal / PSF_COEFFICIENT_PLOT_NAME).resolve()
            )
            self.assertEqual(
                full_range_path,
                (normal / PSF_COEFFICIENT_FULL_RANGE_PLOT_NAME).resolve(),
            )
            for path in (fixed_path, full_range_path):
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertGreater(path.stat().st_size, 1000)

    def test_lr_csm_fourier_resampling_preserves_native_rss(self) -> None:
        """Resample PE only, preserving the normal map's gain rather than forcing unit RSS."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = create_cfl(root / "native", (4, 8, 6, 2, 1))
            source[:, :, :, 0, 0] = 1
            source[:, :, :, 1, 0] = 1j
            source.flush()
            del source
            resample_sensitivity_maps(root / "native", root / "low", target_lin_par=(4, 6))
            self.assertEqual(read_shape(root / "low")[:5], (4, 4, 6, 2, 1))
            maps = np.asarray(open_cfl(root / "low"))
            rss = np.sqrt(np.sum(np.abs(maps[..., 0]) ** 2, axis=3))
            self.assertTrue(np.allclose(rss[rss > 0], np.sqrt(2), atol=1e-6))

    def test_retro_wave_crop_preserves_readout_and_slices_only_pe(self) -> None:
        """Match MPRAGE's direct PE crop without interpolation or RO loss."""

        source = np.arange(5 * 6 * 4, dtype=np.float32).reshape(5, 6, 4).astype(
            np.complex64
        )
        mask = np.asarray(
            [[True, False], [False, True], [True, True], [False, False]],
            dtype=bool,
        )
        cropped = _crop_gre_wave_coil_in_pe(
            source,
            lin_bounds=(1, 5),
            par_bounds=(1, 3),
            target_mask=mask,
        )
        expected = np.array(source[:, 1:5, 1:3], copy=True)
        expected *= mask[None, :, :]
        self.assertEqual(cropped.shape, (5, 4, 2))
        np.testing.assert_array_equal(cropped, expected)
        np.testing.assert_array_equal(cropped[:, 0, 0], source[:, 1, 1])

    def test_partial_retro_preparation_resumes_only_known_artifacts(self) -> None:
        """Permit deterministic overwrite of the failed crop's owned files."""

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "sampling_mask.npy").touch()
            (directory / "wave_kspace_echo-01.hdr").touch()
            (directory / "wave_kspace_echo-01.cfl").touch()
            _validate_recoverable_retro_directory(directory, 1)
            (directory / "unowned.txt").touch()
            with self.assertRaisesRegex(FileExistsError, "unexpected entries"):
                _validate_recoverable_retro_directory(directory, 1)

    def test_new_default_does_not_reuse_or_relabel_legacy_root_inputs(self) -> None:
        """Keep historical root-level VCC=12 GRE inputs byte-identical."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix = root / "input.dat"
            sequence = root / "input.seq"
            twix.write_bytes(b"legacy measured GRE")
            sequence.write_bytes(b"matching sequence")
            inputs = root / "normal" / "bart_inputs"
            inputs.mkdir(parents=True)
            source_mask, source_sampling = pure_cartesian_image_lattice_mask(
                (12, 72),
                acceleration_lin_par=(3, 1),
                residue_lin_par=(2, 0),
            )
            np.save(inputs / "sampling_mask.npy", source_mask, allow_pickle=False)
            echoes = []
            for echo_number, scale in ((1, 1 + 2j), (2, 3 - 1j)):
                echo_label = f"echo-{echo_number:02d}"
                wave_name = f"wave_kspace_{echo_label}"
                psf_name = f"psf_{echo_label}"
                wave = create_cfl(inputs / wave_name, (1000, 12, 72, 1, 1))
                values = np.zeros((1000, 12, 72), dtype=np.complex64)
                values[:, source_mask] = scale
                wave[..., 0, 0] = values
                wave.flush()
                del wave
                psf = create_cfl(inputs / psf_name, (1000, 12, 72, 1, 1))
                psf[:] = np.complex64(1 + echo_number * 0.01j)
                psf.flush()
                del psf
                echoes.append(
                    {
                        "echo": echo_number,
                        "eco_counter": echo_number - 1,
                        "te_s": echo_number * 0.01,
                        "wave_kspace": wave_name,
                        "psf": psf_name,
                        "shared_calibration_id": "shared-test-calibration",
                    }
                )
            calibration = create_cfl(inputs / "kspace_calib", (250, 12, 72, 1))
            calibration[:] = 1
            calibration.flush()
            del calibration
            normal = {
                "status": "measured_multi_echo_wave_gre_bart_inputs_ready",
                "source": {
                    "twix": _file_identity(twix),
                    "sequence": _file_identity(sequence, include_hash=True),
                },
                "geometry": {
                    "case_id": "native_r3x1",
                    "matrix_ro_lin_par": [250, 12, 72],
                    "fov_mm_ro_lin_par": [220.0, 10.8, 180.0],
                    "readout_oversampling_factor": 4,
                },
                "coil_compression": _corrected_gre_coil_compression(),
                "sampling": {**source_sampling, "path": str(inputs / "sampling_mask.npy")},
                "psf_calibration": {
                    "request": {"coefficient_processing": "smooth"},
                    "shared_calibration_id": "shared-test-calibration",
                },
                "echoes": echoes,
            }
            normal_manifest_path = inputs / "manifest.json"
            normal_manifest_path.write_text(
                json.dumps(normal), encoding="utf-8"
            )
            historical_manifest_bytes = normal_manifest_path.read_bytes()

            with self.assertRaisesRegex(ValueError, "Unknown section code"):
                prepare_normal_gre(
                    twix, root, sequence, allow_legacy_artifact_reuse=True
                )
            self.assertEqual(normal_manifest_path.read_bytes(), historical_manifest_bytes)
            self.assertFalse(
                (root / "normal" / "NORMAL_INPUT_REUSE_ATTESTATION.json").exists()
            )
            self.assertTrue((root / "vcc24").is_dir())

    def test_fista_and_wavelet_command_construction(self) -> None:
        """Build explicit 100-iteration FISTA-r0 and selected Wavelet commands."""

        control = build_gre_wave_command(
            maps="maps", psf="psf1", kspace="data1", output="out1", regularization=0
        )
        selected = build_gre_wave_command(
            maps="maps", psf="psf2", kspace="data2", output="out2", regularization=0.02, gpu=True
        )
        self.assertEqual(control[:7], ["bart", "wave", "-w", "-f", "-r", "0", "-i"])
        self.assertEqual(selected[:8], ["bart", "wave", "-g", "-w", "-f", "-r", "0.02", "-i"])
        self.assertIn("1e-6", control)

    def test_all_echo_counts_use_shared_lambda_and_echo_specific_records(self) -> None:
        """Use r=0.015 for every echo while retaining distinct records."""

        records = []
        echo_ids = gre_echo_ids(3)
        echo_times = (0.010, 0.020, 0.030)
        for geometry_id, case in gre_cases().items():
            for echo_id, te_s in zip(echo_ids, echo_times, strict=True):
                record = {
                    "geometry_id": geometry_id,
                    "echo_id": echo_id,
                    "te_s": te_s,
                    "psf": f"{geometry_id}/psf_{echo_id}",
                    "kspace": f"{geometry_id}/wave_kspace_{echo_id}",
                    "output": f"{geometry_id}/selected_wavelet/{echo_id}/image_wave",
                    "nifti": f"{geometry_id}/selected_wavelet/{echo_id}_magnitude.nii.gz",
                }
                record["command"] = build_gre_wave_command(
                    maps=f"{geometry_id}/coil_sens",
                    psf=record["psf"],
                    kspace=record["kspace"],
                    output=record["output"],
                    regularization=case.shared_wavelet_lambda,
                )
                records.append(record)

        self.assertEqual(len(records), 12)
        self.assertTrue(all(record["command"][5] == "0.015" for record in records))
        for geometry_id in GRE_GEOMETRY_IDS:
            echoes = [record for record in records if record["geometry_id"] == geometry_id]
            for key in ("echo_id", "te_s", "psf", "kspace", "output", "nifti"):
                self.assertEqual(len({record[key] for record in echoes}), 3, key)

    def test_validated_bart_restoration_amplitude_and_phase(self) -> None:
        """Restore norm, extended-grid FFT amplitude, and LIN-dependent phase."""

        factor = bart_wave_restoration_factor((250, 250, 72), 2.5, (1000, 250, 72))
        self.assertAlmostEqual(abs(factor), 2.5 * math.sqrt(1000 * 250 * 72))
        self.assertEqual(factor / abs(factor), 1j * ((-1) ** 125))
        image = np.ones((2, 4, 2), dtype=np.complex64)
        restored = restore_bart_wave_image(image, kspace_norm=2.0, encoding_shape=(8, 4, 2))
        self.assertTrue(np.allclose(restored, 16j))

    def test_orientation_is_gre_specific_and_mprage_remains_unchanged(self) -> None:
        """Require GRE RAS flips without changing sagittal MPRAGE policy."""

        self.assertEqual(GRE_LOGICAL_AXIS_ROLES, ("readout", "phase", "slice"))
        self.assertEqual(GRE_BART_ARRAY_AXIS_FLIPS, (False, True, False))
        mprage = (SCRIPTS / "convert_mprage_bart_to_nifti.py").read_text(encoding="utf-8")
        self.assertIn("MPRAGE_BART_ARRAY_AXIS_FLIPS = (False, False, True)", mprage)

    def test_nifti_canonicalization_uses_only_axis_reorientation(self) -> None:
        """Resolve a noncanonical affine to RAS without changing voxel values."""

        import json
        import nibabel as nib

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nifti = root / "image.nii.gz"
            sidecar = root / "image.json"
            values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            affine = np.asarray([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 3], [0, 0, 0, 1]], dtype=float)
            nib.save(nib.Nifti1Image(values, affine), nifti)
            sidecar.write_text(json.dumps({"EchoNumber": 1}), encoding="utf-8")
            record = _canonicalize_saved_nifti(nifti, sidecar)
            saved = nib.load(str(nifti))
            self.assertEqual(nib.aff2axcodes(saved.affine), ("R", "A", "S"))
            self.assertEqual(record["interpolation"], False)
            self.assertEqual(np.asarray(saved.dataobj).size, values.size)

    def test_psf_settings_accept_explicit_smooth_and_sine_line_bounds(self) -> None:
        """Validate the retained smooth mode and manual sine-line bounds."""

        self.assertEqual(_normalize_psf_settings("smooth", None, None)["coefficient_processing"], "smooth")
        self.assertEqual(_normalize_psf_settings("sine-line", 100, 900)["requested_fit_kx_range"], [100, 900])
        with self.assertRaisesRegex(ValueError, "both"):
            _normalize_psf_settings("sine-line", 100, None)


class GreSampleInterfaceTests(unittest.TestCase):
    """Verify readable samples and the no-BART Python boundary."""

    def test_samples_parse_and_publish_shared_selected_lambda(self) -> None:
        """Keep one shared GRE default and visible echo-specific BART commands."""

        normal = SCRIPTS / "sample_gre_normal_recon.sh"
        retro = SCRIPTS / "sample_gre_retro_lr_recon.sh"
        r3x3 = SCRIPTS / "sample_gre_retro_r3x3_recon.sh"
        for script in (normal, retro, r3x3):
            subprocess.run(["bash", "-n", str(script)], check=True)
            help_result = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
            self.assertEqual(help_result.returncode, 0)
            self.assertIn("TWIX.dat OUTPUT_ROOT SEQUENCE.seq", help_result.stdout)
            source = script.read_text(encoding="utf-8")
            self.assertIn("bart ecalib -m 1", source)
            self.assertIn("bart wave -g -w -f -r", source)
            self.assertIn("bart wave -w -f -r", source)
            self.assertIn("wave_command.txt", source)
            self.assertIn('PSF_COEFFICIENT_PROCESSING="sine-line"', source)
            self.assertIn("bart ecalib -m 1", source)
            self.assertIn('VIRTUAL_COILS=24', source)
            self.assertIn('STANDARD_ROOT="$OUTPUT_ROOT/vcc$VIRTUAL_COILS"', source)
        normal_source = normal.read_text(encoding="utf-8")
        retro_source = retro.read_text(encoding="utf-8")
        r3x3_source = r3x3.read_text(encoding="utf-8")
        self.assertIn(
            'GRE_SHARED_WAVELET_LAMBDA_SELECTED_VCC24="0.015"',
            normal_source,
        )
        self.assertIn(
            'GRE_SHARED_WAVELET_LAMBDA_TRANSFERRED_VCC12="0.015"',
            normal_source,
        )
        self.assertIn('elif [[ "$VIRTUAL_COILS" == 24 ]]', normal_source)
        self.assertIn(
            "run_branch wavelet_selected_vcc24 wavelet "
            '"$GRE_SHARED_WAVELET_LAMBDA_SELECTED_VCC24"',
            normal_source,
        )
        # Prewhitened VCC24 normal output has its own reviewed branch; other
        # prewhitened counts keep the unvalidated label.
        self.assertIn(
            'GRE_SHARED_WAVELET_LAMBDA_SELECTED_PREWHITENED_VCC24="0.015"',
            normal_source,
        )
        self.assertIn(
            '[[ "$PREWHITENING_APPLIED" == true && "$VIRTUAL_COILS" == 24 ]]',
            normal_source,
        )
        self.assertIn(
            "run_branch wavelet_selected_prewhitened_vcc24 wavelet "
            '"$GRE_SHARED_WAVELET_LAMBDA_SELECTED_PREWHITENED_VCC24"',
            normal_source,
        )
        self.assertIn("run_branch wavelet_prewhitening_unvalidated", normal_source)
        for source in (normal_source, retro_source, r3x3_source):
            self.assertIn("NOISE_PREWHITENING=true", source)
            self.assertIn("PREP_ARGS+=(--no-noise-prewhitening)", source)
        for source in (retro_source, r3x3_source):
            self.assertIn(
                'GRE_SHARED_WAVELET_LAMBDA_TRANSFERRED_VCC12="0.015"',
                source,
            )
            self.assertIn("wavelet_transferred_vcc12", source)
            self.assertNotIn("wavelet_selected_vcc24", source)
        for source in (normal_source, retro_source, r3x3_source):
            self.assertNotIn("ECHO1_LAMBDA", source)
            self.assertNotIn("ECHO2_LAMBDA", source)
            self.assertIn("ECHO_COUNT", source)
            self.assertIn("echo_number<=ECHO_COUNT", source)
            self.assertIn("psf_$echo_label", source)
            self.assertIn("wave_kspace_$echo_label", source)
            self.assertIn("conversion_args+=(--image", source)
        self.assertIn("--wavelet-lambda", normal_source)
        self.assertIn("GRE_WAVELET_LAMBDA_EXPLICIT=true", normal_source)
        self.assertIn("run_branch wavelet_candidate wavelet", normal_source)
        self.assertNotIn("-l -v", normal_source + retro_source)
        self.assertEqual(retro_source.count("sample_gre_retro_r3x3_recon.sh"), 1)
        self.assertIn("manage_standard_reconstruction.py", r3x3_source)
        self.assertNotIn("native_r3x2", r3x3_source)
        self.assertIn(
            'local branch_root="$CASE_ROOT/bart_output/$branch"', r3x3_source
        )
        self.assertIn(
            'local run_manifest="$branch_root/reconstruction_manifest.json"',
            r3x3_source,
        )
        self.assertNotIn(
            'nifti_root="$CASE_ROOT/nifti/$branch" run_manifest=', r3x3_source
        )

    def test_gre_preparation_defaults_to_automatic_sine_line(self) -> None:
        """Keep the sample, preparation CLI, and Python API defaults aligned."""

        arguments = ["input.dat", "output", "input.seq"]
        for parser in (normal_parser, retro_parser, r3x3_parser):
            parsed = parser().parse_args(arguments)
            self.assertEqual(parsed.psf_coefficient_processing, "sine-line")
            self.assertIsNone(parsed.psf_fit_kx_min)
            self.assertIsNone(parsed.psf_fit_kx_max)
        for function in (prepare_normal_gre, prepare_retro_gre, prepare_retro_gre_r3x3):
            parameter = inspect.signature(function).parameters[
                "psf_coefficient_processing"
            ]
            self.assertEqual(parameter.default, "sine-line")

    def test_python_preparation_and_conversion_never_launch_bart(self) -> None:
        """Keep BART execution exclusively in the user-facing Bash samples."""

        paths = [
            TOOL_ROOT / "wave_retro_lr" / "gre.py",
            SCRIPTS / "prepare_gre_normal.py",
            SCRIPTS / "prepare_gre_retro.py",
            SCRIPTS / "prepare_gre_retro_r3x3.py",
            SCRIPTS / "prepare_gre_retro_maps.py",
            SCRIPTS / "convert_gre_bart_to_nifti.py",
        ]
        for path in paths:
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("subprocess", source, path.name)
            self.assertNotIn("Popen", source, path.name)

    def test_converter_records_quantitative_complex_and_no_masking(self) -> None:
        """Keep display NIfTI normalization separate from complex source data."""

        source = (SCRIPTS / "convert_gre_bart_to_nifti.py").read_text(encoding="utf-8")
        self.assertIn('action="append"', source)
        self.assertNotIn("--image-echo1", source)
        self.assertNotIn("--image-echo2", source)
        self.assertIn('quantitative / f"echo-{echo_index + 1:02d}_complex.npy"', source)
        self.assertIn('"MagnitudeNIfTIIsDisplayNormalized": True', source)
        self.assertIn('"PresentationMaskApplied": False', source)
        self.assertIn('"GRESharedWaveletSelection": dict(selection)', source)
        self.assertIn('"GRESelectedWaveletLambda": selected_lambda', source)
        self.assertNotIn("brain_mask", source.lower())


if __name__ == "__main__":
    unittest.main()
