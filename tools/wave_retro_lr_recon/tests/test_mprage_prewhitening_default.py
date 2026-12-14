"""Contracts for the standard MPRAGE noise-prewhitening default."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from twix_fakes import FakeImageStream, FakeRefscanStream

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = TOOL_ROOT / "scripts"
sys.path.insert(0, str(TOOL_ROOT))

# Import the fixture module, not its TestCase classes, so discovery runs them once.
import test_standard_redesign as standard_fixtures  # noqa: E402
from scripts import (  # noqa: E402
    prepare_mprage_normal,
    prepare_mprage_retro,
    prepare_mprage_retro_r3x3,
)
from scripts.mprage_custom_pipeline import parser as custom_parser  # noqa: E402
from scripts.mprage_metal_pipeline import parser as metal_parser  # noqa: E402
from wave_retro_lr import mprage  # noqa: E402
from wave_retro_lr.bart_io import create_cfl  # noqa: E402
from wave_retro_lr.nifti_collection import (  # noqa: E402
    MASK_BRANCH_PREFERENCE,
    build_mprage_nifti_collection,
)
from wave_retro_lr.reconstruction_state import (  # noqa: E402
    record_completed_reconstruction,
)
from wave_retro_lr.sampling import SamplingPattern  # noqa: E402
from wave_retro_lr.standard import (  # noqa: E402
    prepared_artifact_records,
    write_pca_basis,
)

UNWHITENED_RECORDS: dict[str, dict[str, Any] | None] = {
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
REQUEST = {"virtual_coils": 2, "psf_fit_z_min": 1, "psf_fit_z_max": 3}
R3X1_PATTERN = SamplingPattern(
    name="R3x1",
    acceleration_lin_par=(3, 1),
    lin_residue=1,
    matrix_lin_par=(16, 16),
    acquired_lin=(1, 4, 7, 10, 13),
    acquired_par=tuple(range(16)),
    measurement_index=0,
)


def _write_sources(folder: Path) -> tuple[Path, Path]:
    """Write placeholder TWIX and sequence files used only as identities.

    Args:
        folder: Existing directory that receives both files.

    Returns:
        TWIX path and sequence path.
    """

    twix = folder / "input.dat"
    sequence = folder / "input.seq"
    twix.write_bytes(b"synthetic TWIX identity only")
    sequence.write_bytes(b"synthetic sequence identity only")
    return twix, sequence


def _write_reusable_vcc2_normal_tree(
    output: Path,
    twix: Path,
    sequence: Path,
    noise_prewhitening: dict[str, Any] | None,
) -> Path:
    """Write a small source-bound ``vcc2`` normal MPRAGE tree eligible for reuse.

    The tree passes every materialized-input reuse check of
    ``prepare_normal_mprage`` for the request in ``REQUEST``, so only its
    whitening record decides whether a request may reuse it.

    Args:
        output: User-selected output root that receives ``vcc2``.
        twix: Source TWIX recorded in the manifest.
        sequence: Source sequence recorded in the manifest.
        noise_prewhitening: Manifest ``noise_prewhitening`` record, or
            ``None`` to model a manifest written before the field existed.

    Returns:
        Path of the normal-input manifest.
    """

    inputs = output / "vcc2" / "normal" / "bart_inputs"
    inputs.mkdir(parents=True)
    names = ("wave_kspace", "kspace_calib", "psf", "wave_trajectory", "psf_coefficients")
    shapes = ((8, 16, 16, 2, 1), (4, 16, 16, 2), (8, 16, 16, 1, 1), (8, 2), (8, 3))
    for name, shape in zip(names, shapes):
        array = create_cfl(inputs / name, shape)
        array[...] = 1 if name in {"kspace_calib", "psf"} else 0
        if name == "wave_kspace":
            array[:, R3X1_PATTERN.acquired_lin, :, :, :] = 1
        array.flush()
        del array
    basis = write_pca_basis(
        inputs / "coil_compression_basis.npy", np.eye(2, dtype=np.complex64)
    )
    manifest: dict[str, Any] = {
        "status": "measured_wave_mprage_bart_inputs_ready",
        "standard_pca_variant": "vcc2",
        "source": {
            "twix": mprage._file_identity(twix),
            "sequence": mprage._file_identity(sequence, include_hash=True),
        },
        "geometry": {
            "logical_matrix_ro_lin_par": [4, 16, 16],
            "physical_fov_mm_xyz": [16, 16, 4],
            "readout_oversampling_factor": 2,
        },
        "sampling": R3X1_PATTERN.to_json(),
        "coil_compression": {
            "physical_coils": 2,
            "virtual_coils": 2,
            "retained_energy": 1.0,
            "basis": basis,
            "readout_oversampling_removal": {
                **mprage.COIL_CALIBRATION_READOUT_OVERSAMPLING_REMOVAL,
                "oversampling_factor": 2,
                "input_readout": 8,
                "output_readout": 4,
            },
        },
        "psf_calibration": {
            **mprage._normalize_psf_coefficient_settings("sine-line", None, None),
            **mprage._normalize_psf_spatial_settings(None, None, 1, 3),
            "fit_kx_range": [1, 7],
            "processing_implementation": {
                "files_sha256": {
                    path: "0" * 64 for path in mprage.LEGACY_PSF_IMPLEMENTATION_PATHS
                }
            },
        },
        "output_artifacts": prepared_artifact_records(
            inputs, names, ("coil_compression_basis.npy",)
        ),
    }
    if noise_prewhitening is not None:
        manifest["noise_prewhitening"] = noise_prewhitening
    manifest_path = inputs / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _tree_state(root: Path) -> dict[str, bytes | None]:
    """Record every path below a root, with file bytes, for write detection.

    Args:
        root: Directory to inspect.

    Returns:
        Relative path mapped to file bytes, or ``None`` for a directory.
    """

    return {
        str(path.relative_to(root)): (path.read_bytes() if path.is_file() else None)
        for path in sorted(root.rglob("*"))
    }


def _normalized_tree(output: Path) -> dict[str, Any]:
    """Return an output tree with root paths and timestamps neutralized.

    Args:
        output: Output root to describe.

    Returns:
        Relative path mapped to raw bytes for binary files, or to the parsed
        JSON payload with the output-root prefix and the hash of the tree's
        own normal manifest (whose artifact records name the root) replaced,
        and every ``*_at_utc`` timestamp and ``*mtime_ns`` file time removed.
    """

    def strip_times(value: Any) -> Any:
        """Remove clock-dependent fields recursively from a JSON value.

        Args:
            value: Parsed JSON value.

        Returns:
            The value without keys ending in ``_at_utc`` or ``mtime_ns``.
        """

        if isinstance(value, dict):
            return {
                key: strip_times(item)
                for key, item in value.items()
                if not key.endswith(("_at_utc", "mtime_ns"))
            }
        if isinstance(value, list):
            return [strip_times(item) for item in value]
        return value

    normal_manifest = output / "vcc2" / "normal" / "bart_inputs" / "manifest.json"
    normal_hash = hashlib.sha256(normal_manifest.read_bytes()).hexdigest()
    state: dict[str, Any] = {}
    for path in sorted(output.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(output))
        if path.suffix == ".json":
            text = path.read_text(encoding="utf-8").replace(str(output), "<OUTPUT>")
            text = text.replace(normal_hash, "<NORMAL_MANIFEST_SHA256>")
            state[relative] = strip_times(json.loads(text))
        else:
            state[relative] = path.read_bytes()
    return state


class _BlockedRawAccess(unittest.TestCase):
    """Fail if a preparation call reads raw data or recalibrates the PSF."""

    def setUp(self) -> None:
        """Patch raw-data, implementation-hash, and PSF entry points to fail.

        Returns:
            None.
        """

        for target in (
            "wave_retro_lr.mprage.load_wave_mprage_helpers",
            "wave_retro_lr.mprage._calibrated_psf_inputs",
            "wave_retro_lr.mprage.inspect_twix_sampling",
        ):
            blocker = patch(target, side_effect=AssertionError(f"unexpected call: {target}"))
            blocker.start()
            self.addCleanup(blocker.stop)


class MprageStandardContractTests(_BlockedRawAccess):
    """Verify the standard default, its opt-out, and tree isolation."""

    def test_default_refuses_unwhitened_tree_before_any_read_or_write(self) -> None:
        """Refuse legacy and disabled trees under the default, naming the opt-out."""

        self.assertIs(mprage.MPRAGE_NOISE_PREWHITENING_DEFAULT, True)
        for label, record in UNWHITENED_RECORDS.items():
            with self.subTest(record=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                twix, sequence = _write_sources(root)
                output = root / "output"
                _write_reusable_vcc2_normal_tree(output, twix, sequence, record)
                before = _tree_state(root)
                with patch(
                    "wave_retro_lr.mprage._psf_processing_implementation_identity",
                    side_effect=AssertionError("implementation files were read"),
                ):
                    for prepare, options in (
                        (mprage.prepare_normal_mprage, {"allow_legacy_artifact_reuse": True}),
                        (mprage.prepare_normal_mprage, {"reuse": False}),
                        (mprage.prepare_retro_mprage, {}),
                        (mprage.prepare_retro_mprage_r3x3, {}),
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            r"Existing MPRAGE inputs .* without noise prewhitening"
                            r".*--no-noise-prewhitening.*new OUTPUT_ROOT",
                        ):
                            prepare(
                                twix,
                                output,
                                sequence,
                                noise_prewhitening=True,
                                standard_prewhitening_contract=True,
                                **REQUEST,
                                **options,
                            )
                    # The CLI default reaches the same refusal.
                    with self.assertRaisesRegex(ValueError, "--no-noise-prewhitening"):
                        prepare_mprage_normal.main(
                            [str(twix), str(output), str(sequence), "--virtual-coils", "2",
                             "--psf-fit-z-min", "1", "--psf-fit-z-max", "3"]
                        )
                self.assertEqual(_tree_state(root), before)
                self.assertFalse((output / "vcc2" / "retro").exists())

    def test_opt_out_resumes_unwhitened_tree_exactly_as_the_legacy_contract(self) -> None:
        """Resume normal, retro, and R3x3 identically to the pre-change contract."""

        for label, record in UNWHITENED_RECORDS.items():
            with self.subTest(record=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                twix, sequence = _write_sources(root)
                states = []
                for name, standard in (("legacy", False), ("standard", True)):
                    output = root / name
                    manifest_path = _write_reusable_vcc2_normal_tree(
                        output, twix, sequence, record
                    )
                    historical = manifest_path.read_bytes()
                    options = {
                        **REQUEST,
                        "noise_prewhitening": False,
                        "standard_prewhitening_contract": standard,
                    }
                    manifest = mprage.prepare_normal_mprage(
                        twix, output, sequence, **options
                    )
                    self.assertEqual(manifest, json.loads(historical))
                    mprage.prepare_retro_mprage(twix, output, sequence, **options)
                    mprage.prepare_retro_mprage_r3x3(twix, output, sequence, **options)
                    self.assertEqual(manifest_path.read_bytes(), historical)
                    states.append(_normalized_tree(output))
                self.assertEqual(states[0], states[1])
                self.assertIn("vcc2/retro/native_r3x3/bart_inputs/manifest.json", states[1])

    def test_prewhitened_tree_resumes_by_default_and_refuses_opt_out(self) -> None:
        """Keep a prewhitened tree closed to the unwhitened opt-out."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence = _write_sources(root)
            output = root / "output"
            manifest_path = _write_reusable_vcc2_normal_tree(
                output, twix, sequence, WHITENED_RECORD
            )
            historical = manifest_path.read_bytes()
            before = _tree_state(root)
            for prepare in (
                mprage.prepare_normal_mprage,
                mprage.prepare_retro_mprage,
                mprage.prepare_retro_mprage_r3x3,
            ):
                with self.assertRaisesRegex(
                    ValueError, r"with noise prewhitening.*Omit --no-noise-prewhitening"
                ):
                    prepare(
                        twix,
                        output,
                        sequence,
                        noise_prewhitening=False,
                        standard_prewhitening_contract=True,
                        **REQUEST,
                    )
            self.assertEqual(_tree_state(root), before)
            manifest = mprage.prepare_normal_mprage(
                twix,
                output,
                sequence,
                noise_prewhitening=True,
                standard_prewhitening_contract=True,
                **REQUEST,
            )
            self.assertEqual(manifest["noise_prewhitening"], WHITENED_RECORD)
            self.assertEqual(manifest_path.read_bytes(), historical)
            retro = mprage.prepare_retro_mprage_r3x3(
                twix,
                output,
                sequence,
                noise_prewhitening=True,
                standard_prewhitening_contract=True,
                **REQUEST,
            )
            self.assertEqual(retro["noise_prewhitening"], WHITENED_RECORD)

    def test_malformed_whitening_record_is_never_reused(self) -> None:
        """Reject a whitening record without a boolean request flag."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence = _write_sources(root)
            output = root / "output"
            _write_reusable_vcc2_normal_tree(
                output, twix, sequence, {"status": "applied", "applied": True}
            )
            for enabled in (True, False):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    mprage.prepare_normal_mprage(
                        twix,
                        output,
                        sequence,
                        noise_prewhitening=enabled,
                        standard_prewhitening_contract=True,
                        **REQUEST,
                    )

    def test_library_default_keeps_the_legacy_contract(self) -> None:
        """Leave metal and custom-CSM callers of the Python API unchanged."""

        for function in (
            mprage.prepare_normal_mprage,
            mprage.prepare_retro_mprage,
            mprage.prepare_retro_mprage_r3x3,
        ):
            parameters = inspect.signature(function).parameters
            self.assertIs(parameters["noise_prewhitening"].default, False)
            self.assertIs(parameters["standard_prewhitening_contract"].default, False)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence = _write_sources(root)
            legacy_output = root / "legacy"
            manifest_path = _write_reusable_vcc2_normal_tree(
                legacy_output, twix, sequence, None
            )
            historical = manifest_path.read_bytes()
            # Historical leniency: a manifest without a whitening record is
            # reusable even under an explicit whitening request.
            manifest = mprage.prepare_normal_mprage(
                twix, legacy_output, sequence, noise_prewhitening=True, **REQUEST
            )
            self.assertEqual(manifest, json.loads(historical))
            disabled_output = root / "disabled"
            _write_reusable_vcc2_normal_tree(
                disabled_output, twix, sequence, UNWHITENED_RECORDS["disabled"]
            )
            with self.assertRaisesRegex(ValueError, "different sources"):
                mprage.prepare_normal_mprage(
                    twix, disabled_output, sequence, noise_prewhitening=True, **REQUEST
                )


class MprageFreshPreparationTests(unittest.TestCase):
    """Verify that the opt-out changes only the recorded default."""

    def test_opt_out_fresh_preparation_matches_legacy_bytes(self) -> None:
        """Prepare twice from mocked data; only ``request.default`` may differ."""

        import torch

        class Helpers:
            """Provide the small upstream helper surface used by preparation."""

            @staticmethod
            def _resolve_mprage_wave_mode(*args: Any, **kwargs: Any) -> str:
                """Accept the mocked sequence as a Wave acquisition.

                Args:
                    *args: Ignored positional upstream arguments.
                    **kwargs: Ignored keyword upstream arguments.

                Returns:
                    The literal ``"wave"`` mode.
                """

                return "wave"

            @staticmethod
            def estimate_cc_matrix_coillast(*args: Any, ncc: int, **kwargs: Any):
                """Return a truncated identity coil-compression basis and spectra.

                Args:
                    *args: Ignored positional upstream arguments.
                    ncc: Requested virtual-coil count.
                    **kwargs: Ignored keyword upstream arguments.

                Returns:
                    Four-by-``ncc`` identity basis, singular values, and
                    retained-energy arrays.
                """

                return (
                    np.eye(4, ncc, dtype=np.complex64),
                    np.ones(4, dtype=np.float64),
                    np.ones(4, dtype=np.float64),
                )

            @staticmethod
            def remove_readout_oversampling_kspace(kspace, factor, axis=0):
                """Remove twofold readout oversampling by centered image cropping.

                Args:
                    kspace: Oversampled k-space tensor with readout first.
                    factor: Expected readout oversampling factor (2).
                    axis: Expected readout axis (0).

                Returns:
                    Logical-readout k-space tensor.
                """

                if factor != 2 or axis != 0:
                    raise ValueError("unexpected readout crop request")
                image = torch.fft.fftshift(
                    torch.fft.ifft(torch.fft.ifftshift(kspace, dim=(0,)), dim=0, norm="ortho"),
                    dim=(0,),
                )[2:6]
                return torch.fft.fftshift(
                    torch.fft.fft(torch.fft.ifftshift(image, dim=(0,)), dim=0, norm="ortho"),
                    dim=(0,),
                )

            @staticmethod
            def apply_cc_coillast_torch(kspace, basis, x_chunk=8):
                """Apply the supplied coil-compression matrix.

                Args:
                    kspace: Complex k-space tensor with coils last.
                    basis: Coil-compression matrix.
                    x_chunk: Ignored upstream chunk size.

                Returns:
                    Coil-compressed tensor.
                """

                return kspace @ torch.as_tensor(basis)

        rng = np.random.default_rng(20261214)
        image = np.zeros((8, 16, 16, 4), dtype=np.complex64)
        image[:, R3X1_PATTERN.acquired_lin] = (
            rng.standard_normal((8, 5, 16, 4)) + 1j * rng.standard_normal((8, 5, 16, 4))
        ).astype(np.complex64)
        reference = (
            rng.standard_normal((8, 4, 4, 5, 4)) + 1j * rng.standard_normal((8, 4, 4, 5, 4))
        ).astype(np.complex64)
        definitions = {
            "ReadoutOversamplingFactor": 2,
            "Calibration_Ncalib1": 4,
            "Calibration_Nacs": 4,
        }
        upstream_geometry = {
            "Nro": 4,
            "Nlin": 16,
            "Npar": 16,
            "FOVxyz": (0.016, 0.016, 0.004),
        }
        zero_vectors = tuple(np.zeros(8, dtype=np.float64) for _ in range(5))
        diagnostics = {
            "coefficient_processing": "sine-line",
            "fit_range_selection": "automatic",
            "kx_range": None,
            "kx_range_convention": "half-open [min, max)",
        }

        def sampling(*args: Any, **kwargs: Any):
            """Return the R3x1 pattern with fresh fake image/refscan streams.

            Args:
                *args: Ignored TWIX inspection arguments.
                **kwargs: Ignored TWIX inspection options.

            Returns:
                Sampling pattern and selected-measurement stream mapping.
            """

            return R3X1_PATTERN, {
                "image": FakeImageStream(image.copy()),
                "refscan": FakeRefscanStream(reference.copy()),
            }

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix, sequence = _write_sources(root)
            manifests = {}
            states = {}
            with (
                patch("wave_retro_lr.mprage.load_wave_mprage_helpers", return_value=Helpers()),
                patch(
                    "wave_retro_lr.mprage._read_sequence",
                    return_value=(definitions, upstream_geometry),
                ),
                patch("wave_retro_lr.mprage.inspect_twix_sampling", side_effect=sampling),
                patch(
                    "wave_retro_lr.mprage._calibrated_psf_inputs",
                    return_value=(
                        *zero_vectors,
                        zero_vectors[2:],
                        zero_vectors[2:],
                        np.zeros(8, dtype=np.int64),
                        diagnostics,
                        {},
                    ),
                ),
            ):
                for name, standard in (("legacy", False), ("standard", True)):
                    output = root / name
                    manifests[name] = mprage.prepare_normal_mprage(
                        twix,
                        output,
                        sequence,
                        virtual_coils=2,
                        noise_prewhitening=False,
                        standard_prewhitening_contract=standard,
                    )
                    states[name] = _normalized_tree(output)
            legacy_record = manifests["legacy"]["noise_prewhitening"]
            standard_record = manifests["standard"]["noise_prewhitening"]
            self.assertEqual(legacy_record["status"], "not_applied_disabled")
            self.assertFalse(legacy_record["request"]["default"])
            self.assertTrue(standard_record["request"]["default"])
            self.assertEqual(
                {**standard_record, "request": {**standard_record["request"], "default": False}},
                legacy_record,
            )
            manifest_key = "vcc2/normal/bart_inputs/manifest.json"
            for state in states.values():
                state[manifest_key]["noise_prewhitening"]["request"].pop("default")
            # Every array, basis, plot, and manifest field other than the
            # recorded default is identical between the two contracts.
            self.assertEqual(states["legacy"].keys(), states["standard"].keys())
            self.assertEqual(states["legacy"], states["standard"])


class MprageCommandLineDefaultTests(unittest.TestCase):
    """Verify CLI and launcher defaults for standard and default-off modes."""

    ARGUMENTS = ["input.dat", "output", "input.seq"]

    def test_standard_parsers_whiten_by_default_and_accept_the_opt_out(self) -> None:
        """Default the three standard preparation CLIs to whitening."""

        for module in (prepare_mprage_normal, prepare_mprage_retro, prepare_mprage_retro_r3x3):
            parser = module._parser()
            self.assertIs(parser.parse_args(self.ARGUMENTS).noise_prewhitening, True)
            for flag in ("-no-noise-prewhitening", "--no-noise-prewhitening"):
                self.assertIs(
                    parser.parse_args([*self.ARGUMENTS, flag]).noise_prewhitening, False
                )

    def test_metal_parser_whitens_and_custom_parser_keeps_the_legacy_default(self) -> None:
        """Whiten metal dispatch by default; keep custom-CSM dispatch default-off."""

        metal = metal_parser().parse_args([*self.ARGUMENTS, "--mode", "normal"])
        self.assertIs(metal.noise_prewhitening, True)
        for flag in ("-no-noise-prewhitening", "--no-noise-prewhitening"):
            disabled = metal_parser().parse_args(
                [*self.ARGUMENTS, "--mode", "normal", flag]
            )
            self.assertIs(disabled.noise_prewhitening, False)
        custom = custom_parser().parse_args(
            [*self.ARGUMENTS, "--mode", "normal", "--custom-csm", "custom.json"]
        )
        self.assertIs(custom.noise_prewhitening, False)

    def test_preparation_clis_request_the_standard_contract(self) -> None:
        """Forward the parsed request together with the standard contract."""

        for module, function in (
            (prepare_mprage_normal, "prepare_normal_mprage"),
            (prepare_mprage_retro, "prepare_retro_mprage"),
            (prepare_mprage_retro_r3x3, "prepare_retro_mprage_r3x3"),
        ):
            for extra, expected in (((), True), (("--no-noise-prewhitening",), False)):
                with self.subTest(module=module.__name__, extra=extra), patch.object(
                    module, function
                ) as prepare:
                    self.assertEqual(module.main([*self.ARGUMENTS, *extra]), 0)
                    kwargs = prepare.call_args.kwargs
                    self.assertIs(kwargs["noise_prewhitening"], expected)
                    self.assertIs(kwargs["standard_prewhitening_contract"], True)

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
            environment = {"PATH": f"{fake_bin}:/usr/bin:/bin", "RECORD": str(record)}
            for name, script in (
                ("sample_mprage_normal_recon.sh", "prepare_mprage_normal.py"),
                ("sample_mprage_retro_lr_recon.sh", "prepare_mprage_retro.py"),
                ("sample_mprage_retro_r3x3_recon.sh", "prepare_mprage_retro_r3x3.py"),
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
                        self.assertTrue(arguments[0].endswith(script), arguments[0])
                        self.assertIn(expected, arguments)
                        self.assertNotIn(rejected, arguments)

    def test_normal_launcher_selects_branch_and_lambda_from_the_tree(self) -> None:
        """Run the normal launcher with stub tools and check the Wavelet branch."""

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            fake_bin = base / "bin"
            fake_bin.mkdir()
            python_log = base / "python.log"
            bart_log = base / "bart.log"
            # The stub Python delegates only the launcher's inline manifest
            # reader to the real interpreter; preparation, state records, and
            # conversion are logged no-ops, and BART calls are only logged.
            (fake_bin / "python").write_text(
                "#!/usr/bin/env bash\n"
                f'if [[ "$1" == -c ]]; then exec "{sys.executable}" "$@"; fi\n'
                'if [[ "$1" == */manage_standard_reconstruction.py && "$2" == status ]]; then echo run; exit 0; fi\n'
                'printf \'%s\\n\' "$*" >> "$PYTHON_LOG"\n',
                encoding="utf-8",
            )
            (fake_bin / "bart").write_text(
                '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "$BART_LOG"\n',
                encoding="utf-8",
            )
            for executable in fake_bin.iterdir():
                executable.chmod(0o755)
            environment = {
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "PYTHON_LOG": str(python_log),
                "BART_LOG": str(bart_log),
            }
            for applied, count, branch, value, suffix in (
                (True, 24, "wavelet_selected_prewhitened_vcc24", "4e-2",
                 "BARTWaveMPRAGENormalWaveletSelectedPrewhitenedVCC24"),
                (True, 12, "wavelet_prewhitening_unvalidated", "3.5e-2",
                 "BARTWaveMPRAGENormalWaveletPrewhiteningUnvalidated"),
                (False, 24, "wavelet_selected_vcc24", "3e-2",
                 "BARTWaveMPRAGENormalWaveletSelectedVCC24"),
                (False, 12, "wavelet_transferred_vcc12", "3.5e-2",
                 "BARTWaveMPRAGENormalWaveletTransferredFromVCC12"),
            ):
                with self.subTest(applied=applied, count=count):
                    output = base / f"output_{applied}_{count}"
                    inputs = output / f"vcc{count}" / "normal" / "bart_inputs"
                    inputs.mkdir(parents=True)
                    (inputs / "manifest.json").write_text(
                        json.dumps({"noise_prewhitening": {"applied": applied}}),
                        encoding="utf-8",
                    )
                    (inputs / "sampling_class.txt").write_text("R3x1\n", encoding="utf-8")
                    for log in (python_log, bart_log):
                        log.unlink(missing_ok=True)
                    extra = () if applied else ("--no-noise-prewhitening",)
                    result = subprocess.run(
                        ["bash", str(SCRIPTS / "sample_mprage_normal_recon.sh"),
                         "in.dat", str(output), "in.seq", "--virtual-coils", str(count), *extra],
                        capture_output=True,
                        text=True,
                        env=environment,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    wave_calls = [
                        line.split()
                        for line in bart_log.read_text(encoding="utf-8").splitlines()
                        if line.startswith("wave ")
                    ]
                    self.assertEqual(len(wave_calls), 1)
                    call = wave_calls[0]
                    self.assertEqual(call[call.index("-r") + 1], value)
                    self.assertIn(f"/normal/bart_output/{branch}/image_wave", call[-1])
                    self.assertIn(f"--suffix {suffix}", python_log.read_text(encoding="utf-8"))


class MprageCollectionContractTests(unittest.TestCase):
    """Verify the collection records each variant's whitening contract."""

    def test_prewhitened_variant_records_contract_and_prefers_selected_branch(self) -> None:
        """Collect the prewhitened selected branch and its whitening summary."""

        self.assertLess(
            MASK_BRANCH_PREFERENCE.index("wavelet_selected_prewhitened_vcc24"),
            MASK_BRANCH_PREFERENCE.index("wavelet_prewhitening_unvalidated"),
        )
        writer = standard_fixtures.StandardPcaStateAndCollectionTests._write_variant_branch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for count, record in ((12, None), (24, WHITENED_RECORD)):
                for branch, value in (
                    ("fista_r0", 0.0),
                    (
                        "wavelet_selected_prewhitened_vcc24"
                        if count == 24
                        else "wavelet_transferred_vcc12",
                        0.04 if count == 24 else 0.035,
                    ),
                ):
                    request = writer(self, root, count, case="normal", branch=branch)
                    request["regularization"] = value
                    normal_manifest = Path(request["normal_manifest"])
                    payload = json.loads(normal_manifest.read_text(encoding="utf-8"))
                    if record is not None:
                        payload["noise_prewhitening"] = record
                    # Keep the fixture's byte format so earlier run manifests
                    # remain bound to the same normal-manifest hash.
                    normal_manifest.write_text(
                        json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    record_completed_reconstruction(request.pop("run_manifest"), **request)

            manifest = build_mprage_nifti_collection(root, include_head_mask=True)
            variants = {item["collection_id"]: item for item in manifest["variants"]}
            self.assertEqual(
                variants["vcc24"]["source_contract"]["noise_prewhitening"],
                {"status": "applied", "applied": True, "request_enabled": True},
            )
            self.assertEqual(
                variants["vcc12"]["source_contract"]["noise_prewhitening"],
                {
                    "status": "legacy_unwhitened_source",
                    "applied": False,
                    "request_enabled": False,
                },
            )
            self.assertEqual(
                variants["vcc24"]["head_mask"]["source_branch"],
                "wavelet_selected_prewhitened_vcc24",
            )
            selected = next(
                item
                for item in manifest["cases"]
                if item["collection_id"] == "vcc24"
                and item["branch"] == "wavelet_selected_prewhitened_vcc24"
            )
            self.assertEqual(selected["reconstruction_manifest"]["lambda"], 0.04)


if __name__ == "__main__":
    unittest.main()
