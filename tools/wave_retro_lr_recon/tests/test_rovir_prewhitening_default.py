"""Contracts for the canonical MPRAGE ROVir noise-prewhitening default."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = TOOL_ROOT / "scripts"
sys.path.insert(0, str(TOOL_ROOT))

from scripts.mprage_rovir_workflow import _parser as workflow_parser  # noqa: E402
from wave_retro_lr import rovir_workflow  # noqa: E402
from wave_retro_lr.bart_io import create_cfl, sha256_file  # noqa: E402
from wave_retro_lr.rovir_workflow import (  # noqa: E402
    NORMAL_ROVIR_WAVELET_LAMBDA_PREWHITENED,
    NORMAL_ROVIR_WAVELET_LAMBDA_UNWHITENED,
    ROVIR_NOISE_PREWHITENING_DEFAULT,
    finalize_normal_rovir_wavelet,
    normal_rovir_wavelet_context,
    normal_rovir_wavelet_lambda,
)

LAUNCHER = SCRIPTS / "sample_mprage_rovir_recon.sh"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON fixture file, creating its parent directory.

    Args:
        path: Destination file.
        payload: JSON-serializable mapping.

    Returns:
        None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _wavelet_fixture(root: Path, lambda_text: str) -> dict[str, Path]:
    """Create the completed Wavelet branch artifacts that finalize inspects.

    Args:
        root: Temporary reconstruction root.
        lambda_text: BART ``-r`` token written to the command record.

    Returns:
        Paths of the ROVir root, inputs, CSM, branch, and canonical contract.
    """

    rovir_root = root / "normal" / "rovir"
    inputs = rovir_root / "bart_inputs"
    coil_sens = rovir_root / "bart_output" / "coil_sens"
    branch = rovir_root / "bart_output" / "optimal_wavelet"
    image = branch / "image_wave"
    for base in (coil_sens, inputs / "psf", inputs / "wave_kspace", image):
        base.parent.mkdir(parents=True, exist_ok=True)
        array = create_cfl(base, (2, 2, 2, 1, 1))
        array[...] = 1
        array.flush()
        del array
    contract = rovir_root / "manifest.json"
    contract.write_text('{"status":"mprage_normal_rovir_complete"}\n', encoding="utf-8")
    command = (
        f"bart wave -g -w -f -r {lambda_text} -i 100 -t 1e-6 "
        f"{coil_sens} {inputs / 'psf'} {inputs / 'wave_kspace'} {image}"
    )
    (branch / "wave_command.txt").write_text(command + "\n", encoding="utf-8")
    nifti = rovir_root / "nifti" / "optimal_wavelet" / "sub-normal"
    nifti.mkdir(parents=True)
    for part in ("mag", "phase"):
        image_path = nifti / f"sub-normal_part-{part}_ROVirOptimalWavelet.nii.gz"
        image_path.write_bytes(part.encode("utf-8"))
        image_path.with_name(image_path.name[:-7] + ".json").write_text(
            "{}\n", encoding="utf-8"
        )
    return {
        "rovir_root": rovir_root,
        "inputs": inputs,
        "coil_sens": coil_sens,
        "branch": branch,
        "contract": contract,
    }


class RovirPrewhiteningDefaultTests(unittest.TestCase):
    """Validate the ROVir default, the lambda policy, and its provenance."""

    def test_lambda_follows_recorded_source_whitening(self) -> None:
        """Select 4e-2 only for an applied record and 3.5e-2 otherwise.

        Returns:
            None.
        """

        self.assertEqual(NORMAL_ROVIR_WAVELET_LAMBDA_PREWHITENED, "4e-2")
        self.assertEqual(NORMAL_ROVIR_WAVELET_LAMBDA_UNWHITENED, "3.5e-2")
        self.assertEqual(normal_rovir_wavelet_lambda({}), ("3.5e-2", False))
        self.assertEqual(
            normal_rovir_wavelet_lambda({"noise_prewhitening": {"applied": True}}),
            ("4e-2", True),
        )
        # A request without a usable noise scan is not whitened.
        self.assertEqual(
            normal_rovir_wavelet_lambda(
                {"noise_prewhitening": {"applied": False, "request": {"enabled": True}}}
            ),
            ("3.5e-2", False),
        )
        for malformed in ({"noise_prewhitening": None}, {"noise_prewhitening": {}}):
            with self.assertRaises(ValueError):
                normal_rovir_wavelet_lambda(malformed)

    def test_launcher_and_workflow_cli_default_to_prewhitening(self) -> None:
        """Whiten by default and keep the explicit legacy opt-out.

        Returns:
            None.
        """

        self.assertIs(ROVIR_NOISE_PREWHITENING_DEFAULT, True)
        arguments = ["prepare-invocation", "input.dat", "output", "input.seq"]
        self.assertTrue(workflow_parser().parse_args(arguments).noise_prewhitening)
        for flag in ("-no-noise-prewhitening", "--no-noise-prewhitening"):
            parsed = workflow_parser().parse_args([*arguments, flag])
            self.assertFalse(parsed.noise_prewhitening)
        source = LAUNCHER.read_text(encoding="utf-8")
        # The first assignment is the default; later ones parse explicit flags.
        first_assignment = source.index("NOISE_PREWHITENING=")
        self.assertTrue(source.startswith("NOISE_PREWHITENING=true", first_assignment))
        completed = subprocess.run(
            ["bash", str(LAUNCHER), "--help"], check=False, capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("TWIX noise-scan prewhitening (default)", completed.stdout)
        self.assertNotIn("experimental", completed.stdout)

    def test_wavelet_context_reads_lambda_from_bound_source(self) -> None:
        """Derive the context lambda from the hash-pinned source manifest.

        Returns:
            None.
        """

        for record, expected_text, expected_applied in (
            ({"applied": True, "status": "applied"}, "4e-2", True),
            (None, "3.5e-2", False),
        ):
            with self.subTest(expected_text=expected_text), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                source_manifest = root / "vcc24" / "normal" / "bart_inputs" / "manifest.json"
                source_payload: dict[str, Any] = {"source": {"twix": {}, "sequence": {}}}
                if record is not None:
                    source_payload["noise_prewhitening"] = record
                _write_json(source_manifest, source_payload)
                rovir_root = root / "normal" / "rovir"
                _write_json(
                    rovir_root / "manifest.json",
                    {
                        "status": "mprage_normal_rovir_complete",
                        "retro_consumable": True,
                        "normal_source_manifest": {"sha256": sha256_file(source_manifest)},
                        "source": {"twix": {}, "sequence": {}},
                        "coil_processing": {"virtual_coils": 24},
                    },
                )
                _write_json(
                    rovir_root / "bart_inputs" / "manifest.json",
                    {"source": {"twix": {}, "sequence": {}}},
                )
                context = {
                    "output_root": str(root),
                    "rovir_root": str(rovir_root),
                    "sampling_class": "R3x1",
                    "normal_manifest": str(source_manifest),
                    "normal_manifest_sha256": sha256_file(source_manifest),
                }
                # Artifact records are covered elsewhere; only the lambda wiring is tested.
                with patch.object(
                    rovir_workflow, "normal_rovir_context", return_value=context
                ), patch.object(rovir_workflow, "_validate_source_identity"), patch.object(
                    rovir_workflow, "_validate_file_record"
                ), patch.object(rovir_workflow, "_validate_cfl_record"):
                    result = normal_rovir_wavelet_context(root)
                self.assertEqual(result["wavelet_lambda_text"], expected_text)
                self.assertEqual(result["wavelet_lambda"], float(expected_text))
                self.assertIs(result["noise_prewhitening_applied"], expected_applied)

    def test_prewhitened_finalize_records_basis_and_refuses_legacy_lambda(self) -> None:
        """Accept only the 4e-2 command on a prewhitened source and record why.

        Returns:
            None.
        """

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            paths = _wavelet_fixture(root, "4e-2")
            context = {
                "rovir_root": str(paths["rovir_root"]),
                "bart_inputs": str(paths["inputs"]),
                "coil_sens": str(paths["coil_sens"]),
                "normal_rovir_contract": str(paths["contract"]),
                "wavelet_lambda": 0.04,
                "wavelet_lambda_text": "4e-2",
                "noise_prewhitening_applied": True,
            }
            with patch.object(
                rovir_workflow, "normal_rovir_wavelet_context", return_value=context
            ):
                first = finalize_normal_rovir_wavelet(root)
                second = finalize_normal_rovir_wavelet(root)
            self.assertEqual(first, second)
            selected = first["selected_regularization"]
            self.assertEqual(selected["lambda"], 0.04)
            self.assertIs(selected["noise_prewhitening_applied"], True)
            self.assertIn("prewhitened", selected["lambda_basis"])
            self.assertFalse(selected["optimized_for_rovir"])

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "reconstruction"
            paths = _wavelet_fixture(root, "3.5e-2")
            context = {
                "rovir_root": str(paths["rovir_root"]),
                "bart_inputs": str(paths["inputs"]),
                "coil_sens": str(paths["coil_sens"]),
                "normal_rovir_contract": str(paths["contract"]),
                "wavelet_lambda": 0.04,
                "wavelet_lambda_text": "4e-2",
                "noise_prewhitening_applied": True,
            }
            with patch.object(
                rovir_workflow, "normal_rovir_wavelet_context", return_value=context
            ):
                with self.assertRaises(ValueError):
                    finalize_normal_rovir_wavelet(root)
            self.assertFalse((paths["branch"] / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
