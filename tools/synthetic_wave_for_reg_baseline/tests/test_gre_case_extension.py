"""Contracts for case extensions of a finished noise-controlled GRE sweep.

A case extension (for example ``r3x2_cases``: native R3x2 and LIN-low-resolution
R3x2) consumes a finished format-version-4 run read-only. These tests cover the
configuration contract, the operation scope, the refusal rules on the base
run, the no-overwrite guarantee of the preparation, and the expected
reference-noise energy on cropped grids.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TOOL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = TOOL_ROOT / "scripts"
TEST_ROOT = Path(__file__).resolve().parent
for entry in (SCRIPT_ROOT, TEST_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import gre_synthetic_wave_sweep as sweep  # noqa: E402
from gre_synthetic_wave import case_definitions, validate_config_document  # noqa: E402
from independent_noise_reference import readout_shaped_noise  # noqa: E402
from test_gre_noise_controlled_sweep import noise_controlled_config  # noqa: E402
from wave_retro_lr.bart_io import create_cfl  # noqa: E402

EXTENSION_NAME = "r3x2_cases"
EXTENSION_CASES = ["native_r3x2", "lin_low_resolution_r3x2"]


def _sha256(path: Path) -> str:
    """Return the SHA-256 of one file.

    Args:
        path: Existing file.

    Returns:
        Hex digest.
    """

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, document: dict) -> dict:
    """Write a JSON document and return its path/SHA-256 binding.

    Args:
        path: Destination; parent directories are created.
        document: JSON-serializable document.

    Returns:
        ``{"path", "sha256"}`` of the written file.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": _sha256(path)}


def _payload(path: Path, content: bytes) -> dict:
    """Write a small payload file and return its path/SHA-256 binding.

    Args:
        path: Destination; parent directories are created.
        content: File bytes.

    Returns:
        ``{"path", "sha256"}`` of the written file.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {"path": str(path), "sha256": _sha256(path)}


def _cfl(base: Path, values: np.ndarray) -> dict:
    """Write a small BART CFL pair and return its base/payload binding.

    Args:
        base: CFL basename; parent directories are created.
        values: Complex array to store.

    Returns:
        ``{"base", "payload_sha256", "shape"}`` of the written pair.
    """

    base.parent.mkdir(parents=True, exist_ok=True)
    target = create_cfl(base, values.shape)
    target[...] = values
    target.flush()
    del target
    return {"base": str(base), "payload_sha256": _sha256(base.with_suffix(".cfl")), "shape": list(values.shape)}


def _inventory(root: Path) -> dict[str, str]:
    """Hash every file below a directory.

    Args:
        root: Directory to scan.

    Returns:
        Mapping from relative path to SHA-256.
    """

    return {str(path.relative_to(root)): _sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


class FakeBaseRun:
    """A tiny finished format-version-4 run with every manifest a case extension reads.

    Payloads are a few bytes; the manifests have the schema and hash bindings
    of a real run, so the extension's manifest and payload checks run unchanged.
    """

    def __init__(self, directory: Path) -> None:
        """Write the base run, its configuration, and an extension configuration.

        Args:
            directory: Empty temporary directory.
        """

        self.directory = directory
        parent = directory / "parent"
        parent.mkdir()
        self.base_config = noise_controlled_config(parent)
        self.base_config_path = directory / "base.local.json"
        self.base_config_path.write_text(json.dumps(self.base_config, indent=2) + "\n", encoding="utf-8")
        self.base_sha = _sha256(self.base_config_path)
        self.root = parent / self.base_config["run_name"]
        self.stage_paths: dict[str, Path] = {}
        self._write_stages()
        self.extension_config_path = directory / "extension.local.json"
        self.write_extension_config()

    def stage_path(self, operation: str) -> Path:
        """Return the manifest path of one base stage.

        Args:
            operation: Stage name.

        Returns:
            Manifest path below the run root.
        """

        if operation == "metadata":
            return self.root / "metadata" / "manifest.json"
        return self.root / "preparation" / operation / "manifest.json"

    def _write_stages(self) -> None:
        """Write payloads, stage manifests, the run manifest, and the cases manifest."""

        payloads = self.root / "preparation" / "payloads"
        common = {"status": "complete", "config_sha256": self.base_sha, "format_version": 1}
        echoes = sweep.ECHO_IDS
        profile = payloads / "noise_profile.npy"
        profile.parent.mkdir(parents=True, exist_ok=True)
        np.save(profile, np.ones(4), allow_pickle=False)
        source = {
            **common,
            "operation": "source",
            "noise_protocol": {
                "protocol": {"prewhitening": True, "independent_reference": {"alpha": 0.6, "seed": 20261212}},
                "noise_profile": {"path": str(profile), "sha256": _sha256(profile)},
                "test_noise_profile_factor": 0.36,
                "reference_noise_profile_factor": 1 + 1 / 0.36,
            },
            "echoes": [
                {
                    "echo_id": echo_id,
                    **_payload(payloads / f"source_a_{echo_id}.npy", f"a{index}".encode()),
                    "shape": [250, 250, 72, 24],
                    "independent_reference": _payload(payloads / f"source_b_{echo_id}.npy", f"b{index}".encode()),
                    "noise_seed": [20261212, index],
                }
                for index, echo_id in enumerate(echoes)
            ],
        }
        trajectories = {}
        for echo_id in echoes:
            path = payloads / f"trajectory_{echo_id}.npz"
            np.savez(path, delta_ky_index=np.zeros(3), delta_kz_index=np.zeros(3))
            trajectories[echo_id] = {"path": str(path), "sha256": _sha256(path)}
        self.native_psf = np.arange(8, dtype=np.complex64).reshape(2, 2, 2, 1, 1)
        operator = {
            **common,
            "operation": "theoretical_operator",
            "sequence_config": {"yflip": 1, "zflip": 1},
            "echoes": [
                {
                    "echo_id": echo_id,
                    "trajectory": trajectories[echo_id],
                    "cases": {"native_r3x1": _cfl(payloads / f"psf_native_{echo_id}", self.native_psf)},
                }
                for echo_id in echoes
            ],
        }
        csm = {
            **common,
            "operation": "csm",
            "native": _cfl(payloads / "maps_native", np.ones((2, 2, 1, 1, 1), np.complex64)),
            "lin_low_resolution": _cfl(payloads / "maps_lr", np.ones((2, 1, 1, 1, 1), np.complex64)),
        }
        references = {
            **common,
            "operation": "references",
            "orientation_policy": {},
            "cases": {
                "native_r3x1": {
                    "nifti_geometry": {},
                    "echoes": {
                        echo_id: {"complex": _payload(payloads / f"reference_{echo_id}.npy", echo_id.encode())}
                        for echo_id in echoes
                    },
                }
            },
        }
        brain = {
            **common,
            "operation": "brain_mask",
            "approved": True,
            "approved_mask": _payload(payloads / "brain_mask.nii.gz", b"mask"),
            "approval": {"decision": "approve"},
        }
        documents = {
            "metadata": {**common, "operation": "metadata"},
            "source": source,
            "theoretical_operator": operator,
            "operator_validation": {**common, "operation": "operator_validation"},
            "csm": csm,
            "references": references,
            "brain_mask": brain,
        }
        provenance = {}
        for operation, document in documents.items():
            self.stage_paths[operation] = self.stage_path(operation)
            provenance[sweep.BASE_STAGE_PROVENANCE_KEYS[operation]] = _write_json(self.stage_paths[operation], document)
        provenance["run_manifest"] = _write_json(self.root / "run_manifest.json", {"status": "initialized"})
        provenance["implementation"] = {
            "scientific_contract": {"path": str(SCRIPT_ROOT / "gre_synthetic_wave.py"), "sha256": "1" * 64},
            "workflow": {"path": str(SCRIPT_ROOT / "gre_synthetic_wave_sweep.py"), "sha256": "2" * 64},
        }
        native_cases = {}
        for echo_id in echoes:
            echo_dir = self.root / "preparation" / "cases" / "native_r3x1" / echo_id
            mask = echo_dir / "sampling_mask.npy"
            echo_dir.mkdir(parents=True)
            np.save(mask, np.ones((250, 72), dtype=bool), allow_pickle=False)
            native_cases[echo_id] = _write_json(
                echo_dir / "manifest.json",
                {
                    "status": "complete",
                    "sampling_mask": {"path": str(mask)},
                    "bart_inputs": {"wave_kspace": _cfl(echo_dir / "wave_kspace", np.ones((2, 1), np.complex64))},
                },
            )
        self.cases_path = self.root / "preparation" / "cases" / "manifest.json"
        _write_json(
            self.cases_path,
            {**common, "operation": "cases", "provenance": provenance, "cases": {"native_r3x1": native_cases}},
        )

    def write_extension_config(self, **overrides: object) -> None:
        """Write the extension configuration, optionally with changed top-level fields.

        Args:
            **overrides: Top-level fields replacing those of the base configuration.
        """

        document = copy.deepcopy(self.base_config)
        document.update(overrides)
        document["case_extension"] = {
            "name": EXTENSION_NAME,
            "case_ids": list(EXTENSION_CASES),
            "base_config": {"path": str(self.base_config_path), "sha256": self.base_sha},
            "additional_wavelet_lambdas": [],
        }
        self.extension_config_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    def load(self) -> tuple[dict, dict]:
        """Load the extension configuration as the command line does.

        Returns:
            Parsed configuration and resolved validation metadata.
        """

        return sweep.load_config(self.extension_config_path)

    def rewrite_stage(self, operation: str, update: dict, *, rebind: bool) -> None:
        """Change one stage manifest, optionally re-binding its hash in the cases manifest.

        Args:
            operation: Stage name.
            update: Top-level fields to set.
            rebind: Record the new hash in the cases provenance, so that only
                the content check (not the hash check) can refuse it.
        """

        path = self.stage_paths[operation]
        document = json.loads(path.read_text(encoding="utf-8"))
        document.update(update)
        binding = _write_json(path, document)
        if rebind:
            cases = json.loads(self.cases_path.read_text(encoding="utf-8"))
            cases["provenance"][sweep.BASE_STAGE_PROVENANCE_KEYS[operation]] = binding
            _write_json(self.cases_path, cases)


class CaseExtensionConfigTests(unittest.TestCase):
    """Validation of the ``case_extension`` block and the operation scope."""

    def setUp(self) -> None:
        """Create a temporary output parent and a valid base configuration."""

        self.temporary = tempfile.TemporaryDirectory()
        self.config = noise_controlled_config(Path(self.temporary.name))
        self.block = {
            "name": EXTENSION_NAME,
            "case_ids": list(EXTENSION_CASES),
            "base_config": {"path": "/base/config.local.json", "sha256": "a" * 64},
            "additional_wavelet_lambdas": [],
        }

    def tearDown(self) -> None:
        """Remove the temporary output parent."""

        self.temporary.cleanup()

    def test_extension_keeps_the_grid_and_adds_fista_r0(self) -> None:
        """The extension sweep has the run's lambdas plus the FISTA-r0 control."""

        validated = validate_config_document({**self.config, "case_extension": self.block})
        extension = validated["case_extension"]
        self.assertEqual(extension["sweep_name"], "coarse_r3x2_cases")
        self.assertEqual(extension["wavelet_lambdas"], sorted(self.config["sweep"]["wavelet_lambdas"]))
        self.assertEqual(len(extension["candidate_settings"]), len(self.config["sweep"]["wavelet_lambdas"]) + 1)
        self.assertEqual(extension["candidate_settings"], validated["candidate_settings"])
        self.assertIsNone(validate_config_document(self.config)["case_extension"])

    def test_additional_lambdas_extend_the_grid_additively(self) -> None:
        """Edge extensions add new values only and never repeat the grid."""

        block = {**self.block, "additional_wavelet_lambdas": [0.0035]}
        extension = validate_config_document({**self.config, "case_extension": block})["case_extension"]
        self.assertEqual(extension["wavelet_lambdas"][0], 0.0035)
        with self.assertRaises(ValueError):
            validate_config_document(
                {**self.config, "case_extension": {**self.block, "additional_wavelet_lambdas": [0.015]}}
            )

    def test_rejects_malformed_blocks(self) -> None:
        """Unknown names, other cases, relative base paths, and bad hashes are refused."""

        for change in (
            {"name": "other"},
            {"case_ids": ["native_r3x2"]},
            {"base_config": {"path": "relative.json", "sha256": "a" * 64}},
            {"base_config": {"path": "/base.json", "sha256": "xyz"}},
            {"unexpected": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config_document({**self.config, "case_extension": {**self.block, **change}})

    def test_operation_scope_keeps_base_and_extension_apart(self) -> None:
        """Base stages never run under an extension configuration, and vice versa."""

        base = validate_config_document(self.config)
        extension = validate_config_document({**self.config, "case_extension": self.block})
        with self.assertRaises(ValueError):
            sweep.require_operation_scope(base, "prepare-case-extension", None)
        with self.assertRaises(ValueError):
            sweep.require_operation_scope(base, "reconstruct", "coarse_r3x2_cases")
        sweep.require_operation_scope(base, "reconstruct", "coarse")
        for operation in ("inspect-metadata", "prepare-source", "prepare-csm", "prepare-cases",
                          "approve-brain-mask", "record-selection"):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                sweep.require_operation_scope(extension, operation, None)
        with self.assertRaises(ValueError):
            sweep.require_operation_scope(extension, "reconstruct", "coarse")
        with self.assertRaises(ValueError):
            sweep.require_operation_scope(extension, "evaluate", None)
        sweep.require_operation_scope(extension, "prepare-case-extension", None)
        sweep.require_operation_scope(extension, "evaluate", "coarse_r3x2_cases")

    def test_output_paths_are_new_siblings_of_the_base_outputs(self) -> None:
        """No extension path contains, or lies inside, a directory of the base run."""

        root = Path("/run")
        owned = sweep.case_extension_output_paths(root, EXTENSION_NAME)
        base_paths = [root / "run_manifest.json", root / "metadata"]
        base_paths += [root / "preparation" / name for name in
                       ("source", "theoretical_operator", "operator_validation", "csm", "references",
                        "brain_mask", "cases")]
        for stem in ("coarse", "coarse_shared_noise_reference"):
            for suffix in ("", "_shared_lambda"):
                base_paths += [root / "evaluation" / f"{stem}{suffix}", root / "figures" / f"{stem}{suffix}"]
        base_paths += [root / "reconstructions" / "coarse", root / "evaluation" / "alpha_comparison"]
        for label, path in owned.items():
            for existing in base_paths:
                with self.subTest(label=label, existing=str(existing)):
                    self.assertFalse(path == existing or path.is_relative_to(existing)
                                     or existing.is_relative_to(path))
        self.assertEqual(owned["reconstructions"], root / "reconstructions" / "coarse_r3x2_cases")
        self.assertIn("evaluation/coarse_r3x2_cases_shared_noise_reference_shared_lambda",
                      {key for key in owned})


class CaseExtensionBaseRunTests(unittest.TestCase):
    """Refusal rules on the finished base run."""

    def setUp(self) -> None:
        """Write a fake finished base run."""

        self.temporary = tempfile.TemporaryDirectory()
        self.run = FakeBaseRun(Path(self.temporary.name))

    def tearDown(self) -> None:
        """Remove the fake run."""

        self.temporary.cleanup()

    def _load_base(self) -> dict:
        """Verify the fake base run through the extension contract.

        Returns:
            Result of ``_load_case_extension_base``.
        """

        config, validated = self.run.load()
        return sweep._load_case_extension_base(config, validated, self.run.root)

    def test_intact_base_run_is_accepted_and_payloads_verify(self) -> None:
        """An unchanged base run passes the manifest and payload checks."""

        base = self._load_base()
        self.assertEqual(set(base["native_cases"]), set(sweep.ECHO_IDS))
        self.assertEqual(base["bindings"]["config"]["sha256"], self.run.base_sha)
        sweep._verify_embedded_hashes(sweep._case_extension_consumed_artifacts(base))

    def test_changed_reference_source_payload_is_refused(self) -> None:
        """A changed independent reference b fails the payload hash check."""

        base = self._load_base()
        Path(base["stages"]["source"]["echoes"][1]["independent_reference"]["path"]).write_bytes(b"redrawn")
        with self.assertRaisesRegex(ValueError, "changed or disappeared"):
            sweep._verify_embedded_hashes(sweep._case_extension_consumed_artifacts(base))

    def test_changed_stage_manifest_is_refused(self) -> None:
        """A stage manifest edited after the base cases were prepared is refused."""

        self.run.rewrite_stage("source", {"note": "edited"}, rebind=False)
        with self.assertRaisesRegex(ValueError, "changed after the base cases"):
            self._load_base()

    def test_other_base_configuration_is_refused(self) -> None:
        """A base run prepared under another configuration hash is refused."""

        cases = json.loads(self.run.cases_path.read_text(encoding="utf-8"))
        cases["config_sha256"] = "f" * 64
        _write_json(self.run.cases_path, cases)
        with self.assertRaisesRegex(ValueError, "another configuration"):
            self._load_base()

    def test_changed_base_configuration_file_is_refused(self) -> None:
        """The bound base configuration file must keep its SHA-256."""

        self.run.base_config_path.write_text(self.run.base_config_path.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed or disappeared"):
            self._load_base()

    def test_extension_with_other_solver_settings_is_refused(self) -> None:
        """The extension must use the run's solver, grid, and noise protocol."""

        changed = copy.deepcopy(self.run.base_config["sweep"])
        changed["wavelet_lambdas"] = changed["wavelet_lambdas"][:-1]
        self.run.write_extension_config(sweep=changed)
        with self.assertRaisesRegex(ValueError, r"differing fields: \['sweep'\]"):
            self._load_base()

    def test_other_nifti_convention_is_refused(self) -> None:
        """Base references written under another array-axis convention are refused."""

        self.run.rewrite_stage(
            "references", {"orientation_policy": {"array_axis_convention": "product_adjgre"}}, rebind=True
        )
        with self.assertRaisesRegex(ValueError, "array-axis convention"):
            self._load_base()

    def test_unapproved_mask_and_wrong_source_shape_are_refused(self) -> None:
        """The base mask must be approved and the source must be the native 24-coil grid."""

        self.run.rewrite_stage("brain_mask", {"approved": False}, rebind=True)
        with self.assertRaisesRegex(ValueError, "not approved"):
            self._load_base()
        self.run.rewrite_stage("brain_mask", {"approved": True}, rebind=True)
        source = json.loads(self.run.stage_paths["source"].read_text(encoding="utf-8"))
        source["echoes"][0]["shape"] = [250, 148, 72, 24]
        self.run.rewrite_stage("source", {"echoes": source["echoes"]}, rebind=True)
        with self.assertRaisesRegex(ValueError, "shape"):
            self._load_base()


class CaseExtensionPreparationTests(unittest.TestCase):
    """The preparation writes only below the extension's own paths."""

    def setUp(self) -> None:
        """Write a fake finished base run and replace the numerical stages with stubs."""

        self.temporary = tempfile.TemporaryDirectory()
        self.run = FakeBaseRun(Path(self.temporary.name))
        self.config, self.validated = self.run.load()
        self.synthesized: list[str] = []

        def write_psf(psf_base, delta_ky, delta_kz, case, *, yflip, zflip):
            """Stub of ``_write_theoretical_psf``: writes a tiny PSF."""
            return _cfl(Path(psf_base), np.ones((2, 1), np.complex64))

        def write_reference(echo_source, case, maps_base, echo_dir, **kwargs):
            """Stub of ``_write_case_echo_reference``: writes a tiny reference."""
            return {"complex": _payload(Path(echo_dir) / "direct_fft_complex.npy", b"ref"), "nifti_orientation": {}}

        def map_mask(native_path, output_path):
            """Stub of ``_map_mask_to_lr``: writes a tiny mask."""
            return _payload(Path(output_path), b"lr mask")

        def synthesize(source_path, case, psf_base, pure_mask, echo_dir, **kwargs):
            """Stub of ``_synthesize_case_echo_wave_kspace``: writes a mask and k-space."""
            self.synthesized.append(f"{case.case_id}/{Path(echo_dir).name}")
            mask = Path(echo_dir) / "sampling_mask.npy"
            mask.parent.mkdir(parents=True, exist_ok=True)
            np.save(mask, pure_mask, allow_pickle=False)
            return mask, _cfl(Path(echo_dir) / "wave_kspace", np.ones((2, 1), np.complex64))

        patches = [
            mock.patch.object(sweep, "theoretical_psf", return_value=self.run.native_psf[..., 0, 0]),
            mock.patch.object(sweep, "_write_theoretical_psf", side_effect=write_psf),
            mock.patch.object(sweep, "_gre_nifti_geometry", return_value=(np.eye(4), np.eye(4), {})),
            mock.patch.object(sweep, "_write_case_echo_reference", side_effect=write_reference),
            mock.patch.object(sweep, "_map_mask_to_lr", side_effect=map_mask),
            mock.patch.object(sweep, "_synthesize_case_echo_wave_kspace", side_effect=synthesize),
            mock.patch.object(sweep, "_acquired_samples_match", return_value={"mismatching_samples": 0}),
            mock.patch.object(sweep, "_bart_identity", return_value={"path": "bart"}),
            mock.patch.object(sweep.shutil, "which", return_value=sys.executable),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self) -> None:
        """Remove the fake run."""

        self.temporary.cleanup()

    def test_preparation_writes_only_owned_paths_and_reuses_itself(self) -> None:
        """Existing files stay byte-identical; a second call reuses the extension."""

        before = _inventory(self.run.root)
        manifest = sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        after = _inventory(self.run.root)

        for relative, digest in before.items():
            self.assertEqual(after.get(relative), digest, relative)
        owned = [path.relative_to(self.run.root)
                 for path in sweep.case_extension_output_paths(self.run.root, EXTENSION_NAME).values()]
        for relative in set(after) - set(before):
            self.assertTrue(any(Path(relative) == path or Path(relative).is_relative_to(path) for path in owned),
                            relative)

        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(set(manifest["cases"]), set(EXTENSION_CASES))
        self.assertFalse(manifest["noise_realization"]["redrawn"])
        lr_mask = manifest["derived_inputs"]["lin_low_resolution_r3x2"]["brain_mask"]
        self.assertFalse(lr_mask["separate_user_approval_required"])
        csm = json.loads(self.run.stage_paths["csm"].read_text(encoding="utf-8"))
        for case_id, maps_key in (("native_r3x2", "native"), ("lin_low_resolution_r3x2", "lin_low_resolution")):
            for echo_id in sweep.ECHO_IDS:
                case = json.loads(Path(manifest["cases"][case_id][echo_id]["path"]).read_text(encoding="utf-8"))
                self.assertEqual(case["bart_inputs"]["maps"], csm[maps_key])
                self.assertIn("reference_noise_profile_factor", case["noise_protocol"])
        self.assertNotIn("path", json.dumps(manifest["base_implementation"]))
        self.assertTrue((self.run.root / "run_manifest_r3x2_cases.json").is_file())

        # A second call reuses the completed extension without synthesizing or writing.
        calls = list(self.synthesized)
        again = sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        self.assertEqual(again["preparation_signature_sha256"], manifest["preparation_signature_sha256"])
        self.assertEqual(self.synthesized, calls)
        self.assertEqual(_inventory(self.run.root), after)

    def test_reuse_refuses_a_changed_base_payload(self) -> None:
        """A completed extension is not reused once a consumed base payload changes."""

        sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        source = json.loads(self.run.stage_paths["source"].read_text(encoding="utf-8"))
        Path(source["echoes"][0]["path"]).write_bytes(b"different test source")
        with self.assertRaisesRegex(ValueError, "changed or disappeared"):
            sweep.prepare_case_extension(self.config, self.validated, self.run.root)

    def test_existing_extension_outputs_are_never_adopted(self) -> None:
        """A fresh preparation refuses when an extension output path already exists."""

        occupied = self.run.root / "reconstructions" / "coarse_r3x2_cases"
        occupied.mkdir(parents=True)
        before = _inventory(self.run.root)
        with self.assertRaises(FileExistsError):
            sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        self.assertFalse((self.run.root / "preparation" / EXTENSION_NAME).exists())
        self.assertEqual(_inventory(self.run.root), before)
        self.assertEqual(self.synthesized, [])

    def test_extension_under_another_contract_is_refused(self) -> None:
        """A completed extension made for another base binding is never overwritten."""

        sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        manifest_path = self.run.root / "preparation" / EXTENSION_NAME / "manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        document["preparation_signature_sha256"] = "0" * 64
        _write_json(manifest_path, document)
        before = _inventory(self.run.root)
        with self.assertRaisesRegex(ValueError, "another base run or case contract"):
            sweep.prepare_case_extension(self.config, self.validated, self.run.root)
        self.assertEqual(_inventory(self.run.root), before)


class ExpectedReferenceNoiseEnergyTests(unittest.TestCase):
    """Monte-Carlo check of the expected reference-noise energy on cropped grids."""

    def _monte_carlo(self, lin_bounds: tuple[int, int]) -> tuple[float, float]:
        """Compare the analytic energy with simulated reference noise on a toy grid.

        The noise is drawn exactly as the sweep draws it (readout-shaped, white
        in hybrid space) and scaled by the reference factor ``1 + 1/alpha^2``;
        the LIN crop, SENSE direct-FFT combination, and non-RSS maps are the
        ones the LR case uses.

        Args:
            lin_bounds: Half-open LIN crop of the toy native grid.

        Returns:
            Monte-Carlo mean energy and the analytic expectation.
        """

        rng = np.random.default_rng(7)
        native_shape, coils = (6, 10, 4), 3
        start, stop = lin_bounds
        grid = (native_shape[0], stop - start, native_shape[2])
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            maps = (rng.standard_normal((*grid, coils)) + 1j * rng.standard_normal((*grid, coils))) * 0.7
            maps_base = directory / "maps"
            _cfl(maps_base, maps.astype(np.complex64)[..., None])
            profile = np.linspace(0.5, 2.0, native_shape[0])
            np.save(directory / "profile.npy", profile, allow_pickle=False)
            factor = 1 + 1 / 0.6**2
            brain = rng.random(grid) > 0.3
            case = {
                "noise_protocol": {
                    "noise_profile": {"path": str(directory / "profile.npy")},
                    "reference_noise_profile_factor": factor,
                },
                "geometry": {"crop_bounds_from_native": [[0, native_shape[0]], [start, stop], [0, native_shape[2]]]},
                "bart_inputs": {"maps": {"base": str(maps_base)}},
            }
            expected = sweep._expected_reference_noise_energy(case, brain, "primary")
            energies = []
            for _ in range(600):
                noise = readout_shaped_noise(rng, (*native_shape, coils), profile) * np.float32(math.sqrt(factor))
                image = sweep._sense_direct_reference(noise[:, start:stop], maps_base, workers=1)
                energies.append(float(np.sum(np.abs(image[brain]) ** 2)))
        return float(np.mean(energies)), float(expected)

    def test_energy_matches_monte_carlo_on_full_and_lin_cropped_grids(self) -> None:
        """The ortho-FFT LIN crop keeps per-voxel variance factor * P(x) / sum |S|^2."""

        for bounds in ((0, 10), (3, 9)):
            with self.subTest(lin_bounds=bounds):
                simulated, expected = self._monte_carlo(bounds)
                self.assertAlmostEqual(simulated / expected, 1.0, delta=0.03)

    def test_shared_noise_reference_and_readout_crop(self) -> None:
        """The shared-noise reference has no removable energy; a readout crop is refused."""

        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            np.save(directory / "profile.npy", np.ones(6), allow_pickle=False)
            case = {
                "noise_protocol": {
                    "noise_profile": {"path": str(directory / "profile.npy")},
                    "reference_noise_profile_factor": 2.0,
                },
                "geometry": {"crop_bounds_from_native": [[1, 5], [0, 4], [0, 2]]},
                "bart_inputs": {"maps": {"base": str(directory / "maps")}},
            }
            brain = np.ones((4, 4, 2), dtype=bool)
            self.assertIsNone(sweep._expected_reference_noise_energy(case, brain, "shared-noise"))
            with self.assertRaisesRegex(ValueError, "full native readout"):
                sweep._expected_reference_noise_energy(case, brain, "primary")

    def test_production_lr_case_keeps_the_full_readout(self) -> None:
        """The LIN-low-resolution case crops LIN only, so P(x) applies unchanged."""

        cases = case_definitions(include_native_r3x3=True)
        lr = cases["lin_low_resolution_r3x2"]
        self.assertEqual(tuple(lr.crop_bounds_from_native[0]), (0, 250))
        self.assertEqual(tuple(lr.crop_bounds_from_native[1]), (51, 199))
        self.assertEqual(tuple(lr.matrix_ro_lin_par), (250, 148, 72))
        self.assertEqual(tuple(cases["native_r3x2"].crop_bounds_from_native[0]), (0, 250))


if __name__ == "__main__":
    unittest.main()
