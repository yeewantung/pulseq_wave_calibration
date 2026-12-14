#!/usr/bin/env python3
"""Prepare, reconstruct, and evaluate the two-echo synthetic-Wave GRE sweep."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parent
TOOL_ROOT = SCRIPT_ROOT.parent
REPOSITORY_ROOT = TOOL_ROOT.parents[1]
RETRO_TOOL_ROOT = REPOSITORY_ROOT / "tools" / "wave_retro_lr_recon"
GRE_ORIENTATION_POLICY_VERSION = 3
GRE_LOGICAL_AXIS_ROLES = ("readout", "phase", "slice")
# Legacy affine flips copied from the measured Pulseq Wave-GRE convention; kept
# unchanged so that existing GRE runs keep their exact geometry.
GRE_AFFINE_AXIS_FLIPS = (False, True, False)
# Product AdjGre TWIX arrays: the legacy flips complemented on every axis. The
# canonical-RAS result is the point inversion of the legacy export on the same
# voxel grid and matches the scanner DICOM (world-space NCC check below).
GRE_PRODUCT_ADJGRE_AFFINE_AXIS_FLIPS = (True, False, True)
# A DICOM-verified reference must correlate with the scanner DICOM at least
# this well as stored, and beat every other axis reversal by the margin. Left-
# right reversals of a near-symmetric head differ least (~0.19 on the source).
GRE_DICOM_ORIENTATION_MIN_NCC = 0.6
GRE_DICOM_ORIENTATION_MIN_MARGIN = 0.1
GRE_BRAIN_MASK_CANDIDATE_GRID_VERSION = 4
GRE_PRIOR_MASK_CANDIDATE_ID = "prior_approved_mprage_f0p59_d1"
GRE_PRIOR_MASK_ANTERIOR_D1_CANDIDATE_ID = "prior_approved_mprage_f0p59_d1_anterior-d1"
GRE_BART_OUTPUT_CONVENTION_VERSION = 2
GRE_NIFTI_EXPORT_VERSION = 3
if str(RETRO_TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(RETRO_TOOL_ROOT))

from gre_synthetic_wave import (  # noqa: E402
    CASE_EXTENSION_CASE_IDS,
    CASE_EXTENSION_FIELD,
    COARSE_LAMBDAS,
    ECHO_IDS,
    ECHO_TIMES_S,
    EXTENDED_READOUT,
    LEGACY_NIFTI_ARRAY_AXIS_CONVENTION,
    LLR_BLOCK_SIZES,
    NATIVE_R3X3_CASE_ID,
    NIFTI_ARRAY_AXIS_CONVENTION_FIELD,
    PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION,
    NATIVE_FOV_MM,
    NATIVE_MATRIX,
    SOURCE_MATRIX,
    VIRTUAL_COILS,
    apply_sampling_mask,
    bart_wave_restoration_factor,
    build_case_mask,
    build_wave_command,
    candidate_name,
    case_definitions,
    case_extension_sweep_name,
    circular_phase_metrics,
    coarse_candidate_settings,
    completed_manifest_reusable,
    crop_native_for_case,
    inter_echo_metrics,
    json_sha256,
    restore_bart_normalization,
    native_r3x3_case,
    theoretical_psf,
    validate_config_document,
    validate_echo_counters,
)
from wave_retro_lr.bart_io import (  # noqa: E402
    bart_base,
    cfl_record,
    create_cfl,
    open_cfl,
    read_shape,
    recombine_split_complex_cfl,
    sha256_file,
)
from wave_retro_lr.core import centered_fftn  # noqa: E402
from wave_retro_lr.noise_prewhitening import prepare_noise_prewhitening  # noqa: E402
from independent_noise_reference import (  # noqa: E402
    air_mask_from_coil_images,
    orthogonal_complement,
    readout_noise_profile_from_air,
    readout_shaped_noise,
    recorrupted_pair,
)
from wave_retro_lr.retrospective import (  # noqa: E402
    resample_sensitivity_maps,
    synthesize_wave_from_no_wave_crop,
)
from wave_retro_lr.sampling import validate_pure_cartesian_image_lattice  # noqa: E402

# Case-extension sweeps and the preparation directory that indexes their cases.
CASE_EXTENSION_BY_SWEEP = {case_extension_sweep_name(name): name for name in CASE_EXTENSION_CASE_IDS}
GRE_AFFINE_AXIS_FLIPS_BY_CONVENTION = {
    LEGACY_NIFTI_ARRAY_AXIS_CONVENTION: GRE_AFFINE_AXIS_FLIPS,
    PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION: GRE_PRODUCT_ADJGRE_AFFINE_AXIS_FLIPS,
}


def utc_now() -> str:
    """Return a timezone-aware UTC timestamp.

    Returns:
        ISO-8601 UTC timestamp string.
    """

    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one JSON document by atomic replacement.

    Args:
        path: Destination JSON path.
        payload: JSON-compatible mapping to serialize.

    Returns:
        None. The destination is replaced only after serialization completes.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path, label: str) -> dict[str, Any]:
    """Load one required JSON object.

    Args:
        path: Existing JSON file.
        label: Human-readable input name for validation errors.

    Returns:
        Parsed JSON object.
    """

    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return document


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and validate one ignored machine-local sweep configuration.

    Args:
        path: Path to the private local JSON configuration.

    Returns:
        Parsed configuration and resolved validation metadata.
    """

    resolved = path.expanduser().resolve()
    config = load_json(resolved, "GRE sweep configuration")
    validated = validate_config_document(config)
    for label, value in config.get("inputs", {}).items():
        if label == "dicom_globs":
            continue
        input_path = Path(str(value)).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Configured {label} file not found: {input_path}")
    validated["config_path"] = str(resolved)
    validated["config_sha256"] = sha256_file(resolved)
    return config, validated


def require_confirmed_root(validated: Mapping[str, Any], confirmation: Path | None) -> Path:
    """Require an exact user-approved run-root confirmation before writing.

    Args:
        validated: Resolved configuration metadata.
        confirmation: Explicit run-root value supplied on the command line.

    Returns:
        Confirmed run root, created if it does not yet exist.
    """

    configured = Path(str(validated["run_root"])).expanduser()
    if confirmation is None or confirmation.expanduser().resolve() != configured.resolve():
        raise ValueError(f"Writing requires --confirm-run-root {configured}")
    configured.mkdir(parents=True, exist_ok=True)
    return configured


def stage_manifest_path(root: Path, operation: str) -> Path:
    """Return the stable manifest path for one preparation operation.

    Args:
        root: Approved experiment run root.
        operation: Stable preparation operation name.

    Returns:
        Operation manifest path below the preparation tree.
    """

    return root / "preparation" / operation / "manifest.json"


def file_identity(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    """Record one input file's path, size, timestamp, and optional SHA-256.

    Args:
        path: Existing file to identify.
        include_hash: Compute and include a full SHA-256 digest when true.

    Returns:
        JSON-native file provenance record.
    """

    stat = path.stat()
    record: dict[str, Any] = {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_hash:
        record["sha256"] = sha256_file(path)
    return record


def _verify_embedded_hashes(value: Any) -> None:
    """Recursively verify manifest records that bind paths to hashes.

    Args:
        value: Arbitrarily nested manifest value.

    Returns:
        None. A mismatch raises instead of accepting stale artifacts.
    """

    if isinstance(value, Mapping):
        path_value = value.get("path")
        digest = value.get("sha256")
        if isinstance(path_value, str) and isinstance(digest, str):
            path = Path(path_value)
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Manifest-bound file changed or disappeared: {path}")
        base_value = value.get("base")
        payload_digest = value.get("payload_sha256")
        if isinstance(base_value, str) and isinstance(payload_digest, str):
            payload = Path(base_value).with_suffix(".cfl")
            if not payload.is_file() or sha256_file(payload) != payload_digest:
                raise ValueError(f"Manifest-bound BART payload changed or disappeared: {payload}")
        for nested in value.values():
            _verify_embedded_hashes(nested)
    elif isinstance(value, list):
        for nested in value:
            _verify_embedded_hashes(nested)


def _reuse_completed_operation(
    manifest_path: Path,
    validated: Mapping[str, Any],
    *,
    allowed_statuses: tuple[str, ...] = ("complete",),
) -> dict[str, Any] | None:
    """Reuse one stage only after configuration and artifact hash validation.

    Args:
        manifest_path: Existing operation manifest candidate.
        validated: Current resolved configuration metadata.
        allowed_statuses: Status values that are safe to reuse.

    Returns:
        Validated manifest, or ``None`` when no reusable manifest exists.
    """

    if not manifest_path.is_file():
        return None
    manifest = load_json(manifest_path, "existing operation manifest")
    if manifest.get("config_sha256") != validated["config_sha256"]:
        raise ValueError(f"Existing operation uses a different configuration: {manifest_path}")
    if manifest.get("status") not in allowed_statuses:
        return None
    _verify_embedded_hashes(manifest)
    return manifest


def _select_twix_measurement(root: Any) -> tuple[int, Any]:
    """Select the TWIX measurement with the largest populated image stream.

    Args:
        root: mapVBVD single measurement or multi-measurement collection.

    Returns:
        Selected zero-based measurement index and measurement object.
    """

    measurements = list(root) if isinstance(root, (list, tuple)) else [root]
    candidates = []
    for index, measurement in enumerate(measurements):
        image = getattr(measurement, "image", None)
        if image is not None and int(getattr(image, "NAcq", 0)) > 0:
            candidates.append((int(image.NAcq), index, measurement))
    if not candidates:
        raise ValueError("No populated TWIX image stream was found.")
    _, index, measurement = max(candidates)
    return index, measurement


def _twix_value(mapping: Any, key: tuple[str, ...], default: Any = None) -> Any:
    """Read one mapVBVD MeasYaps value across mapping implementations.

    Args:
        mapping: MeasYaps-compatible mapping.
        key: Tuple key used by mapVBVD.
        default: Value returned when the key is unavailable.

    Returns:
        Stored value or ``default``.
    """

    try:
        value = mapping.get(key, default)
    except Exception:
        try:
            value = mapping[key]
        except Exception:
            value = default
    return default if value is None else value


def _open_source_twix(path: Path) -> tuple[int, Any, Any, dict[str, Any]]:
    """Open and validate the fully sampled two-echo R1 GRE source.

    Args:
        path: Fully sampled Siemens TWIX file.

    Returns:
        Measurement index, measurement, image stream, and echo metadata.
    """

    import mapvbvd

    root = mapvbvd.mapVBVD(str(path), quiet=True)
    index, measurement = _select_twix_measurement(root)
    image = measurement.image
    image.flagRemoveOS = True
    image.squeeze = True
    shape = tuple(int(value) for value in image.sqzSize)
    dims = list(image.sqzDims)
    expected_shape = (256, 44, 256, 72, 2)
    if shape != expected_shape or dims != ["Col", "Cha", "Lin", "Par", "Eco"]:
        raise ValueError(f"Unexpected source TWIX layout {dims} {shape}; expected {expected_shape}.")
    lines = np.asarray(image.Lin, dtype=np.int64)
    partitions = np.asarray(image.Par, dtype=np.int64)
    echoes = np.asarray(image.Eco, dtype=np.int64)
    yaps = measurement.hdr["MeasYaps"]
    te_s = tuple(float(_twix_value(yaps, ("alTE", str(i)), math.nan)) * 1e-6 for i in range(2))
    if not np.allclose(te_s, ECHO_TIMES_S, rtol=0.0, atol=1e-9):
        raise ValueError(f"Source TWIX echo times {te_s} do not match {ECHO_TIMES_S}.")
    echo_records = validate_echo_counters(
        lines,
        partitions,
        echoes,
        matrix_lin_par=(256, 72),
        echo_times_s=te_s,
    )
    metadata = {
        "measurement_index": index,
        "mapvbvd_squeezed_dimensions": dims,
        "mapvbvd_shape": list(shape),
        "echo_times_s": list(te_s),
        "echoes": echo_records,
        "source_matrix_ro_lin_par": list(SOURCE_MATRIX),
    }
    return index, measurement, image, metadata


def _iter_source_chunks(
    image: Any,
    *,
    echo_index: int,
    partition_chunk: int,
    coil_transform: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield centered 250x250 target chunks in coil-last layout.

    Args:
        image: Configured five-dimensional mapVBVD image stream.
        echo_index: Zero-based Eco dimension index.
        partition_chunk: Maximum PAR partitions per payload read.
        coil_transform: Optional ``(44, 44)`` coil-last right-multiplication,
            used for noise prewhitening before coil compression.

    Yields:
        Start, stop, and complex64 RO/LIN/PAR/COIL chunk.
    """

    for start in range(0, 72, partition_chunk):
        stop = min(start + partition_chunk, 72)
        raw = np.asarray(image[:, :, :, start:stop, echo_index], dtype=np.complex64)
        expected = (256, 44, 256, stop - start)
        if raw.shape != expected or not np.isfinite(raw).all():
            raise ValueError(f"Source chunk has shape {raw.shape}; expected {expected}.")
        cropped = np.transpose(raw[3:253, :, 3:253, :], (0, 2, 3, 1))
        if coil_transform is not None:
            cropped = np.asarray(cropped @ coil_transform, dtype=np.complex64)
        yield start, stop, cropped


def _coil_basis(
    image: Any,
    *,
    virtual_coils: int,
    partition_chunk: int,
    readout_step: int,
    coil_transform: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate one shared physical-to-virtual basis from balanced echo covariances.

    Args:
        image: Configured source mapVBVD image stream.
        virtual_coils: Requested number of leading standard-PCA components.
        partition_chunk: Maximum PAR partitions per payload read.
        readout_step: Readout subsampling step used only for covariance estimation.
        coil_transform: Optional prewhitening applied before PCA, so the basis
            acts on whitened coils.

    Returns:
        Orthonormal compression basis and covariance diagnostics.
    """

    echo_covariances = []
    echo_rows = []
    for echo in range(2):
        covariance = np.zeros((44, 44), dtype=np.complex128)
        rows = 0
        for _, _, chunk in _iter_source_chunks(
            image, echo_index=echo, partition_chunk=partition_chunk, coil_transform=coil_transform
        ):
            design = np.ascontiguousarray(chunk[::readout_step]).reshape(-1, 44)
            usable = design[np.any(design != 0, axis=1)]
            covariance += usable.conj().T @ usable
            rows += int(usable.shape[0])
        covariance = 0.5 * (covariance + covariance.conj().T)
        trace = float(np.trace(covariance).real)
        if trace <= 0 or not np.isfinite(covariance).all():
            raise ValueError(f"Echo {echo + 1} coil covariance is invalid.")
        echo_covariances.append(covariance / trace)
        echo_rows.append(rows)
    combined = 0.5 * (echo_covariances[0] + echo_covariances[1])
    eigenvalues, eigenvectors = np.linalg.eigh(combined)
    order = np.argsort(eigenvalues)[::-1]
    basis = np.asarray(eigenvectors[:, order[:virtual_coils]], dtype=np.complex64)
    residual = float(np.max(np.abs(basis.conj().T @ basis - np.eye(virtual_coils))))
    if residual > 1e-5:
        raise ValueError(f"Coil basis orthonormality residual is {residual:g}.")
    retained = float(np.sum(eigenvalues[order[:virtual_coils]]) / np.sum(eigenvalues))
    return basis, {
        "physical_coils": 44,
        "virtual_coils": virtual_coils,
        "calibration_source": "both fully sampled echoes with trace-balanced covariance",
        "usable_rows_per_echo": echo_rows,
        "readout_step": readout_step,
        "retained_normalized_covariance_fraction": retained,
        "orthonormality_maximum_residual": residual,
    }


def _operator_cases(validated: Mapping[str, Any]) -> dict[str, Any]:
    """Return the case grids that need a theoretical PSF.

    Args:
        validated: Resolved configuration metadata.

    Returns:
        All historical cases for format versions 1-3; for version 4 the
        configured cases, which always include ``native_r3x1``.
    """

    if validated.get("format_version") != 4:
        return case_definitions()
    definitions = case_definitions(include_native_r3x3=True)
    return {case_id: definitions[case_id] for case_id in validated["case_ids"]}


def _prepare_noise_controlled_source(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    output: Path,
    *,
    source_path: Path,
    image: Any,
) -> dict[str, Any]:
    """Prepare prewhitened sources and the optional independent-noise split.

    Noise prewhitening uses ``prepare_noise_prewhitening`` from
    ``tools/wave_retro_lr_recon/wave_retro_lr/noise_prewhitening.py`` (the
    measured-data reconstruction implementation) on the TWIX noise-adjust
    scan; standard PCA then acts on the whitened coils. The per-position noise
    variance ``P(x)`` and the recorrupted split come from
    ``independent_noise_reference.py``.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved version-4 configuration metadata.
        output: ``preparation/source`` directory of the confirmed run root.
        source_path: Fully sampled R1 source TWIX.
        image: Opened mapVBVD image stream of ``source_path``.

    Returns:
        Source manifest without the TWIX identity fields, which the caller adds.

    Raises:
        ValueError: If the TWIX has no noise-adjust scan or the noise estimate
            is inconsistent between echoes.
    """

    protocol = validated["noise"]
    settings = config["coil_compression"]
    virtual_coils = int(validated["virtual_coils"])
    workers = int(config["runtime"]["fft_workers"])
    plan = prepare_noise_prewhitening(source_path, 44, enabled=True)
    if plan.covariance is None:
        raise ValueError("Noise-controlled sweeps require a TWIX noise-adjust scan.")
    whitening = (
        np.asarray(plan.matrix, dtype=np.complex64)
        if plan.matrix is not None
        else np.eye(44, dtype=np.complex64)
    )
    basis, basis_metadata = _coil_basis(
        image,
        virtual_coils=virtual_coils,
        partition_chunk=int(settings["partition_chunk"]),
        readout_step=int(settings["readout_step"]),
        coil_transform=whitening,
    )
    basis_path = output / "coil_basis.npy"
    whitening_path = output / "noise_prewhitening_matrix.npy"
    covariance_path = output / "noise_covariance_normalized.npy"
    np.save(basis_path, basis, allow_pickle=False)
    np.save(whitening_path, whitening, allow_pickle=False)
    np.save(covariance_path, np.asarray(plan.covariance), allow_pickle=False)

    # Whitened, compressed measured k-space for both echoes stays in memory:
    # the noise profile is estimated from both before either split is drawn.
    # The discarded whitened channels are kept only for that estimate.
    complement = orthogonal_complement(basis)
    profile_basis = basis if complement is None else complement
    measured = []
    discarded = []
    for echo_index in range(len(ECHO_IDS)):
        values = np.empty((*NATIVE_MATRIX, virtual_coils), dtype=np.complex64)
        noise_channels = np.empty((*NATIVE_MATRIX, profile_basis.shape[1]), dtype=np.complex64)
        for start, stop, chunk in _iter_source_chunks(
            image,
            echo_index=echo_index,
            partition_chunk=int(settings["partition_chunk"]),
            coil_transform=whitening,
        ):
            values[:, :, start:stop, :] = np.asarray(chunk @ basis, dtype=np.complex64)
            noise_channels[:, :, start:stop, :] = np.asarray(chunk @ profile_basis, dtype=np.complex64)
        if not np.isfinite(values).all():
            raise ValueError(f"Whitened {ECHO_IDS[echo_index]} source is non-finite.")
        measured.append(values)
        discarded.append(noise_channels)

    estimator = protocol["air_noise_profile"]
    profiles = []
    profile_records = []
    for echo_index, values in enumerate(measured):
        # Air is located on the signal-carrying retained channels; the noise
        # variance is read from the discarded ones, where PCA leaves almost
        # no object signal or ghosting.
        images = centered_fftn(values, axes=(0, 1, 2), inverse=True, workers=workers)
        air = air_mask_from_coil_images(
            images,
            threshold_fraction=float(estimator["threshold_fraction"]),
            smoothing_voxels=int(estimator["smoothing_voxels"]),
            dilation_voxels=int(estimator["dilation_voxels"]),
        )
        del images
        noise_images = centered_fftn(discarded[echo_index], axes=(0, 1, 2), inverse=True, workers=workers)
        profile, record = readout_noise_profile_from_air(
            noise_images, air, smoothing_positions=int(estimator["smoothing_positions"])
        )
        del noise_images
        profiles.append(profile)
        profile_records.append({"echo_id": ECHO_IDS[echo_index], **record})
    del discarded
    ratio = profile_records[1]["mean_variance"] / profile_records[0]["mean_variance"]
    if not 0.8 <= ratio <= 1.25:
        raise ValueError(f"Echo noise estimates disagree (ratio {ratio:.3f}); check air-voxel contamination.")
    # Both echoes share one receiver chain, so the noise profile is common;
    # residual ghosts can only inflate an air estimate, hence the minimum.
    noise_profile = np.minimum(profiles[0], profiles[1])
    profile_path = output / "noise_profile_whitened_readout.npy"
    np.save(profile_path, noise_profile, allow_pickle=False)

    split = protocol["independent_reference"]
    echoes = []
    for echo_index, (echo_id, values) in enumerate(zip(ECHO_IDS, measured, strict=True)):
        echo_dir = output / echo_id
        echo_dir.mkdir(parents=True, exist_ok=True)
        test_path = echo_dir / "no_wave_kspace.npy"
        record: dict[str, Any] = {
            "echo": echo_index + 1,
            "echo_id": echo_id,
            "te_s": ECHO_TIMES_S[echo_index],
            "shape": [*NATIVE_MATRIX, virtual_coils],
        }
        if split is None:
            np.save(test_path, values, allow_pickle=False)
            record["content"] = "measured whitened compressed k-space (shared-noise reference design)"
        else:
            rng = np.random.default_rng([int(split["seed"]), echo_index])
            noise = readout_shaped_noise(rng, values.shape, noise_profile)
            test, reference = recorrupted_pair(values, noise, float(split["alpha"]))
            del noise
            reference_path = echo_dir / "independent_reference_kspace.npy"
            np.save(test_path, test, allow_pickle=False)
            np.save(reference_path, reference, allow_pickle=False)
            record["content"] = "test source a = y + alpha z"
            record["independent_reference"] = {
                "content": "reference source b = y - z / alpha",
                "path": str(reference_path),
                "sha256": sha256_file(reference_path),
                "l2_norm": float(np.linalg.norm(reference)),
            }
            record["noise_seed"] = [int(split["seed"]), echo_index]
            del test, reference
        test_values = np.load(test_path, mmap_mode="r", allow_pickle=False)
        record.update(
            {
                "path": str(test_path),
                "sha256": sha256_file(test_path),
                "l2_norm": float(np.linalg.norm(test_values)),
                "measured_l2_norm": float(np.linalg.norm(values)),
            }
        )
        echoes.append(record)
    del measured
    return {
        "format_version": 2,
        "status": "complete",
        "operation": "source",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "source_to_native_operation": "centered logical k-space crop without image interpolation",
        "source_to_native_crop_bounds_ro_lin_par": [[3, 253], [3, 253], [0, 72]],
        "native_geometry": validated["geometry"],
        "coil_basis": {
            **basis_metadata,
            "calibration_source": "both whitened fully sampled echoes with trace-balanced covariance",
            "path": str(basis_path),
            "sha256": sha256_file(basis_path),
        },
        "noise_protocol": {
            "protocol": protocol,
            "prewhitening": plan.record,
            "prewhitening_matrix": file_identity(whitening_path),
            "normalized_noise_covariance": file_identity(covariance_path),
            "noise_profile": {
                **file_identity(profile_path),
                "content": "whitened per-voxel noise variance P(x) along the logical readout",
                "combination": "per-position minimum of the two echo estimates",
                "estimation_channels": (
                    "retained virtual coils (no channel discarded)"
                    if complement is None
                    else f"{complement.shape[1]} whitened channels orthogonal to the retained PCA basis"
                ),
            },
            "per_echo_profile_estimates": profile_records,
            "echo2_to_echo1_mean_variance_ratio": ratio,
            "test_noise_profile_factor": 1.0 if split is None else split["test_noise_variance_factor"],
            "reference_noise_profile_factor": None if split is None else split["reference_noise_variance_factor"],
            "reference_noise_independent_of_test": split is not None,
        },
        "echoes": echoes,
    }


def prepare_source(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Prepare shared coil compression and two native-grid no-Wave sources.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed, hash-bound source preparation manifest.
    """

    metadata = load_json(root / "metadata" / "manifest.json", "metadata manifest")
    if metadata.get("status") != "complete":
        raise ValueError("Source preparation requires completed metadata validation.")
    output = root / "preparation" / "source"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    reusable = _reuse_completed_operation(manifest_path, validated)
    if reusable is not None:
        return reusable
    source_path = Path(str(config["inputs"]["source_twix"])).expanduser().resolve()
    source_record = file_identity(source_path)
    _, _, image, twix_metadata = _open_source_twix(source_path)
    if validated.get("format_version") == 4:
        manifest = _prepare_noise_controlled_source(
            config, validated, output, source_path=source_path, image=image
        )
        manifest.update({"source_twix": source_record, "twix_metadata": twix_metadata})
        write_json_atomic(manifest_path, manifest)
        return manifest
    settings = config["coil_compression"]
    virtual_coils = int(validated["virtual_coils"])
    basis, basis_metadata = _coil_basis(
        image,
        virtual_coils=virtual_coils,
        partition_chunk=int(settings["partition_chunk"]),
        readout_step=int(settings["readout_step"]),
    )
    basis_path = output / "coil_basis.npy"
    np.save(basis_path, basis, allow_pickle=False)
    echoes = []
    for echo_index, echo_id in enumerate(ECHO_IDS):
        path = output / echo_id / "no_wave_kspace.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        target = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.complex64, shape=(*NATIVE_MATRIX, virtual_coils)
        )
        squared_norm = 0.0
        for start, stop, chunk in _iter_source_chunks(
            image,
            echo_index=echo_index,
            partition_chunk=int(settings["partition_chunk"]),
        ):
            compressed = np.asarray(chunk @ basis, dtype=np.complex64)
            if not np.isfinite(compressed).all():
                raise ValueError(f"Compressed {echo_id} chunk is non-finite.")
            target[:, :, start:stop, :] = compressed
            squared_norm += float(np.vdot(compressed, compressed).real)
        target.flush()
        del target
        echoes.append(
            {
                "echo": echo_index + 1,
                "echo_id": echo_id,
                "te_s": ECHO_TIMES_S[echo_index],
                "path": str(path),
                "shape": [*NATIVE_MATRIX, virtual_coils],
                "sha256": sha256_file(path),
                "l2_norm": math.sqrt(squared_norm),
            }
        )
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "source",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "source_twix": source_record,
        "twix_metadata": twix_metadata,
        "source_to_native_operation": "centered logical k-space crop without image interpolation",
        "source_to_native_crop_bounds_ro_lin_par": [[3, 253], [3, 253], [0, 72]],
        "native_geometry": validated["geometry"],
        "coil_basis": {**basis_metadata, "path": str(basis_path), "sha256": sha256_file(basis_path)},
        "echoes": echoes,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _load_upstream_gre_module() -> Any:
    """Load the pinned upstream GRE module without invoking its CLI.

    Returns:
        Imported pinned Wave-GRE Python module.
    """

    path = REPOSITORY_ROOT / "external" / "wave-gre-flow-comp" / "recon" / "recon_wave_gre_from_twix_integrated_nifti.py"
    upstream_root = path.parent
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    spec = importlib.util.spec_from_file_location("pinned_wave_gre_focused", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pinned Wave-GRE module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_theoretical_psf(
    psf_base: Path,
    delta_ky: np.ndarray,
    delta_kz: np.ndarray,
    case: Any,
    *,
    yflip: int,
    zflip: int,
) -> dict[str, Any]:
    """Evaluate one echo's theoretical Wave PSF on a case grid and store it.

    Args:
        psf_base: Destination BART basename.
        delta_ky: Sequence-derived normalized ky offsets of the echo.
        delta_kz: Sequence-derived normalized kz offsets of the echo.
        case: ``GreCase`` whose LIN/PAR matrix sets the PSF grid.
        yflip: Validated ky trajectory sign.
        zflip: Validated kz trajectory sign.

    Returns:
        Hash-bound CFL record with the maximum deviation from unit magnitude.

    Raises:
        ValueError: If the PSF is not unit magnitude.
    """

    psf = theoretical_psf(
        delta_ky,
        delta_kz,
        nlin=case.matrix_ro_lin_par[1],
        npar=case.matrix_ro_lin_par[2],
        yflip=yflip,
        zflip=zflip,
    )
    psf_base.parent.mkdir(parents=True, exist_ok=True)
    target = create_cfl(psf_base, (*psf.shape, 1, 1))
    target[..., 0, 0] = psf
    target.flush()
    del target
    magnitude_error = float(np.max(np.abs(np.abs(psf) - 1.0)))
    if magnitude_error > 2e-5:
        raise ValueError(f"PSF is not unit magnitude: {psf_base}")
    return {**cfl_record(psf_base), "unit_magnitude_maximum_error": magnitude_error}


def prepare_operator(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Prepare echo-specific theoretical sequence-derived PSFs on both grids.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed theoretical trajectory and PSF manifest.
    """

    metadata = load_json(root / "metadata" / "manifest.json", "metadata manifest")
    if metadata.get("status") != "complete":
        raise ValueError("Operator preparation requires completed metadata validation.")
    output = root / "preparation" / "theoretical_operator"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    sequence_path = Path(str(config["inputs"]["sequence"])).expanduser().resolve()
    native = _load_upstream_gre_module()
    sequence = native._load_sequence(sequence_path)
    cfg = native._derive_gre_config(sequence, yflip_override=None, zflip_override=None)
    required = {
        "Nx": 250,
        "Ny": 250,
        "Nz": 72,
        "Nx_os": 1000,
        "Necho": 2,
        "orientation": "TRA",
    }
    for key, value in required.items():
        if cfg[key] != value:
            raise ValueError(f"Sequence {key}={cfg[key]!r}; expected {value!r}.")
    if not np.allclose(cfg["FOVxyz_m"], np.asarray(NATIVE_FOV_MM) / 1000.0, atol=1e-12, rtol=0):
        raise ValueError("Sequence FOV does not match 220x220x180 mm.")
    if not np.allclose(cfg["TE_s"], ECHO_TIMES_S, atol=1e-9, rtol=0):
        raise ValueError("Sequence echo times do not match 10/20 ms.")
    image_lines, _ = native._split_adc_trajectory(sequence, cfg)
    trajectories = native._echo_theoretical_wave_trajectories(image_lines, cfg)
    echoes = []
    for echo_index, (delta_ky, delta_kz) in enumerate(trajectories):
        echo_id = ECHO_IDS[echo_index]
        echo_dir = output / echo_id
        echo_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = echo_dir / "trajectory.npz"
        np.savez(trajectory_path, delta_ky_index=delta_ky, delta_kz_index=delta_kz)
        case_records = {
            case_id: _write_theoretical_psf(
                echo_dir / case_id / "psf",
                delta_ky,
                delta_kz,
                case,
                yflip=int(cfg["yflip"]),
                zflip=int(cfg["zflip"]),
            )
            for case_id, case in _operator_cases(validated).items()
        }
        echoes.append(
            {
                "echo": echo_index + 1,
                "echo_id": echo_id,
                "te_s": ECHO_TIMES_S[echo_index],
                "trajectory": file_identity(trajectory_path),
                "cases": case_records,
            }
        )
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "theoretical_operator",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "sequence": file_identity(sequence_path),
        "operator_model": "theoretical sequence trajectory without measured PSF calibration",
        "measured_wave_samples_or_coefficients_used": False,
        "sequence_config": {
            key: (np.asarray(cfg[key]).tolist() if isinstance(cfg[key], np.ndarray) else cfg[key])
            for key in ("Nx", "Ny", "Nz", "Nx_os", "Necho", "TE_s", "FOVxyz_m", "orientation", "yflip", "zflip")
        },
        "echoes": echoes,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _invert_full_wave_encoding(
    wave_kspace: np.ndarray,
    psf: np.ndarray,
    *,
    logical_readout: int,
    workers: int,
) -> np.ndarray:
    """Invert the full-sampling synthetic Wave operator for validation.

    Args:
        wave_kspace: Fully sampled Wave-encoded k-space.
        psf: Matching unit-magnitude theoretical PSF.
        logical_readout: Logical image readout matrix before Wave extension.
        workers: Maximum SciPy FFT worker count.

    Returns:
        Recovered logical no-Wave k-space.
    """

    encoded = np.asarray(wave_kspace, dtype=np.complex64)
    modulation = np.asarray(psf, dtype=np.complex64)
    if encoded.shape != modulation.shape or logical_readout > encoded.shape[0]:
        raise ValueError("Full Wave data, PSF, and logical readout are incompatible.")
    hybrid = centered_fftn(encoded, axes=(1, 2), inverse=True, workers=workers)
    hybrid *= np.conj(modulation)
    extended_image = centered_fftn(hybrid, axes=(0,), inverse=True, workers=workers)
    start = encoded.shape[0] // 2 - logical_readout // 2
    image = extended_image[start : start + logical_readout]
    return centered_fftn(image, axes=(0, 1, 2), workers=workers)


def validate_operator_roundtrip(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Validate PSF-one and theoretical-PSF full-sampling round trips.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed per-echo operator-validation manifest.
    """

    source = _require_complete(root, "source")
    operator = _require_complete(root, "theoretical_operator")
    output = root / "preparation" / "operator_validation"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    workers = int(config["runtime"]["fft_workers"])
    records = []
    for echo_index, echo_id in enumerate(ECHO_IDS):
        no_wave_all = np.load(source["echoes"][echo_index]["path"], mmap_mode="r", allow_pickle=False)
        no_wave = np.asarray(no_wave_all[..., 0], dtype=np.complex64)
        psf_base = operator["echoes"][echo_index]["cases"]["native_r3x1"]["base"]
        psf = np.asarray(open_cfl(psf_base)).squeeze()
        tests = {}
        for label, modulation in (
            ("identity_psf", np.ones_like(psf)),
            ("theoretical_psf", psf),
        ):
            encoded = synthesize_wave_from_no_wave_crop(
                no_wave,
                modulation,
                readout_oversampled=EXTENDED_READOUT,
                target_mask=None,
                fft_workers=workers,
            )
            recovered = _invert_full_wave_encoding(
                encoded,
                modulation,
                logical_readout=NATIVE_MATRIX[0],
                workers=workers,
            )
            difference = recovered - no_wave
            relative = float(np.linalg.norm(difference) / np.linalg.norm(no_wave))
            maximum = float(np.max(np.abs(difference)))
            if not np.isfinite(recovered).all() or relative > 5e-5:
                raise ValueError(f"{echo_id} {label} operator round trip failed: {relative:g}.")
            tests[label] = {
                "relative_complex_l2_error": relative,
                "maximum_complex_error": maximum,
                "finite": True,
            }
        records.append({"echo_id": echo_id, "echo": echo_index + 1, "te_s": ECHO_TIMES_S[echo_index], "tests": tests})
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "operator_validation",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "validation_scope": "full-sampling forward/inverse round trip on one shared-basis coil per echo",
        "tolerance_relative_complex_l2": 5e-5,
        "echoes": records,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _require_complete(root: Path, operation: str) -> dict[str, Any]:
    """Load one completed preparation manifest.

    Args:
        root: Confirmed experiment run root.
        operation: Required preparation operation name.

    Returns:
        Parsed completed operation manifest.
    """

    path = stage_manifest_path(root, operation)
    manifest = load_json(path, f"{operation} manifest")
    if manifest.get("status") != "complete":
        raise ValueError(f"Preparation operation is not complete: {operation}")
    return manifest


def _stream_npy_to_cfl(
    source_path: Path, output_base: Path, *, virtual_coils: int
) -> dict[str, Any]:
    """Export one RO/LIN/PAR/COIL complex64 NPY to a BART CFL pair.

    Args:
        source_path: Native no-Wave complex64 NPY file.
        output_base: Destination BART basename.
        virtual_coils: Expected compressed coil dimension.

    Returns:
        Hash-bound BART CFL record.
    """

    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if source.shape != (*NATIVE_MATRIX, virtual_coils) or source.dtype != np.complex64:
        raise ValueError("Native no-Wave source has the wrong shape or dtype.")
    target = create_cfl(output_base, (*source.shape, 1))
    for start in range(0, source.shape[2], 4):
        stop = min(start + 4, source.shape[2])
        target[:, :, start:stop, :, 0] = source[:, :, start:stop, :]
    target.flush()
    del target
    return cfl_record(output_base)


def _run_logged(
    command: Sequence[str], log_path: Path, *, environment: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Run one command while streaming and retaining combined output.

    Args:
        command: Exact external command argument vector.
        log_path: Combined stdout/stderr log path.
        environment: Optional complete child-process environment.

    Returns:
        Command, timing, return-code, and log provenance.
    """

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_utc = utc_now()
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=None if environment is None else dict(environment),
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        returncode = process.wait()
    record = {
        "command": list(command),
        "started_utc": started_utc,
        "ended_utc": utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "return_code": returncode,
        "log": str(log_path),
        "log_sha256": sha256_file(log_path),
    }
    if returncode != 0:
        raise RuntimeError(f"Command failed with status {returncode}: {' '.join(command)}")
    return record


def _fsl_runtime_environment(bet: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve and freeze the FSL runtime required by a BET wrapper.

    Args:
        bet: Resolved BET executable or site wrapper path.

    Returns:
        Complete subprocess environment and FSL provenance record.

    Raises:
        FileNotFoundError: No complete FSL installation can be resolved from
            the current environment or configured BET wrapper.
    """

    bet_path = Path(bet)
    candidates: list[Path] = []
    configured_root = os.environ.get("FSLDIR")
    if configured_root:
        candidates.append(Path(configured_root))
    try:
        wrapper_text = bet_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        wrapper_text = ""
    for target in re.findall(r"(?m)^\s*(/[^\s\"']+/bin/bet)(?:\s|$)", wrapper_text):
        candidates.append(Path(target).parent.parent)
    candidates.append(bet_path.parent.parent)
    required_relative = (
        Path("bin/bet"),
        Path("bin/remove_ext"),
        Path("bin/bet2"),
        Path("bin/fslstats"),
        Path("bin/fast"),
        Path("bin/fslmaths"),
        Path("bin/standard_space_roi"),
        Path("etc/fslconf/fsl.sh"),
    )
    fsldir = next(
        (
            candidate
            for candidate in candidates
            if all((candidate / relative).is_file() for relative in required_relative)
            and (candidate / "data/standard").is_dir()
        ),
        None,
    )
    if fsldir is None:
        raise FileNotFoundError(f"Could not resolve a complete FSL installation from BET wrapper: {bet_path}")
    search_roots = [fsldir / "share/fsl/bin", fsldir / "bin"]
    search_path = os.pathsep.join(
        [str(path) for path in search_roots if path.is_dir()] + [os.environ.get("PATH", "")]
    )
    environment = {
        **os.environ,
        "FSLDIR": str(fsldir),
        "FSLOUTPUTTYPE": "NIFTI_GZ",
        "FSLMULTIFILEQUIT": "TRUE",
        "FSLTCLSH": str(fsldir / "bin/fsltclsh"),
        "FSLWISH": str(fsldir / "bin/fslwish"),
        "FSL_LOAD_NIFTI_EXTENSIONS": "0",
        "FSL_SKIP_GLOBAL": "0",
        "PATH": search_path,
    }
    version_path = fsldir / "etc/fslversion"
    provenance = {
        "configured_bet": file_identity(bet_path),
        "fsldir": str(fsldir),
        "fsl_version": version_path.read_text(encoding="utf-8").strip() if version_path.is_file() else None,
        "required_tools": {
            relative.name: file_identity(fsldir / relative) for relative in required_relative
        },
        "environment": {
            key: environment[key]
            for key in (
                "FSLDIR",
                "FSLOUTPUTTYPE",
                "FSLMULTIFILEQUIT",
                "FSLTCLSH",
                "FSLWISH",
                "FSL_LOAD_NIFTI_EXTENSIONS",
                "FSL_SKIP_GLOBAL",
                "PATH",
            )
        },
    }
    return environment, provenance


def prepare_csm(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Run the approved one-time echo-1 BART ecalib CSM generation.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed shared native/LR CSM manifest.
    """

    source = _require_complete(root, "source")
    output = root / "preparation" / "csm"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    echo1 = Path(source["echoes"][0]["path"])
    virtual_coils = int(validated["virtual_coils"])
    calibration_base = output / "native_echo-01_calibration_kspace"
    calibration_record = _stream_npy_to_cfl(
        echo1, calibration_base, virtual_coils=virtual_coils
    )
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    maps_base = output / "native" / "coil_sens"
    maps_base.parent.mkdir(parents=True, exist_ok=True)
    command = [
        bart,
        "ecalib",
        "-m",
        "1",
        "-c",
        f"{float(config['csm']['ecalib_crop']):.12g}",
        "-r",
        "250:32:32",
        str(calibration_base),
        str(maps_base),
    ]
    run = _run_logged(command, output / "ecalib.log")
    if read_shape(maps_base)[:5] != (*NATIVE_MATRIX, virtual_coils, 1):
        raise ValueError(f"ecalib maps have unexpected shape {read_shape(maps_base)}.")
    maps = open_cfl(maps_base)
    if not np.isfinite(maps).all():
        raise ValueError("ecalib maps contain non-finite values.")
    rss_squared = np.zeros(NATIVE_MATRIX, dtype=np.float32)
    for coil in range(virtual_coils):
        sensitivity = np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()
        rss_squared += np.abs(sensitivity).astype(np.float32) ** 2
    rss = np.sqrt(rss_squared)
    support = rss > 1e-6
    if not np.any(support):
        raise ValueError("ecalib maps contain no supported voxels.")
    maximum_rss_error = float(np.max(np.abs(rss[support] - 1.0)))
    if maximum_rss_error > 5e-3:
        raise ValueError(f"ecalib CSM RSS normalization failed: {maximum_rss_error:g}.")
    low_base = output / "lin_low_resolution" / "coil_sens"
    low_base.parent.mkdir(parents=True, exist_ok=True)
    resample_sensitivity_maps(maps_base, low_base, target_lin_par=(148, 72))
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "csm",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "shared_across_echoes": True,
        "calibration_echo": 1,
        "calibration_te_s": ECHO_TIMES_S[0],
        "calibration_region_ro_lin_par": [250, 32, 32],
        "calibration_kspace": calibration_record,
        "ecalib": run,
        "native": cfl_record(maps_base),
        "lin_low_resolution": cfl_record(low_base),
        "native_rss_normalization": {
            "support_threshold": 1e-6,
            "support_voxel_count": int(np.count_nonzero(support)),
            "maximum_absolute_error_from_one": maximum_rss_error,
        },
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _sense_direct_reference(no_wave: np.ndarray, maps_base: Path, *, workers: int) -> np.ndarray:
    """Build a complex SENSE-combined direct-FFT reference with shared CSMs.

    Args:
        no_wave: Case-matched no-Wave k-space in RO/LIN/PAR/COIL order.
        maps_base: Case-matched shared CSM BART basename.
        workers: Maximum SciPy FFT worker count.

    Returns:
        Finite complex64 direct-FFT reference image.
    """

    maps = open_cfl(maps_base)
    expected = (*no_wave.shape[:3], no_wave.shape[3], 1)
    if read_shape(maps_base)[:5] != expected:
        raise ValueError(f"CSM shape {read_shape(maps_base)} does not match {expected}.")
    numerator = np.zeros(no_wave.shape[:3], dtype=np.complex64)
    denominator = np.zeros(no_wave.shape[:3], dtype=np.float32)
    for coil in range(no_wave.shape[3]):
        image = centered_fftn(no_wave[..., coil], axes=(0, 1, 2), inverse=True, workers=workers)
        sensitivity = np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()
        numerator += np.conj(sensitivity) * image
        denominator += np.abs(sensitivity).astype(np.float32) ** 2
    support = denominator > 1e-8
    reference = np.zeros_like(numerator)
    reference[support] = numerator[support] / denominator[support]
    if not np.isfinite(reference).all() or not np.any(reference):
        raise ValueError("Complex direct-FFT reference is invalid.")
    return reference


def _configured_array_axis_convention(validated: Mapping[str, Any]) -> str:
    """Return the NIfTI array-axis convention selected by the configuration.

    Args:
        validated: Resolved configuration metadata from ``load_config``.

    Returns:
        Configured convention name; the legacy convention when none is set.
    """

    return str(validated.get(NIFTI_ARRAY_AXIS_CONVENTION_FIELD, LEGACY_NIFTI_ARRAY_AXIS_CONVENTION))


def _recorded_array_axis_convention(geometry: Mapping[str, Any]) -> str:
    """Return the NIfTI array-axis convention recorded in one geometry record.

    Args:
        geometry: ``nifti_geometry``/``nifti_orientation`` record or the
            references ``orientation_policy``.

    Returns:
        Recorded convention name. Records written before the convention was
        introduced carry no ``array_axis_convention`` key and are legacy.
    """

    return str(geometry.get("array_axis_convention", LEGACY_NIFTI_ARRAY_AXIS_CONVENTION))


def _require_array_axis_convention(
    geometry: Mapping[str, Any], validated: Mapping[str, Any], *, context: str
) -> None:
    """Refuse to resume or consume outputs written under another convention.

    Args:
        geometry: Recorded geometry record of an existing artifact.
        validated: Resolved configuration metadata.
        context: Human-readable artifact description for the error message.

    Returns:
        None when the recorded and configured conventions agree.

    Raises:
        ValueError: If the recorded convention differs from the configured one.
    """

    recorded = _recorded_array_axis_convention(geometry)
    configured = _configured_array_axis_convention(validated)
    if recorded != configured:
        raise ValueError(
            f"{context} was written with the '{recorded}' GRE NIfTI array-axis convention, but the "
            f"configuration selects '{configured}'. Existing outputs are never re-oriented; use a "
            f"new run root (or restore {NIFTI_ARRAY_AXIS_CONVENTION_FIELD}) instead."
        )


def _gre_nifti_geometry(
    config: Mapping[str, Any],
    shape: tuple[int, int, int],
    *,
    convention: str = LEGACY_NIFTI_ARRAY_AXIS_CONVENTION,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build GRE logical and canonical-RAS geometry without resampling.

    Args:
        config: Validated private workflow configuration.
        shape: Target logical image shape.
        convention: NIfTI array-axis convention. The legacy default returns
            exactly the historical record (no ``array_axis_convention`` key).
            The product AdjGre convention records its name and requires a
            DICOM orientation check of every exported reference.

    Returns:
        Logical affine, canonical-RAS affine, and orientation diagnostics.

    Raises:
        ValueError: If the convention is unknown or the affine is not RAS-able.
    """

    import nibabel as nib

    if convention not in GRE_AFFINE_AXIS_FLIPS_BY_CONVENTION:
        raise ValueError(f"Unknown GRE NIfTI array-axis convention: {convention!r}")
    affine_axis_flips = GRE_AFFINE_AXIS_FLIPS_BY_CONVENTION[convention]
    upstream = _load_upstream_gre_module()
    from utils.nifti_export_twix import make_nifti_affine_from_twix

    logical_affine, voxel, info = make_nifti_affine_from_twix(
        twix_file=Path(str(config["inputs"]["measured_wave_twix"])).expanduser().resolve(),
        scan_index=-1,
        npy_shape=shape,
        twix_array_axis_roles=GRE_LOGICAL_AXIS_ROLES,
        twix_array_axis_flips=affine_axis_flips,
        twix_coord_system="LPS",
        twix_inplane_rot_sign=-1.0,
        twix_use_fov_for_voxel_size=True,
        twix_fov_override={"readout": 220.0, "phase": 220.0, "slice": 180.0},
    )
    del upstream
    logical_orientation = nib.orientations.io_orientation(logical_affine)
    ras_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    logical_to_ras = nib.orientations.ornt_transform(logical_orientation, ras_orientation)
    ras_to_logical = nib.orientations.ornt_transform(ras_orientation, logical_orientation)
    canonical_affine = logical_affine @ nib.orientations.inv_ornt_aff(logical_to_ras, shape)
    canonical_shape = tuple(int(shape[index]) for index in np.argsort(logical_to_ras[:, 0]))
    if tuple(nib.aff2axcodes(canonical_affine)) != ("R", "A", "S"):
        raise ValueError("GRE NIfTI geometry could not be canonicalized to RAS.")
    geometry = {
        "orientation_policy_version": GRE_ORIENTATION_POLICY_VERSION,
        "sequence_family": "GRE",
        "compatibility_scope": "GRE-specific; MPRAGE orientation policy is unchanged",
        "logical_axis_roles": list(GRE_LOGICAL_AXIS_ROLES),
        "affine_axis_flips": list(affine_axis_flips),
        "logical_shape": list(shape),
        "canonical_ras_shape": list(canonical_shape),
        "logical_affine": logical_affine.tolist(),
        "canonical_ras_affine": canonical_affine.tolist(),
        "logical_orientation_codes": list(nib.aff2axcodes(logical_affine)),
        "canonical_orientation_codes": ["R", "A", "S"],
        "logical_to_canonical_ras_transform": logical_to_ras.tolist(),
        "canonical_ras_to_logical_transform": ras_to_logical.tolist(),
        "voxel_size_mm_logical_axes": list(voxel),
        "twix_geometry": info,
        "validation": {
            "basis": "GRE source DICOM comparison",
            "opposite_all_three_physical_directions_rejected": True,
            "interpolation_during_orientation_transform": False,
        },
    }
    if convention != LEGACY_NIFTI_ARRAY_AXIS_CONVENTION:
        # The legacy record above (including its incorrect rejection claim) is
        # kept verbatim for legacy runs because export signatures hash it.
        geometry["array_axis_convention"] = convention
        geometry["validation"] = {
            "basis": "world-space NCC of every exported reference against the same-echo scanner DICOM",
            "all_eight_axis_reversals_compared": True,
            "minimum_ncc": GRE_DICOM_ORIENTATION_MIN_NCC,
            "minimum_margin_over_other_reversals": GRE_DICOM_ORIENTATION_MIN_MARGIN,
            "per_echo_record": "dicom_orientation_check",
            "interpolation_during_orientation_transform": False,
        }
    return logical_affine, canonical_affine, geometry


def _apply_orientation(array: np.ndarray, transform: Sequence[Sequence[float]]) -> np.ndarray:
    """Apply one lossless permutation/reversal orientation transform.

    Args:
        array: Three-dimensional logical or canonical image array.
        transform: nibabel orientation transform rows.

    Returns:
        Contiguous reoriented array with unchanged voxel values.
    """

    import nibabel as nib

    values = np.asarray(array)
    if values.ndim != 3:
        raise ValueError(f"Orientation transform requires a 3-D array, got {values.shape}.")
    oriented = nib.orientations.apply_orientation(values, np.asarray(transform, dtype=float))
    return np.ascontiguousarray(oriented)


def _write_case_echo_reference(
    echo_source: Mapping[str, Any],
    case: Any,
    maps_base: Path,
    echo_dir: Path,
    *,
    echo_index: int,
    geometry: Mapping[str, Any],
    canonical_affine: np.ndarray,
    workers: int,
    dicom_reference: tuple[Path, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Write the complex direct-FFT reference(s) of one case and echo.

    With an independent-noise split the primary reference is built from the
    reference source b; the test source a (used for every reconstruction
    input) also yields the shared-noise reference of the historical design.

    Args:
        echo_source: One echo record of the source manifest.
        case: ``GreCase`` whose native-to-case crop is applied in k-space.
        maps_base: Case-grid CSM BART basename.
        echo_dir: New output directory for this case and echo.
        echo_index: Zero-based echo index.
        geometry: GRE NIfTI geometry record of the case grid.
        canonical_affine: Canonical-RAS affine of the case grid.
        workers: Maximum SciPy FFT worker count.
        dicom_reference: Same-echo scanner DICOM path, volume, and affine for
            the orientation check, or ``None`` (legacy convention).

    Returns:
        Reference record with hash-bound complex, magnitude, and phase files.

    Raises:
        ValueError: If a DICOM orientation check is requested and fails; it
            runs before any file of this echo is written.
    """

    import nibabel as nib

    split = echo_source.get("independent_reference")
    reference_path = split["path"] if split is not None else echo_source["path"]
    native = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    reference = _sense_direct_reference(crop_native_for_case(native, case), maps_base, workers=workers)
    magnitude_ras = _apply_orientation(
        np.abs(reference).astype(np.float32),
        geometry["logical_to_canonical_ras_transform"],
    )
    phase_ras = _apply_orientation(
        np.angle(reference).astype(np.float32),
        geometry["logical_to_canonical_ras_transform"],
    )
    dicom_check = None
    if dicom_reference is not None:
        dicom_path, dicom_volume, dicom_affine = dicom_reference
        dicom_check = {
            "dicom": file_identity(dicom_path),
            **_dicom_orientation_check(magnitude_ras, canonical_affine, dicom_volume, dicom_affine),
        }
    echo_dir.mkdir(parents=True, exist_ok=True)
    complex_path = echo_dir / "direct_fft_complex.npy"
    np.save(complex_path, reference, allow_pickle=False)
    magnitude_path = echo_dir / "direct_fft_magnitude.nii.gz"
    phase_path = echo_dir / "direct_fft_phase.nii.gz"
    nib.save(nib.Nifti1Image(magnitude_ras, canonical_affine), magnitude_path)
    nib.save(nib.Nifti1Image(phase_ras, canonical_affine), phase_path)
    record = {
        "echo": echo_index + 1,
        "te_s": ECHO_TIMES_S[echo_index],
        "complex": file_identity(complex_path),
        "magnitude_nifti": file_identity(magnitude_path),
        "phase_nifti": file_identity(phase_path),
        "nifti_orientation": geometry,
    }
    if dicom_check is not None:
        record["dicom_orientation_check"] = dicom_check
    if split is not None:
        test_source = np.load(echo_source["path"], mmap_mode="r", allow_pickle=False)
        shared = _sense_direct_reference(crop_native_for_case(test_source, case), maps_base, workers=workers)
        shared_path = echo_dir / "shared_noise_direct_fft_complex.npy"
        np.save(shared_path, shared, allow_pickle=False)
        record["reference_source"] = "independent_noise_reference_kspace"
        record["shared_noise_reference"] = {
            "complex": file_identity(shared_path),
            "source": "test source; its noise is shared with every reconstruction input",
        }
    return record


def prepare_references(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Create complex native and LR direct-FFT references for both echoes.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed per-case and per-echo reference manifest. Under the product
        AdjGre convention every echo record carries ``dicom_orientation_check``.

    Raises:
        ValueError: If an existing references manifest records another NIfTI
            array-axis convention, or a product-convention reference fails the
            scanner-DICOM orientation check (checked before its NIfTI is written).
    """

    source = _require_complete(root, "source")
    csm = _require_complete(root, "csm")
    output = root / "preparation" / "references"
    convention = _configured_array_axis_convention(validated)
    if (output / "manifest.json").is_file():
        existing = load_json(output / "manifest.json", "existing references manifest")
        _require_array_axis_convention(
            existing.get("orientation_policy", {}), validated, context=f"The references in {output}"
        )
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None and reusable.get("orientation_policy_version") == GRE_ORIENTATION_POLICY_VERSION:
        return reusable
    # Product-convention references are verified against the same-echo
    # scanner DICOM; the legacy convention is known to fail this check.
    dicom_references = (
        {}
        if convention == LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
        else {index + 1: _echo_dicom_reference(root, index + 1) for index in range(len(ECHO_IDS))}
    )
    workers = int(config["runtime"]["fft_workers"])
    records = {}
    active_cases = case_definitions(include_native_r3x3=True)
    for case_id in validated["case_ids"]:
        case = active_cases[case_id]
        maps_record = csm["lin_low_resolution"] if case_id == "lin_low_resolution_r3x2" else csm["native"]
        maps_base = Path(maps_record["base"])
        _, canonical_affine, geometry = _gre_nifti_geometry(
            config, case.matrix_ro_lin_par, convention=convention
        )
        case_echoes = {
            echo_id: _write_case_echo_reference(
                source["echoes"][echo_index],
                case,
                maps_base,
                output / case_id / echo_id,
                echo_index=echo_index,
                geometry=geometry,
                canonical_affine=canonical_affine,
                workers=workers,
                dicom_reference=dicom_references.get(echo_index + 1),
            )
            for echo_index, echo_id in enumerate(ECHO_IDS)
        }
        records[case_id] = {"geometry": case.to_json(), "nifti_geometry": geometry, "echoes": case_echoes}
    orientation_policy = {
        "sequence_family": "GRE",
        "logical_axis_roles": list(GRE_LOGICAL_AXIS_ROLES),
        "affine_axis_flips": list(GRE_AFFINE_AXIS_FLIPS_BY_CONVENTION[convention]),
        "stored_nifti_orientation": "RAS",
        "voxel_reordering": "lossless permutation and reversal without interpolation",
        "mprage_policy_modified": False,
    }
    if convention != LEGACY_NIFTI_ARRAY_AXIS_CONVENTION:
        orientation_policy["array_axis_convention"] = convention
        orientation_policy["dicom_orientation_verified"] = True
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "references",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "orientation_policy_version": GRE_ORIENTATION_POLICY_VERSION,
        "orientation_policy": orientation_policy,
        "combination": "complex SENSE combination with one shared echo-1-derived CSM",
        "cases": records,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _dilate_mask_anterior(mask: np.ndarray) -> np.ndarray:
    """Expand a canonical-RAS mask by exactly one voxel toward anterior.

    Args:
        mask: Three-dimensional binary mask whose axis 1 increases toward anterior.

    Returns:
        Boolean mask containing the original support and its one-voxel A shift.
    """

    values = np.asarray(mask, dtype=bool)
    if values.ndim != 3:
        raise ValueError("Anterior mask dilation requires a three-dimensional mask.")
    expanded = values.copy()
    expanded[:, 1:, :] |= values[:, :-1, :]
    return expanded


def prepare_brain_mask_candidate(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    root: Path,
    *,
    source_manifest_path: Path | None,
) -> dict[str, Any]:
    """Map a previously approved same-subject mask to the GRE reference.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        source_manifest_path: Manifest for the previously reviewed MPRAGE mask.

    Returns:
        Candidate manifest requiring explicit visual approval on the GRE image.
    """

    import nibabel as nib
    from nibabel.processing import resample_from_to
    from prepare_reference_brain_mask import make_mask_qc

    references = _require_complete(root, "references")
    if references.get("orientation_policy_version") != GRE_ORIENTATION_POLICY_VERSION:
        raise ValueError("References use the legacy GRE orientation; rerun the references stage first.")
    orientation = references["cases"]["native_r3x1"]["nifti_geometry"]
    input_path = Path(references["cases"]["native_r3x1"]["echoes"]["echo-01"]["magnitude_nifti"]["path"])
    output = root / "preparation" / "brain_mask"
    if source_manifest_path is None:
        raise ValueError("prepare-brain-mask requires --brain-mask-source-manifest.")
    source_manifest_path = source_manifest_path.expanduser().resolve()
    reusable = _reuse_completed_operation(
        output / "manifest.json",
        validated,
        allowed_statuses=("candidate_awaiting_user_approval", "complete"),
    )
    if (
        reusable is not None
        and reusable.get("candidate_grid_version") == GRE_BRAIN_MASK_CANDIDATE_GRID_VERSION
        and reusable.get("source_approved_mask_manifest", {}).get("path")
        == str(source_manifest_path)
    ):
        return reusable
    source_manifest = load_json(source_manifest_path, "previously approved brain-mask manifest")
    approval = source_manifest.get("approval", {})
    if (
        source_manifest.get("status") != "approved_for_metrics"
        or approval.get("mask_boundary_visually_approved") is not True
        or approval.get("left_right_orientation_visually_approved") is not True
    ):
        raise ValueError("The source brain-mask manifest does not record boundary and LR approval.")
    source_record = source_manifest.get("brain_mask", {})
    recorded_source = Path(str(source_record.get("path", ""))).expanduser()
    relocated_source = source_manifest_path.parent / recorded_source.name
    source_candidates = [relocated_source, recorded_source]
    source_mask_path = next((path for path in source_candidates if path.is_file()), None)
    if source_mask_path is None:
        raise FileNotFoundError(
            f"Approved source mask was not found at either {recorded_source} or {relocated_source}."
        )
    recorded_hash = source_record.get("sha256")
    if not isinstance(recorded_hash, str) or sha256_file(source_mask_path) != recorded_hash:
        raise ValueError("The approved source mask does not match its manifest SHA-256.")

    source_image = nib.load(str(input_path))
    if tuple(nib.aff2axcodes(source_image.affine)) != ("R", "A", "S"):
        raise ValueError("GRE mask target must use the validated canonical RAS orientation.")
    prior_mask_image = nib.load(str(source_mask_path))
    if tuple(nib.aff2axcodes(prior_mask_image.affine)) != ("R", "A", "S"):
        raise ValueError("Previously approved source mask must use canonical RAS orientation.")
    prior_values = np.asarray(prior_mask_image.dataobj)
    if (
        prior_values.ndim != 3
        or not np.isfinite(prior_values).all()
        or not np.all((prior_values == 0) | (prior_values == 1))
        or not np.any(prior_values)
    ):
        raise ValueError("Previously approved source mask must be a nonempty finite binary 3D image.")

    magnitude = np.asarray(source_image.dataobj)
    voxel_volume_ml = float(np.prod(source_image.header.get_zooms()[:3]) / 1000.0)
    mapped_image = resample_from_to(
        prior_mask_image,
        (source_image.shape, source_image.affine),
        order=0,
        mode="constant",
        cval=0.0,
    )
    base_mask = np.asarray(mapped_image.dataobj) > 0.5
    base_mask_voxels = int(base_mask.sum())
    if (
        base_mask.shape != NATIVE_MATRIX
        or base_mask_voxels <= 0
        or base_mask_voxels >= base_mask.size
    ):
        raise ValueError("Resampled prior mask has invalid GRE geometry or support.")
    source_volume_ml = int(np.count_nonzero(prior_values)) * float(
        np.prod(prior_mask_image.header.get_zooms()[:3]) / 1000.0
    )
    base_volume_ml = base_mask_voxels * voxel_volume_ml
    relative_volume_change = base_volume_ml / source_volume_ml - 1.0
    if not math.isfinite(relative_volume_change) or abs(relative_volume_change) > 0.05:
        raise ValueError(
            "Resampling changed approved-mask physical volume by more than 5%; "
            "verify cross-sequence geometry before proceeding."
        )
    anterior_d1_mask = _dilate_mask_anterior(base_mask)
    candidate_specs = (
        (
            GRE_PRIOR_MASK_CANDIDATE_ID,
            base_mask,
            {"kind": "none"},
        ),
        (
            GRE_PRIOR_MASK_ANTERIOR_D1_CANDIDATE_ID,
            anterior_d1_mask,
            {
                "kind": "directional_dilation",
                "direction": "anterior in canonical RAS",
                "distance_voxels": 1,
                "distance_mm": float(source_image.header.get_zooms()[1]),
                "shift_axis_only": True,
            },
        ),
    )
    candidates = {}
    for candidate_id, mask, postprocessing in candidate_specs:
        candidate_dir = output / "candidates" / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        mask_path = candidate_dir / "brain_mask_resampled_to_gre_ras.nii.gz"
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), source_image.affine), mask_path)
        qc_path = output / "qc" / f"brain_mask_candidate_{candidate_id}_overlay.png"
        qc_path.parent.mkdir(parents=True, exist_ok=True)
        qc = make_mask_qc(magnitude, mask, qc_path)
        mask_voxels = int(mask.sum())
        mapped_volume_ml = mask_voxels * voxel_volume_ml
        boundary_counts = {
            "x_min_left": int(mask[0, :, :].sum()),
            "x_max_right": int(mask[-1, :, :].sum()),
            "y_min_posterior": int(mask[:, 0, :].sum()),
            "y_max_anterior": int(mask[:, -1, :].sum()),
            "z_min_inferior": int(mask[:, :, 0].sum()),
            "z_max_superior": int(mask[:, :, -1].sum()),
        }
        candidates[candidate_id] = {
            "candidate_id": candidate_id,
            "method": "nearest-neighbor physical-space resampling of an approved same-subject MPRAGE mask",
            "postprocessing": postprocessing,
            "candidate_mask": {
                **file_identity(mask_path),
                "voxel_count": mask_voxels,
                "mask_fraction": float(mask.mean()),
                "volume_ml": mapped_volume_ml,
                "boundary_voxel_counts": boundary_counts,
            },
            "source_mask_volume_ml": source_volume_ml,
            "relative_volume_change": mapped_volume_ml / source_volume_ml - 1.0,
            "qc_figure": {**file_identity(qc_path), **qc},
        }
    manifest = {
        "format_version": 1,
        "status": "candidate_awaiting_user_approval",
        "operation": "brain_mask",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "candidate_grid_version": GRE_BRAIN_MASK_CANDIDATE_GRID_VERSION,
        "candidate_ids": list(candidates),
        "candidates": candidates,
        "candidate_method": {
            "name": "approved_same_subject_mprage_mask_resampled_to_gre",
            "interpolation": "nearest neighbor in scanner physical coordinates",
            "original_reference_modified": False,
            "source_mask_modified": False,
            "ordinary_bet_threshold_sweep_rejected": True,
            "fsl_bet_B_rejected": True,
            "fsl_bet_B_rejection_reason": (
                "BET -B crashed in its recursive robust-center pass and FAST returned an essentially unity bias field."
            ),
        },
        "input": file_identity(input_path),
        "source_approved_mask_manifest": file_identity(source_manifest_path),
        "source_approved_mask": file_identity(source_mask_path),
        "source_approval": approval,
        "orientation": orientation,
        "qc_implementation": file_identity(SCRIPT_ROOT / "prepare_reference_brain_mask.py"),
        "approved": False,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _enhanced_dicom_volume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a multi-frame enhanced MR DICOM with its scanner geometry.

    Args:
        path: Enhanced MR Image Storage file with per-frame plane positions.

    Returns:
        Float32 volume in (column, row, frame) order with frames sorted along
        the slice normal, and its voxel-to-RAS affine.
    """

    import pydicom

    dataset = pydicom.dcmread(str(path))
    frames = dataset.PerFrameFunctionalGroupsSequence
    shared = dataset.SharedFunctionalGroupsSequence[0]

    def group(name: str) -> Any:
        """Return a functional group from the shared or first per-frame items."""

        return getattr(shared, name, None) or getattr(frames[0], name)

    orientation = np.asarray(group("PlaneOrientationSequence")[0].ImageOrientationPatient, dtype=float)
    spacing = np.asarray(group("PixelMeasuresSequence")[0].PixelSpacing, dtype=float)
    positions = np.asarray([frame.PlanePositionSequence[0].ImagePositionPatient for frame in frames], float)
    row_direction, column_direction = orientation[:3], orientation[3:]
    order = np.argsort(positions @ np.cross(row_direction, column_direction))
    pixels = np.asarray(dataset.pixel_array, dtype=np.float32)[order]
    positions = positions[order]
    affine = np.eye(4)
    affine[:3, 0] = row_direction * spacing[1]
    affine[:3, 1] = column_direction * spacing[0]
    affine[:3, 2] = (positions[-1] - positions[0]) / max(len(positions) - 1, 1)
    affine[:3, 3] = positions[0]
    # DICOM patient coordinates are LPS; NIfTI world coordinates are RAS.
    return np.transpose(pixels, (2, 1, 0)), np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


def _world_ncc(
    reference: np.ndarray, reference_affine: np.ndarray, volume: np.ndarray, volume_affine: np.ndarray
) -> float:
    """Correlate two images at the world positions of the reference voxels.

    Args:
        reference: Reference magnitude array.
        reference_affine: Reference voxel-to-world affine.
        volume: Second magnitude array, linearly interpolated.
        volume_affine: Second voxel-to-world affine.

    Returns:
        Normalized cross-correlation over reference voxels inside the volume.
    """

    from scipy.ndimage import map_coordinates

    grid = np.stack(np.meshgrid(*[np.arange(n) for n in reference.shape], indexing="ij"), -1).reshape(-1, 3)
    world = grid @ reference_affine[:3, :3].T + reference_affine[:3, 3]
    voxels = (np.linalg.inv(volume_affine) @ np.c_[world, np.ones(len(world))].T)[:3]
    sampled = map_coordinates(volume, voxels, order=1, cval=0.0)
    inside = np.all((voxels >= 0) & (voxels <= (np.asarray(volume.shape)[:, None] - 1)), axis=0)
    first = np.asarray(reference, dtype=np.float64).reshape(-1)[inside]
    second = sampled[inside].astype(np.float64)
    first -= first.mean()
    second -= second.mean()
    return float(first @ second / np.sqrt((first @ first) * (second @ second)))


def _choose_synthstrip_orientation(
    reference: np.ndarray, reference_affine: np.ndarray, volume: np.ndarray, volume_affine: np.ndarray
) -> dict[str, Any]:
    """Decide whether the reference must be point-inverted before SynthStrip.

    The GRE NIfTI geometry reuses the measured-Wave axis convention. For the
    product source this can yield an image reflected in all three axes, which
    SynthStrip cannot segment. The scanner DICOM of the same acquisition fixes
    the true anatomy, so the orientation with the higher world-space
    correlation is used for SynthStrip only; the mask is mapped back.

    Args:
        reference: Canonical-RAS reference magnitude.
        reference_affine: Its affine.
        volume: Scanner DICOM magnitude of the same acquisition.
        volume_affine: Its voxel-to-RAS affine.

    Returns:
        Both correlations and ``reverse_all_axes``.

    Raises:
        ValueError: If neither orientation matches the DICOM convincingly.
    """

    as_is = _world_ncc(reference, reference_affine, volume, volume_affine)
    reversed_all = _world_ncc(reference[::-1, ::-1, ::-1], reference_affine, volume, volume_affine)
    if max(as_is, reversed_all) < 0.6 or abs(as_is - reversed_all) < 0.2:
        raise ValueError(
            f"SynthStrip orientation is ambiguous (DICOM NCC {as_is:.3f} as is, {reversed_all:.3f} reversed)."
        )
    return {
        "dicom_ncc_as_is": as_is,
        "dicom_ncc_all_axes_reversed": reversed_all,
        "reverse_all_axes": reversed_all > as_is,
    }


def _echo_dicom_reference(root: Path, echo: int) -> tuple[Path, np.ndarray, np.ndarray]:
    """Load the first validated scanner DICOM reference of one echo.

    Args:
        root: Run root whose metadata stage recorded ``dicom_references``.
        echo: One-based echo number.

    Returns:
        DICOM path, its magnitude volume, and its voxel-to-RAS affine.

    Raises:
        ValueError: If metadata validation is incomplete or lists no such echo.
    """

    metadata = load_json(root / "metadata" / "manifest.json", "metadata manifest")
    if metadata.get("status") != "complete":
        raise ValueError("The DICOM orientation check requires completed metadata validation.")
    record = next((item for item in metadata.get("dicom_references", []) if item["echo"] == echo), None)
    if record is None:
        raise ValueError(f"Metadata lists no scanner DICOM reference for echo {echo}.")
    path = Path(record["path"])
    volume, affine = _enhanced_dicom_volume(path)
    return path, volume, affine


def _dicom_orientation_check(
    reference: np.ndarray, reference_affine: np.ndarray, volume: np.ndarray, volume_affine: np.ndarray
) -> dict[str, Any]:
    """Verify a canonical-RAS reference against the scanner DICOM in world space.

    Every combination of reversing the three stored array axes (the stored
    image itself, three single-axis, three two-axis reversals, and the point
    inversion) is correlated with the DICOM at the reference voxel positions.
    The stored image must be the best match by a fixed margin.

    Args:
        reference: Canonical-RAS reference magnitude as it will be exported.
        reference_affine: Its affine.
        volume: Scanner DICOM magnitude of the same acquisition and echo.
        volume_affine: Its voxel-to-RAS affine.

    Returns:
        JSON-native record with the NCC of every reversal, keyed ``none``,
        ``x``, ``y``, ``z``, ``xy``, ``xz``, ``yz``, ``xyz``, the closest
        alternative, the thresholds, and ``passed`` (always true on return).

    Raises:
        ValueError: If the stored orientation is not the convincing best match.
    """

    ncc = {}
    for flips in itertools.product((False, True), repeat=3):
        label = "".join(axis for axis, flipped in zip("xyz", flips) if flipped) or "none"
        view = reference[tuple(slice(None, None, -1) if flipped else slice(None) for flipped in flips)]
        ncc[label] = _world_ncc(view, reference_affine, volume, volume_affine)
    alternative = max((label for label in ncc if label != "none"), key=ncc.__getitem__)
    record = {
        "method": "world-space NCC of all eight canonical-axis reversals against the scanner DICOM",
        "ncc_by_canonical_axis_reversal": ncc,
        "dicom_ncc_as_stored": ncc["none"],
        "closest_alternative_reversal": alternative,
        "closest_alternative_ncc": ncc[alternative],
        "minimum_ncc": GRE_DICOM_ORIENTATION_MIN_NCC,
        "minimum_margin": GRE_DICOM_ORIENTATION_MIN_MARGIN,
    }
    if (
        ncc["none"] < GRE_DICOM_ORIENTATION_MIN_NCC
        or ncc["none"] - ncc[alternative] < GRE_DICOM_ORIENTATION_MIN_MARGIN
    ):
        rounded = {label: round(value, 3) for label, value in ncc.items()}
        raise ValueError(
            "GRE NIfTI orientation does not match the scanner DICOM (world NCC by reversed "
            f"canonical axes: {rounded}); refusing to export a mis-oriented reference."
        )
    return {**record, "passed": True}


def prepare_synthstrip_brain_mask_candidate(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Create a SynthStrip brain-mask candidate awaiting explicit user approval.

    The candidate is computed by FreeSurfer ``mri_synthstrip`` on the canonical
    RAS magnitude NIfTI of the native echo-1 reference. The mask is used only
    for metrics; ``approve-brain-mask`` freezes it after visual review. Under
    the legacy GRE NIfTI convention the reference may be point-inverted, so
    SynthStrip then runs on a reversed copy and the mask is reversed back.
    Under the DICOM-verified product AdjGre convention the reference must
    already match the DICOM as stored.

    Args:
        config: Validated private workflow configuration (format version 4).
        validated: Resolved configuration metadata with SynthStrip settings.
        root: Confirmed experiment run root.

    Returns:
        Candidate manifest with status ``candidate_awaiting_user_approval``, or
        the existing approved manifest when the stage already completed.

    Raises:
        RuntimeError: If ``mri_synthstrip`` fails or writes no mask.
        ValueError: If the mask is empty, full, or not on the reference grid;
            if the references use another NIfTI array-axis convention than
            configured; or if a product-convention reference would need the
            point-inversion workaround.
    """

    import nibabel as nib
    import shlex
    from prepare_reference_brain_mask import make_mask_qc

    settings = validated["brain_mask_settings"]
    references = _require_complete(root, "references")
    orientation = references["cases"]["native_r3x1"]["nifti_geometry"]
    _require_array_axis_convention(orientation, validated, context="The SynthStrip input reference")
    input_path = Path(references["cases"]["native_r3x1"]["echoes"]["echo-01"]["magnitude_nifti"]["path"])
    output = root / "preparation" / "brain_mask"
    reusable = _reuse_completed_operation(
        output / "manifest.json",
        validated,
        allowed_statuses=("candidate_awaiting_user_approval", "complete"),
    )
    if reusable is not None:
        return reusable
    candidate_id = "synthstrip"
    candidate_dir = output / "candidates" / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    mask_path = candidate_dir / "brain_mask_synthstrip_ras.nii.gz"
    reference_image = nib.load(str(input_path))
    reference_values = np.asarray(reference_image.dataobj, dtype=np.float32)
    dicom_path, dicom_volume, dicom_affine = _echo_dicom_reference(root, 1)
    orientation_check = {
        "dicom": file_identity(dicom_path),
        **_choose_synthstrip_orientation(reference_values, reference_image.affine, dicom_volume, dicom_affine),
    }
    del dicom_volume
    if (
        orientation_check["reverse_all_axes"]
        and _recorded_array_axis_convention(orientation) != LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
    ):
        raise ValueError(
            "The DICOM-verified GRE reference appears point-inverted at the SynthStrip stage "
            f"(DICOM NCC {orientation_check['dicom_ncc_as_is']:.3f} as stored, "
            f"{orientation_check['dicom_ncc_all_axes_reversed']:.3f} reversed); the legacy "
            "reversal workaround is reserved for the legacy convention."
        )
    synthstrip_input = input_path
    if orientation_check["reverse_all_axes"]:
        synthstrip_input = candidate_dir / "synthstrip_input_point_inverted_ras.nii.gz"
        nib.save(nib.Nifti1Image(reference_values[::-1, ::-1, ::-1], reference_image.affine), synthstrip_input)
    command = [
        "mri_synthstrip",
        "-i",
        str(synthstrip_input),
        "-m",
        str(mask_path),
        "-b",
        repr(float(settings["border_mm"])),
        "-t",
        str(int(settings["threads"])),
    ]
    # SynthStrip only runs inside a sourced FreeSurfer environment.
    script = (
        f"export FREESURFER_HOME={shlex.quote(settings['freesurfer_home'])}; "
        'source "$FREESURFER_HOME/SetUpFreeSurfer.sh" >/dev/null 2>&1; ' + shlex.join(command)
    )
    run = _run_logged(["bash", "-c", script], output / "synthstrip.log")
    if not mask_path.is_file():
        raise RuntimeError(f"mri_synthstrip wrote no mask; see {output / 'synthstrip.log'}")
    mask_image = nib.load(str(mask_path))
    mask = np.asarray(mask_image.dataobj) > 0.5
    if orientation_check["reverse_all_axes"]:
        mask = mask[::-1, ::-1, ::-1]
    if (
        mask.shape != reference_image.shape
        or not np.allclose(mask_image.affine, reference_image.affine, atol=1e-4)
        or not np.any(mask)
        or np.all(mask)
    ):
        raise ValueError("SynthStrip mask is empty, full, or off the reference grid.")
    binary_path = candidate_dir / "brain_mask_resampled_to_gre_ras.nii.gz"
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), reference_image.affine), binary_path)
    qc_path = output / "qc" / f"brain_mask_candidate_{candidate_id}_overlay.png"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc = make_mask_qc(np.asarray(reference_image.dataobj), mask, qc_path)
    voxel_volume_ml = float(np.prod(reference_image.header.get_zooms()[:3]) / 1000.0)
    candidates = {
        candidate_id: {
            "candidate_id": candidate_id,
            "method": "FreeSurfer mri_synthstrip on the native echo-1 R1 reference magnitude",
            "postprocessing": {"kind": "none", "synthstrip_border_mm": settings["border_mm"]},
            "candidate_mask": {
                **file_identity(binary_path),
                "voxel_count": int(mask.sum()),
                "mask_fraction": float(mask.mean()),
                "volume_ml": int(mask.sum()) * voxel_volume_ml,
            },
            "synthstrip_output": file_identity(mask_path),
            "qc_figure": {**file_identity(qc_path), **qc},
        }
    }
    manifest = {
        "format_version": 1,
        "status": "candidate_awaiting_user_approval",
        "operation": "brain_mask",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "candidate_grid_version": GRE_BRAIN_MASK_CANDIDATE_GRID_VERSION,
        "candidate_ids": [candidate_id],
        "candidates": candidates,
        "candidate_method": {
            "name": "synthstrip_on_r1_reference",
            "freesurfer_home": settings["freesurfer_home"],
            "command": run,
            "usage": "metrics only; never a reconstruction input",
            "input_orientation_check": orientation_check,
        },
        "input": file_identity(input_path),
        "orientation": orientation,
        "qc_implementation": file_identity(SCRIPT_ROOT / "prepare_reference_brain_mask.py"),
        "approved": False,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def approve_brain_mask(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    root: Path,
    *,
    reviewer: str,
    decision: str,
    candidate_id: str,
) -> dict[str, Any]:
    """Record the user's visual decision and freeze an approved mask.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        reviewer: Nonempty reviewer identity recorded in provenance.
        decision: Explicit approval decision.
        candidate_id: Explicit reviewed brain-mask candidate identifier.

    Returns:
        Completed approved-mask manifest.

    Raises:
        ValueError: If the decision, candidate, or recorded geometry (including
            its NIfTI array-axis convention) does not match the review contract.
    """

    import nibabel as nib

    manifest_path = root / "preparation" / "brain_mask" / "manifest.json"
    manifest = load_json(manifest_path, "brain mask candidate manifest")
    if manifest.get("status") != "candidate_awaiting_user_approval":
        raise ValueError("Brain mask is not awaiting a user decision.")
    if decision != "approve" or not reviewer.strip():
        raise ValueError("Only an explicit approve decision with reviewer identity can freeze the mask.")
    if manifest.get("candidate_grid_version") != GRE_BRAIN_MASK_CANDIDATE_GRID_VERSION:
        raise ValueError("Brain-mask approval requires the current reviewed candidate grid.")
    if candidate_id not in manifest.get("candidates", {}):
        raise ValueError(f"Select one reviewed brain-mask candidate from {manifest.get('candidate_ids', [])}.")
    selected = manifest["candidates"][candidate_id]
    source = Path(selected["candidate_mask"]["path"])
    if sha256_file(source) != selected["candidate_mask"]["sha256"]:
        raise ValueError("Brain mask candidate changed after QC generation.")
    orientation = manifest["orientation"]
    _require_array_axis_convention(orientation, validated, context="The brain-mask candidate")
    source_image = nib.load(str(source))
    source_values = (np.asarray(source_image.dataobj) > 0.5).astype(np.uint8)
    if tuple(nib.aff2axcodes(source_image.affine)) != ("R", "A", "S"):
        raise ValueError("Approved brain-mask candidate must be stored in canonical RAS orientation.")
    if list(source_values.shape) != orientation["canonical_ras_shape"]:
        raise ValueError("Brain-mask candidate shape differs from the recorded canonical-RAS geometry.")
    logical_values = _apply_orientation(
        source_values,
        orientation["canonical_ras_to_logical_transform"],
    ).astype(np.uint8, copy=False)
    if logical_values.shape != NATIVE_MATRIX or int(logical_values.sum()) != int(source_values.sum()):
        raise ValueError("Lossless brain-mask conversion back to GRE logical space failed.")
    approved_dir = manifest_path.parent / "approved"
    approved_dir.mkdir(parents=True, exist_ok=True)
    approved_ras = approved_dir / "brain_mask_native_ras.nii.gz"
    approved_logical = approved_dir / "brain_mask_native_logical.nii.gz"
    shutil.copy2(source, approved_ras)
    nib.save(
        nib.Nifti1Image(logical_values, np.asarray(orientation["logical_affine"], dtype=float)),
        approved_logical,
    )
    manifest.update(
        {
            "status": "complete",
            "approved": True,
            "approval": {
                "decision": decision,
                "reviewer": reviewer,
                "candidate_id": candidate_id,
                "candidate_method": selected["method"],
                "candidate_postprocessing": selected["postprocessing"],
                "reviewed_qc_figure": selected["qc_figure"],
                "recorded_utc": utc_now(),
            },
            "approved_mask": {
                **file_identity(approved_logical),
                "array_space": "GRE logical RO/LIN/PAR",
                "shape": list(logical_values.shape),
                "voxel_count": int(logical_values.sum()),
            },
            "approved_mask_canonical_ras": {
                **file_identity(approved_ras),
                "array_space": "canonical RAS",
                "shape": list(source_values.shape),
                "voxel_count": int(source_values.sum()),
            },
        }
    )
    write_json_atomic(manifest_path, manifest)
    return manifest


def reuse_approved_brain_mask(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Copy one hash-bound previously approved GRE mask into a new sweep.

    Args:
        config: Validated one-shot sweep configuration.
        validated: Resolved configuration metadata.
        root: Confirmed new experiment root.

    Returns:
        Completed local brain-mask manifest bound to the prior approval.

    Raises:
        ValueError: If the source approval, payload hash, geometry, or values differ.
    """
    import nibabel as nib

    binding = config["reused_brain_mask"]
    source_manifest_path = Path(str(binding["path"])).expanduser().resolve()
    if (
        not source_manifest_path.is_file()
        or sha256_file(source_manifest_path) != binding["sha256"]
    ):
        raise ValueError("Pinned approved GRE brain-mask manifest changed or disappeared.")
    source = load_json(source_manifest_path, "approved GRE brain-mask manifest")
    if source.get("status") != "complete" or source.get("approved") is not True:
        raise ValueError("Reused GRE brain-mask manifest is not explicitly approved.")
    record = source.get("approved_mask")
    if not isinstance(record, Mapping):
        raise ValueError("Reused GRE brain-mask manifest has no approved logical mask.")
    source_path = Path(str(record.get("path", ""))).expanduser().resolve()
    if not source_path.is_file() or sha256_file(source_path) != record.get("sha256"):
        raise ValueError("Reused approved GRE brain-mask payload changed or disappeared.")
    image = nib.load(str(source_path))
    values = np.asarray(image.dataobj)
    if (
        values.shape != NATIVE_MATRIX
        or not np.isfinite(values).all()
        or not np.all((values == 0) | (values == 1))
        or not np.any(values)
    ):
        raise ValueError("Reused GRE brain mask has invalid geometry or values.")

    output = root / "preparation" / "brain_mask"
    manifest_path = output / "manifest.json"
    reusable = _reuse_completed_operation(manifest_path, validated)
    if reusable is not None:
        return reusable
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "approved_brain_mask_native_logical.nii.gz"
    shutil.copy2(source_path, destination)
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "brain_mask",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "approved": True,
        "approval": source.get("approval"),
        "approved_mask": {
            **file_identity(destination),
            "array_space": "GRE logical RO/LIN/PAR",
            "shape": list(values.shape),
            "voxel_count": int(np.count_nonzero(values)),
        },
        "source_approved_manifest": file_identity(source_manifest_path),
        "source_approved_mask": file_identity(source_path),
        "reuse_policy": "byte-preserving copy of an already approved same-dataset GRE mask",
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _map_mask_to_lr(native_path: Path, output_path: Path) -> dict[str, Any]:
    """Map the frozen native mask to LR using affine-aware nearest neighbors.

    Args:
        native_path: Approved native-grid binary mask NIfTI.
        output_path: Destination LIN-low-resolution mask NIfTI.

    Returns:
        Hash, shape, and voxel-count record for the mapped mask.
    """

    import nibabel as nib
    from nibabel.processing import resample_from_to

    source = nib.load(str(native_path))
    target_shape = (250, 148, 72)
    target_affine = source.affine.copy()
    old_vector = source.affine[:3, 1].copy()
    old_center = source.affine @ np.array([(250 - 1) / 2, (250 - 1) / 2, (72 - 1) / 2, 1.0])
    target_affine[:3, 1] = old_vector * (250.0 / 148.0)
    target_center_index = np.array([(250 - 1) / 2, (148 - 1) / 2, (72 - 1) / 2])
    target_affine[:3, 3] = old_center[:3] - target_affine[:3, :3] @ target_center_index
    mapped = resample_from_to(source, (target_shape, target_affine), order=0)
    values = (np.asarray(mapped.dataobj) > 0.5).astype(np.uint8)
    nib.save(nib.Nifti1Image(values, target_affine), output_path)
    return {**file_identity(output_path), "shape": list(values.shape), "voxel_count": int(values.sum())}


def _load_reuse_manifests(
    config: Mapping[str, Any], *, verify_payloads: bool
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and validate the completed GRE manifests reused by native R3x3.

    Args:
        config: Validated format-version 2 GRE configuration.
        verify_payloads: Verify every directly reused file and CFL payload hash.

    Returns:
        Reused operation manifests and the two native-R3x1 echo manifests.

    Raises:
        ValueError: If provenance, geometry, echo, or artifact contracts differ.
    """

    extension = config["native_r3x3_extension"]
    operations: dict[str, dict[str, Any]] = {}
    for label, binding in extension["reuse_manifests"].items():
        path = Path(str(binding["path"])).expanduser().resolve()
        if not path.is_file() or sha256_file(path) != binding["sha256"]:
            raise ValueError(f"Pinned reused manifest changed or disappeared: {label}: {path}")
        document = load_json(path, f"reused {label} manifest")
        expected_operation = "theoretical_operator" if label == "theoretical_operator" else label
        if document.get("status") != "complete" or document.get("operation") != expected_operation:
            raise ValueError(f"Reused {label} manifest is not a completed {expected_operation} stage.")
        operations[label] = document
    if operations["brain_mask"].get("approved") is not True:
        raise ValueError("The reused native GRE brain mask is not approved.")
    if operations["source"].get("native_geometry", {}).get("native_matrix_ro_lin_par") != list(NATIVE_MATRIX):
        raise ValueError("The reused no-Wave source does not use native GRE geometry.")
    case_index = operations["cases"].get("cases", {}).get("native_r3x1")
    if not isinstance(case_index, Mapping) or set(case_index) != set(ECHO_IDS):
        raise ValueError("The reused cases manifest must bind both native_r3x1 echoes.")
    echoes: dict[str, dict[str, Any]] = {}
    expected_case = case_definitions()["native_r3x1"].to_json()
    for echo_index, echo_id in enumerate(ECHO_IDS):
        binding = case_index[echo_id]
        path = Path(str(binding["path"]))
        if not path.is_file() or sha256_file(path) != binding["sha256"]:
            raise ValueError(f"Pinned native_r3x1 case manifest changed: {path}")
        case = load_json(path, f"native_r3x1/{echo_id} manifest")
        if (
            case.get("status") != "complete"
            or case.get("geometry") != expected_case
            or case.get("echo_id") != echo_id
            or case.get("echo") != echo_index + 1
            or not math.isclose(float(case.get("te_s", math.nan)), ECHO_TIMES_S[echo_index])
        ):
            raise ValueError(f"Reused native_r3x1 scientific contract changed for {echo_id}.")
        provenance_labels = {
            "source": "source_manifest",
            "theoretical_operator": "operator_manifest",
            "csm": "csm_manifest",
            "references": "reference_manifest",
            "brain_mask": "brain_mask_manifest",
        }
        for operation_label, provenance_label in provenance_labels.items():
            recorded = case.get("provenance", {}).get(provenance_label, {})
            binding = extension["reuse_manifests"][operation_label]
            if recorded.get("path") != binding["path"] or recorded.get("sha256") != binding["sha256"]:
                raise ValueError(f"Reused case provenance is inconsistent for {operation_label}.")
        source_mask_path = Path(case["sampling_mask"]["path"])
        if sha256_file(source_mask_path) != case["sampling_mask"]["file_sha256"]:
            raise ValueError(f"Reused native_r3x1 sampling mask changed for {echo_id}.")
        source_mask = np.load(source_mask_path, allow_pickle=False)
        validate_pure_cartesian_image_lattice(source_mask, case["sampling_mask"])
        target_mask, target_metadata = build_case_mask(native_r3x3_case())
        if np.any(target_mask & ~source_mask):
            raise ValueError("GRE native_r3x3 is not an exact subset of native_r3x1.")
        if target_metadata["acquired_coordinate_count"] != 1992 or target_metadata[
            "logical_sha256"
        ] != "e57069cd4f3cc9af4a78e70cb10f66b79ad1ceb35efac966c871df3822febefa":
            raise ValueError("GRE native_r3x3 mask count/hash contract changed.")
        expected_records = (
            operations["csm"]["native"],
            operations["theoretical_operator"]["echoes"][echo_index]["cases"]["native_r3x1"],
            operations["references"]["cases"]["native_r3x1"]["echoes"][echo_id],
            operations["brain_mask"]["approved_mask"],
        )
        actual_records = (
            case["bart_inputs"]["maps"],
            case["bart_inputs"]["psf"],
            case["direct_fft_reference"],
            case["brain_mask"],
        )
        for expected_record, actual_record in zip(expected_records, actual_records, strict=True):
            expected_path = expected_record.get("base", expected_record.get("path"))
            actual_path = actual_record.get("base", actual_record.get("path"))
            expected_hash = expected_record.get("payload_sha256", expected_record.get("sha256"))
            actual_hash = actual_record.get("payload_sha256", actual_record.get("sha256"))
            if expected_path != actual_path or expected_hash != actual_hash:
                raise ValueError(f"Reused input binding changed for native_r3x1/{echo_id}.")
        if verify_payloads:
            _verify_embedded_hashes(case["bart_inputs"])
            _verify_embedded_hashes(case["direct_fft_reference"])
            _verify_embedded_hashes(case["brain_mask"])
            for label, record in case["bart_inputs"].items():
                values = open_cfl(Path(record["base"]))
                for start in range(0, values.shape[0], 16):
                    if not np.isfinite(np.asarray(values[start : start + 16])).all():
                        raise ValueError(f"Reused {label} contains non-finite values for {echo_id}.")
            reference = np.load(case["direct_fft_reference"]["complex"]["path"], mmap_mode="r")
            for start in range(0, reference.shape[0], 16):
                if not np.isfinite(np.asarray(reference[start : start + 16])).all():
                    raise ValueError(f"Reused direct-FFT reference is non-finite for {echo_id}.")
            source_record = operations["source"]["echoes"][echo_index]
            _verify_embedded_hashes(source_record)
            source_values = np.load(source_record["path"], mmap_mode="r")
            if tuple(source_values.shape) != (*NATIVE_MATRIX, VIRTUAL_COILS):
                raise ValueError(f"Reused no-Wave source shape changed for {echo_id}.")
            for start in range(0, source_values.shape[0], 16):
                if not np.isfinite(np.asarray(source_values[start : start + 16])).all():
                    raise ValueError(f"Reused no-Wave source is non-finite for {echo_id}.")
            import nibabel as nib

            brain_values = np.asarray(nib.load(case["brain_mask"]["path"]).dataobj)
            if brain_values.shape != NATIVE_MATRIX or not np.isfinite(brain_values).all():
                raise ValueError(f"Reused brain mask geometry or finite-value check failed for {echo_id}.")
            if not np.all((brain_values == 0) | (brain_values == 1)):
                raise ValueError(f"Reused brain mask is not binary for {echo_id}.")
        echoes[echo_id] = {"path": str(path), "manifest": case}
    return operations, echoes


def validate_reused_inputs(config: Mapping[str, Any], validated: Mapping[str, Any]) -> dict[str, Any]:
    """Validate native-R3x3 reused inputs without creating the new run root.

    Args:
        config: Validated format-version 2 GRE configuration.
        validated: Resolved configuration and exact mask metadata.

    Returns:
        Read-only validation summary for the two reused echo sources.
    """

    if config.get("format_version") != 2:
        raise ValueError("validate-reused-inputs is only valid for the native R3x3 extension.")
    operations, echoes = _load_reuse_manifests(config, verify_payloads=True)
    return {
        "status": "validated_only",
        "case_ids": validated["case_ids"],
        "echo_ids": list(echoes),
        "mask": validated["masks"][NATIVE_R3X3_CASE_ID],
        "reused_operations": sorted(operations),
        "production_output_created": False,
    }


def prepare_reused_r3x3_case(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Create native-R3x3 inputs by exact subsetting of completed R3x1 Wave data.

    Args:
        config: Validated format-version 2 GRE configuration.
        validated: Resolved configuration and mask metadata.
        root: Explicitly confirmed new native-R3x3 run root.

    Returns:
        Completed manifest for two echo-specific native-R3x3 case manifests.

    Side Effects:
        Writes only below the new run root; reused R3x1/R3x2 data remain read-only.
    """

    if config.get("format_version") != 2:
        raise ValueError("prepare-reused-r3x3 is only valid for the native R3x3 extension.")
    output = root / "preparation" / "cases"
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    operations, source_echoes = _load_reuse_manifests(config, verify_payloads=True)
    case = native_r3x3_case()
    target_mask, mask_metadata = build_case_mask(case)
    mask_path = output / NATIVE_R3X3_CASE_ID / "sampling_mask.npy"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mask_path, target_mask, allow_pickle=False)
    source_manifest_bindings = {
        label: dict(config["native_r3x3_extension"]["reuse_manifests"][label])
        for label in sorted(operations)
    }
    reused_inputs_path = root / "preparation" / "reused_inputs" / "manifest.json"
    reused_inputs_manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "reused_inputs",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "bindings": source_manifest_bindings,
        "validated_case_ids": [NATIVE_R3X3_CASE_ID],
        "validated_echo_ids": list(ECHO_IDS),
        "validation": {
            "manifest_hashes": True,
            "artifact_hashes": True,
            "finite_values": True,
            "native_geometry": True,
            "approved_brain_mask": True,
            "acs_or_refscan_merged": False,
        },
    }
    write_json_atomic(reused_inputs_path, reused_inputs_manifest)
    reused_inputs_identity = file_identity(reused_inputs_path)
    case_echoes: dict[str, dict[str, Any]] = {}
    for echo_index, echo_id in enumerate(ECHO_IDS):
        source_binding = source_echoes[echo_id]
        source_case = source_binding["manifest"]
        source_mask = np.load(source_case["sampling_mask"]["path"], allow_pickle=False)
        source_base = Path(source_case["bart_inputs"]["wave_kspace"]["base"])
        source_values = open_cfl(source_base)
        expected_source_shape = (EXTENDED_READOUT, NATIVE_MATRIX[1], NATIVE_MATRIX[2], VIRTUAL_COILS, 1)
        if tuple(source_values.shape[:5]) != expected_source_shape:
            raise ValueError(f"Reused Wave k-space shape changed for {echo_id}: {source_values.shape}")
        echo_dir = output / NATIVE_R3X3_CASE_ID / echo_id
        echo_dir.mkdir(parents=True, exist_ok=True)
        target_base = echo_dir / "wave_kspace"
        target = create_cfl(target_base, expected_source_shape)
        target[...] = 0
        norm_squared = 0.0
        acquired_mismatch = 0
        outside_nonzero = 0
        for coil in range(VIRTUAL_COILS):
            acquired = np.asarray(source_values[:, target_mask, coil, 0])
            if not np.isfinite(acquired).all():
                raise ValueError(f"Reused acquired samples are non-finite for {echo_id}, coil {coil}.")
            target[:, target_mask, coil, 0] = acquired
            copied = np.asarray(target[:, target_mask, coil, 0])
            acquired_mismatch += int(np.count_nonzero(copied != acquired))
            outside_nonzero += int(np.count_nonzero(np.asarray(target[:, ~target_mask, coil, 0])))
            norm_squared += float(np.vdot(acquired, acquired).real)
        target.flush()
        del target
        if acquired_mismatch != 0 or outside_nonzero != 0 or norm_squared <= 0:
            raise ValueError(f"R3x3 source-subset/zero-mask validation failed for {echo_id}.")
        wave_record = cfl_record(target_base)
        wave_record.update(
            {
                "l2_norm": math.sqrt(norm_squared),
                "acquired_mismatch_count": acquired_mismatch,
                "unacquired_nonzero_count": outside_nonzero,
                "finite_acquired_samples": True,
                "source_subset": {
                    "case_id": "native_r3x1",
                    "case_manifest": file_identity(Path(source_binding["path"])),
                    "source_sampling_mask_logical_sha256": source_case["sampling_mask"]["logical_sha256"],
                    "target_is_subset": bool(np.all(~target_mask | source_mask)),
                    "acquired_sample_equality": "bitwise exact",
                },
            }
        )
        manifest = {
            "format_version": 2,
            "status": "complete",
            "case_id": NATIVE_R3X3_CASE_ID,
            "echo_id": echo_id,
            "echo": echo_index + 1,
            "te_s": ECHO_TIMES_S[echo_index],
            "geometry": case.to_json(),
            "sampling_mask": {
                **mask_metadata,
                "path": str(mask_path),
                "file_sha256": sha256_file(mask_path),
            },
            "bart_inputs": {
                "maps": source_case["bart_inputs"]["maps"],
                "psf": source_case["bart_inputs"]["psf"],
                "wave_kspace": wave_record,
            },
            "direct_fft_reference": source_case["direct_fft_reference"],
            "brain_mask": source_case["brain_mask"],
            "provenance": {
                "reused_inputs_manifest": reused_inputs_identity,
                "reuse_manifests": source_manifest_bindings,
                "source_case_manifest": file_identity(Path(source_binding["path"])),
                "implementation": {
                    "scientific_contract": file_identity(SCRIPT_ROOT / "gre_synthetic_wave.py"),
                    "workflow": file_identity(Path(__file__).resolve()),
                },
            },
            "calibration_samples_merged_into_wave_kspace": False,
            "measured_wave_samples_used": False,
            "reused_without_regeneration": [
                "no-Wave source provenance",
                "coil sensitivity maps",
                "20260821 theoretical PSF",
                "direct-FFT reference",
                "approved BET brain mask",
            ],
        }
        manifest_path = echo_dir / "manifest.json"
        write_json_atomic(manifest_path, manifest)
        case_echoes[echo_id] = file_identity(manifest_path)
    run_manifest = {
        "format_version": 2,
        "status": "initialized",
        "workflow": config["workflow"],
        "run_name": validated["run_name"],
        "run_root": str(root),
        "created_utc": utc_now(),
        "config": {
            "path": validated["config_path"],
            "sha256": validated["config_sha256"],
            "snapshot": config,
        },
        "repository": {
            "head": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True,
                capture_output=True, text=True,
            ).stdout.strip()
        },
        "production_execution_by_agent": False,
    }
    write_json_atomic(root / "run_manifest.json", run_manifest)
    manifest = {
        "format_version": 2,
        "status": "complete",
        "operation": "cases",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "case_ids": [NATIVE_R3X3_CASE_ID],
        "cases": {NATIVE_R3X3_CASE_ID: case_echoes},
        "reused_inputs_manifest": reused_inputs_identity,
        "source_subset_case": "native_r3x1",
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _synthesize_case_echo_wave_kspace(
    source_path: Path,
    case: Any,
    psf_base: Path,
    pure_mask: np.ndarray,
    echo_dir: Path,
    *,
    virtual_coils: int,
    workers: int,
) -> tuple[Path, dict[str, Any]]:
    """Synthesize one case/echo pure-mask Wave k-space from the no-Wave test source.

    The native no-Wave source is cropped to the case grid in k-space, Wave
    encoded with the case PSF by ``synthesize_wave_from_no_wave_crop`` from
    ``tools/wave_retro_lr_recon/wave_retro_lr/retrospective.py``, and masked
    to the pure Cartesian lattice with exact zeros elsewhere.

    Args:
        source_path: Native RO/LIN/PAR/COIL complex64 test-source NPY.
        case: ``GreCase`` with the native-to-case crop.
        psf_base: Echo- and case-grid theoretical PSF basename.
        pure_mask: Boolean LIN/PAR sampling lattice of the case.
        echo_dir: New output directory; receives ``sampling_mask.npy`` and
            ``wave_kspace.{hdr,cfl}``.
        virtual_coils: Compressed coil count.
        workers: Maximum SciPy FFT worker count.

    Returns:
        Sampling-mask path and hash-bound Wave k-space record with its L2 norm
        and exact acquired-equality / outside-zero counts.

    Raises:
        ValueError: If the sampling-mask equality checks fail.
    """

    native = np.load(source_path, mmap_mode="r", allow_pickle=False)
    no_wave = crop_native_for_case(native, case)
    psf = np.asarray(open_cfl(psf_base))[..., 0, 0]
    echo_dir.mkdir(parents=True, exist_ok=True)
    mask_path = echo_dir / "sampling_mask.npy"
    np.save(mask_path, pure_mask, allow_pickle=False)
    wave_base = echo_dir / "wave_kspace"
    target = create_cfl(
        wave_base,
        (EXTENDED_READOUT, case.matrix_ro_lin_par[1], case.matrix_ro_lin_par[2], virtual_coils, 1),
    )
    norm_squared = 0.0
    acquired_mismatch = 0
    outside_nonzero = 0
    for coil in range(virtual_coils):
        full = synthesize_wave_from_no_wave_crop(
            no_wave[..., coil],
            psf,
            readout_oversampled=EXTENDED_READOUT,
            target_mask=None,
            fft_workers=workers,
        )
        masked, checks = apply_sampling_mask(full, pure_mask)
        if not all(checks.values()):
            raise ValueError(f"Sampling checks failed for {echo_dir}.")
        target[..., coil, 0] = masked
        acquired_mismatch += int(np.count_nonzero(masked[:, pure_mask] != full[:, pure_mask]))
        outside_nonzero += int(np.count_nonzero(masked[:, ~pure_mask]))
        norm_squared += float(np.vdot(masked, masked).real)
    target.flush()
    del target
    wave_record = cfl_record(wave_base)
    wave_record.update(
        {
            "l2_norm": math.sqrt(norm_squared),
            "acquired_mismatch_count": acquired_mismatch,
            "unacquired_nonzero_count": outside_nonzero,
        }
    )
    return mask_path, wave_record


def _case_echo_manifest(
    case: Any,
    echo_index: int,
    *,
    sampling_mask: Mapping[str, Any],
    bart_inputs: Mapping[str, Any],
    reference_record: Mapping[str, Any],
    brain_mask_record: Mapping[str, Any] | None,
    provenance: Mapping[str, Any],
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble one prepared case/echo manifest in the schema all sweep stages read.

    Args:
        case: ``GreCase`` of the prepared inputs.
        echo_index: Zero-based echo index.
        sampling_mask: Mask metadata with its path and file hash.
        bart_inputs: ``maps``, ``psf``, and ``wave_kspace`` records.
        reference_record: Direct-FFT reference record of this case and echo.
        brain_mask_record: Metrics brain mask on the case grid.
        provenance: Upstream manifest and implementation bindings.
        source: Source-stage manifest; its noise protocol is copied.

    Returns:
        Completed case/echo manifest (format version 1).
    """

    manifest = {
        "format_version": 1,
        "status": "complete",
        "case_id": case.case_id,
        "echo_id": ECHO_IDS[echo_index],
        "echo": echo_index + 1,
        "te_s": ECHO_TIMES_S[echo_index],
        "geometry": case.to_json(),
        "sampling_mask": dict(sampling_mask),
        "bart_inputs": dict(bart_inputs),
        "direct_fft_reference": reference_record,
        "brain_mask": brain_mask_record,
        "provenance": provenance,
        "calibration_samples_merged_into_wave_kspace": False,
        "measured_wave_samples_used": False,
    }
    if "shared_noise_reference" in reference_record:
        manifest["shared_noise_reference"] = reference_record["shared_noise_reference"]
    if source.get("noise_protocol") is not None:
        manifest["noise_protocol"] = {
            key: source["noise_protocol"][key]
            for key in ("protocol", "noise_profile", "test_noise_profile_factor", "reference_noise_profile_factor")
        }
    return manifest


def prepare_cases(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Generate case-matched pure-mask synthetic-Wave data and bind inputs.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed manifest indexing all six prepared case/echo inputs.

    Raises:
        ValueError: If the references record another NIfTI array-axis
            convention than configured, or a required stage is incomplete.
    """

    source = _require_complete(root, "source")
    operator = _require_complete(root, "theoretical_operator")
    operator_validation = _require_complete(root, "operator_validation")
    csm = _require_complete(root, "csm")
    references = _require_complete(root, "references")
    for case_id in validated["case_ids"]:
        _require_array_axis_convention(
            references["cases"].get(case_id, {}).get("nifti_geometry", {}),
            validated,
            context=f"The {case_id} references",
        )
    brain = _require_complete(root, "brain_mask")
    metadata_path = root / "metadata" / "manifest.json"
    metadata = load_json(metadata_path, "metadata manifest")
    if metadata.get("status") != "complete":
        raise ValueError("Case preparation requires completed metadata validation.")
    run_manifest_path = root / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(run_manifest_path)
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    provenance = {
        "run_manifest": file_identity(run_manifest_path),
        "metadata_manifest": file_identity(metadata_path),
        "source_manifest": file_identity(stage_manifest_path(root, "source")),
        "operator_manifest": file_identity(stage_manifest_path(root, "theoretical_operator")),
        "operator_validation_manifest": file_identity(stage_manifest_path(root, "operator_validation")),
        "csm_manifest": file_identity(stage_manifest_path(root, "csm")),
        "reference_manifest": file_identity(stage_manifest_path(root, "references")),
        "brain_mask_manifest": file_identity(stage_manifest_path(root, "brain_mask")),
        "bart": _bart_identity(bart),
        "implementation": {
            "scientific_contract": file_identity(SCRIPT_ROOT / "gre_synthetic_wave.py"),
            "workflow": file_identity(Path(__file__).resolve()),
        },
    }
    if brain.get("approved") is not True:
        raise ValueError("Case preparation requires an explicitly approved BET mask.")
    output = root / "preparation" / "cases"
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    masks_dir = root / "preparation" / "brain_mask" / "mapped_masks"
    native_mask_path = Path(brain["approved_mask"]["path"])
    lr_mask_record = None
    if "lin_low_resolution_r3x2" in validated["case_ids"]:
        masks_dir.mkdir(parents=True, exist_ok=True)
        lr_mask_record = _map_mask_to_lr(
            native_mask_path, masks_dir / "brain_mask_lin_low_resolution.nii.gz"
        )
    case_records = {}
    active_cases = case_definitions(include_native_r3x3=True)
    virtual_coils = int(validated["virtual_coils"])
    for case_id in validated["case_ids"]:
        case = active_cases[case_id]
        pure_mask, mask_metadata = build_case_mask(case)
        validate_pure_cartesian_image_lattice(pure_mask, mask_metadata)
        case_echoes = {}
        for echo_index, echo_id in enumerate(ECHO_IDS):
            psf_record = operator["echoes"][echo_index]["cases"][case_id]
            echo_dir = output / case_id / echo_id
            mask_path, wave_record = _synthesize_case_echo_wave_kspace(
                Path(source["echoes"][echo_index]["path"]),
                case,
                Path(psf_record["base"]),
                pure_mask,
                echo_dir,
                virtual_coils=virtual_coils,
                workers=int(config["runtime"]["fft_workers"]),
            )
            maps_record = csm["lin_low_resolution"] if case_id == "lin_low_resolution_r3x2" else csm["native"]
            manifest = _case_echo_manifest(
                case,
                echo_index,
                sampling_mask={**mask_metadata, "path": str(mask_path), "file_sha256": sha256_file(mask_path)},
                bart_inputs={"maps": maps_record, "psf": psf_record, "wave_kspace": wave_record},
                reference_record=references["cases"][case_id]["echoes"][echo_id],
                brain_mask_record=(
                    brain["approved_mask"]
                    if case_id != "lin_low_resolution_r3x2"
                    else lr_mask_record
                ),
                provenance=provenance,
                source=source,
            )
            case_manifest = echo_dir / "manifest.json"
            write_json_atomic(case_manifest, manifest)
            case_echoes[echo_id] = {"path": str(case_manifest), "sha256": sha256_file(case_manifest)}
        case_records[case_id] = case_echoes
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "cases",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "provenance": provenance,
        "cases": case_records,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


# Case extensions of a finished noise-controlled run. The extension consumes
# the run's completed stages read-only (verified by manifest and payload
# hashes) and writes only below the paths of ``case_extension_output_paths``.
CASE_EXTENSION_FORMAT_VERSION = 1
# Base stage manifests and the provenance key under which the base
# prepare-cases stage recorded each one's SHA-256.
BASE_STAGE_PROVENANCE_KEYS = {
    "metadata": "metadata_manifest",
    "source": "source_manifest",
    "theoretical_operator": "operator_manifest",
    "operator_validation": "operator_validation_manifest",
    "csm": "csm_manifest",
    "references": "reference_manifest",
    "brain_mask": "brain_mask_manifest",
}
# Operations an extension configuration may run. Every base-run stage is
# refused, so an extension configuration can never rewrite the finished run.
CASE_EXTENSION_OPERATIONS = (
    "validate-config",
    "prepare-case-extension",
    "reconstruct",
    "export-nifti",
    "evaluate",
    "plot",
    "evaluate-shared-lambda",
    "plot-shared-lambda",
)


def _require_case_extension(validated: Mapping[str, Any], sweep_name: str | None = None) -> dict[str, Any]:
    """Return the configured case extension, optionally checking its sweep name.

    Args:
        validated: Resolved configuration metadata.
        sweep_name: Sweep the caller is about to use, or ``None``.

    Returns:
        Validated ``case_extension`` record.

    Raises:
        ValueError: If the configuration has no case extension or the sweep
            name is not the extension's own sweep.
    """

    extension = validated.get(CASE_EXTENSION_FIELD)
    if extension is None:
        raise ValueError(f"This operation requires a configuration with a {CASE_EXTENSION_FIELD} block.")
    if sweep_name is not None and sweep_name != extension["sweep_name"]:
        raise ValueError(f"The configured case extension uses sweep {extension['sweep_name']!r}, not {sweep_name!r}.")
    return extension


def require_operation_scope(validated: Mapping[str, Any], operation: str, sweep_name: str | None) -> None:
    """Keep base-run operations and case-extension operations apart.

    Args:
        validated: Resolved configuration metadata.
        operation: Requested CLI operation.
        sweep_name: Requested ``--sweep`` value, or ``None``.

    Returns:
        None when the operation may run under this configuration.

    Raises:
        ValueError: If a base configuration requests an extension sweep or
            stage, or an extension configuration requests a base-run stage,
            omits ``--sweep``, or names another sweep than its own.
    """

    extension = validated.get(CASE_EXTENSION_FIELD)
    if extension is None:
        if operation == "prepare-case-extension" or sweep_name in CASE_EXTENSION_BY_SWEEP:
            raise ValueError(f"Case-extension operations require a configuration with a {CASE_EXTENSION_FIELD} block.")
        return
    if operation not in CASE_EXTENSION_OPERATIONS:
        raise ValueError(
            f"{operation} is a base-run operation; an extension configuration may only run "
            f"{list(CASE_EXTENSION_OPERATIONS)} so that the finished run is never rewritten."
        )
    if operation not in ("validate-config", "prepare-case-extension"):
        if sweep_name is None:
            raise ValueError(
                f"{operation} under an extension configuration requires --sweep {extension['sweep_name']}."
            )
        _require_case_extension(validated, sweep_name)


def case_extension_output_paths(root: Path, name: str) -> dict[str, Path]:
    """Return every path a case extension may create below a run root.

    The extension's preparation, reconstruction, evaluation, and figure
    directories are siblings of the run's own directories, never inside them.
    Log files are written to ``logs/`` with the extension name as prefix.

    Args:
        root: Run root of the finished base run.
        name: Case-extension name.

    Returns:
        Mapping from a stable label to the path the extension owns.
    """

    sweep = case_extension_sweep_name(name)
    paths = {
        "preparation": root / "preparation" / name,
        "run_manifest": root / f"run_manifest_{name}.json",
        "reconstructions": root / "reconstructions" / sweep,
    }
    for kind in REFERENCE_KINDS:
        evaluation_name = _evaluation_name(sweep, kind)
        for directory in (evaluation_name, f"{evaluation_name}_shared_lambda"):
            paths[f"evaluation/{directory}"] = root / "evaluation" / directory
            paths[f"figures/{directory}"] = root / "figures" / directory
    return paths


def _require_extension_config_matches_base(config: Mapping[str, Any], base_document: Mapping[str, Any]) -> None:
    """Require the extension configuration to be the base configuration plus its block.

    Equality covers the solver, lambda grid, noise protocol, NIfTI
    convention, CSM, and geometry, so the new cases run with exactly the
    settings of the finished run.

    Args:
        config: Extension configuration document.
        base_document: The finished run's configuration document.

    Returns:
        None when both agree outside ``case_extension``.

    Raises:
        ValueError: Naming every differing top-level field.
    """

    stripped = {key: value for key, value in config.items() if key != CASE_EXTENSION_FIELD}
    if stripped != dict(base_document):
        differing = sorted(
            key for key in set(stripped) | set(base_document) if stripped.get(key) != base_document.get(key)
        )
        raise ValueError(
            f"The extension configuration must equal the base run's configuration except for "
            f"{CASE_EXTENSION_FIELD}; differing fields: {differing}."
        )


def _base_stage_manifest_path(root: Path, operation: str) -> Path:
    """Return the manifest path of one base-run stage.

    Args:
        root: Run root.
        operation: Stage name from ``BASE_STAGE_PROVENANCE_KEYS``.

    Returns:
        ``metadata/manifest.json`` or ``preparation/<operation>/manifest.json``.
    """

    return root / "metadata" / "manifest.json" if operation == "metadata" else stage_manifest_path(root, operation)


def _git_committed_sha256(path: Path) -> dict[str, str] | None:
    """Return the git HEAD commit and the SHA-256 of a file as committed there.

    Args:
        path: File inside this repository.

    Returns:
        ``{"commit", "sha256"}``, or ``None`` when the file is not tracked at HEAD.
    """

    import hashlib

    try:
        relative = path.resolve().relative_to(REPOSITORY_ROOT.resolve())
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        blob = subprocess.run(
            ["git", "show", f"HEAD:{relative.as_posix()}"], cwd=REPOSITORY_ROOT, check=True, capture_output=True
        ).stdout
    except (ValueError, OSError, subprocess.CalledProcessError):
        return None
    return {"commit": head, "sha256": hashlib.sha256(blob).hexdigest()}


def _historical_implementation(recorded: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the code that produced reused base artifacts.

    The records keep each recorded SHA-256 but no ``path`` key, so
    ``_verify_embedded_hashes`` never compares them with today's files: they
    document which code made the reused inputs instead of gating on it. The
    reused inputs themselves are gated by their data hashes.

    Args:
        recorded: ``provenance.implementation`` of the base cases manifest.

    Returns:
        Per-file name, recorded SHA-256, and whether it equals the file at git
        HEAD and in the working tree today.
    """

    result = {}
    for label, record in recorded.items():
        path = Path(str(record["path"]))
        committed = _git_committed_sha256(path)
        result[label] = {
            "file": path.name,
            "recorded_sha256": record["sha256"],
            "git_head": None if committed is None else committed["commit"],
            "equals_file_at_git_head": None if committed is None else committed["sha256"] == record["sha256"],
            "equals_working_tree_file": path.is_file() and sha256_file(path) == record["sha256"],
        }
    return result


def _case_extension_implementation() -> dict[str, Any]:
    """Bind the code that writes case-extension artifacts.

    Returns:
        Path-bound file identities. A later preparation call verifies them
        strictly, so completed extension inputs are never reused under changed code.
    """

    return {
        "scientific_contract": file_identity(SCRIPT_ROOT / "gre_synthetic_wave.py"),
        "workflow": file_identity(Path(__file__).resolve()),
        "wave_synthesis": file_identity(RETRO_TOOL_ROOT / "wave_retro_lr" / "retrospective.py"),
        "centered_fft": file_identity(RETRO_TOOL_ROOT / "wave_retro_lr" / "core.py"),
    }


def _load_case_extension_base(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Verify the finished base run that a case extension builds on.

    Checks manifests only (payloads are verified separately): the bound base
    configuration, the completed base stages made with it, every stage
    manifest unchanged since the base prepare-cases stage recorded its hash,
    the approved brain mask, the NIfTI convention, and the source geometry.

    Args:
        config: Extension configuration document.
        validated: Resolved extension configuration metadata.
        root: Confirmed run root of the base run.

    Returns:
        Base stage documents, the base cases manifest and native_r3x1 case
        manifests, and path/SHA-256 bindings of every base manifest.

    Raises:
        ValueError: If any binding, status, configuration hash, approval, or
            convention differs from the finished base run.
    """

    extension = _require_case_extension(validated)
    binding = extension["base_config"]
    base_config_path = Path(binding["path"]).expanduser().resolve()
    if not base_config_path.is_file() or sha256_file(base_config_path) != binding["sha256"]:
        raise ValueError(f"The bound base configuration changed or disappeared: {base_config_path}")
    _require_extension_config_matches_base(config, load_json(base_config_path, "base configuration"))
    cases_path = stage_manifest_path(root, "cases")
    cases = _require_complete(root, "cases")
    if cases.get("config_sha256") != binding["sha256"]:
        raise ValueError("The run's prepared cases were made with another configuration than the bound base one.")
    provenance = cases.get("provenance", {})
    bindings: dict[str, Any] = {
        "config": dict(binding),
        "cases": {"path": str(cases_path), "sha256": sha256_file(cases_path)},
    }
    stages = {}
    for operation, key in BASE_STAGE_PROVENANCE_KEYS.items():
        path = _base_stage_manifest_path(root, operation)
        recorded = provenance.get(key, {})
        if Path(str(recorded.get("path", ""))).resolve() != path.resolve():
            raise ValueError(f"The base cases manifest binds another {operation} manifest: {recorded.get('path')}")
        if not path.is_file() or sha256_file(path) != recorded.get("sha256"):
            raise ValueError(f"The base {operation} manifest changed after the base cases were prepared: {path}")
        document = load_json(path, f"base {operation} manifest")
        if document.get("status") != "complete" or document.get("config_sha256") != binding["sha256"]:
            raise ValueError(f"The base {operation} stage is incomplete or used another configuration.")
        stages[operation] = document
        bindings[operation] = {"path": str(path), "sha256": recorded["sha256"]}
    run_manifest_path = root / "run_manifest.json"
    recorded = provenance.get("run_manifest", {})
    if not run_manifest_path.is_file() or sha256_file(run_manifest_path) != recorded.get("sha256"):
        raise ValueError("The base run manifest changed after the base cases were prepared.")
    bindings["run_manifest"] = {"path": str(run_manifest_path), "sha256": recorded["sha256"]}
    if stages["brain_mask"].get("approved") is not True:
        raise ValueError("The base run's brain mask is not approved.")
    references = stages["references"]
    _require_array_axis_convention(
        references.get("orientation_policy", {}), validated, context="The base run's references"
    )
    for case_id, record in references.get("cases", {}).items():
        _require_array_axis_convention(
            record.get("nifti_geometry", {}), validated, context=f"The base {case_id} references"
        )
    source = stages["source"]
    virtual_coils = int(validated["virtual_coils"])
    if source.get("noise_protocol") is None or len(source.get("echoes", [])) != len(ECHO_IDS):
        raise ValueError("The base run has no prewhitened noise-controlled two-echo source.")
    for echo in source["echoes"]:
        if echo.get("shape") != [*NATIVE_MATRIX, virtual_coils]:
            raise ValueError(f"The base source {echo.get('echo_id')} has shape {echo.get('shape')}.")
    native_index = cases.get("cases", {}).get("native_r3x1")
    if not isinstance(native_index, Mapping) or set(native_index) != set(ECHO_IDS):
        raise ValueError("The base cases manifest must bind both native_r3x1 echoes.")
    native_cases = {}
    for echo_id in ECHO_IDS:
        path = Path(native_index[echo_id]["path"])
        if not path.is_file() or sha256_file(path) != native_index[echo_id]["sha256"]:
            raise ValueError(f"The base native_r3x1 case manifest changed: {path}")
        native_cases[echo_id] = load_json(path, f"base native_r3x1/{echo_id} manifest")
    bindings["native_r3x1_case_manifests"] = {echo_id: dict(native_index[echo_id]) for echo_id in ECHO_IDS}
    return {"stages": stages, "cases": cases, "native_cases": native_cases, "bindings": bindings}


def _case_extension_consumed_artifacts(base: Mapping[str, Any]) -> dict[str, Any]:
    """Collect the hash-bound base payloads a case extension reads.

    Args:
        base: Result of ``_load_case_extension_base``.

    Returns:
        Records with ``path``/``sha256`` or ``base``/``payload_sha256`` pairs,
        in the form ``_verify_embedded_hashes`` checks.
    """

    stages = base["stages"]
    source, operator, csm = stages["source"], stages["theoretical_operator"], stages["csm"]
    references, brain = stages["references"], stages["brain_mask"]
    return {
        "noise_controlled_source": [
            {
                "echo_id": echo["echo_id"],
                "test_source": {"path": echo["path"], "sha256": echo["sha256"]},
                "reference_source": (
                    None
                    if echo.get("independent_reference") is None
                    else {
                        "path": echo["independent_reference"]["path"],
                        "sha256": echo["independent_reference"]["sha256"],
                    }
                ),
                "noise_seed": echo.get("noise_seed"),
            }
            for echo in source["echoes"]
        ],
        "noise_profile": source["noise_protocol"]["noise_profile"],
        "csm": {"native": csm["native"], "lin_low_resolution": csm["lin_low_resolution"]},
        "trajectories": {echo["echo_id"]: echo["trajectory"] for echo in operator["echoes"]},
        "native_psf": {echo["echo_id"]: echo["cases"]["native_r3x1"] for echo in operator["echoes"]},
        "native_references": references["cases"]["native_r3x1"]["echoes"],
        "approved_brain_mask": brain["approved_mask"],
        "native_r3x1_wave_kspace": {
            echo_id: case["bart_inputs"]["wave_kspace"] for echo_id, case in base["native_cases"].items()
        },
    }


def _acquired_samples_match(
    candidate_base: Path, reference_base: Path, mask: np.ndarray, reference_mask: np.ndarray
) -> dict[str, Any]:
    """Prove that a sub-lattice case carries the reference case's samples bitwise.

    Args:
        candidate_base: New pure-mask Wave k-space basename.
        reference_base: Completed Wave k-space basename of a superset lattice.
        mask: New LIN/PAR sampling lattice.
        reference_mask: Lattice of the completed case.

    Returns:
        Compared and mismatching sample counts (the latter always zero).

    Raises:
        ValueError: If the lattice is not a subset, shapes differ, or any
            acquired sample differs.
    """

    if np.any(mask & ~reference_mask):
        raise ValueError("The new sampling lattice is not a subset of the completed case's lattice.")
    candidate, reference = open_cfl(candidate_base), open_cfl(reference_base)
    if candidate.shape != reference.shape:
        raise ValueError(f"Wave k-space shapes differ: {candidate.shape} vs {reference.shape}.")
    compared = mismatching = 0
    for coil in range(candidate.shape[3]):
        new = np.asarray(candidate[:, mask, coil, 0])
        old = np.asarray(reference[:, mask, coil, 0])
        compared += int(new.size)
        mismatching += int(np.count_nonzero(new != old))
    if mismatching:
        raise ValueError(f"{mismatching} acquired samples differ from the completed case.")
    return {
        "reference_wave_kspace": str(reference_base),
        "compared_samples": compared,
        "mismatching_samples": 0,
        "equality": "bitwise",
    }


def prepare_case_extension(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Prepare the R3x2 cases of a finished noise-controlled run without touching it.

    The new cases use the run's own prepared test source a and reference b
    (hash-verified, never redrawn), its shared CSMs (native and the LIN-
    resampled LR maps of the base CSM stage), theoretical trajectories,
    native references, and approved native mask. Only the sampling lattice
    and, for ``lin_low_resolution_r3x2``, the LIN crop with its PSF,
    references, and nearest-neighbour mask differ, exactly as in formats 1-3.

    Provenance: reused base artifacts are gated by their manifest and payload
    hashes; the code that made them is recorded as history only
    (``base_implementation``), while the code writing the extension is bound
    strictly (``implementation``) and checked again whenever a completed
    extension is reused.

    Args:
        config: Extension configuration (base configuration plus block).
        validated: Resolved extension configuration metadata.
        root: Confirmed run root of the finished base run.

    Returns:
        Completed extension manifest indexing both new cases and echoes.

    Raises:
        ValueError: If the base run, its payloads, or its convention differ
            from the bound contract, or an existing extension has another one.
        FileExistsError: If a fresh extension would adopt existing paths.

    Side Effects:
        Writes only below ``case_extension_output_paths``.
    """

    extension = _require_case_extension(validated)
    name = extension["name"]
    base = _load_case_extension_base(config, validated, root)
    paths = case_extension_output_paths(root, name)
    output = paths["preparation"]
    manifest_path = output / "manifest.json"
    definitions = case_definitions(include_native_r3x3=True)
    convention = _configured_array_axis_convention(validated)
    signature_payload = {
        "case_extension_format_version": CASE_EXTENSION_FORMAT_VERSION,
        "name": name,
        "case_ids": extension["case_ids"],
        "case_geometry": {case_id: definitions[case_id].to_json() for case_id in extension["case_ids"]},
        "sampling_masks": {case_id: build_case_mask(definitions[case_id])[1] for case_id in extension["case_ids"]},
        "base_run": base["bindings"],
        "nifti_array_axis_convention": convention,
    }
    signature = json_sha256(signature_payload)
    if manifest_path.is_file():
        existing = load_json(manifest_path, "case-extension manifest")
        if existing.get("preparation_signature_sha256") != signature:
            raise ValueError(f"{manifest_path} was prepared under another base run or case contract.")
        if existing.get("status") == "complete":
            _verify_embedded_hashes(existing)
            return existing
        # An interrupted preparation of the same contract is redone in place;
        # only the extension's own preparation files are rewritten.
        occupied = [
            str(path)
            for key, path in paths.items()
            if key not in ("preparation", "run_manifest") and path.exists()
        ]
    else:
        occupied = [str(path) for path in paths.values() if path.exists()]
    if occupied:
        raise FileExistsError(f"Refusing to adopt existing paths for a case extension: {occupied}")
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    write_json_atomic(
        manifest_path,
        {
            "format_version": CASE_EXTENSION_FORMAT_VERSION,
            "status": "running",
            "operation": name,
            "preparation_signature_sha256": signature,
            "started_utc": utc_now(),
        },
    )
    consumed = _case_extension_consumed_artifacts(base)
    _verify_embedded_hashes(consumed)
    stages = base["stages"]
    source, operator, csm = stages["source"], stages["theoretical_operator"], stages["csm"]
    references, brain = stages["references"], stages["brain_mask"]
    workers = int(config["runtime"]["fft_workers"])
    virtual_coils = int(validated["virtual_coils"])
    yflip = int(operator["sequence_config"]["yflip"])
    zflip = int(operator["sequence_config"]["zflip"])
    lr_case = definitions["lin_low_resolution_r3x2"]
    lr_dir = output / lr_case.case_id

    # LR operator: the same theoretical PSF evaluated on the 148-line grid from
    # the base run's stored trajectories. The native PSF recomputed from those
    # trajectories must first reproduce the base operator bitwise.
    lr_psf = {}
    for echo_index, echo_id in enumerate(ECHO_IDS):
        with np.load(operator["echoes"][echo_index]["trajectory"]["path"], allow_pickle=False) as trajectory:
            delta_ky = np.asarray(trajectory["delta_ky_index"])
            delta_kz = np.asarray(trajectory["delta_kz_index"])
        recomputed = theoretical_psf(
            delta_ky, delta_kz, nlin=NATIVE_MATRIX[1], npar=NATIVE_MATRIX[2], yflip=yflip, zflip=zflip
        )
        stored = np.asarray(open_cfl(operator["echoes"][echo_index]["cases"]["native_r3x1"]["base"]))[..., 0, 0]
        if not np.array_equal(recomputed, stored):
            raise ValueError(f"The stored {echo_id} trajectory does not reproduce the base native PSF.")
        del recomputed, stored
        lr_psf[echo_id] = {
            **_write_theoretical_psf(
                lr_dir / "theoretical_operator" / echo_id / "psf", delta_ky, delta_kz, lr_case, yflip=yflip, zflip=zflip
            ),
            "derivation": "theoretical_psf of the base trajectory on the LIN-low-resolution grid",
            "base_trajectory": operator["echoes"][echo_index]["trajectory"],
            "native_psf_reproduced_bitwise_from_base_trajectory": True,
        }

    # LR references: direct FFT of the LIN-cropped b (and a) on the LR grid,
    # SENSE-combined with the base run's LR maps.
    _, lr_affine, lr_geometry = _gre_nifti_geometry(config, lr_case.matrix_ro_lin_par, convention=convention)
    dicom_references = (
        {}
        if convention == LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
        else {index + 1: _echo_dicom_reference(root, index + 1) for index in range(len(ECHO_IDS))}
    )
    lr_references = {
        echo_id: _write_case_echo_reference(
            source["echoes"][echo_index],
            lr_case,
            Path(csm["lin_low_resolution"]["base"]),
            lr_dir / "references" / echo_id,
            echo_index=echo_index,
            geometry=lr_geometry,
            canonical_affine=lr_affine,
            workers=workers,
            dicom_reference=dicom_references.get(echo_index + 1),
        )
        for echo_index, echo_id in enumerate(ECHO_IDS)
    }

    # LR metrics mask: the formats 1-3 nearest-neighbour mapping of the
    # approved native mask. It is a deterministic function of the approved
    # mask, so the historical contract asks for no separate approval.
    mask_dir = lr_dir / "brain_mask"
    mask_dir.mkdir(parents=True, exist_ok=True)
    lr_mask = _map_mask_to_lr(Path(brain["approved_mask"]["path"]), mask_dir / "brain_mask_lin_low_resolution.nii.gz")

    inputs = {
        "native_r3x2": {
            "maps": csm["native"],
            "psf": {echo_id: consumed["native_psf"][echo_id] for echo_id in ECHO_IDS},
            "references": references["cases"]["native_r3x1"]["echoes"],
            "brain_mask": brain["approved_mask"],
        },
        lr_case.case_id: {
            "maps": csm["lin_low_resolution"],
            "psf": lr_psf,
            "references": lr_references,
            "brain_mask": lr_mask,
        },
    }
    implementation = _case_extension_implementation()
    base_implementation = _historical_implementation(base["cases"]["provenance"]["implementation"])
    provenance = {
        "case_extension": name,
        "extension_config": {"path": validated["config_path"], "sha256": validated["config_sha256"]},
        "base_run": base["bindings"],
        "bart": _bart_identity(bart),
        "implementation": implementation,
        "base_implementation": base_implementation,
    }
    case_records: dict[str, Any] = {}
    subset_checks: dict[str, Any] = {}
    for case_id in extension["case_ids"]:
        case = definitions[case_id]
        pure_mask, mask_metadata = build_case_mask(case)
        validate_pure_cartesian_image_lattice(pure_mask, mask_metadata)
        case_echoes = {}
        for echo_index, echo_id in enumerate(ECHO_IDS):
            echo_dir = output / case_id / echo_id
            psf_record = inputs[case_id]["psf"][echo_id]
            mask_path, wave_record = _synthesize_case_echo_wave_kspace(
                Path(source["echoes"][echo_index]["path"]),
                case,
                Path(psf_record["base"]),
                pure_mask,
                echo_dir,
                virtual_coils=virtual_coils,
                workers=workers,
            )
            if case.matrix_ro_lin_par == NATIVE_MATRIX:
                # Same grid as native_r3x1: the new lattice must carry exactly
                # the completed R3x1 samples, i.e. the same noise realization.
                native_case = base["native_cases"][echo_id]
                subset_checks[f"{case_id}/{echo_id}"] = _acquired_samples_match(
                    Path(wave_record["base"]),
                    Path(native_case["bart_inputs"]["wave_kspace"]["base"]),
                    pure_mask,
                    np.load(native_case["sampling_mask"]["path"], allow_pickle=False),
                )
            manifest = _case_echo_manifest(
                case,
                echo_index,
                sampling_mask={**mask_metadata, "path": str(mask_path), "file_sha256": sha256_file(mask_path)},
                bart_inputs={"maps": inputs[case_id]["maps"], "psf": psf_record, "wave_kspace": wave_record},
                reference_record=inputs[case_id]["references"][echo_id],
                brain_mask_record=inputs[case_id]["brain_mask"],
                provenance=provenance,
                source=source,
            )
            case_manifest = echo_dir / "manifest.json"
            write_json_atomic(case_manifest, manifest)
            case_echoes[echo_id] = {"path": str(case_manifest), "sha256": sha256_file(case_manifest)}
        case_records[case_id] = case_echoes

    run_manifest_path = paths["run_manifest"]
    if not run_manifest_path.exists():
        repository_status = subprocess.run(
            ["git", "status", "--porcelain", "--", str(TOOL_ROOT)],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        write_json_atomic(
            run_manifest_path,
            {
                "format_version": 1,
                "status": "initialized",
                "workflow": config["workflow"],
                "run_name": validated["run_name"],
                "run_root": str(root),
                "case_extension": name,
                "case_ids": extension["case_ids"],
                "created_utc": utc_now(),
                "purpose": (
                    "Extend the finished noise-controlled run with native_r3x2 and lin_low_resolution_r3x2 "
                    "using its own noise split, operator, CSM, references, and approved mask."
                ),
                "config": {
                    "path": validated["config_path"],
                    "sha256": validated["config_sha256"],
                    "snapshot": config,
                },
                "base_run_manifest": base["bindings"]["run_manifest"],
                "base_cases_manifest": base["bindings"]["cases"],
                "repository": {
                    "head": subprocess.run(
                        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True
                    ).stdout.strip(),
                    "tool_working_tree_changes": repository_status,
                },
                "preparation_manifest": str(manifest_path),
                "owned_paths": {key: str(path) for key, path in paths.items()},
                "existing_run_files_modified": False,
            },
        )
    manifest = {
        "format_version": CASE_EXTENSION_FORMAT_VERSION,
        "status": "complete",
        "operation": name,
        "case_extension": name,
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "preparation_signature_sha256": signature,
        "preparation_signature": signature_payload,
        "base_run": base["bindings"],
        "consumed_base_artifacts": consumed,
        "base_implementation": base_implementation,
        "implementation": implementation,
        "noise_realization": {
            "redrawn": False,
            "source_manifest": base["bindings"]["source"],
            "split": source["noise_protocol"]["protocol"]["independent_reference"],
            "echo_noise_seeds": [echo.get("noise_seed") for echo in source["echoes"]],
            "sources": "the base run's hash-verified a = y + alpha z and b = y - z / alpha, unchanged",
            "native_r3x2_acquired_samples_equal_native_r3x1": subset_checks,
        },
        "derived_inputs": {
            "native_r3x2": "base native_r3x1 CSM, PSF, references, and approved mask (identical native grid)",
            lr_case.case_id: {
                "csm": {
                    **csm["lin_low_resolution"],
                    "derivation": "base csm stage: native ecalib maps resampled to the LIN-cropped grid; no new ecalib",
                },
                "theoretical_psf": lr_psf,
                "references": "direct FFT of the LIN-cropped test/reference sources on the LR grid with the LR maps",
                "nifti_geometry": lr_geometry,
                "brain_mask": {
                    **lr_mask,
                    "derivation": "_map_mask_to_lr: affine-aware nearest-neighbour mapping of the approved native mask",
                    "source_approved_mask": brain["approved_mask"],
                    "source_approval": brain.get("approval"),
                    "separate_user_approval_required": False,
                    "reason": "deterministic function of the approved native mask, as in formats 1-3",
                },
            },
        },
        "solver": {
            "backend": "gpu",
            "command": "build_wave_command: bart wave -g -w -f -r <lambda> -i 100 -t 1e-6 (FISTA-r0: -r 0)",
            "iterations": config["sweep"]["iterations"],
            "tolerance": config["sweep"]["tolerance"],
            "base_wavelet_lambdas": list(validated["wavelet_lambdas"]),
            "identical_to_base_run": "enforced: extension configuration equals the base configuration",
        },
        "case_ids": extension["case_ids"],
        "cases": case_records,
        "owned_paths": {key: str(path) for key, path in paths.items()},
        "run_manifest": file_identity(run_manifest_path),
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _dicom_echo_time_ms(dataset: Any) -> float:
    """Find one effective echo time recursively in a DICOM dataset.

    Args:
        dataset: pydicom dataset or nested sequence item.

    Returns:
        Effective echo time in milliseconds.
    """

    direct = getattr(dataset, "EffectiveEchoTime", None)
    if direct is None:
        direct = getattr(dataset, "EchoTime", None)
    if direct is not None:
        return float(direct)
    for element in dataset:
        if element.VR == "SQ":
            for item in element.value:
                try:
                    return _dicom_echo_time_ms(item)
                except ValueError:
                    pass
    raise ValueError("DICOM object contains no effective echo time.")


def _dicom_keyword_values(dataset: Any, keyword: str) -> list[Any]:
    """Collect values for one DICOM keyword through all nested sequences.

    Args:
        dataset: pydicom dataset or nested sequence item.
        keyword: Standard DICOM keyword to collect.

    Returns:
        Values in traversal order.
    """

    values = []
    for element in dataset:
        if element.keyword == keyword:
            values.append(element.value)
        if element.VR == "SQ":
            for item in element.value:
                values.extend(_dicom_keyword_values(item, keyword))
    return values


def inspect_metadata(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Validate all metadata without mixing measured-Wave image data.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed source/measured-Wave/DICOM/sequence metadata manifest.
    """

    import glob
    import mapvbvd
    import pydicom

    output = root / "metadata"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    source_path = Path(str(config["inputs"]["source_twix"])).expanduser().resolve()
    _, _, _, source_metadata = _open_source_twix(source_path)
    measured_path = Path(str(config["inputs"]["measured_wave_twix"])).expanduser().resolve()
    measured_root = mapvbvd.mapVBVD(str(measured_path), quiet=True)
    measurement_index, measured = _select_twix_measurement(measured_root)
    measured_image = measured.image
    measured_image.flagRemoveOS = True
    measured_image.squeeze = True
    measured_shape = tuple(int(value) for value in measured_image.sqzSize)
    if measured_shape != (500, 44, 249, 72, 2):
        raise ValueError(f"Measured-Wave image layout changed: {measured_shape}.")
    echo_values = sorted({int(value) for value in measured_image.Eco})
    if echo_values != [0, 1]:
        raise ValueError(f"Measured-Wave Eco counters changed: {echo_values}.")
    measured_metadata = {
        "measurement_index": measurement_index,
        "mapvbvd_shape_after_remove_os": list(measured_shape),
        "header_logical_matrix_ro_lin_par": [250, 250, 72],
        "observed_image_lin_indices": sorted({int(value) for value in measured_image.Lin}),
        "observed_image_par_indices": sorted({int(value) for value in measured_image.Par}),
        "observed_echo_counters": echo_values,
        "role": "geometry, metadata, orientation, and qualitative validation only",
        "image_samples_used": False,
        "refscan_or_acs_samples_used": False,
        "psf_coefficients_used": False,
    }
    measured_yaps = measured.hdr["MeasYaps"]
    measured_te_s = [
        float(_twix_value(measured_yaps, ("alTE", str(index)), math.nan)) * 1e-6
        for index in range(2)
    ]
    if not np.allclose(measured_te_s, ECHO_TIMES_S, rtol=0.0, atol=1e-9):
        raise ValueError(f"Measured-Wave echo times changed: {measured_te_s}.")
    measured_metadata.update(
        {
            "echo_times_s": measured_te_s,
            "twix_header_matrix_base_phase_partition": [
                int(_twix_value(measured_yaps, ("sKSpace", "lBaseResolution"), -1)),
                int(_twix_value(measured_yaps, ("sKSpace", "lPhaseEncodingLines"), -1)),
                int(_twix_value(measured_yaps, ("sKSpace", "lPartitions"), -1)),
            ],
            "nominal_fov_mm_ro_lin_par": [
                float(_twix_value(measured_yaps, ("sSliceArray", "asSlice", "0", "dReadoutFOV"), math.nan)),
                float(_twix_value(measured_yaps, ("sSliceArray", "asSlice", "0", "dPhaseFOV"), math.nan)),
                float(_twix_value(measured_yaps, ("sSliceArray", "asSlice", "0", "dThickness"), math.nan)),
            ],
        }
    )
    if not np.allclose(measured_metadata["nominal_fov_mm_ro_lin_par"], NATIVE_FOV_MM, rtol=0.0, atol=1e-6):
        raise ValueError("Measured-Wave nominal FOV does not match the approved geometry.")
    dicom_paths: list[Path] = []
    for pattern in config["inputs"]["dicom_globs"]:
        dicom_paths.extend(Path(value).resolve() for value in glob.glob(str(pattern)))
    dicom_records = []
    for path in sorted(set(dicom_paths)):
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True)
        echo_time_ms = _dicom_echo_time_ms(dataset)
        if not any(math.isclose(echo_time_ms, expected, abs_tol=1e-6) for expected in (10.0, 20.0)):
            raise ValueError(f"Unexpected DICOM echo time {echo_time_ms} ms in {path}.")
        record = {
            "path": str(path),
            "sop_instance_uid": str(dataset.SOPInstanceUID),
            "series_instance_uid": str(dataset.SeriesInstanceUID),
            "series_number": int(dataset.SeriesNumber),
            "echo_time_ms": echo_time_ms,
            "echo": 1 if math.isclose(echo_time_ms, 10.0, abs_tol=1e-6) else 2,
            "rows": int(dataset.Rows),
            "columns": int(dataset.Columns),
            "number_of_frames": int(dataset.NumberOfFrames),
        }
        pixel_spacings = _dicom_keyword_values(dataset, "PixelSpacing")
        slice_thicknesses = _dicom_keyword_values(dataset, "SliceThickness")
        orientations = _dicom_keyword_values(dataset, "ImageOrientationPatient")
        positions = _dicom_keyword_values(dataset, "ImagePositionPatient")
        if not pixel_spacings or not slice_thicknesses or not orientations or not positions:
            raise ValueError(f"DICOM geometry metadata is incomplete: {path}")
        unique_pixel_spacing = sorted({tuple(float(value) for value in item) for item in pixel_spacings})
        unique_slice_thickness = sorted({float(value) for value in slice_thicknesses})
        unique_orientation = sorted({tuple(float(value) for value in item) for item in orientations})
        position_values = [tuple(float(value) for value in item) for item in positions]
        record.update(
            {
                "pixel_spacing_mm": [list(value) for value in unique_pixel_spacing],
                "slice_thickness_mm": unique_slice_thickness,
                "image_orientation_patient_lps": [list(value) for value in unique_orientation],
                "image_position_patient_lps_first": list(position_values[0]),
                "image_position_patient_lps_last": list(position_values[-1]),
                "image_position_count": len(position_values),
            }
        )
        if (record["rows"], record["columns"], record["number_of_frames"]) != (256, 256, 72):
            raise ValueError(f"Unexpected DICOM matrix in {path}: {record}.")
        for orientation in unique_orientation:
            row = np.asarray(orientation[:3], dtype=float)
            column = np.asarray(orientation[3:], dtype=float)
            normal = np.cross(row, column)
            if not np.allclose(np.abs(normal), [0.0, 0.0, 1.0], rtol=0.0, atol=1e-6):
                raise ValueError(f"DICOM reference is not transverse: {path}")
        if unique_pixel_spacing != [(0.859375, 0.859375)] or unique_slice_thickness != [2.5]:
            raise ValueError(f"Unexpected DICOM voxel spacing in {path}.")
        if len(position_values) != 72:
            raise ValueError(f"DICOM reference does not contain 72 frame positions: {path}")
        dicom_records.append(record)
    if not dicom_records or {record["echo"] for record in dicom_records} != {1, 2}:
        raise ValueError("DICOM metadata did not provide both 10 ms and 20 ms echo references.")
    sequence_path = Path(str(config["inputs"]["sequence"])).expanduser().resolve()
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "metadata",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "source_twix": {**file_identity(source_path), "metadata": source_metadata},
        "measured_wave_twix": {**file_identity(measured_path), "metadata": measured_metadata},
        "sequence": file_identity(sequence_path),
        "dicom_references": dicom_records,
        "echo_mapping": [
            {"echo": 1, "te_s": 0.010, "twix_eco_counter": 0},
            {"echo": 2, "te_s": 0.020, "twix_eco_counter": 1},
        ],
        "delta_te_s": 0.010,
        "geometry": validated["geometry"],
    }
    write_json_atomic(output / "manifest.json", manifest)
    repository = {
        "head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "submodules": subprocess.run(
            ["git", "submodule", "status", "--recursive"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines(),
    }
    run_manifest = {
        "format_version": 1,
        "status": "initialized",
        "workflow": config["workflow"],
        "run_name": validated["run_name"],
        "run_root": str(root),
        "created_utc": utc_now(),
        "config": {
            "path": validated["config_path"],
            "sha256": validated["config_sha256"],
            "snapshot": config,
        },
        "repository": repository,
        "metadata_manifest": {
            "path": str(output / "manifest.json"),
            "sha256": sha256_file(output / "manifest.json"),
        },
        "production_execution_by_agent": False,
    }
    write_json_atomic(root / "run_manifest.json", run_manifest)
    return manifest


def _bart_identity(bart: str) -> dict[str, Any]:
    """Record the exact BART executable, hash, and reported version.

    Args:
        bart: Resolved BART executable path.

    Returns:
        Executable path/hash and version command output.
    """

    executable = Path(bart).resolve()
    process = subprocess.run(
        [str(executable), "version"], capture_output=True, text=True, check=False
    )
    version_text = (process.stdout + process.stderr).strip()
    return {
        "path": str(executable),
        "sha256": sha256_file(executable),
        "version_output": version_text,
        "version_return_code": process.returncode,
    }


def _validated_case_manifests(root: Path, sweep_name: str = "coarse") -> dict[tuple[str, str], dict[str, Any]]:
    """Load all manifest-indexed, hash-bound prepared case/echo manifests.

    Args:
        root: Confirmed experiment run root.
        sweep_name: Sweep whose cases are requested. A case-extension sweep
            reads ``preparation/<extension>/manifest.json``; every other sweep
            reads the run's ``preparation/cases/manifest.json``.

    Returns:
        Mapping from case/echo keys to paths and validated manifests.
    """

    preparation = _require_complete(root, CASE_EXTENSION_BY_SWEEP.get(sweep_name, "cases"))
    indexed_cases = preparation.get("cases")
    allowed = case_definitions(include_native_r3x3=True)
    if not isinstance(indexed_cases, Mapping) or not indexed_cases or not set(indexed_cases) <= set(allowed):
        raise ValueError("Prepared cases contain no cases or an unsupported case identifier.")
    result = {}
    for case_id in indexed_cases:
        if not isinstance(indexed_cases[case_id], Mapping) or set(indexed_cases[case_id]) != set(ECHO_IDS):
            raise ValueError(f"Prepared case must contain both echoes: {case_id}")
        for echo_id in ECHO_IDS:
            record = indexed_cases[case_id][echo_id]
            path = Path(record["path"])
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"Prepared case manifest changed: {path}")
            manifest = load_json(path, f"{case_id}/{echo_id} manifest")
            if manifest.get("status") != "complete":
                raise ValueError(f"Prepared case is not complete: {case_id}/{echo_id}")
            if manifest.get("geometry") != allowed[case_id].to_json():
                raise ValueError(f"Prepared case geometry changed: {case_id}/{echo_id}")
            mask = np.load(manifest["sampling_mask"]["path"], allow_pickle=False)
            validate_pure_cartesian_image_lattice(mask, manifest["sampling_mask"])
            if sha256_file(Path(manifest["sampling_mask"]["path"])) != manifest["sampling_mask"]["file_sha256"]:
                raise ValueError(f"Prepared sampling mask changed: {case_id}/{echo_id}")
            for input_record in manifest["bart_inputs"].values():
                base = Path(input_record["base"])
                if sha256_file(base.with_suffix(".cfl")) != input_record["payload_sha256"]:
                    raise ValueError(f"Prepared BART input changed: {base}")
            result[(case_id, echo_id)] = {"path": path, "manifest": manifest}
    return result


def _fine_settings(root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load user-recorded fine settings bound to coarse results.

    Args:
        root: Confirmed experiment run root.

    Returns:
        Explicit fine settings for every case/echo group.
    """

    path = root / "selections" / "refinement_request.json"
    document = load_json(path, "refinement request")
    if document.get("status") != "approved_for_fine_sweep":
        raise ValueError("Fine sweep requires an approved refinement request.")
    result = {}
    case_ids = sorted({case_id for case_id, _ in _validated_case_manifests(root)})
    for case_id in case_ids:
        for echo_id in ECHO_IDS:
            settings = document["groups"][case_id][echo_id]
            result[(case_id, echo_id)] = [dict(value) for value in settings]
    return result


def _parse_bart_log(path: Path) -> dict[str, Any]:
    """Extract available optimizer diagnostics from one BART log.

    Args:
        path: Combined BART stdout/stderr log.

    Returns:
        Parsed eigenvalue, timing, iteration, and convergence fields.
    """

    text = path.read_text(encoding="utf-8")
    diagnostics: dict[str, Any] = {"convergence_reported": False}
    patterns = {
        "maximum_eigenvalue": r"Max eval:\s*([0-9.eE+-]+)",
        "internal_reconstruction_seconds": r"Reconstruction time:\s*([0-9.eE+-]+) seconds",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            diagnostics[key] = float(match.group(1))
    iteration_matches = re.findall(r"(?:iter(?:ation)?)[^0-9]*([0-9]+)", text, flags=re.IGNORECASE)
    diagnostics["last_reported_iteration"] = int(iteration_matches[-1]) if iteration_matches else None
    diagnostics["convergence_reported"] = bool(re.search(r"converged", text, flags=re.IGNORECASE))
    return diagnostics


def _free_gpu_memory_mib() -> int:
    """Return the free memory of the least-loaded visible GPU from ``nvidia-smi``.

    Returns:
        Largest per-GPU free memory in MiB.

    Raises:
        RuntimeError: If ``nvidia-smi`` is unavailable or reports nothing.
    """

    process = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    values = [int(line) for line in process.stdout.split() if line.strip().isdigit()]
    if process.returncode != 0 or not values:
        raise RuntimeError("nvidia-smi did not report GPU memory; cannot check GPU headroom.")
    return max(values)


def _wait_for_gpu_headroom(
    minimum_free_mib: int, *, poll_seconds: float = 30.0, timeout_seconds: float = 4 * 3600
) -> dict[str, Any] | None:
    """Wait until a shared GPU has room for one more BART job.

    Args:
        minimum_free_mib: Required free GPU memory in MiB; zero disables the check.
        poll_seconds: Delay between ``nvidia-smi`` queries.
        timeout_seconds: Longest total wait before giving up.

    Returns:
        ``None`` when disabled, otherwise the free memory seen at launch and the wait time.

    Raises:
        TimeoutError: If the headroom does not appear within the timeout.
    """

    if minimum_free_mib <= 0:
        return None
    started = time.perf_counter()
    while True:
        free = _free_gpu_memory_mib()
        if free >= minimum_free_mib:
            return {"free_mib_at_launch": free, "required_free_mib": minimum_free_mib,
                    "waited_seconds": time.perf_counter() - started}
        if time.perf_counter() - started > timeout_seconds:
            raise TimeoutError(f"GPU free memory stayed below {minimum_free_mib} MiB for {timeout_seconds:.0f} s.")
        print(f"Waiting for GPU headroom: {free} MiB free, {minimum_free_mib} MiB required.", flush=True)
        time.sleep(poll_seconds)


def run_sweep(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    root: Path,
    *,
    sweep: str,
    resume: bool,
    validate_only: bool,
    min_free_gpu_mib: int = 0,
) -> dict[str, Any]:
    """Validate or execute a coarse/fine/case-extension GPU BART Wave sweep.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        sweep: ``coarse``, ``fine``, or the configured case-extension sweep.
        resume: Reuse only exact hash- and command-matched completed jobs.
        validate_only: Validate job inputs/counts without launching BART.
        min_free_gpu_mib: Free GPU memory required before each BART launch on
            a shared GPU; zero (default) launches without checking.

    Returns:
        Validation summary or completed sweep manifest.
    """

    if sweep not in {"coarse", "fine", *CASE_EXTENSION_BY_SWEEP}:
        raise ValueError("Sweep must be coarse, fine, or a case-extension sweep.")
    cases = _validated_case_manifests(root, sweep)
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    identity = _bart_identity(bart)
    if sweep in CASE_EXTENSION_BY_SWEEP:
        # The extension's grid is the run's grid plus optional additive values.
        extension_settings = _require_case_extension(validated, sweep)["candidate_settings"]
        settings_by_group = {key: [dict(value) for value in extension_settings] for key in cases}
    elif sweep == "coarse":
        settings_by_group = {key: [dict(value) for value in validated["candidate_settings"]] for key in cases}
    else:
        settings_by_group = _fine_settings(root)
    expected_jobs = sum(len(values) for values in settings_by_group.values())
    if validate_only:
        return {"status": "validated_only", "sweep": sweep, "job_count": expected_jobs}
    output_root = root / "reconstructions" / sweep
    records = []
    for (case_id, echo_id), case_record in cases.items():
        case = case_record["manifest"]
        for setting in settings_by_group[(case_id, echo_id)]:
            name = candidate_name(setting)
            output = output_root / case_id / echo_id / name
            output.mkdir(parents=True, exist_ok=True)
            manifest_path = output / "manifest.json"
            final_base = output / "image_wave"
            partial_base = output / "image_wave_partial"
            command = build_wave_command(
                bart,
                setting,
                maps=case["bart_inputs"]["maps"]["base"],
                psf=case["bart_inputs"]["psf"]["base"],
                kspace=case["bart_inputs"]["wave_kspace"]["base"],
                output=partial_base,
            )
            signature_payload = {
                "case_manifest_sha256": sha256_file(case_record["path"]),
                "setting": setting,
                "command": command,
                "bart": identity,
                "backend": "gpu",
            }
            signature = json_sha256(signature_payload)
            if manifest_path.is_file():
                old = load_json(manifest_path, "candidate manifest")
                final_hash = (
                    sha256_file(final_base.with_suffix(".cfl"))
                    if final_base.with_suffix(".cfl").is_file()
                    else None
                )
                if resume and completed_manifest_reusable(old, signature, final_hash):
                    records.append({"path": str(manifest_path), "sha256": sha256_file(manifest_path)})
                    continue
                if final_base.with_suffix(".cfl").exists() or final_base.with_suffix(".hdr").exists():
                    raise ValueError(f"Refusing to overwrite stale completed-looking output: {final_base}")
            pending = {
                "format_version": 1,
                "status": "running",
                "sweep": sweep,
                "case_id": case_id,
                "echo_id": echo_id,
                "echo": case["echo"],
                "te_s": case["te_s"],
                "setting": setting,
                "signature_sha256": signature,
                "signature": signature_payload,
                "started_utc": utc_now(),
            }
            write_json_atomic(manifest_path, pending)
            gpu_headroom = _wait_for_gpu_headroom(min_free_gpu_mib)
            run = _run_logged(command, output / "bart.log")
            if gpu_headroom is not None:
                run["gpu_headroom_check"] = gpu_headroom
            if setting["method"] == "llr":
                recombination = recombine_split_complex_cfl(partial_base, final_base)
            else:
                partial_base.with_suffix(".hdr").replace(final_base.with_suffix(".hdr"))
                partial_base.with_suffix(".cfl").replace(final_base.with_suffix(".cfl"))
                recombination = None
            expected_shape = tuple(case["geometry"]["matrix_ro_lin_par"])
            observed = read_shape(final_base)
            if observed[:3] != expected_shape or any(value != 1 for value in observed[3:]):
                raise ValueError(f"BART output shape {observed} differs from {expected_shape}.")
            image = open_cfl(final_base)
            if not np.isfinite(image).all():
                raise ValueError(f"BART output is non-finite: {final_base}")
            pending.update(
                {
                    "status": "complete",
                    "ended_utc": utc_now(),
                    "run": run,
                    "bart_diagnostics": _parse_bart_log(Path(run["log"])),
                    "requested_maximum_iterations": 100,
                    "requested_tolerance": 1e-6,
                    "input_kspace_norm_for_restoration": case["bart_inputs"]["wave_kspace"]["l2_norm"],
                    "input_encoding_shape_for_restoration": case["bart_inputs"]["wave_kspace"]["shape"][:3],
                    "recombination": recombination,
                    "output": cfl_record(final_base),
                }
            )
            write_json_atomic(manifest_path, pending)
            records.append({"path": str(manifest_path), "sha256": sha256_file(manifest_path)})
    sweep_manifest = {
        "format_version": 1,
        "status": "complete",
        "sweep": sweep,
        "created_utc": utc_now(),
        "backend": "gpu",
        "bart": identity,
        "job_count": expected_jobs,
        "candidate_manifests": records,
    }
    write_json_atomic(output_root / "sweep_manifest.json", sweep_manifest)
    return sweep_manifest


def _load_sweep(root: Path, sweep: str) -> tuple[Path, dict[str, Any]]:
    """Load and hash-validate every candidate in a completed sweep.

    Args:
        root: Confirmed experiment run root.
        sweep: Coarse or fine sweep identifier.

    Returns:
        Sweep manifest path and parsed validated manifest.
    """

    path = root / "reconstructions" / sweep / "sweep_manifest.json"
    manifest = load_json(path, f"{sweep} sweep manifest")
    if manifest.get("status") != "complete" or manifest.get("sweep") != sweep:
        raise ValueError(f"{sweep} sweep is not complete.")
    for record in manifest["candidate_manifests"]:
        candidate_path = Path(record["path"])
        if sha256_file(candidate_path) != record["sha256"]:
            raise ValueError(f"Candidate manifest changed: {candidate_path}")
        candidate = load_json(candidate_path, "candidate manifest")
        output = Path(candidate["output"]["base"])
        if sha256_file(output.with_suffix(".cfl")) != candidate["output"]["payload_sha256"]:
            raise ValueError(f"Candidate payload changed: {output}")
    return path, manifest


def _candidate_documents(sweep: Mapping[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index candidates without scanning reconstruction directories.

    Args:
        sweep: Completed sweep manifest.

    Returns:
        Mapping from case/echo/candidate keys to job manifests.
    """

    result = {}
    for record in sweep["candidate_manifests"]:
        document = load_json(Path(record["path"]), "candidate manifest")
        key = (document["case_id"], document["echo_id"], candidate_name(document["setting"]))
        if key in result:
            raise ValueError(f"Sweep repeats candidate {key}.")
        result[key] = document
    return result


def _restoration_encoding_shape(document: Mapping[str, Any]) -> tuple[int, int, int]:
    """Resolve the extended BART Wave FFT grid for one reconstruction.

    Args:
        document: Completed reconstruction job manifest.

    Returns:
        Extended-RO/LIN/PAR encoding shape used by BART ``wave``.
    """

    recorded = document.get("input_encoding_shape_for_restoration")
    if recorded is not None:
        shape = tuple(int(value) for value in recorded)
    else:
        output_shape = tuple(int(value) for value in document["output"]["shape"][:3])
        shape = (EXTENDED_READOUT, output_shape[1], output_shape[2])
    if len(shape) != 3 or shape[0] != EXTENDED_READOUT:
        raise ValueError(f"Unexpected BART Wave restoration grid: {shape}.")
    return shape


def _restoration_record(document: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the fixed scale and phase correction for one BART output.

    Args:
        document: Completed reconstruction job manifest.

    Returns:
        JSON-native restoration inputs and complex factor components.
    """

    image_shape = tuple(int(value) for value in document["output"]["shape"][:3])
    encoding_shape = _restoration_encoding_shape(document)
    kspace_norm = float(document["input_kspace_norm_for_restoration"])
    factor = bart_wave_restoration_factor(image_shape, kspace_norm, encoding_shape)
    return {
        "convention_version": GRE_BART_OUTPUT_CONVENTION_VERSION,
        "policy": (
            "restore BART input L2 normalization, unnormalized extended-grid FFT scale, "
            "and deterministic fftmod global phase"
        ),
        "kspace_l2_norm": kspace_norm,
        "image_shape_ro_lin_par": list(image_shape),
        "encoding_shape_extended_ro_lin_par": list(encoding_shape),
        "factor_real": float(factor.real),
        "factor_imaginary": float(factor.imag),
        "factor_magnitude": float(abs(factor)),
        "candidate_specific_fit": False,
    }


def _scaling_matches_current_bart_convention(
    recorded: Any, expected: Mapping[str, Any]
) -> tuple[bool, str]:
    """Compare an evaluation scaling record with the current fixed convention.

    Args:
        recorded: Scaling metadata stored for one evaluated candidate.
        expected: Scaling metadata recomputed from its reconstruction manifest.

    Returns:
        A match flag and the provenance basis. Records made immediately before
        the explicit convention marker was added are accepted only when every
        other field exactly matches the current convention.
    """

    if not isinstance(recorded, Mapping):
        return False, "invalid"
    recorded_dict = dict(recorded)
    expected_dict = dict(expected)
    if recorded_dict == expected_dict:
        return True, "explicit convention marker"
    legacy_expected = dict(expected_dict)
    legacy_expected.pop("convention_version", None)
    if "convention_version" not in recorded_dict and recorded_dict == legacy_expected:
        return True, "exact legacy scaling audit"
    return False, "mismatch"


def _audit_evaluation_bart_convention(
    evaluation: Mapping[str, Any], sweep: Mapping[str, Any]
) -> dict[str, Any]:
    """Prove that a completed evaluation used the current BART output scaling.

    Args:
        evaluation: Completed coarse evaluation manifest.
        sweep: Hash-validated coarse sweep manifest.

    Returns:
        JSON-native audit record describing the convention and validation basis.

    Raises:
        ValueError: If metric provenance, candidate coverage, or any fixed
            restoration record does not match the current convention.
    """

    if evaluation.get("status") != "complete":
        raise ValueError("Coarse evaluation is not complete.")
    recorded_version = evaluation.get("bart_output_convention_version")
    if recorded_version not in (None, GRE_BART_OUTPUT_CONVENTION_VERSION):
        raise ValueError("Coarse evaluation records an incompatible BART output convention.")
    _verify_embedded_hashes(evaluation)
    metrics_record = evaluation.get("metrics")
    if not isinstance(metrics_record, Mapping) or not isinstance(metrics_record.get("path"), str):
        raise ValueError("Coarse evaluation does not bind its metrics file.")
    metrics = load_json(Path(metrics_record["path"]), "coarse evaluation metrics")
    records = metrics.get("per_echo")
    if not isinstance(records, list):
        raise ValueError("Coarse evaluation metrics do not contain per-echo records.")

    candidates = _candidate_documents(sweep)
    if len(records) != len(candidates):
        raise ValueError("Coarse evaluation candidate count does not match the coarse sweep.")
    seen: set[tuple[str, str, str]] = set()
    bases: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Coarse evaluation contains an invalid per-echo record.")
        key = (str(record.get("case_id")), str(record.get("echo_id")), str(record.get("candidate_name")))
        document = candidates.get(key)
        if document is None or key in seen:
            raise ValueError(f"Coarse evaluation has missing or repeated candidate provenance: {key}.")
        expected_manifest = Path(document["output"]["base"]).parent / "manifest.json"
        candidate_record = record.get("candidate_manifest")
        if (
            not isinstance(candidate_record, Mapping)
            or candidate_record.get("path") != str(expected_manifest)
        ):
            raise ValueError(f"Coarse evaluation candidate manifest does not match the sweep: {key}.")
        matches, basis = _scaling_matches_current_bart_convention(
            record.get("scaling"), _restoration_record(document)
        )
        if not matches:
            raise ValueError(f"Coarse evaluation uses stale BART output scaling for {key}.")
        bases.add(basis)
        seen.add(key)
    if seen != set(candidates):
        raise ValueError("Coarse evaluation does not cover every coarse candidate exactly once.")
    return {
        "convention_version": GRE_BART_OUTPUT_CONVENTION_VERSION,
        "validation": sorted(bases),
        "candidate_records_verified": len(seen),
        "metrics_sha256": str(metrics_record["sha256"]),
    }


def _complex_candidate(document: Mapping[str, Any]) -> np.ndarray:
    """Load one BART image and restore its internal normalization.

    Args:
        document: Completed reconstruction job manifest.

    Returns:
        Three-dimensional complex64 image on restored input scale.
    """

    values = np.asarray(open_cfl(document["output"]["base"])).squeeze()
    restored = restore_bart_normalization(
        values,
        float(document["input_kspace_norm_for_restoration"]),
        _restoration_encoding_shape(document),
    )
    if restored.ndim != 3:
        raise ValueError(f"Restored BART candidate must be 3-D, got {restored.shape}.")
    return restored


def _candidate_nifti_arrays(
    candidate: np.ndarray, orientation: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one logical complex reconstruction to viewable RAS arrays.

    Args:
        candidate: Three-dimensional complex reconstruction in GRE logical order.
        orientation: Validated logical-to-canonical-RAS geometry record.

    Returns:
        Float32 magnitude and wrapped-phase arrays in canonical RAS order.
    """

    values = np.asarray(candidate)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("NIfTI export requires one finite three-dimensional candidate.")
    canonical = _apply_orientation(
        values,
        orientation["logical_to_canonical_ras_transform"],
    )
    expected_shape = tuple(int(value) for value in orientation["canonical_ras_shape"])
    if canonical.shape != expected_shape:
        raise ValueError(
            f"Canonical candidate shape {canonical.shape} differs from {expected_shape}."
        )
    magnitude = np.abs(canonical).astype(np.float32)
    phase = np.angle(canonical).astype(np.float32)
    return magnitude, phase


def _normalize_magnitude_for_display(
    magnitude: np.ndarray, *, percentile: float = 99.0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the documented MPRAGE-style positive-voxel normalization.

    Args:
        magnitude: Finite nonnegative magnitude image on restored scale.
        percentile: Positive-voxel percentile mapped to one.

    Returns:
        Float32 display magnitude and JSON-native normalization metadata.
    """

    values = np.asarray(magnitude, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Display normalization requires a finite nonnegative 3-D magnitude.")
    if not 0.0 < percentile <= 100.0:
        raise ValueError("Display normalization percentile must lie in (0, 100].")
    positive = values[values > 0]
    if positive.size == 0:
        raise ValueError("Magnitude image has no positive voxels to normalize.")
    scale = float(np.percentile(positive, percentile))
    if not math.isfinite(scale) or scale <= np.finfo(np.float32).tiny:
        raise ValueError("Magnitude display normalization produced an invalid scale.")
    normalized = np.ascontiguousarray((values / scale).astype(np.float32, copy=False))
    return normalized, {
        "Method": "positive-finite-percentile",
        "Percentile": percentile,
        "InputPercentileValue": scale,
        "OutputPercentileValue": 1.0,
        "Clipped": False,
    }


def _save_nifti_atomic(image: Any, path: Path) -> None:
    """Save one NIfTI through an adjacent temporary file and atomic rename.

    Args:
        image: Nibabel image object to serialize.
        path: Final ``.nii`` or ``.nii.gz`` output path.

    Returns:
        None. The destination is replaced only after serialization succeeds.
    """

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.nii.gz")
    try:
        import nibabel as nib

        nib.save(image, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_exportable_case_geometry(
    cases: Mapping[tuple[str, str], Mapping[str, Any]], validated: Mapping[str, Any]
) -> None:
    """Check that every prepared case may export NIfTIs with its recorded geometry.

    Every candidate inherits its case reference geometry. The references stage
    verified product-convention geometry against the scanner DICOM, so the
    export re-checks that record instead of recomputing the correlation.

    Args:
        cases: Validated case/echo manifests from ``_validated_case_manifests``.
        validated: Resolved configuration metadata.

    Returns:
        None when every case may be exported.

    Raises:
        ValueError: If a case records another NIfTI array-axis convention than
            configured, or a product-convention reference lacks its passing
            scanner-DICOM orientation check.
    """

    for (case_id, echo_id), entry in cases.items():
        reference = entry["manifest"]["direct_fft_reference"]
        orientation = reference["nifti_orientation"]
        _require_array_axis_convention(orientation, validated, context=f"The {case_id}/{echo_id} prepared case")
        if (
            _recorded_array_axis_convention(orientation) != LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
            and reference.get("dicom_orientation_check", {}).get("passed") is not True
        ):
            raise ValueError(f"The {case_id}/{echo_id} reference has no passing scanner-DICOM orientation check.")


def export_sweep_nifti(
    validated: Mapping[str, Any], root: Path, *, sweep_name: str
) -> dict[str, Any]:
    """Export every restored sweep candidate as magnitude and phase NIfTI.

    Args:
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        sweep_name: Coarse or fine sweep identifier.

    Returns:
        Completed export manifest with candidate-level image identities.

    Raises:
        ValueError: If a prepared case records another NIfTI array-axis
            convention than configured, or a product-convention reference
            lacks its passing scanner-DICOM orientation check.
    """

    import nibabel as nib

    sweep_path, sweep = _load_sweep(root, sweep_name)
    sweep_identity = file_identity(sweep_path)
    cases = _validated_case_manifests(root, sweep_name)
    _require_exportable_case_geometry(cases, validated)
    candidates = _candidate_documents(sweep)
    export_manifest_path = root / "reconstructions" / sweep_name / "nifti_export_manifest.json"
    if export_manifest_path.is_file():
        previous = load_json(export_manifest_path, f"{sweep_name} NIfTI export manifest")
        if (
            previous.get("status") == "complete"
            and previous.get("config_sha256") == validated["config_sha256"]
            and previous.get("export_version") == GRE_NIFTI_EXPORT_VERSION
            and previous.get("sweep_manifest", {}).get("sha256") == sweep_identity["sha256"]
        ):
            _verify_embedded_hashes(previous)
            return previous

    records = []
    for key in sorted(candidates):
        case_id, echo_id, name = key
        document = candidates[key]
        case = cases[(case_id, echo_id)]["manifest"]
        orientation = case["direct_fft_reference"]["nifti_orientation"]
        output_base = Path(document["output"]["base"])
        candidate_manifest_path = output_base.parent / "manifest.json"
        restoration = _restoration_record(document)
        signature_payload = {
            "export_version": GRE_NIFTI_EXPORT_VERSION,
            "candidate_manifest_sha256": sha256_file(candidate_manifest_path),
            "candidate_payload_sha256": document["output"]["payload_sha256"],
            "restoration": restoration,
            "orientation": orientation,
            "components": ["magnitude", "wrapped_phase"],
            "magnitude_display_normalization": {
                "method": "positive-finite-percentile",
                "percentile": 99.0,
            },
        }
        signature = json_sha256(signature_payload)
        job_manifest_path = output_base.parent / "nifti_export_manifest.json"
        if job_manifest_path.is_file():
            previous_job = load_json(job_manifest_path, "candidate NIfTI export manifest")
            if previous_job.get("status") == "complete" and previous_job.get("signature_sha256") == signature:
                _verify_embedded_hashes(previous_job)
                records.append(file_identity(job_manifest_path))
                continue
            previous_version = previous_job.get("signature", {}).get("export_version")
            if not isinstance(previous_version, int) or previous_version >= GRE_NIFTI_EXPORT_VERSION:
                raise ValueError(f"Stale NIfTI export manifest requires review: {job_manifest_path}")

        candidate = _complex_candidate(document)
        restored_magnitude, phase = _candidate_nifti_arrays(candidate, orientation)
        magnitude, magnitude_normalization = _normalize_magnitude_for_display(
            restored_magnitude,
            percentile=99.0,
        )
        affine = np.asarray(orientation["canonical_ras_affine"], dtype=float)
        magnitude_path = output_base.parent / "image_wave_magnitude_ras.nii.gz"
        phase_path = output_base.parent / "image_wave_phase_ras.nii.gz"
        magnitude_image = nib.Nifti1Image(magnitude, affine)
        magnitude_image.header["cal_min"] = 0.0
        magnitude_image.header["cal_max"] = float(np.percentile(magnitude, 99.5))
        magnitude_image.set_qform(affine, code=1)
        magnitude_image.set_sform(affine, code=1)
        phase_image = nib.Nifti1Image(phase, affine)
        phase_image.header["cal_min"] = -math.pi
        phase_image.header["cal_max"] = math.pi
        phase_image.set_qform(affine, code=1)
        phase_image.set_sform(affine, code=1)
        _save_nifti_atomic(magnitude_image, magnitude_path)
        _save_nifti_atomic(phase_image, phase_path)
        job_manifest = {
            "format_version": 1,
            "status": "complete",
            "created_utc": utc_now(),
            "sweep": sweep_name,
            "case_id": case_id,
            "echo_id": echo_id,
            "candidate_name": name,
            "setting": document["setting"],
            "signature_sha256": signature,
            "signature": signature_payload,
            "bart_wave_restoration": restoration,
            "source_candidate_manifest": file_identity(candidate_manifest_path),
            "magnitude_nifti": {
                **file_identity(magnitude_path),
                "dtype": "float32",
                "shape": list(magnitude.shape),
                "orientation": "RAS",
                "units": "normalized arbitrary",
                "normalization": magnitude_normalization,
                "header_calibration_window": [
                    float(magnitude_image.header["cal_min"]),
                    float(magnitude_image.header["cal_max"]),
                ],
            },
            "phase_nifti": {
                **file_identity(phase_path),
                "dtype": "float32",
                "shape": list(phase.shape),
                "orientation": "RAS",
                "units": "radians",
                "range": [-math.pi, math.pi],
                "header_calibration_window": [-math.pi, math.pi],
            },
            "reference_magnitude_nifti": case["direct_fft_reference"]["magnitude_nifti"],
            "reference_phase_nifti": case["direct_fft_reference"]["phase_nifti"],
        }
        write_json_atomic(job_manifest_path, job_manifest)
        records.append(file_identity(job_manifest_path))

    manifest = {
        "format_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "sweep": sweep_name,
        "config_sha256": validated["config_sha256"],
        "export_version": GRE_NIFTI_EXPORT_VERSION,
        "bart_output_convention_version": GRE_BART_OUTPUT_CONVENTION_VERSION,
        "sweep_manifest": sweep_identity,
        "candidate_count": len(records),
        "components": ["magnitude", "wrapped_phase"],
        "stored_orientation": "canonical RAS",
        "magnitude_display_normalization": "positive-voxel p99 mapped to 1, matching MPRAGE export convention",
        "quantitative_metrics_source": "restored complex BART CFL, not display-normalized NIfTI",
        "candidate_export_manifests": records,
    }
    write_json_atomic(export_manifest_path, manifest)
    return manifest


def _magnitude_metrics(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute magnitude fidelity and fixed-background QC metrics.

    Args:
        reference: Complex direct-FFT reference.
        candidate: Complex reconstruction on restored scale.
        mask: Approved fixed brain mask.

    Returns:
        Magnitude, gradient, background, finite, and dynamic-range metrics.
    """

    from skimage.metrics import structural_similarity

    ref = np.abs(np.asarray(reference, dtype=np.complex64)).astype(np.float64)
    cand = np.abs(np.asarray(candidate, dtype=np.complex64)).astype(np.float64)
    brain = np.asarray(mask, dtype=bool)
    if ref.shape != cand.shape or ref.shape != brain.shape or not np.any(brain):
        raise ValueError("Magnitude metric arrays and approved brain mask must match.")
    ref_values = ref[brain]
    cand_values = cand[brain]
    error = cand_values - ref_values
    reference_norm = float(np.linalg.norm(ref_values))
    data_range = float(np.percentile(ref_values, 99.5) - np.percentile(ref_values, 0.5))
    if reference_norm <= 0 or data_range <= 0:
        raise ValueError("Magnitude reference has invalid scale in the brain mask.")
    centered_ref = ref_values - np.mean(ref_values)
    centered_cand = cand_values - np.mean(cand_values)
    ncc_denominator = float(np.linalg.norm(centered_ref) * np.linalg.norm(centered_cand))
    gradient_error = 0.0
    gradient_reference = 0.0
    gradient_candidate = 0.0
    gradient_cross = 0.0
    for axis in range(3):
        ref_gradient = np.gradient(ref, axis=axis)[brain]
        cand_gradient = np.gradient(cand, axis=axis)[brain]
        difference = cand_gradient - ref_gradient
        gradient_error += float(np.vdot(difference, difference).real)
        gradient_reference += float(np.vdot(ref_gradient, ref_gradient).real)
        gradient_candidate += float(np.vdot(cand_gradient, cand_gradient).real)
        gradient_cross += float(np.vdot(ref_gradient, cand_gradient).real)
    background = ~brain
    low_reference = ref <= 0.01 * float(np.percentile(ref_values, 99))
    background &= low_reference
    if not np.any(background):
        background = ~brain
    absolute_error = np.abs(error)
    _, ssim_map = structural_similarity(ref, cand, data_range=data_range, full=True)
    return {
        "nrmse_brain": float(np.linalg.norm(error) / reference_norm),
        "ssim_brain": float(np.mean(ssim_map[brain])),
        "ncc_brain": float(np.vdot(centered_ref, centered_cand).real / ncc_denominator) if ncc_denominator > 0 else math.nan,
        "mean_bias_brain": float(np.mean(error)),
        "median_bias_brain": float(np.median(error)),
        "absolute_error_p50": float(np.percentile(absolute_error, 50)),
        "absolute_error_p90": float(np.percentile(absolute_error, 90)),
        "absolute_error_p95": float(np.percentile(absolute_error, 95)),
        "absolute_error_p99": float(np.percentile(absolute_error, 99)),
        "gradient_nrmse_brain": float(math.sqrt(gradient_error / gradient_reference)) if gradient_reference > 0 else math.nan,
        "gradient_ncc_brain": float(gradient_cross / math.sqrt(gradient_reference * gradient_candidate)) if gradient_reference > 0 and gradient_candidate > 0 else math.nan,
        "background_energy_fraction": float(np.vdot(cand[background], cand[background]).real / np.vdot(cand, cand).real),
        "finite_fraction": float(np.mean(np.isfinite(cand))),
        "candidate_maximum": float(np.max(cand)),
        "candidate_p999": float(np.percentile(cand, 99.9)),
    }


def _global_echo_metrics(
    references: Sequence[np.ndarray],
    candidates: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    phase_supports: Sequence[np.ndarray],
    per_echo_metrics: Sequence[Mapping[str, Any]],
    measured_kspace_norms: Sequence[float],
) -> dict[str, float]:
    """Compute energy-pooled fidelity metrics across multiple GRE echoes.

    Args:
        references: Complex direct-FFT reference volumes ordered by echo.
        candidates: Complex reconstructions matching ``references``.
        masks: Fixed brain masks for the corresponding echo grids.
        phase_supports: Reference-derived nonempty phase supports.
        per_echo_metrics: Existing convention-v2 metric records used for SSIM
            and acquired-data residual aggregation.
        measured_kspace_norms: Positive measured-data L2 norms by echo.

    Returns:
        Joint magnitude, gradient, phase, background, SSIM, and data-residual
        metrics. NRMSE denominators pool reference energy before division.

    Raises:
        ValueError: If echo counts, geometry, supports, or scales are invalid.
    """

    count = len(references)
    if count < 2 or not (
        len(candidates)
        == len(masks)
        == len(phase_supports)
        == len(per_echo_metrics)
        == len(measured_kspace_norms)
        == count
    ):
        raise ValueError("Global echo metrics require aligned inputs for at least two echoes.")

    reference_parts = []
    candidate_parts = []
    error_parts = []
    phase_error_parts = []
    gradient_error = 0.0
    gradient_reference = 0.0
    gradient_candidate = 0.0
    gradient_cross = 0.0
    background_energy = 0.0
    candidate_energy = 0.0
    residual_error_squared = 0.0
    measured_squared = 0.0
    for reference, candidate, mask, phase_support, metrics, measured_norm in zip(
        references,
        candidates,
        masks,
        phase_supports,
        per_echo_metrics,
        measured_kspace_norms,
        strict=True,
    ):
        ref_complex = np.asarray(reference, dtype=np.complex64)
        cand_complex = np.asarray(candidate, dtype=np.complex64)
        brain = np.asarray(mask, dtype=bool)
        support = np.asarray(phase_support, dtype=bool)
        if (
            ref_complex.shape != cand_complex.shape
            or ref_complex.shape != brain.shape
            or ref_complex.shape != support.shape
            or not np.any(brain)
            or not np.any(support)
            or not np.isfinite(ref_complex).all()
            or not np.isfinite(cand_complex).all()
        ):
            raise ValueError("Global echo metric arrays, masks, and supports must match and be finite.")
        if not math.isfinite(float(measured_norm)) or float(measured_norm) <= 0:
            raise ValueError("Global data-residual aggregation requires positive k-space norms.")

        ref = np.abs(ref_complex).astype(np.float64)
        cand = np.abs(cand_complex).astype(np.float64)
        ref_values = ref[brain]
        cand_values = cand[brain]
        reference_parts.append(ref_values)
        candidate_parts.append(cand_values)
        error_parts.append(cand_values - ref_values)
        phase_error_parts.append(
            np.angle(cand_complex[support] * np.conj(ref_complex[support])).astype(np.float64)
        )
        for axis in range(3):
            ref_gradient = np.gradient(ref, axis=axis)[brain]
            cand_gradient = np.gradient(cand, axis=axis)[brain]
            difference = cand_gradient - ref_gradient
            gradient_error += float(np.vdot(difference, difference).real)
            gradient_reference += float(np.vdot(ref_gradient, ref_gradient).real)
            gradient_candidate += float(np.vdot(cand_gradient, cand_gradient).real)
            gradient_cross += float(np.vdot(ref_gradient, cand_gradient).real)

        background = (~brain) & (ref <= 0.01 * float(np.percentile(ref_values, 99)))
        if not np.any(background):
            background = ~brain
        background_energy += float(np.vdot(cand[background], cand[background]).real)
        candidate_energy += float(np.vdot(cand, cand).real)
        residual = float(metrics["normalized_acquired_data_residual"])
        residual_error_squared += (residual * float(measured_norm)) ** 2
        measured_squared += float(measured_norm) ** 2

    reference_values = np.concatenate(reference_parts)
    candidate_values = np.concatenate(candidate_parts)
    errors = np.concatenate(error_parts)
    phase_errors = np.concatenate(phase_error_parts)
    reference_norm = float(np.linalg.norm(reference_values))
    centered_reference = reference_values - np.mean(reference_values)
    centered_candidate = candidate_values - np.mean(candidate_values)
    ncc_denominator = float(np.linalg.norm(centered_reference) * np.linalg.norm(centered_candidate))
    phase_vector = np.mean(np.exp(1j * phase_errors))
    absolute_errors = np.abs(errors)
    absolute_phase_errors = np.abs(phase_errors)
    if reference_norm <= 0 or ncc_denominator <= 0 or gradient_reference <= 0:
        raise ValueError("Global echo reference energy or variance is zero.")
    return {
        "global_magnitude_nrmse_brain": float(np.linalg.norm(errors) / reference_norm),
        "global_magnitude_ncc_brain": float(
            np.vdot(centered_reference, centered_candidate).real / ncc_denominator
        ),
        "mean_echo_ssim_brain": float(
            np.mean([float(metrics["ssim_brain"]) for metrics in per_echo_metrics])
        ),
        "global_magnitude_mean_bias_brain": float(np.mean(errors)),
        "global_magnitude_median_bias_brain": float(np.median(errors)),
        "global_magnitude_absolute_error_p95": float(np.percentile(absolute_errors, 95)),
        "global_gradient_nrmse_brain": float(math.sqrt(gradient_error / gradient_reference)),
        "global_gradient_ncc_brain": float(
            gradient_cross / math.sqrt(gradient_reference * gradient_candidate)
        ),
        "global_background_energy_fraction": float(background_energy / candidate_energy),
        "global_circular_mean_error_rad": float(np.angle(phase_vector)),
        "global_circular_dispersion": float(1.0 - abs(phase_vector)),
        "global_median_absolute_phase_error_rad": float(np.median(absolute_phase_errors)),
        "global_p95_absolute_phase_error_rad": float(np.percentile(absolute_phase_errors, 95)),
        "global_normalized_acquired_data_residual": float(
            math.sqrt(residual_error_squared / measured_squared)
        ),
    }


def _pooled_complex_metrics(per_echo_metrics: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Pool per-echo complex fidelity energies into two-echo metrics.

    Args:
        per_echo_metrics: Per-echo metric records containing the energies
            written by ``_complex_fidelity_metrics``.

    Returns:
        Pooled complex NRMSE and, when every echo has an expected independent
        reference-noise energy, its noise-removed estimate. Empty when the
        records predate complex fidelity metrics.
    """

    if not per_echo_metrics or any("complex_error_energy_brain" not in m for m in per_echo_metrics):
        return {}
    error = sum(float(m["complex_error_energy_brain"]) for m in per_echo_metrics)
    reference = sum(float(m["complex_reference_energy_brain"]) for m in per_echo_metrics)
    pooled = {"global_complex_nrmse_brain": math.sqrt(error / reference)}
    if all("expected_reference_noise_energy_brain" in m for m in per_echo_metrics):
        noise = sum(float(m["expected_reference_noise_energy_brain"]) for m in per_echo_metrics)
        pooled["global_complex_nrmse_brain_reference_noise_removed"] = math.sqrt(
            max(error - noise, 0.0) / max(reference - noise, 1e-30)
        )
    return pooled


def _data_consistency(
    candidate: np.ndarray,
    case: Mapping[str, Any],
    *,
    workers: int,
) -> dict[str, float | int | bool]:
    """Evaluate the Wave forward residual on intended acquired samples.

    Args:
        candidate: Complex reconstructed image.
        case: Prepared case/echo manifest.
        workers: Maximum SciPy FFT worker count.

    Returns:
        Normalized acquired residual and outside-mask input checks.
    """

    mask = np.load(case["sampling_mask"]["path"], allow_pickle=False)
    validate_pure_cartesian_image_lattice(mask, case["sampling_mask"])
    maps = open_cfl(case["bart_inputs"]["maps"]["base"])
    psf = np.asarray(open_cfl(case["bart_inputs"]["psf"]["base"])).squeeze()
    measured = open_cfl(case["bart_inputs"]["wave_kspace"]["base"])
    error_squared = 0.0
    measured_squared = 0.0
    outside_nonzero = 0
    virtual_coils = int(maps.shape[3])
    if measured.shape[3] != virtual_coils:
        raise ValueError("GRE maps and measured Wave k-space coil counts differ.")
    for coil in range(virtual_coils):
        sensitivity = np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()
        coil_image = np.asarray(candidate * sensitivity, dtype=np.complex64)
        no_wave = centered_fftn(coil_image, axes=(0, 1, 2), workers=workers)
        predicted = synthesize_wave_from_no_wave_crop(
            no_wave,
            psf,
            readout_oversampled=EXTENDED_READOUT,
            target_mask=None,
            fft_workers=workers,
        )
        observed = np.asarray(measured[:, :, :, coil, 0, ...]).squeeze()
        difference = predicted[:, mask] - observed[:, mask]
        error_squared += float(np.vdot(difference, difference).real)
        measured_squared += float(np.vdot(observed[:, mask], observed[:, mask]).real)
        outside_nonzero += int(np.count_nonzero(observed[:, ~mask]))
    if measured_squared <= 0:
        raise ValueError("Acquired Wave data have zero norm.")
    return {
        "normalized_acquired_data_residual": math.sqrt(error_squared / measured_squared),
        "input_unacquired_nonzero_count": outside_nonzero,
        "input_zero_outside_mask": outside_nonzero == 0,
    }


REFERENCE_KINDS = ("primary", "shared-noise")


def _evaluation_name(sweep_name: str, reference_kind: str) -> str:
    """Return the evaluation/figure directory name for one reference kind.

    Args:
        sweep_name: Coarse or fine sweep identifier.
        reference_kind: ``primary`` (the case's direct-FFT reference; for a
            noise-controlled split this is the independent reference) or
            ``shared-noise`` (the test source itself, as in earlier sweeps).

    Returns:
        ``sweep_name`` for the primary reference, otherwise a suffixed name.
    """

    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"Reference kind must be one of {REFERENCE_KINDS}.")
    return sweep_name if reference_kind == "primary" else f"{sweep_name}_shared_noise_reference"


def _case_reference_path(case: Mapping[str, Any], reference_kind: str) -> Path:
    """Return the complex reference NPY of one prepared case for a reference kind.

    Args:
        case: Prepared case/echo manifest.
        reference_kind: ``primary`` or ``shared-noise``.

    Returns:
        Path of the complex reference image.

    Raises:
        ValueError: If a shared-noise reference is requested for a case without
            an independent-noise split.
    """

    if reference_kind == "primary":
        return Path(case["direct_fft_reference"]["complex"]["path"])
    if "shared_noise_reference" not in case:
        raise ValueError("Shared-noise evaluation requires an independent-noise split.")
    return Path(case["shared_noise_reference"]["complex"]["path"])


def _expected_reference_noise_energy(
    case: Mapping[str, Any], brain: np.ndarray, reference_kind: str
) -> float | None:
    """Return the expected noise energy of an independent reference in the brain.

    The reference noise is white across prewhitened, orthonormally compressed
    coils and white in hybrid ``(x, ky, kz)`` space with variance
    ``factor * P(x)`` per sample. A case grid keeps a subset of the native
    ``ky``/``kz`` samples and the full readout; the centered orthonormal
    inverse FFT over the kept samples maps white noise of per-sample variance
    ``v`` to per-voxel variance ``v`` whatever their number. Each coil image
    of a LIN-cropped (LIN-low-resolution) grid therefore still has variance
    ``factor * P(x)`` per voxel, and the SENSE direct-FFT combination has
    variance ``factor * P(x) / sum_c |S_c|^2`` with the case's own maps (which
    need not be RSS-normalized). The reference is fully sampled on its grid,
    so the reconstruction's acceleration (R3x1, R3x2, R3x3) does not enter.

    Args:
        case: Prepared case/echo manifest.
        brain: Approved brain mask on the case grid.
        reference_kind: ``primary`` or ``shared-noise``.

    Returns:
        Expected energy, or ``None`` when the reference noise is not
        independent of the reconstruction input.

    Raises:
        ValueError: If the case crops the readout, where ``P(x)`` is defined.
    """

    protocol = case.get("noise_protocol")
    if reference_kind != "primary" or not protocol or protocol.get("reference_noise_profile_factor") is None:
        return None
    profile = np.load(protocol["noise_profile"]["path"], allow_pickle=False)
    crop = case.get("geometry", {}).get("crop_bounds_from_native")
    if crop is not None and list(crop[0]) != [0, profile.shape[0]]:
        raise ValueError("The readout noise profile requires the full native readout on the case grid.")
    maps = open_cfl(case["bart_inputs"]["maps"]["base"])
    energy = np.zeros(brain.shape, dtype=np.float64)
    for coil in range(int(maps.shape[3])):
        energy += np.abs(np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()) ** 2
    if profile.shape != (brain.shape[0],):
        raise ValueError("Noise profile does not match the case readout dimension.")
    support = brain & (energy > 1e-8)
    variance = float(protocol["reference_noise_profile_factor"]) * profile[:, None, None] / np.where(
        energy > 1e-8, energy, 1.0
    )
    return float(np.sum(variance[support]))


def _complex_fidelity_metrics(
    reference: np.ndarray, candidate: np.ndarray, brain: np.ndarray, noise_energy: float | None
) -> dict[str, float]:
    """Compute complex brain NRMSE and its reference-noise-removed estimate.

    Args:
        reference: Complex reference image.
        candidate: Complex reconstruction on the restored scale.
        brain: Approved brain mask.
        noise_energy: Expected independent reference-noise energy in the brain,
            or ``None`` when unavailable.

    Returns:
        Error/reference energies, complex NRMSE, and, with ``noise_energy``,
        ``sqrt((E_err - E_n) / (E_ref - E_n))``, an unbiased-in-expectation
        estimate of the NRMSE against the noise-free object.
    """

    error = np.asarray(candidate, dtype=np.complex128)[brain] - np.asarray(reference, dtype=np.complex128)[brain]
    error_energy = float(np.vdot(error, error).real)
    reference_energy = float(np.vdot(reference[brain], reference[brain]).real)
    metrics = {
        "complex_error_energy_brain": error_energy,
        "complex_reference_energy_brain": reference_energy,
        "complex_nrmse_brain": math.sqrt(error_energy / reference_energy),
    }
    if noise_energy is not None:
        metrics["expected_reference_noise_energy_brain"] = noise_energy
        metrics["complex_nrmse_brain_reference_noise_removed"] = math.sqrt(
            max(error_energy - noise_energy, 0.0) / max(reference_energy - noise_energy, 1e-30)
        )
    return metrics


def evaluate_sweep(
    config: Mapping[str, Any],
    validated: Mapping[str, Any],
    root: Path,
    *,
    sweep_name: str,
    reference_kind: str = "primary",
) -> dict[str, Any]:
    """Evaluate one manifest-backed sweep without candidate ranking.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        sweep_name: Coarse or fine sweep identifier.
        reference_kind: ``primary`` or ``shared-noise`` reference.

    Returns:
        Completed evaluation manifest with no automatic selection.
    """

    import csv
    import nibabel as nib

    sweep_path, sweep = _load_sweep(root, sweep_name)
    candidates = _candidate_documents(sweep)
    cases = _validated_case_manifests(root, sweep_name)
    output = root / "evaluation" / _evaluation_name(sweep_name, reference_kind)
    output.mkdir(parents=True, exist_ok=True)
    metric_records = []
    complex_cache: dict[tuple[str, str, str], np.ndarray] = {}
    noise_energy_cache: dict[tuple[str, str], float | None] = {}
    for key, document in candidates.items():
        case_id, echo_id, name = key
        case = cases[(case_id, echo_id)]["manifest"]
        reference = np.load(_case_reference_path(case, reference_kind), allow_pickle=False)
        brain = np.asarray(nib.load(case["brain_mask"]["path"]).dataobj) > 0.5
        if (case_id, echo_id) not in noise_energy_cache:
            noise_energy_cache[(case_id, echo_id)] = _expected_reference_noise_energy(
                case, brain, reference_kind
            )
        candidate = _complex_candidate(document)
        if candidate.shape != reference.shape or candidate.shape != brain.shape:
            raise ValueError(f"Evaluation geometry mismatch for {key}.")
        signal_threshold = 0.05 * float(np.percentile(np.abs(reference[brain]), 99))
        phase_support = brain & (np.abs(reference) >= signal_threshold)
        metrics = {
            **_magnitude_metrics(reference, candidate, brain),
            **_complex_fidelity_metrics(
                reference, candidate, brain, noise_energy_cache[(case_id, echo_id)]
            ),
            **circular_phase_metrics(reference, candidate, phase_support),
            **_data_consistency(candidate, case, workers=int(config["runtime"]["fft_workers"])),
        }
        record = {
            "case_id": case_id,
            "echo_id": echo_id,
            "echo": case["echo"],
            "te_s": case["te_s"],
            "candidate_name": name,
            "setting": document["setting"],
            "candidate_manifest": {
                "path": str(Path(document["output"]["base"]).parent / "manifest.json"),
            },
            "scaling": _restoration_record(document),
            "metrics": metrics,
        }
        metric_records.append(record)
        complex_cache[key] = candidate
    cross_echo = []
    case_ids = sorted({case_id for case_id, _ in cases})
    for case_id in case_ids:
        names_echo1 = {key[2] for key in candidates if key[:2] == (case_id, "echo-01")}
        names_echo2 = {key[2] for key in candidates if key[:2] == (case_id, "echo-02")}
        for name in sorted(names_echo1 & names_echo2):
            case1 = cases[(case_id, "echo-01")]["manifest"]
            case2 = cases[(case_id, "echo-02")]["manifest"]
            reference1 = np.load(_case_reference_path(case1, reference_kind), allow_pickle=False)
            reference2 = np.load(_case_reference_path(case2, reference_kind), allow_pickle=False)
            brain = np.asarray(nib.load(case1["brain_mask"]["path"]).dataobj) > 0.5
            threshold = 0.05 * float(np.percentile(np.abs(reference1[brain]), 99))
            support = brain & (np.abs(reference1) >= threshold) & (np.abs(reference2) >= threshold)
            cross_echo.append(
                {
                    "case_id": case_id,
                    "candidate_name": name,
                    "pairing": "same-method and same-parameter",
                    "delta_te_s": ECHO_TIMES_S[1] - ECHO_TIMES_S[0],
                    "support_voxel_count": int(np.count_nonzero(support)),
                    "excluded_low_signal_fraction_within_brain": float(
                        1.0 - np.count_nonzero(support) / np.count_nonzero(brain)
                    ),
                    "metrics": inter_echo_metrics(
                        reference1,
                        reference2,
                        complex_cache[(case_id, "echo-01", name)],
                        complex_cache[(case_id, "echo-02", name)],
                        support,
                        delta_te_s=ECHO_TIMES_S[1] - ECHO_TIMES_S[0],
                    ),
                }
            )
    metrics_path = output / "metrics.json"
    write_json_atomic(metrics_path, {"per_echo": metric_records, "same_setting_cross_echo": cross_echo})
    csv_path = output / "metrics.csv"
    metric_names = sorted({key for record in metric_records for key in record["metrics"]})
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["case_id", "echo_id", "method", "lambda", "block_size", *metric_names],
        )
        writer.writeheader()
        for record in metric_records:
            writer.writerow(
                {
                    "case_id": record["case_id"],
                    "echo_id": record["echo_id"],
                    "method": record["setting"]["method"],
                    "lambda": record["setting"]["lambda"],
                    "block_size": record["setting"]["block_size"],
                    **record["metrics"],
                }
            )
    manifest = {
        "format_version": 1,
        "status": "complete",
        "sweep": sweep_name,
        "reference_kind": reference_kind,
        "created_utc": utc_now(),
        "sweep_manifest": {"path": str(sweep_path), "sha256": sha256_file(sweep_path)},
        "metrics": file_identity(metrics_path),
        "metrics_csv": file_identity(csv_path),
        "candidate_count": len(metric_records),
        "bart_output_convention_version": GRE_BART_OUTPUT_CONVENTION_VERSION,
        "automatic_selection_performed": False,
        "composite_score_computed": False,
    }
    write_json_atomic(output / "evaluation_manifest.json", manifest)
    return manifest


def _curve_key(setting: Mapping[str, Any]) -> tuple[str, int | None]:
    """Return the regularizer-family key used for plots and review.

    Args:
        setting: Candidate method and optional LLR block configuration.

    Returns:
        Method and explicit optional block-size tuple.
    """

    method = str(setting["method"])
    block = None if setting.get("block_size") is None else int(setting["block_size"])
    return method, block


def plot_sweep(root: Path, *, sweep_name: str, reference_kind: str = "primary") -> dict[str, Any]:
    """Generate fixed-window images and curves without winner markers.

    Args:
        root: Confirmed experiment run root.
        sweep_name: Coarse or fine sweep identifier.
        reference_kind: ``primary`` or ``shared-noise`` reference.

    Returns:
        Completed figure manifest bound to its evaluation.
    """

    import matplotlib.pyplot as plt

    evaluation_name = _evaluation_name(sweep_name, reference_kind)
    evaluation_path = root / "evaluation" / evaluation_name / "evaluation_manifest.json"
    evaluation = load_json(evaluation_path, f"{sweep_name} evaluation manifest")
    if evaluation.get("status") != "complete" or evaluation.get("automatic_selection_performed") is not False:
        raise ValueError("Plotting requires a completed non-ranking evaluation.")
    metrics_document = load_json(Path(evaluation["metrics"]["path"]), "evaluation metrics")
    _, sweep = _load_sweep(root, sweep_name)
    candidates = _candidate_documents(sweep)
    coarse_candidates: dict[tuple[str, str, str], dict[str, Any]] = {}
    if sweep_name == "fine":
        _, coarse = _load_sweep(root, "coarse")
        coarse_candidates = _candidate_documents(coarse)
    cases = _validated_case_manifests(root, sweep_name)
    output = root / "figures" / evaluation_name
    curves_dir = output / "metric_curves"
    images_dir = output / "fixed_window"
    curves_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    curve_metrics = [
        "nrmse_brain",
        "ssim_brain",
        "normalized_acquired_data_residual",
        "median_absolute_error_rad",
        "background_energy_fraction",
    ]
    # Complex fidelity is plotted only when the evaluation recorded it.
    first_metrics = metrics_document["per_echo"][0]["metrics"] if metrics_document["per_echo"] else {}
    curve_metrics.extend(
        name
        for name in ("complex_nrmse_brain", "complex_nrmse_brain_reference_noise_removed")
        if name in first_metrics
    )
    case_ids = sorted({case_id for case_id, _ in cases})
    for case_id in case_ids:
        for echo_id in ECHO_IDS:
            records = [
                record
                for record in metrics_document["per_echo"]
                if record["case_id"] == case_id and record["echo_id"] == echo_id
            ]
            positive = [record for record in records if float(record["setting"]["lambda"]) > 0]
            curve_keys = sorted(
                {_curve_key(record["setting"]) for record in positive},
                key=lambda value: (value[0], -1 if value[1] is None else value[1]),
            )
            case_geometry = cases[(case_id, echo_id)]["manifest"]["geometry"]
            te_ms = 1000.0 * float(cases[(case_id, echo_id)]["manifest"]["te_s"])
            geometry_label = (
                f"TE {te_ms:g} ms, matrix {case_geometry['matrix_ro_lin_par']}, "
                f"voxel {case_geometry['voxel_mm_ro_lin_par']} mm"
            )
            figure, axes = plt.subplots(len(curve_metrics), 1, figsize=(7, 3 * len(curve_metrics)))
            for method, block in curve_keys:
                selected = sorted(
                    [record for record in positive if _curve_key(record["setting"]) == (method, block)],
                    key=lambda record: float(record["setting"]["lambda"]),
                )
                label = method if block is None else f"{method}, block {block}"
                lambdas = [float(record["setting"]["lambda"]) for record in selected]
                for axis, metric in zip(axes, curve_metrics, strict=True):
                    axis.plot(lambdas, [record["metrics"][metric] for record in selected], marker="o", label=label)
                    axis.set_xscale("log")
                    axis.set_xlabel("lambda")
                    axis.set_ylabel(metric)
                    axis.grid(True, alpha=0.25)
            axes[0].legend()
            figure.suptitle(
                f"{case_id}, {echo_id}, {geometry_label}: quantitative curves "
                "(no automatic selection)"
            )
            figure.tight_layout()
            curve_path = curves_dir / f"{case_id}_{echo_id}_curves.png"
            figure.savefig(curve_path, dpi=180)
            plt.close(figure)
            figures.append(file_identity(curve_path))
            case = cases[(case_id, echo_id)]["manifest"]
            reference = np.load(_case_reference_path(case, reference_kind), allow_pickle=False)
            window = float(np.percentile(np.abs(reference), 99.5))
            control_key = (case_id, echo_id, "fista_lambda-0")
            control_document = candidates.get(control_key) or coarse_candidates.get(control_key)
            if control_document is None:
                raise ValueError(f"No FISTA control is available for {case_id}/{echo_id}.")
            for curve_key in curve_keys:
                selected_records = sorted(
                    [record for record in positive if _curve_key(record["setting"]) == curve_key],
                    key=lambda record: float(record["setting"]["lambda"]),
                )
                volumes = [("direct FFT", reference), ("FISTA lambda 0", _complex_candidate(control_document))]
                for record in selected_records:
                    document = candidates[(case_id, echo_id, record["candidate_name"])]
                    setting = record["setting"]
                    label = f"lambda {setting['lambda']:g}"
                    volumes.append((label, _complex_candidate(document)))
                figure, axes = plt.subplots(3, len(volumes), figsize=(3 * len(volumes), 9), squeeze=False)
                orientation = case["direct_fft_reference"]["nifti_orientation"]
                shape = tuple(orientation["canonical_ras_shape"])
                slices = (shape[0] // 2, shape[1] // 2, shape[2] // 2)
                for column, (label, volume) in enumerate(volumes):
                    magnitude = np.abs(
                        _apply_orientation(
                            volume,
                            orientation["logical_to_canonical_ras_transform"],
                        )
                    )
                    planes = (
                        magnitude[slices[0], :, :].T,
                        magnitude[:, slices[1], :].T,
                        magnitude[:, :, slices[2]].T,
                    )
                    for row, plane in enumerate(planes):
                        axes[row, column].imshow(plane, cmap="gray", origin="lower", vmin=0, vmax=window)
                        axes[row, column].axis("off")
                    axes[0, column].set_title(label)
                axes[0, 0].set_ylabel("sagittal")
                axes[1, 0].set_ylabel("coronal")
                axes[2, 0].set_ylabel("axial")
                method, block = curve_key
                descriptor = method if block is None else f"{method}_block-{block}"
                figure.suptitle(
                    f"{case_id}, {echo_id}, {descriptor}, {geometry_label}; "
                    f"fixed window [0, {window:.5g}]"
                )
                figure.tight_layout()
                image_path = images_dir / f"{case_id}_{echo_id}_{descriptor}.png"
                figure.savefig(image_path, dpi=150)
                plt.close(figure)
                figures.append(file_identity(image_path))
    manifest = {
        "format_version": 1,
        "status": "complete",
        "sweep": sweep_name,
        "created_utc": utc_now(),
        "evaluation_manifest": {"path": str(evaluation_path), "sha256": sha256_file(evaluation_path)},
        "bart_output_convention_version": GRE_BART_OUTPUT_CONVENTION_VERSION,
        "figures": figures,
        "fixed_candidate_independent_windows": True,
        "automatic_winner_markers": False,
    }
    write_json_atomic(output / "figure_manifest.json", manifest)
    return manifest


def _validated_explicit_refinement_settings(
    entries: Any, *, case_id: str, echo_id: str
) -> list[dict[str, Any]]:
    """Validate explicit user-reviewed fine-sweep lambda lists.

    Args:
        entries: Per-group list of regularizer and lambda-list mappings.
        case_id: GRE geometry identifier used in validation errors.
        echo_id: Echo identifier used in validation errors.

    Returns:
        Ordered BART setting records for one case/echo group.
    """

    if not isinstance(entries, list):
        raise ValueError(f"Refinement entries must be a list for {case_id}/{echo_id}.")
    settings = []
    for entry in entries:
        if not isinstance(entry, Mapping) or "lambdas" not in entry:
            raise ValueError(f"Refinement entries require explicit lambdas for {case_id}/{echo_id}.")
        method = str(entry.get("method", ""))
        block = None if entry.get("block_size") is None else int(entry["block_size"])
        if method not in {"wavelet", "llr"}:
            raise ValueError("Refinement method must be wavelet or llr.")
        if (method == "wavelet" and block is not None) or (
            method == "llr" and block not in LLR_BLOCK_SIZES
        ):
            raise ValueError("Refinement block contract is invalid.")
        raw_lambdas = entry["lambdas"]
        if not isinstance(raw_lambdas, list) or not raw_lambdas or len(raw_lambdas) > 32:
            raise ValueError("Each explicit refinement lambda list must contain 1 to 32 values.")
        lambdas = [float(value) for value in raw_lambdas]
        if (
            any(not math.isfinite(value) or value <= 0 for value in lambdas)
            or lambdas != sorted(lambdas)
            or len(lambdas) != len(set(lambdas))
        ):
            raise ValueError("Explicit refinement lambdas must be positive, finite, unique, and increasing.")
        settings.extend(
            {"method": method, "lambda": value, "block_size": block}
            for value in lambdas
        )
    names = [candidate_name(setting) for setting in settings]
    if len(names) != len(set(names)):
        raise ValueError(f"Refinement review repeats a candidate for {case_id}/{echo_id}.")
    return settings


def record_refinement(root: Path, review_path: Path, *, reviewer: str) -> dict[str, Any]:
    """Validate and record explicit user-reviewed fine-sweep settings.

    Args:
        root: Confirmed experiment run root.
        review_path: User-edited local refinement review JSON.
        reviewer: Nonempty reviewer identity.

    Returns:
        Hash-bound explicit fine-sweep request.
    """

    if not reviewer.strip():
        raise ValueError("A reviewer identity is required.")
    coarse_path, coarse = _load_sweep(root, "coarse")
    evaluation_path = root / "evaluation" / "coarse" / "evaluation_manifest.json"
    figures_path = root / "figures" / "coarse" / "figure_manifest.json"
    evaluation = load_json(evaluation_path, evaluation_path.name)
    try:
        convention_audit = _audit_evaluation_bart_convention(evaluation, coarse)
    except ValueError as error:
        raise ValueError(
            "Rerun coarse-evaluate with the current BART output convention first. "
            f"Audit failed: {error}"
        ) from error
    figures = load_json(figures_path, figures_path.name)
    if (
        figures.get("status") != "complete"
        or figures.get("bart_output_convention_version")
        not in (None, GRE_BART_OUTPUT_CONVENTION_VERSION)
        or figures.get("evaluation_manifest", {}).get("sha256") != sha256_file(evaluation_path)
    ):
        raise ValueError("Rerun coarse-plot against the current coarse evaluation first.")
    _verify_embedded_hashes(figures)
    review = load_json(review_path.expanduser().resolve(), "refinement review")
    if review.get("format_version") != 2:
        raise ValueError("Explicit GRE refinement review requires format_version 2.")
    case_ids = sorted({case_id for case_id, _ in _validated_case_manifests(root)})
    groups = review.get("groups")
    if not isinstance(groups, Mapping) or set(groups) != set(case_ids):
        raise ValueError(f"Refinement review must contain exactly {case_ids}.")
    settings_by_group = {}
    for case_id in case_ids:
        if not isinstance(groups[case_id], Mapping) or set(groups[case_id]) != set(ECHO_IDS):
            raise ValueError(f"Refinement review must contain both echoes for {case_id}.")
        settings_by_group[case_id] = {}
        for echo_id in ECHO_IDS:
            settings_by_group[case_id][echo_id] = _validated_explicit_refinement_settings(
                groups[case_id][echo_id],
                case_id=case_id,
                echo_id=echo_id,
            )
        if case_id == NATIVE_R3X3_CASE_ID and (
            settings_by_group[case_id]["echo-01"] != settings_by_group[case_id]["echo-02"]
        ):
            raise ValueError("native_r3x3 refinement must use identical settings for both echoes.")
    document = {
        "format_version": 1,
        "status": "approved_for_fine_sweep",
        "recorded_utc": utc_now(),
        "reviewer": reviewer,
        "source_review": file_identity(review_path.expanduser().resolve()),
        "coarse_sweep": {"path": str(coarse_path), "sha256": sha256_file(coarse_path), "job_count": coarse["job_count"]},
        "coarse_evaluation": file_identity(evaluation_path),
        "coarse_evaluation_bart_convention_audit": convention_audit,
        "coarse_figures": file_identity(figures_path),
        "refinement_rule": "explicit user-reviewed lambda lists; no automatic interpolation or ranking",
        "fine_job_count": sum(len(settings_by_group[case][echo]) for case in case_ids for echo in ECHO_IDS),
        "groups": settings_by_group,
        "automatic_selection_performed": False,
    }
    output = root / "selections" / "refinement_request.json"
    write_json_atomic(output, document)
    return document


def record_final_selection(root: Path, review_path: Path, *, reviewer: str) -> dict[str, Any]:
    """Record explicit Wavelet and LLR selections for every group.

    Args:
        root: Confirmed experiment run root.
        review_path: User-edited local final-selection JSON.
        reviewer: Nonempty reviewer identity.

    Returns:
        Completed selection manifest with no automatic winner logic.
    """

    if not reviewer.strip():
        raise ValueError("A reviewer identity is required.")
    review = load_json(review_path.expanduser().resolve(), "final selection review")
    available: dict[tuple[str, str, str], dict[str, Any]] = {}
    sweep_bindings = []
    for sweep_name in ("coarse", "fine"):
        path = root / "reconstructions" / sweep_name / "sweep_manifest.json"
        if not path.is_file():
            continue
        resolved, sweep = _load_sweep(root, sweep_name)
        available.update(_candidate_documents(sweep))
        sweep_bindings.append({"path": str(resolved), "sha256": sha256_file(resolved)})
    case_ids = sorted({case_id for case_id, _ in _validated_case_manifests(root)})
    groups = review.get("groups")
    if not isinstance(groups, Mapping) or set(groups) != set(case_ids):
        raise ValueError(f"Final selection must contain exactly {case_ids}.")
    selected = {}
    for case_id in case_ids:
        if not isinstance(groups[case_id], Mapping) or set(groups[case_id]) != set(ECHO_IDS):
            raise ValueError(f"Final selection must contain both echoes for {case_id}.")
        selected[case_id] = {}
        for echo_id in ECHO_IDS:
            entries = groups[case_id][echo_id]
            if not isinstance(entries, Mapping) or set(entries) != {"wavelet", "llr"}:
                raise ValueError(f"Select exactly one Wavelet and one LLR candidate for {case_id}/{echo_id}.")
            selected[case_id][echo_id] = {}
            for family in ("wavelet", "llr"):
                setting = dict(entries[family])
                setting["method"] = family
                setting.setdefault("block_size", None)
                name = candidate_name(setting)
                key = (case_id, echo_id, name)
                if key not in available:
                    raise ValueError(f"Selected candidate is not in a completed sweep: {key}")
                candidate_manifest = Path(available[key]["output"]["base"]).parent / "manifest.json"
                selected[case_id][echo_id][family] = {
                    "setting": setting,
                    "candidate_name": name,
                    "candidate_manifest": {"path": str(candidate_manifest), "sha256": sha256_file(candidate_manifest)},
                }
    document = {
        "format_version": 1,
        "status": "complete",
        "recorded_utc": utc_now(),
        "reviewer": reviewer,
        "source_review": file_identity(review_path.expanduser().resolve()),
        "sweep_manifests": sweep_bindings,
        "groups": selected,
        "automatic_selection_performed": False,
    }
    output = root / "selections" / "final_selection.json"
    write_json_atomic(output, document)
    return document


def evaluate_final_selection(root: Path) -> dict[str, Any]:
    """Evaluate independently selected echo pairs for Wavelet and LLR.

    Args:
        root: Confirmed experiment run root.

    Returns:
        Final cross-echo evaluation manifest.
    """

    import nibabel as nib

    selection_path = root / "selections" / "final_selection.json"
    selection = load_json(selection_path, "final selection")
    if selection.get("status") != "complete" or selection.get("automatic_selection_performed") is not False:
        raise ValueError("A complete explicit final selection is required.")
    cases = _validated_case_manifests(root)
    records = []
    case_ids = sorted({case_id for case_id, _ in cases})
    for case_id in case_ids:
        case1 = cases[(case_id, "echo-01")]["manifest"]
        case2 = cases[(case_id, "echo-02")]["manifest"]
        reference1 = np.load(case1["direct_fft_reference"]["complex"]["path"], allow_pickle=False)
        reference2 = np.load(case2["direct_fft_reference"]["complex"]["path"], allow_pickle=False)
        brain = np.asarray(nib.load(case1["brain_mask"]["path"]).dataobj) > 0.5
        threshold = 0.05 * float(np.percentile(np.abs(reference1[brain]), 99))
        support = brain & (np.abs(reference1) >= threshold) & (np.abs(reference2) >= threshold)
        for family in ("wavelet", "llr"):
            echo_documents = []
            settings = []
            for echo_id in ECHO_IDS:
                selected = selection["groups"][case_id][echo_id][family]
                path = Path(selected["candidate_manifest"]["path"])
                if sha256_file(path) != selected["candidate_manifest"]["sha256"]:
                    raise ValueError(f"Selected candidate manifest changed: {path}")
                echo_documents.append(load_json(path, "selected candidate"))
                settings.append(selected["setting"])
            candidate1, candidate2 = (_complex_candidate(document) for document in echo_documents)
            records.append(
                {
                    "case_id": case_id,
                    "family": family,
                    "pairing": "independently user-selected echo settings",
                    "echo_1_setting": settings[0],
                    "echo_2_setting": settings[1],
                    "delta_te_s": ECHO_TIMES_S[1] - ECHO_TIMES_S[0],
                    "support_voxel_count": int(np.count_nonzero(support)),
                    "excluded_low_signal_fraction_within_brain": float(
                        1.0 - np.count_nonzero(support) / np.count_nonzero(brain)
                    ),
                    "scaling_policy": (
                        "fixed BART L2, extended-grid FFT, and fftmod convention restoration; "
                        "no per-echo LSQ scaling"
                    ),
                    "metrics": inter_echo_metrics(
                        reference1,
                        reference2,
                        candidate1,
                        candidate2,
                        support,
                        delta_te_s=ECHO_TIMES_S[1] - ECHO_TIMES_S[0],
                    ),
                }
            )
    output = root / "evaluation" / "final_selection"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "inter_echo_metrics.json"
    write_json_atomic(metrics_path, {"records": records})
    manifest = {
        "format_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "selection": {"path": str(selection_path), "sha256": sha256_file(selection_path)},
        "metrics": file_identity(metrics_path),
        "automatic_selection_performed": False,
    }
    write_json_atomic(output / "evaluation_manifest.json", manifest)
    return manifest


def evaluate_shared_lambda(
    root: Path, *, sweep_name: str = "fine", reference_kind: str = "primary"
) -> dict[str, Any]:
    """Evaluate echo-matched regularizer settings after pooling both GRE echoes.

    Args:
        root: Confirmed experiment run root.
        sweep_name: Coarse or fine sweep identifier.
        reference_kind: ``primary`` or ``shared-noise`` reference.

    Returns:
        Completed non-ranking evaluation manifest for all shared-lambda curves.
    """

    import csv
    import nibabel as nib

    evaluation_name = _evaluation_name(sweep_name, reference_kind)
    evaluation_path = root / "evaluation" / evaluation_name / "evaluation_manifest.json"
    evaluation = load_json(evaluation_path, f"{sweep_name} evaluation manifest")
    sweep_path, sweep = _load_sweep(root, sweep_name)
    convention_audit = _audit_evaluation_bart_convention(evaluation, sweep)
    sweep_metrics = load_json(Path(evaluation["metrics"]["path"]), f"{sweep_name} metrics")
    candidates = _candidate_documents(sweep)
    cases = _validated_case_manifests(root, sweep_name)
    per_echo_index = {
        (record["case_id"], record["echo_id"], record["candidate_name"]): record
        for record in sweep_metrics["per_echo"]
    }
    cross_echo_index = {
        (record["case_id"], record["candidate_name"]): record
        for record in sweep_metrics["same_setting_cross_echo"]
    }
    records = []
    case_ids = sorted({case_id for case_id, _ in cases})
    for case_id in case_ids:
        echo_names = [
            {
                key[2]
                for key, document in candidates.items()
                if key[:2] == (case_id, echo_id)
                and float(document["setting"]["lambda"]) > 0
            }
            for echo_id in ECHO_IDS
        ]
        shared_names = set.intersection(*echo_names)
        if len(shared_names) != len(echo_names[0]) or any(names != shared_names for names in echo_names):
            raise ValueError(f"{sweep_name} candidates are not echo-matched for {case_id}.")

        references = []
        masks = []
        phase_supports = []
        for echo_id in ECHO_IDS:
            case = cases[(case_id, echo_id)]["manifest"]
            reference = np.load(_case_reference_path(case, reference_kind), allow_pickle=False)
            brain = np.asarray(nib.load(case["brain_mask"]["path"]).dataobj) > 0.5
            threshold = 0.05 * float(np.percentile(np.abs(reference[brain]), 99))
            references.append(reference)
            masks.append(brain)
            phase_supports.append(brain & (np.abs(reference) >= threshold))

        ordered_names = sorted(
            shared_names,
            key=lambda name: (
                _curve_key(candidates[(case_id, ECHO_IDS[0], name)]["setting"]),
                float(candidates[(case_id, ECHO_IDS[0], name)]["setting"]["lambda"]),
            ),
        )
        for name in ordered_names:
            documents = [candidates[(case_id, echo_id, name)] for echo_id in ECHO_IDS]
            settings = [document["setting"] for document in documents]
            if settings[0] != settings[1]:
                raise ValueError(f"Candidate {case_id}/{name} does not use one shared setting.")
            echo_metric_records = [
                per_echo_index[(case_id, echo_id, name)] for echo_id in ECHO_IDS
            ]
            candidates_by_echo = [_complex_candidate(document) for document in documents]
            global_metrics = _global_echo_metrics(
                references,
                candidates_by_echo,
                masks,
                phase_supports,
                [record["metrics"] for record in echo_metric_records],
                [float(document["input_kspace_norm_for_restoration"]) for document in documents],
            )
            global_metrics.update(
                _pooled_complex_metrics([record["metrics"] for record in echo_metric_records])
            )
            records.append(
                {
                    "case_id": case_id,
                    "candidate_name": name,
                    "shared_setting": settings[0],
                    "echoes": [
                        {
                            "echo_id": echo_id,
                            "te_s": ECHO_TIMES_S[index],
                            "candidate_manifest": file_identity(
                                Path(documents[index]["output"]["base"]).parent / "manifest.json"
                            ),
                        }
                        for index, echo_id in enumerate(ECHO_IDS)
                    ],
                    "global_metrics": global_metrics,
                    "cross_echo_metrics": cross_echo_index[(case_id, name)]["metrics"],
                }
            )
            del candidates_by_echo

    if not records:
        raise ValueError(f"No positive echo-matched candidates exist in the {sweep_name} sweep.")
    output = root / "evaluation" / f"{evaluation_name}_shared_lambda"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    write_json_atomic(
        metrics_path,
        {
            "format_version": 1,
            "status": "complete",
            "pooling_policy": {
                "magnitude_nrmse": "pool squared error and reference energy over both echoes before division",
                "magnitude_ncc": "concatenate brain-mask voxels from both echoes before centering",
                "gradient_metrics": "pool gradient energies and cross-products over echoes and axes",
                "phase_metrics": "concatenate reference-supported circular phase errors from both echoes",
                "ssim": "equal arithmetic mean of the two echo-specific brain SSIM values",
                "data_residual": "pool squared residuals using measured k-space L2 norms",
                "complex_nrmse": "pool complex error, reference, and expected reference-noise energies over both echoes",
            },
            "reference_kind": reference_kind,
            "record_count": len(records),
            "records": records,
        },
    )
    csv_path = output / "metrics.csv"
    global_names = sorted(records[0]["global_metrics"])
    cross_names = sorted(records[0]["cross_echo_metrics"])
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "case_id",
                "method",
                "lambda",
                "block_size",
                *global_names,
                *(f"cross_echo_{name}" for name in cross_names),
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "case_id": record["case_id"],
                    "method": record["shared_setting"]["method"],
                    "lambda": record["shared_setting"]["lambda"],
                    "block_size": record["shared_setting"]["block_size"],
                    **record["global_metrics"],
                    **{
                        f"cross_echo_{name}": value
                        for name, value in record["cross_echo_metrics"].items()
                    },
                }
            )
    manifest = {
        "format_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "sweep": sweep_name,
        "sweep_manifest": file_identity(sweep_path),
        "evaluation": file_identity(evaluation_path),
        "bart_convention_audit": convention_audit,
        "metrics": file_identity(metrics_path),
        "metrics_csv": file_identity(csv_path),
        "case_count": len(case_ids),
        "setting_count_per_case": len(records) // len(case_ids),
        "reference_kind": reference_kind,
        "automatic_selection_performed": False,
    }
    write_json_atomic(output / "evaluation_manifest.json", manifest)
    return manifest


def plot_shared_lambda(
    root: Path, *, sweep_name: str = "fine", reference_kind: str = "primary"
) -> dict[str, Any]:
    """Plot global two-echo metrics for each regularizer curve.

    Args:
        root: Confirmed experiment run root.
        sweep_name: Coarse or fine sweep identifier.
        reference_kind: ``primary`` or ``shared-noise`` reference.

    Returns:
        Completed figure manifest with one curve panel set per geometry.
    """

    import matplotlib.pyplot as plt

    evaluation_name = _evaluation_name(sweep_name, reference_kind)
    evaluation_path = root / "evaluation" / f"{evaluation_name}_shared_lambda" / "evaluation_manifest.json"
    evaluation = load_json(evaluation_path, "shared-lambda evaluation manifest")
    if evaluation.get("status") != "complete" or evaluation.get("automatic_selection_performed") is not False:
        raise ValueError("Shared-lambda plotting requires a complete non-ranking evaluation.")
    _verify_embedded_hashes(evaluation)
    metrics = load_json(Path(evaluation["metrics"]["path"]), "shared-lambda metrics")
    output = root / "figures" / f"{evaluation_name}_shared_lambda"
    output.mkdir(parents=True, exist_ok=True)
    specifications = (
        ("global", "global_magnitude_nrmse_brain", "Global magnitude NRMSE ↓"),
        ("global", "global_magnitude_ncc_brain", "Global magnitude NCC ↑"),
        ("global", "mean_echo_ssim_brain", "Mean echo SSIM ↑"),
        ("global", "global_gradient_nrmse_brain", "Global gradient NRMSE ↓"),
        ("global", "global_gradient_ncc_brain", "Global gradient NCC ↑"),
        ("global", "global_p95_absolute_phase_error_rad", "Global phase |error| p95 ↓"),
        ("global", "global_circular_dispersion", "Global phase dispersion ↓"),
        ("global", "global_normalized_acquired_data_residual", "Global acquired residual ↓"),
        ("cross", "unwrapped_delta_b0_nrmse", "Cross-echo ΔB0 NRMSE ↓"),
        ("cross", "unwrapped_delta_b0_mae_hz", "Cross-echo ΔB0 MAE (Hz) ↓"),
        ("cross", "wrapped_delta_b0_mae_hz", "Wrapped ΔB0 MAE (Hz) ↓"),
        ("cross", "magnitude_ratio_mad", "Magnitude-ratio MAD ↓"),
    )
    complex_specifications = tuple(
        spec
        for spec in (
            ("global", "global_complex_nrmse_brain", "Global complex NRMSE ↓"),
            (
                "global",
                "global_complex_nrmse_brain_reference_noise_removed",
                "Global complex NRMSE, reference noise removed ↓",
            ),
        )
        if metrics["records"] and spec[1] in metrics["records"][0]["global_metrics"]
    )
    # Complex fidelity leads the panel set when it exists.
    specifications = complex_specifications + specifications
    rows = math.ceil(len(specifications) / 3)
    figures = []
    case_ids = sorted({record["case_id"] for record in metrics["records"]})
    for case_id in case_ids:
        case_records = [record for record in metrics["records"] if record["case_id"] == case_id]
        curve_keys = sorted(
            {_curve_key(record["shared_setting"]) for record in case_records},
            key=lambda value: (value[0], -1 if value[1] is None else value[1]),
        )
        for curve_key in curve_keys:
            records = sorted(
                [record for record in case_records if _curve_key(record["shared_setting"]) == curve_key],
                key=lambda record: float(record["shared_setting"]["lambda"]),
            )
            lambdas = [float(record["shared_setting"]["lambda"]) for record in records]
            figure, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows), squeeze=False)
            for axis in axes.flat[len(specifications):]:
                axis.axis("off")
            for axis, (source, name, label) in zip(axes.flat, specifications):
                key = "global_metrics" if source == "global" else "cross_echo_metrics"
                axis.plot(lambdas, [float(record[key][name]) for record in records], marker="o")
                axis.set_xscale("log")
                axis.set_xlabel("Shared lambda")
                axis.set_ylabel(label)
                axis.grid(True, alpha=0.25)
            method, block = curve_key
            descriptor = method if block is None else f"{method}_block-{block}"
            figure.suptitle(
                f"{case_id}: {sweep_name} {descriptor} shared-lambda metrics "
                "(no automatic selection)",
                fontsize=15,
            )
            figure.tight_layout()
            path = output / f"{case_id}_{descriptor}_shared_lambda_curves.png"
            figure.savefig(path, dpi=180)
            plt.close(figure)
            figures.append(file_identity(path))
    manifest = {
        "format_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "evaluation": file_identity(evaluation_path),
        "figures": figures,
        "case_count": len(figures),
        "automatic_selection_markers": False,
    }
    write_json_atomic(output / "figure_manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-oriented command-line interface.

    Returns:
        Argument parser for all validation, preparation, and review operations.
    """

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "operation",
        choices=(
            "validate-config",
            "validate-reused-inputs",
            "inspect-metadata",
            "prepare-source",
            "prepare-operator",
            "validate-operator",
            "prepare-csm",
            "prepare-references",
            "prepare-brain-mask",
            "reuse-brain-mask",
            "approve-brain-mask",
            "prepare-cases",
            "prepare-reused-r3x3",
            "prepare-case-extension",
            "reconstruct",
            "export-nifti",
            "evaluate",
            "plot",
            "record-refinement",
            "record-selection",
            "evaluate-selection",
            "evaluate-shared-lambda",
            "plot-shared-lambda",
        ),
    )
    parser.add_argument("--confirm-run-root", type=Path)
    parser.add_argument(
        "--sweep",
        choices=("coarse", "fine", *CASE_EXTENSION_BY_SWEEP),
        help="Sweep to run; a case-extension sweep requires a configuration with case_extension.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--min-free-gpu-mib",
        type=int,
        default=0,
        help="reconstruct: wait before each BART launch until this much GPU memory is free (0 disables).",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--reviewer")
    parser.add_argument("--decision", choices=("approve", "reject"))
    parser.add_argument("--brain-mask-candidate")
    parser.add_argument("--brain-mask-source-manifest", type=Path)
    parser.add_argument(
        "--reference",
        choices=REFERENCE_KINDS,
        default="primary",
        help=(
            "Evaluation reference: the case's direct-FFT reference (independent-noise "
            "reference for format-version-4 splits) or the shared-noise test source."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute exactly one user-selected workflow operation.

    Args:
        argv: Optional command-line arguments; ``None`` uses process arguments.

    Returns:
        Zero after successful validation or operation completion.
    """

    args = build_parser().parse_args(argv)
    config, validated = load_config(args.config)
    require_operation_scope(validated, args.operation, args.sweep)
    if args.operation == "validate-config":
        print(json.dumps(validated, indent=2, sort_keys=True))
        return 0
    if args.operation == "validate-reused-inputs":
        result = validate_reused_inputs(config, validated)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    root = require_confirmed_root(validated, args.confirm_run_root)
    operation_functions = {
        "inspect-metadata": inspect_metadata,
        "prepare-source": prepare_source,
        "prepare-operator": prepare_operator,
        "validate-operator": validate_operator_roundtrip,
        "prepare-csm": prepare_csm,
        "prepare-references": prepare_references,
        "prepare-cases": prepare_cases,
        "prepare-reused-r3x3": prepare_reused_r3x3_case,
        "prepare-case-extension": prepare_case_extension,
    }
    if args.operation == "prepare-brain-mask" and validated.get("format_version") == 4:
        result = prepare_synthstrip_brain_mask_candidate(config, validated, root)
    elif args.operation == "prepare-brain-mask":
        result = prepare_brain_mask_candidate(
            config,
            validated,
            root,
            source_manifest_path=args.brain_mask_source_manifest,
        )
    elif args.operation == "reuse-brain-mask":
        if config.get("format_version") != 3:
            raise ValueError("reuse-brain-mask is restricted to one-shot Wavelet sweeps.")
        result = reuse_approved_brain_mask(config, validated, root)
    elif args.operation in operation_functions:
        result = operation_functions[args.operation](config, validated, root)
    elif args.operation == "approve-brain-mask":
        result = approve_brain_mask(
            config,
            validated,
            root,
            reviewer=args.reviewer or "",
            decision=args.decision or "",
            candidate_id=args.brain_mask_candidate or "",
        )
    elif args.operation == "reconstruct":
        if args.sweep is None:
            raise ValueError("reconstruct requires --sweep coarse or fine.")
        result = run_sweep(
            config,
            validated,
            root,
            sweep=args.sweep,
            resume=args.resume,
            validate_only=args.validate_only,
            min_free_gpu_mib=args.min_free_gpu_mib,
        )
    elif args.operation == "export-nifti":
        if args.sweep is None:
            raise ValueError("export-nifti requires --sweep coarse or fine.")
        result = export_sweep_nifti(validated, root, sweep_name=args.sweep)
    elif args.operation == "evaluate":
        if args.sweep is None:
            raise ValueError("evaluate requires --sweep coarse or fine.")
        result = evaluate_sweep(
            config, validated, root, sweep_name=args.sweep, reference_kind=args.reference
        )
    elif args.operation == "plot":
        if args.sweep is None:
            raise ValueError("plot requires --sweep coarse or fine.")
        result = plot_sweep(root, sweep_name=args.sweep, reference_kind=args.reference)
    elif args.operation == "record-refinement":
        if args.review is None:
            raise ValueError("record-refinement requires --review.")
        result = record_refinement(root, args.review, reviewer=args.reviewer or "")
    elif args.operation == "record-selection":
        if args.review is None:
            raise ValueError("record-selection requires --review.")
        result = record_final_selection(root, args.review, reviewer=args.reviewer or "")
    elif args.operation == "evaluate-selection":
        result = evaluate_final_selection(root)
    elif args.operation == "evaluate-shared-lambda":
        result = evaluate_shared_lambda(
            root, sweep_name=args.sweep or "fine", reference_kind=args.reference
        )
    elif args.operation == "plot-shared-lambda":
        result = plot_shared_lambda(
            root, sweep_name=args.sweep or "fine", reference_kind=args.reference
        )
    else:
        raise AssertionError(f"Unhandled operation: {args.operation}")
    print(json.dumps({"operation": args.operation, "status": result.get("status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
