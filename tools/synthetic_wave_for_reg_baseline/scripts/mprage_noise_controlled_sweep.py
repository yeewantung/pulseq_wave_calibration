#!/usr/bin/env python3
"""Prepare, reconstruct, and evaluate the noise-controlled synthetic-Wave MPRAGE sweep.

This is the single-volume MPRAGE port of the format-version-4 GRE workflow in
``gre_synthetic_wave_sweep.py``. The noise protocol (prewhitening, standard
PCA on whitened coils, air-voxel readout noise profile ``P(x)`` from the
PCA-discarded channels, recorrupted test/reference split), the metrics, the
evaluation naming, and the SynthStrip review gate are imported from the GRE
implementation. MPRAGE-specific parts are the 64-channel 256^3 sagittal
source, the sequence-derived Wave operator on a 1024-sample extended readout,
the MPRAGE NIfTI orientation convention, the ecalib calibration region, and
the BART Wave global-phase restoration, which on the MPRAGE grid differs from
the GRE grid (see ``bart_wave_fftmod_phase``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parent
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

# Importing the GRE workflow also places tools/wave_retro_lr_recon on sys.path.
from gre_synthetic_wave import (  # noqa: E402
    apply_sampling_mask,
    bart_wave_restoration_factor,
    build_wave_command,
    candidate_name,
    circular_phase_metrics,
    completed_manifest_reusable,
    json_sha256,
    validate_noise_protocol,
    validate_synthstrip_brain_mask,
    wavelet_only_candidate_settings,
)
from gre_synthetic_wave_sweep import (  # noqa: E402
    REFERENCE_KINDS,
    REPOSITORY_ROOT,
    _apply_orientation,
    _bart_identity,
    _case_reference_path,
    _choose_synthstrip_orientation,
    _complex_fidelity_metrics,
    _curve_key,
    _dicom_orientation_check,
    _enhanced_dicom_volume,
    _evaluation_name,
    _expected_reference_noise_energy,
    _invert_full_wave_encoding,
    _magnitude_metrics,
    _normalize_magnitude_for_display,
    _parse_bart_log,
    _require_complete,
    _reuse_completed_operation,
    _run_logged,
    _save_nifti_atomic,
    _sense_direct_reference,
    _twix_value,
    _verify_embedded_hashes,
    file_identity,
    load_json,
    require_confirmed_root,
    stage_manifest_path,
    utc_now,
    write_json_atomic,
)
from estimate_coil_compression import (  # noqa: E402
    accumulate_coil_covariance,
    coil_basis_from_covariance,
    configure_stream,
    select_imaging_measurement,
)
from independent_noise_reference import (  # noqa: E402
    air_mask_from_coil_images,
    orthogonal_complement,
    readout_noise_profile_from_air,
    readout_shaped_noise,
    recorrupted_pair,
)
from wave_synthesis import build_theoretical_psf, generate_theoretical_wave_trajectory  # noqa: E402
from wave_retro_lr.bart_io import cfl_record, create_cfl, open_cfl, read_shape, sha256_file  # noqa: E402
from wave_retro_lr.core import centered_fftn  # noqa: E402
from wave_retro_lr.noise_prewhitening import prepare_noise_prewhitening  # noqa: E402
from wave_retro_lr.retrospective import synthesize_wave_from_no_wave_crop  # noqa: E402
from wave_retro_lr.sampling import (  # noqa: E402
    pure_cartesian_image_lattice_mask,
    validate_pure_cartesian_image_lattice,
)

WORKFLOW_NAME = "synthetic_wave_mprage_noise_controlled_sweep"
FORMAT_VERSION = 1
# MPRAGE has one echo; the echo identifier keeps evaluation tables compatible
# with the GRE comparison tools, which group rows by ``echo_id``.
VOLUME_ID = "echo-01"
NATIVE_MATRIX = (256, 256, 256)
NATIVE_FOV_MM = (256.0, 256.0, 256.0)
EXTENDED_READOUT = 1024
PHYSICAL_COILS = 64
VIRTUAL_COILS = 24
SOURCE_DIMENSIONS = ["Col", "Cha", "Lin", "Par"]
SOURCE_SHAPE = (256, PHYSICAL_COILS, 256, 256)
# Theoretical Wave operator settings of the established MPRAGE pipeline.
SEQUENCE_CALIBRATION_NCALIB = 72
SEQUENCE_CALIBRATION_NACS = 32
SEQUENCE_ORIENTATION = "SAG"
PE1_PHASE_SIGN = -1
PE2_PHASE_SIGN = -1
SEQUENCE_IMAGING_READOUT_LINES = 21760
# MPRAGE NIfTI convention (export_grappa_rss.py / run_no_wave_sense.py): the
# logical array axis 0 is physically reversed, the TWIX affine uses the roles
# and flips below, and the result is canonicalized to RAS. Here the axis-0
# reversal is folded into the logical affine so no array copy is reversed.
MPRAGE_LOGICAL_AXIS_ROLES = ("phase", "readout", "slice")
MPRAGE_PHYSICAL_ARRAY_FLIPS = (True, False, False)
MPRAGE_AFFINE_AXIS_FLIPS = (True, False, True)
MPRAGE_ORIENTATION_POLICY_VERSION = 1
MPRAGE_BART_OUTPUT_CONVENTION_VERSION = 1
MPRAGE_NIFTI_EXPORT_VERSION = 1
# Pure image-lattice cases. The logical mask hashes equal those of the earlier
# MPRAGE pure-mask sweeps, so the sampling patterns are directly comparable.
MPRAGE_CASES: dict[str, dict[str, Any]] = {
    "native_r3x1": {
        "label": "native R3x1",
        "acceleration_lin_par": (3, 1),
        "residue_lin_par": (1, 0),
        "expected_mask_logical_sha256": "ea4e03688efd6458eab1470c6a422ea08d2f7ffc377a4f86c72bbaf6c5e1418b",
    },
    "native_r3x3": {
        "label": "native R3x3",
        "acceleration_lin_par": (3, 3),
        "residue_lin_par": (1, 2),
        "expected_mask_logical_sha256": "36412ff8771b49c3f60b7b2d6ff766101a99334d73811c75d4b45571b2b536f3",
    },
}
# ecalib memory is dominated by the calibration region: on this source a
# full-readout 256:32:32 region exceeded 240 GiB even on a 64-partition crop,
# so the MPRAGE CSM uses a centred 32^3 region of the fully sampled test source.
CSM_CALIBRATION_SIZE = (32, 32, 32)
RESTORATION_CHECK_MAXIMUM_PHASE_RAD = 0.2
RESTORATION_CHECK_SCALE_RANGE = (0.8, 1.25)


def bart_wave_fftmod_phase(image_shape: Sequence[int], encoding_shape: Sequence[int]) -> complex:
    """Return the deterministic global phase of a BART ``wave`` reconstruction.

    BART ``wave`` applies ``fftmod`` on the extended encoding grid; relative to
    the centred orthonormal synthesis convention its image carries the phase
    ``(-i)^((EXT - RO) / 2) * (-1)^((LIN + PAR) / 2)``. The formula was
    validated with GPU BART on thirteen even grids, including the GRE grid
    250x250x72 (EXT 1000, phase ``-i``, identical to the GRE formula) and the
    MPRAGE grid 256^3 (EXT 1024, phase ``+1``, where the GRE formula is wrong).

    Args:
        image_shape: Even logical image shape in RO/LIN/PAR order.
        encoding_shape: Even extended Wave encoding shape in EXT/LIN/PAR order.

    Returns:
        Unit-magnitude complex phase factor.

    Raises:
        ValueError: If a dimension is odd or the shapes are incompatible.
    """

    logical = tuple(int(value) for value in image_shape)
    encoded = tuple(int(value) for value in encoding_shape)
    if len(logical) != 3 or len(encoded) != 3 or any(value <= 0 or value % 2 for value in logical + encoded):
        raise ValueError("The BART Wave phase convention is validated for positive even dimensions only.")
    if encoded[0] < logical[0] or encoded[1:] != logical[1:]:
        raise ValueError("BART Wave encoding and image shapes have incompatible geometry.")
    readout_shift = (encoded[0] - logical[0]) // 2
    phase = (-1j) ** (readout_shift % 4) * (-1) ** (((logical[1] + logical[2]) // 2) % 2)
    return complex(phase)


def mprage_restoration_factor(
    image_shape: Sequence[int], kspace_norm: float, encoding_shape: Sequence[int]
) -> complex:
    """Return the complex factor restoring a BART ``wave`` image to input scale.

    The amplitude (input L2 normalization and unnormalized extended-grid FFT)
    comes from ``gre_synthetic_wave.bart_wave_restoration_factor``; the phase
    from ``bart_wave_fftmod_phase``.

    Args:
        image_shape: Even logical image shape in RO/LIN/PAR order.
        kspace_norm: Positive L2 norm of the BART k-space input.
        encoding_shape: Extended Wave encoding shape in EXT/LIN/PAR order.

    Returns:
        Complex restoration factor.
    """

    amplitude = abs(bart_wave_restoration_factor(image_shape, kspace_norm, encoding_shape))
    return complex(amplitude * bart_wave_fftmod_phase(image_shape, encoding_shape))


def restoration_record(document: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the fixed scale and phase correction of one BART output.

    Args:
        document: Completed reconstruction job manifest.

    Returns:
        JSON-native restoration inputs and complex factor components.
    """

    image_shape = tuple(int(value) for value in document["output"]["shape"][:3])
    encoding_shape = tuple(int(value) for value in document["input_encoding_shape_for_restoration"])
    kspace_norm = float(document["input_kspace_norm_for_restoration"])
    factor = mprage_restoration_factor(image_shape, kspace_norm, encoding_shape)
    return {
        "convention_version": MPRAGE_BART_OUTPUT_CONVENTION_VERSION,
        "policy": (
            "restore BART input L2 normalization, unnormalized extended-grid FFT scale, "
            "and the grid-dependent fftmod global phase"
        ),
        "kspace_l2_norm": kspace_norm,
        "image_shape_ro_lin_par": list(image_shape),
        "encoding_shape_extended_ro_lin_par": list(encoding_shape),
        "factor_real": float(factor.real),
        "factor_imaginary": float(factor.imag),
        "factor_magnitude": float(abs(factor)),
        "candidate_specific_fit": False,
    }


def complex_candidate(document: Mapping[str, Any]) -> np.ndarray:
    """Load one BART image and restore its internal normalization and phase.

    Args:
        document: Completed reconstruction job manifest.

    Returns:
        Three-dimensional complex64 image on the restored input scale.
    """

    values = np.asarray(open_cfl(document["output"]["base"]), dtype=np.complex64).squeeze()
    if values.ndim != 3:
        raise ValueError(f"BART candidate must be 3-D, got {values.shape}.")
    record = restoration_record(document)
    restored = values * np.complex64(complex(record["factor_real"], record["factor_imaginary"]))
    if not np.isfinite(restored).all():
        raise ValueError("Restored BART image contains non-finite values.")
    return restored


def case_mask(case_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build and verify the pure image-lattice mask of one MPRAGE case.

    Args:
        case_id: Key of ``MPRAGE_CASES``.

    Returns:
        Boolean LIN/PAR mask and its metadata.

    Raises:
        ValueError: If the logical mask hash differs from the earlier MPRAGE sweeps.
    """

    case = MPRAGE_CASES[case_id]
    mask, metadata = pure_cartesian_image_lattice_mask(
        NATIVE_MATRIX[1:],
        acceleration_lin_par=case["acceleration_lin_par"],
        residue_lin_par=case["residue_lin_par"],
    )
    validate_pure_cartesian_image_lattice(mask, metadata)
    if metadata["logical_sha256"] != case["expected_mask_logical_sha256"]:
        raise ValueError(f"{case_id} sampling mask hash differs from the established MPRAGE mask.")
    return mask, metadata


def case_geometry(case_id: str) -> dict[str, Any]:
    """Return the JSON geometry record of one MPRAGE case.

    Args:
        case_id: Key of ``MPRAGE_CASES``.

    Returns:
        Matrix, FOV, voxel, extended readout, and sampling description.
    """

    case = MPRAGE_CASES[case_id]
    return {
        "case_id": case_id,
        "label": case["label"],
        "matrix_ro_lin_par": list(NATIVE_MATRIX),
        "fov_mm_ro_lin_par": list(NATIVE_FOV_MM),
        "voxel_mm_ro_lin_par": [fov / size for fov, size in zip(NATIVE_FOV_MM, NATIVE_MATRIX)],
        "extended_wave_readout": EXTENDED_READOUT,
        "acceleration_lin_par": list(case["acceleration_lin_par"]),
        "residue_lin_par": list(case["residue_lin_par"]),
        "expected_mask_logical_sha256": case["expected_mask_logical_sha256"],
    }


def _validate_integer_list(value: Any, length: int, label: str) -> list[int]:
    """Validate one list of positive integers.

    Args:
        value: Parsed configuration value.
        length: Required list length.
        label: Field name for error messages.

    Returns:
        The values as a list of Python integers.

    Raises:
        ValueError: If the value is not a list of ``length`` positive integers.
    """

    if (
        not isinstance(value, list)
        or len(value) != length
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in value)
    ):
        raise ValueError(f"{label} must be a list of {length} positive integers.")
    return [int(item) for item in value]


def validate_config_document(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the private MPRAGE noise-controlled sweep configuration.

    Args:
        config: Parsed JSON configuration. Required blocks: ``inputs``
            (``source_twix``, ``sequence``, ``dicom_globs``), ``noise`` (GRE
            format-4 protocol), ``geometry``, ``sampling``,
            ``coil_compression``, ``csm``, ``brain_mask`` (SynthStrip),
            ``sweep`` (Wavelet-only), and ``runtime`` (GPU).

    Returns:
        Resolved run identity, protocol, and candidate settings.

    Raises:
        ValueError: If any field violates the MPRAGE workflow contract.
    """

    if config.get("format_version") != FORMAT_VERSION or config.get("workflow") != WORKFLOW_NAME:
        raise ValueError(f"Expected workflow {WORKFLOW_NAME!r} with format_version {FORMAT_VERSION}.")
    case_ids = config.get("case_ids")
    if (
        not isinstance(case_ids, list)
        or not case_ids
        or len(set(case_ids)) != len(case_ids)
        or not set(case_ids) <= set(MPRAGE_CASES)
        or "native_r3x1" not in case_ids
    ):
        raise ValueError(f"case_ids must be a subset of {list(MPRAGE_CASES)} that includes native_r3x1.")
    inputs = config.get("inputs")
    if not isinstance(inputs, Mapping) or set(inputs) != {"source_twix", "sequence", "dicom_globs"}:
        raise ValueError("inputs must contain exactly source_twix, sequence, and dicom_globs.")
    globs = inputs["dicom_globs"]
    if not isinstance(globs, list) or not globs or not all(isinstance(item, str) and item for item in globs):
        raise ValueError("inputs.dicom_globs must be a nonempty list of patterns.")
    geometry = config.get("geometry")
    expected_geometry = {
        "native_matrix_ro_lin_par": list(NATIVE_MATRIX),
        "fov_mm_ro_lin_par": list(NATIVE_FOV_MM),
        "extended_wave_readout": EXTENDED_READOUT,
    }
    if not isinstance(geometry, Mapping) or dict(geometry) != expected_geometry:
        raise ValueError(f"geometry must equal {expected_geometry}.")
    if config.get("sampling") != {"mask_kind": "pure_cartesian_image_lattice"}:
        raise ValueError("sampling must be {'mask_kind': 'pure_cartesian_image_lattice'}.")
    compression = config.get("coil_compression")
    if (
        not isinstance(compression, Mapping)
        or compression.get("physical_coils") != PHYSICAL_COILS
        or compression.get("virtual_coils") != VIRTUAL_COILS
        or compression.get("covariance") != "whitened_single_volume"
    ):
        raise ValueError(
            f"coil_compression must map {PHYSICAL_COILS} whitened coils to {VIRTUAL_COILS} "
            "with covariance 'whitened_single_volume'."
        )
    partition_chunk = compression.get("partition_chunk")
    readout_step = compression.get("readout_step")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (partition_chunk, readout_step)):
        raise ValueError("coil_compression partition_chunk and readout_step must be positive integers.")
    csm = config.get("csm")
    if not isinstance(csm, Mapping):
        raise ValueError("csm must be an object.")
    calibration_size = _validate_integer_list(csm.get("calibration_size_ro_lin_par"), 3, "csm.calibration_size_ro_lin_par")
    if tuple(calibration_size) != CSM_CALIBRATION_SIZE:
        raise ValueError(f"csm.calibration_size_ro_lin_par must equal {list(CSM_CALIBRATION_SIZE)}.")
    crop = float(csm.get("ecalib_crop", math.nan))
    if csm.get("ecalib_maps") != 1 or not 0.0 < crop < 1.0 or csm.get("calibration_source") != "test_source":
        raise ValueError("csm requires ecalib_maps 1, ecalib_crop in (0, 1), and calibration_source 'test_source'.")
    noise = validate_noise_protocol(config.get("noise"))
    brain = validate_synthstrip_brain_mask(config.get("brain_mask"))
    sweep = config.get("sweep")
    if not isinstance(sweep, Mapping) or sweep.get("mode") != "wavelet_only":
        raise ValueError("sweep.mode must be 'wavelet_only'.")
    if set(sweep) != {"mode", "wavelet_lambdas", "iterations", "tolerance"}:
        raise ValueError("sweep accepts exactly mode, wavelet_lambdas, iterations, and tolerance.")
    settings = wavelet_only_candidate_settings(tuple(float(v) for v in sweep["wavelet_lambdas"]))
    if sweep.get("iterations") != 100 or float(sweep.get("tolerance", math.nan)) != 1e-6:
        raise ValueError("The BART Wave command is fixed to 100 iterations and tolerance 1e-6.")
    runtime = config.get("runtime")
    if (
        not isinstance(runtime, Mapping)
        or runtime.get("backend") != "gpu"
        or not isinstance(runtime.get("bart"), str)
        or isinstance(runtime.get("fft_workers"), bool)
        or not isinstance(runtime.get("fft_workers"), int)
        or runtime["fft_workers"] < 1
    ):
        raise ValueError("runtime requires backend 'gpu', a bart command, and fft_workers >= 1.")
    output_parent = Path(str(config.get("output_parent", ""))).expanduser()
    run_name = str(config.get("run_name", ""))
    if not output_parent.is_absolute() or not output_parent.is_dir() or not run_name or Path(run_name).name != run_name:
        raise ValueError("output_parent must be an existing absolute directory and run_name a plain name.")
    return {
        "workflow": WORKFLOW_NAME,
        "format_version": FORMAT_VERSION,
        "output_parent": str(output_parent),
        "run_name": run_name,
        "run_root": str(output_parent / run_name),
        "case_ids": list(case_ids),
        "geometry": {case_id: case_geometry(case_id) for case_id in case_ids},
        "noise": noise,
        "brain_mask_settings": brain,
        "virtual_coils": VIRTUAL_COILS,
        "csm": {"calibration_size_ro_lin_par": calibration_size, "ecalib_crop": crop, "ecalib_maps": 1},
        "candidate_settings": settings,
        "job_count": len(settings) * len(case_ids),
        "backend": "gpu",
    }


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and validate one ignored machine-local MPRAGE sweep configuration.

    Args:
        path: Path to the private local JSON configuration.

    Returns:
        Parsed configuration and resolved validation metadata.

    Raises:
        FileNotFoundError: If a configured input file is missing.
    """

    resolved = path.expanduser().resolve()
    config = load_json(resolved, "MPRAGE sweep configuration")
    validated = validate_config_document(config)
    for label in ("source_twix", "sequence"):
        input_path = Path(str(config["inputs"][label])).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Configured {label} file not found: {input_path}")
    validated["config_path"] = str(resolved)
    validated["config_sha256"] = sha256_file(resolved)
    return config, validated


def _open_source(path: Path) -> tuple[int, Any, Any, dict[str, Any]]:
    """Open and validate the fully sampled product MPRAGE TWIX.

    Args:
        path: Siemens TWIX file of the R1 product MPRAGE.

    Returns:
        Measurement index, measurement, configured image stream, and header record.

    Raises:
        ValueError: If the image layout, matrix, FOV, or acceleration differ.
    """

    import mapvbvd

    root = mapvbvd.mapVBVD(str(path), quiet=True)
    index, measurement = select_imaging_measurement(root)
    image = configure_stream(measurement["image"])
    dims = list(image.sqzDims)
    shape = tuple(int(value) for value in image.sqzSize)
    if dims != SOURCE_DIMENSIONS or shape != SOURCE_SHAPE:
        raise ValueError(f"Unexpected MPRAGE source layout {dims} {shape}; expected {SOURCE_SHAPE}.")
    yaps = measurement["hdr"]["MeasYaps"]
    header = {
        "matrix_base_phase_partition": [
            int(_twix_value(yaps, ("sKSpace", "lBaseResolution"), -1)),
            int(_twix_value(yaps, ("sKSpace", "lPhaseEncodingLines"), -1)),
            int(_twix_value(yaps, ("sKSpace", "lPartitions"), -1)),
        ],
        "fov_mm_readout_phase_slab": [
            float(_twix_value(yaps, ("sSliceArray", "asSlice", "0", "dReadoutFOV"), math.nan)),
            float(_twix_value(yaps, ("sSliceArray", "asSlice", "0", "dPhaseFOV"), math.nan)),
            float(_twix_value(yaps, ("sSliceArray", "asSlice", "0", "dThickness"), math.nan)),
        ],
        "te_us": float(_twix_value(yaps, ("alTE", "0"), math.nan)),
        "tr_us": float(_twix_value(yaps, ("alTR", "0"), math.nan)),
        "ti_us": float(_twix_value(yaps, ("alTI", "0"), math.nan)),
        "dwell_ns": float(_twix_value(yaps, ("sRXSPEC", "alDwellTime", "0"), math.nan)),
        "pat_mode": int(_twix_value(yaps, ("sPat", "ucPATMode"), -1)),
        "phase_partial_fourier_code": int(_twix_value(yaps, ("sKSpace", "ucPhasePartialFourier"), -1)),
        "slice_partial_fourier_code": int(_twix_value(yaps, ("sKSpace", "ucSlicePartialFourier"), -1)),
    }
    if header["matrix_base_phase_partition"] != list(NATIVE_MATRIX):
        raise ValueError(f"Source TWIX matrix {header['matrix_base_phase_partition']} is not 256^3.")
    if not np.allclose(header["fov_mm_readout_phase_slab"], NATIVE_FOV_MM, rtol=0.0, atol=1e-6):
        raise ValueError(f"Source TWIX FOV {header['fov_mm_readout_phase_slab']} is not 256 mm^3.")
    # PAT mode 1 is "none"; partial-Fourier code 16 is 8/8 (off).
    if header["pat_mode"] != 1 or header["phase_partial_fourier_code"] != 16 or header["slice_partial_fourier_code"] != 16:
        raise ValueError(f"Source TWIX is not a fully sampled R1 acquisition: {header}.")
    metadata = {
        "measurement_index": index,
        "mapvbvd_squeezed_dimensions": dims,
        "mapvbvd_shape_after_remove_os": list(shape),
        "header": header,
    }
    return index, measurement, image, metadata


def _dicom_records(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the configured scanner DICOMs of the same MPRAGE acquisition.

    Args:
        config: Validated private workflow configuration.

    Returns:
        Records sorted by series number; the first one is the orientation reference.

    Raises:
        ValueError: If no file matches or a file is not a sagittal 1 mm 256^3 volume.
    """

    import glob

    import pydicom

    paths: set[Path] = set()
    for pattern in config["inputs"]["dicom_globs"]:
        paths.update(Path(value).resolve() for value in glob.glob(str(pattern)))
    records = []
    for path in sorted(paths):
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True)
        shared = dataset.SharedFunctionalGroupsSequence[0]
        frames = dataset.PerFrameFunctionalGroupsSequence
        orientation_group = getattr(shared, "PlaneOrientationSequence", None) or frames[0].PlaneOrientationSequence
        measures_group = getattr(shared, "PixelMeasuresSequence", None) or frames[0].PixelMeasuresSequence
        orientation = np.asarray(orientation_group[0].ImageOrientationPatient, dtype=float)
        spacing = [float(value) for value in measures_group[0].PixelSpacing]
        thickness = float(measures_group[0].SliceThickness)
        normal = np.cross(orientation[:3], orientation[3:])
        record = {
            "path": str(path),
            "sha256": sha256_file(path),
            "series_number": int(dataset.SeriesNumber),
            "series_description": str(getattr(dataset, "SeriesDescription", "")),
            "series_instance_uid": str(dataset.SeriesInstanceUID),
            "rows": int(dataset.Rows),
            "columns": int(dataset.Columns),
            "number_of_frames": int(dataset.NumberOfFrames),
            "pixel_spacing_mm": spacing,
            "slice_thickness_mm": thickness,
            "image_orientation_patient_lps": orientation.tolist(),
        }
        if (record["rows"], record["columns"], record["number_of_frames"]) != NATIVE_MATRIX:
            raise ValueError(f"DICOM {path} is not a 256^3 volume.")
        if not np.allclose(spacing + [thickness], [1.0, 1.0, 1.0], rtol=0.0, atol=1e-4):
            raise ValueError(f"DICOM {path} does not have 1 mm isotropic voxels.")
        if not np.allclose(np.abs(normal), [1.0, 0.0, 0.0], rtol=0.0, atol=1e-2):
            raise ValueError(f"DICOM {path} is not sagittal.")
        records.append(record)
    if not records:
        raise ValueError("No scanner DICOM matched inputs.dicom_globs.")
    return sorted(records, key=lambda item: (item["series_number"], item["path"]))


def inspect_metadata(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Validate the source TWIX, sequence, and DICOM metadata and start the run manifest.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed metadata manifest. ``run_manifest.json`` is written as a side effect.
    """

    output = root / "metadata"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    source_path = Path(str(config["inputs"]["source_twix"])).expanduser().resolve()
    _, _, _, source_metadata = _open_source(source_path)
    sequence_path = Path(str(config["inputs"]["sequence"])).expanduser().resolve()
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "metadata",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "source_twix": {**file_identity(source_path), "metadata": source_metadata},
        "sequence": file_identity(sequence_path),
        "dicom_references": _dicom_records(config),
        "geometry": validated["geometry"],
    }
    write_json_atomic(output / "manifest.json", manifest)
    repository = {
        "head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "status_short": subprocess.run(
            ["git", "status", "--short", "--", "tools/synthetic_wave_for_reg_baseline"],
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
        "config": {"path": validated["config_path"], "sha256": validated["config_sha256"], "snapshot": config},
        "repository": repository,
        "metadata_manifest": file_identity(output / "manifest.json"),
    }
    write_json_atomic(root / "run_manifest.json", run_manifest)
    return manifest


def prepare_source(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Prewhiten, compress, measure ``P(x)``, and split the fully sampled source.

    The noise-adjust scan defines the whitening matrix (``prepare_noise_prewhitening``),
    standard PCA on the whitened coils keeps 24 channels, the air mask is found
    on the retained channels, and ``P(x)`` is read from the 40 discarded
    channels. With a configured split the test source ``a = y + alpha z`` and
    the reference source ``b = y - z / alpha`` are stored; ``z`` is drawn with
    seed ``[seed, 0]``.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed, hash-bound source manifest.

    Raises:
        ValueError: If the TWIX lacks a noise-adjust scan or data are non-finite.
    """

    metadata = _require_metadata(root)
    del metadata
    output = root / "preparation" / "source"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    protocol = validated["noise"]
    settings = config["coil_compression"]
    workers = int(config["runtime"]["fft_workers"])
    chunk = int(settings["partition_chunk"])
    source_path = Path(str(config["inputs"]["source_twix"])).expanduser().resolve()
    source_record = file_identity(source_path)
    _, _, image, twix_metadata = _open_source(source_path)
    plan = prepare_noise_prewhitening(source_path, PHYSICAL_COILS, enabled=True)
    if plan.covariance is None or plan.matrix is None:
        raise ValueError("The noise-controlled MPRAGE sweep requires a TWIX noise-adjust scan.")
    whitening = np.asarray(plan.matrix, dtype=np.complex64)

    # The whitened 64-channel volume (8.6 GB) is kept once in memory so that
    # the PCA covariance and the projections need only one TWIX pass.
    nro, _, nlin, npar = SOURCE_SHAPE
    whitened = np.empty((nro, nlin, npar, PHYSICAL_COILS), dtype=np.complex64)
    for start in range(0, npar, chunk):
        stop = min(start + chunk, npar)
        raw = np.asarray(image[:, :, :, start:stop], dtype=np.complex64)
        if raw.shape != (nro, PHYSICAL_COILS, nlin, stop - start) or not np.isfinite(raw).all():
            raise ValueError(f"Source chunk {start}:{stop} has shape {raw.shape} or non-finite values.")
        whitened[:, :, start:stop, :] = np.transpose(raw, (0, 2, 3, 1)) @ whitening

    def chunks() -> Any:
        """Yield coil-last whitened partition chunks for the covariance."""

        for start in range(0, npar, chunk):
            yield start, min(start + chunk, npar), whitened[:, :, start : start + chunk, :]

    covariance, covariance_rows = accumulate_coil_covariance(
        chunks(), ncoil=PHYSICAL_COILS, readout_step=int(settings["readout_step"])
    )
    basis, singular_values, cumulative = coil_basis_from_covariance(covariance, max_ncc=VIRTUAL_COILS)
    residual = float(np.max(np.abs(basis.conj().T @ basis - np.eye(VIRTUAL_COILS))))
    if residual > 1e-5:
        raise ValueError(f"Coil basis orthonormality residual is {residual:g}.")
    complement = orthogonal_complement(basis)
    measured = np.ascontiguousarray(whitened @ basis)
    discarded = np.ascontiguousarray(whitened @ complement)
    del whitened
    if not np.isfinite(measured).all():
        raise ValueError("Whitened compressed source is non-finite.")
    basis_path = output / "coil_basis.npy"
    whitening_path = output / "noise_prewhitening_matrix.npy"
    covariance_path = output / "noise_covariance_normalized.npy"
    np.save(basis_path, basis, allow_pickle=False)
    np.save(whitening_path, whitening, allow_pickle=False)
    np.save(covariance_path, np.asarray(plan.covariance), allow_pickle=False)

    # Air is located on the signal-carrying retained channels; P(x) is read
    # from the discarded ones, where PCA leaves almost no object signal.
    estimator = protocol["air_noise_profile"]
    images = centered_fftn(measured, axes=(0, 1, 2), inverse=True, workers=workers)
    air = air_mask_from_coil_images(
        images,
        threshold_fraction=float(estimator["threshold_fraction"]),
        smoothing_voxels=int(estimator["smoothing_voxels"]),
        dilation_voxels=int(estimator["dilation_voxels"]),
    )
    retained_profile, retained_record = readout_noise_profile_from_air(
        images, air, smoothing_positions=int(estimator["smoothing_positions"])
    )
    del images, retained_profile
    noise_images = centered_fftn(discarded, axes=(0, 1, 2), inverse=True, workers=workers)
    del discarded
    noise_profile, profile_record = readout_noise_profile_from_air(
        noise_images, air, smoothing_positions=int(estimator["smoothing_positions"])
    )
    del noise_images, air
    profile_path = output / "noise_profile_whitened_readout.npy"
    np.save(profile_path, noise_profile, allow_pickle=False)

    split = protocol["independent_reference"]
    test_path = output / "no_wave_kspace.npy"
    measured_norm = float(np.linalg.norm(measured))
    record: dict[str, Any] = {"volume_id": VOLUME_ID, "shape": [*NATIVE_MATRIX, VIRTUAL_COILS]}
    if split is None:
        np.save(test_path, measured, allow_pickle=False)
        record["content"] = "measured whitened compressed k-space (shared-noise reference design)"
    else:
        rng = np.random.default_rng([int(split["seed"]), 0])
        noise = readout_shaped_noise(rng, measured.shape, noise_profile)
        test, reference = recorrupted_pair(measured, noise, float(split["alpha"]))
        del noise, measured
        reference_path = output / "independent_reference_kspace.npy"
        np.save(test_path, test, allow_pickle=False)
        np.save(reference_path, reference, allow_pickle=False)
        record["content"] = "test source a = y + alpha z"
        record["independent_reference"] = {
            "content": "reference source b = y - z / alpha",
            "path": str(reference_path),
            "sha256": sha256_file(reference_path),
            "l2_norm": float(np.linalg.norm(reference)),
        }
        record["noise_seed"] = [int(split["seed"]), 0]
        del test, reference
    test_values = np.load(test_path, mmap_mode="r", allow_pickle=False)
    record.update(
        {
            "path": str(test_path),
            "sha256": sha256_file(test_path),
            "l2_norm": float(np.linalg.norm(test_values)),
            "measured_l2_norm": measured_norm,
        }
    )
    del test_values
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "source",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "source_twix": source_record,
        "twix_metadata": twix_metadata,
        "native_matrix_ro_lin_par": list(NATIVE_MATRIX),
        "coil_basis": {
            **file_identity(basis_path),
            "physical_coils": PHYSICAL_COILS,
            "virtual_coils": VIRTUAL_COILS,
            "calibration_source": "whitened fully sampled source, single volume",
            "covariance_rows": covariance_rows,
            "readout_step": int(settings["readout_step"]),
            "retained_normalized_covariance_fraction": float(cumulative[VIRTUAL_COILS - 1]),
            "leading_singular_values": [float(value) for value in singular_values[: VIRTUAL_COILS + 4]],
            "orthonormality_maximum_residual": residual,
        },
        "noise_protocol": {
            "protocol": protocol,
            "prewhitening": plan.record,
            "prewhitening_matrix": file_identity(whitening_path),
            "normalized_noise_covariance": file_identity(covariance_path),
            "noise_profile": {
                **file_identity(profile_path),
                "content": "whitened per-voxel noise variance P(x) along the logical readout",
                "estimation_channels": (
                    f"{PHYSICAL_COILS - VIRTUAL_COILS} whitened channels orthogonal to the retained PCA basis"
                ),
            },
            "profile_estimate": profile_record,
            "retained_channel_profile_estimate": retained_record,
            "retained_to_discarded_mean_variance_ratio": float(
                retained_record["mean_variance"] / profile_record["mean_variance"]
            ),
            "test_noise_profile_factor": 1.0 if split is None else split["test_noise_variance_factor"],
            "reference_noise_profile_factor": None if split is None else split["reference_noise_variance_factor"],
            "reference_noise_independent_of_test": split is not None,
        },
        "volume": record,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _require_metadata(root: Path) -> dict[str, Any]:
    """Load the completed metadata manifest.

    Args:
        root: Confirmed experiment run root.

    Returns:
        Parsed metadata manifest.

    Raises:
        ValueError: If metadata validation has not completed.
    """

    metadata = load_json(root / "metadata" / "manifest.json", "metadata manifest")
    if metadata.get("status") != "complete":
        raise ValueError("This stage requires completed metadata validation.")
    return metadata


def prepare_operator(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Derive the theoretical Wave trajectory and native-grid PSF from the sequence.

    Uses ``generate_theoretical_wave_trajectory`` and ``build_theoretical_psf``
    from ``wave_synthesis.py`` with the established MPRAGE settings (SAG
    mapping, 1024-sample extended readout, PE phase signs -1).

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed operator manifest with the hash-bound BART PSF.

    Raises:
        ValueError: If the sequence layout or the PSF invariants differ.
    """

    _require_metadata(root)
    output = root / "preparation" / "theoretical_operator"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    sequence_path = Path(str(config["inputs"]["sequence"])).expanduser().resolve()
    delta_ky, delta_kz, info = generate_theoretical_wave_trajectory(
        sequence_path,
        nx_os=EXTENDED_READOUT,
        ncalib=SEQUENCE_CALIBRATION_NCALIB,
        nacs=SEQUENCE_CALIBRATION_NACS,
        orientation=SEQUENCE_ORIENTATION,
    )
    if info["imaging_readout_lines"] != SEQUENCE_IMAGING_READOUT_LINES or info["readout_oversampling_factor"] != 4:
        raise ValueError(f"Unexpected MPRAGE Wave sequence layout: {info}.")
    trajectory_path = output / "trajectory.npz"
    np.savez(trajectory_path, delta_ky_index=delta_ky, delta_kz_index=delta_kz)
    psf = build_theoretical_psf(
        delta_ky, delta_kz, ny=NATIVE_MATRIX[1], nz=NATIVE_MATRIX[2], yflip=PE1_PHASE_SIGN, zflip=PE2_PHASE_SIGN
    )
    if psf.shape != (EXTENDED_READOUT, *NATIVE_MATRIX[1:]):
        raise ValueError(f"Theoretical PSF has shape {psf.shape}.")
    magnitude_error = float(np.max(np.abs(np.abs(psf) - 1.0)))
    if magnitude_error > 2e-5:
        raise ValueError("Theoretical PSF is not unit magnitude.")
    psf_base = output / "native" / "psf"
    target = create_cfl(psf_base, (*psf.shape, 1, 1))
    target[..., 0, 0] = psf
    target.flush()
    del target
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "theoretical_operator",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "sequence": file_identity(sequence_path),
        "operator_model": "theoretical sequence trajectory without measured PSF calibration",
        "trajectory": file_identity(trajectory_path),
        "trajectory_info": info,
        "settings": {
            "extended_readout": EXTENDED_READOUT,
            "calibration_ncalib1": SEQUENCE_CALIBRATION_NCALIB,
            "calibration_nacs": SEQUENCE_CALIBRATION_NACS,
            "orientation": SEQUENCE_ORIENTATION,
            "pe1_phase_sign": PE1_PHASE_SIGN,
            "pe2_phase_sign": PE2_PHASE_SIGN,
        },
        "native": {**cfl_record(psf_base), "unit_magnitude_maximum_error": magnitude_error},
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def validate_operator_roundtrip(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Validate identity-PSF and theoretical-PSF full-sampling round trips.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed operator-validation manifest.

    Raises:
        ValueError: If a round trip exceeds the relative error tolerance.
    """

    source = _require_complete(root, "source")
    operator = _require_complete(root, "theoretical_operator")
    output = root / "preparation" / "operator_validation"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    workers = int(config["runtime"]["fft_workers"])
    values = np.load(source["volume"]["path"], mmap_mode="r", allow_pickle=False)
    no_wave = np.asarray(values[..., 0], dtype=np.complex64)
    psf = np.asarray(open_cfl(operator["native"]["base"]), dtype=np.complex64).squeeze()
    tests = {}
    for label, modulation in (("identity_psf", np.ones_like(psf)), ("theoretical_psf", psf)):
        encoded = synthesize_wave_from_no_wave_crop(
            no_wave, modulation, readout_oversampled=EXTENDED_READOUT, target_mask=None, fft_workers=workers
        )
        recovered = _invert_full_wave_encoding(
            encoded, modulation, logical_readout=NATIVE_MATRIX[0], workers=workers
        )
        relative = float(np.linalg.norm(recovered - no_wave) / np.linalg.norm(no_wave))
        energy_ratio = float(np.linalg.norm(encoded) / np.linalg.norm(no_wave))
        if not np.isfinite(recovered).all() or relative > 5e-5 or abs(energy_ratio - 1.0) > 1e-4:
            raise ValueError(f"{label} operator round trip failed: {relative:g}, energy ratio {energy_ratio:g}.")
        tests[label] = {"relative_complex_l2_error": relative, "encoded_to_input_l2_ratio": energy_ratio}
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "operator_validation",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "validation_scope": "full-sampling forward/inverse round trip on virtual coil 1 of the test source",
        "tolerance_relative_complex_l2": 5e-5,
        "tests": tests,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def _stream_npy_to_cfl(source_path: Path, output_base: Path) -> dict[str, Any]:
    """Export one RO/LIN/PAR/COIL complex64 NPY to a BART CFL pair.

    Args:
        source_path: Native no-Wave complex64 NPY file.
        output_base: Destination BART basename.

    Returns:
        Hash-bound BART CFL record.
    """

    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if source.shape != (*NATIVE_MATRIX, VIRTUAL_COILS) or source.dtype != np.complex64:
        raise ValueError("Native no-Wave source has the wrong shape or dtype.")
    target = create_cfl(output_base, (*source.shape, 1))
    for start in range(0, source.shape[2], 16):
        stop = min(start + 16, source.shape[2])
        target[:, :, start:stop, :, 0] = source[:, :, start:stop, :]
    target.flush()
    del target
    return cfl_record(output_base)


def prepare_csm(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Run BART ecalib once on the fully sampled test source.

    The runner serializes this stage with other ecalib jobs through an
    optional ``flock`` (``BART_ECALIB_LOCK``); ecalib runs on the CPU.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed CSM manifest.

    Raises:
        ValueError: If the maps have the wrong shape, are non-finite, or are
            not RSS-normalized on their support.
    """

    source = _require_complete(root, "source")
    output = root / "preparation" / "csm"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    calibration_base = output / "calibration_kspace"
    calibration_record = _stream_npy_to_cfl(Path(source["volume"]["path"]), calibration_base)
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    maps_base = output / "native" / "coil_sens"
    maps_base.parent.mkdir(parents=True, exist_ok=True)
    size = validated["csm"]["calibration_size_ro_lin_par"]
    command = [
        bart,
        "ecalib",
        "-m",
        "1",
        "-c",
        f"{float(validated['csm']['ecalib_crop']):.12g}",
        "-r",
        ":".join(str(value) for value in size),
        str(calibration_base),
        str(maps_base),
    ]
    run = _run_logged(command, output / "ecalib.log")
    if read_shape(maps_base)[:5] != (*NATIVE_MATRIX, VIRTUAL_COILS, 1):
        raise ValueError(f"ecalib maps have unexpected shape {read_shape(maps_base)}.")
    maps = open_cfl(maps_base)
    rss_squared = np.zeros(NATIVE_MATRIX, dtype=np.float32)
    for coil in range(VIRTUAL_COILS):
        sensitivity = np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()
        if not np.isfinite(sensitivity).all():
            raise ValueError("ecalib maps contain non-finite values.")
        rss_squared += np.abs(sensitivity).astype(np.float32) ** 2
    rss = np.sqrt(rss_squared)
    support = rss > 1e-6
    if not np.any(support):
        raise ValueError("ecalib maps contain no supported voxels.")
    maximum_rss_error = float(np.max(np.abs(rss[support] - 1.0)))
    if maximum_rss_error > 5e-3:
        raise ValueError(f"ecalib CSM RSS normalization failed: {maximum_rss_error:g}.")
    # The calibration copy is only an ecalib input; it duplicates the test source.
    calibration_base.with_suffix(".cfl").unlink()
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "csm",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "calibration_source": "fully sampled test source (same noise as every reconstruction input)",
        "calibration_region_ro_lin_par": list(size),
        "calibration_kspace": {
            "removed_after_ecalib": True,
            "source_sha256": calibration_record["payload_sha256"],
            "shape": calibration_record["shape"],
        },
        "ecalib": run,
        "native": cfl_record(maps_base),
        "native_rss_normalization": {
            "support_threshold": 1e-6,
            "support_voxel_count": int(np.count_nonzero(support)),
            "maximum_absolute_error_from_one": maximum_rss_error,
        },
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def mprage_nifti_geometry(
    twix_path: Path, measurement_index: int, shape: tuple[int, int, int]
) -> dict[str, Any]:
    """Build the MPRAGE logical and canonical-RAS geometry without resampling.

    Applies the established MPRAGE convention (TWIX roles ``phase, readout,
    slice``, affine flips ``(True, False, True)``, physical reversal of the
    first array axis) and folds that reversal into the logical affine, so the
    logical RO/LIN/PAR arrays map to canonical RAS by a lossless permutation.

    Args:
        twix_path: Source TWIX with the acquisition geometry.
        measurement_index: Image measurement index inside the TWIX.
        shape: Logical image shape.

    Returns:
        JSON-native geometry record with logical and canonical affines and the
        orientation transforms in both directions.

    Raises:
        ValueError: If the affine cannot be canonicalized to RAS.
    """

    import nibabel as nib

    recon_root = REPOSITORY_ROOT / "external" / "wave-mprage" / "recon"
    if str(recon_root) not in sys.path:
        sys.path.insert(0, str(recon_root))
    from utils.nifti_export_twix import make_nifti_affine_from_twix

    reversed_affine, voxel, info = make_nifti_affine_from_twix(
        twix_file=twix_path,
        scan_index=measurement_index,
        npy_shape=shape,
        twix_array_axis_roles=MPRAGE_LOGICAL_AXIS_ROLES,
        twix_array_axis_flips=MPRAGE_AFFINE_AXIS_FLIPS,
        twix_coord_system="LPS",
        twix_inplane_rot_sign=-1.0,
        twix_use_fov_for_voxel_size=False,
        voxel_size_mm=(1.0, 1.0, 1.0),
    )
    # Logical index i along axis 0 is stored at N - 1 - i in the reversed array.
    reversal = np.eye(4)
    reversal[0, 0] = -1.0
    reversal[0, 3] = shape[0] - 1
    logical_affine = np.asarray(reversed_affine, dtype=float) @ reversal
    logical_orientation = nib.orientations.io_orientation(logical_affine)
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    logical_to_ras = nib.orientations.ornt_transform(logical_orientation, ras)
    ras_to_logical = nib.orientations.ornt_transform(ras, logical_orientation)
    canonical_affine = logical_affine @ nib.orientations.inv_ornt_aff(logical_to_ras, shape)
    canonical_shape = tuple(int(shape[index]) for index in np.argsort(logical_to_ras[:, 0]))
    if tuple(nib.aff2axcodes(canonical_affine)) != ("R", "A", "S"):
        raise ValueError("MPRAGE NIfTI geometry could not be canonicalized to RAS.")
    return {
        "orientation_policy_version": MPRAGE_ORIENTATION_POLICY_VERSION,
        "sequence_family": "MPRAGE",
        "twix_array_axis_roles": list(MPRAGE_LOGICAL_AXIS_ROLES),
        "physical_array_axis_flips_folded_into_affine": list(MPRAGE_PHYSICAL_ARRAY_FLIPS),
        "affine_axis_flips": list(MPRAGE_AFFINE_AXIS_FLIPS),
        "logical_shape": list(shape),
        "canonical_ras_shape": list(canonical_shape),
        "logical_affine": logical_affine.tolist(),
        "canonical_ras_affine": canonical_affine.tolist(),
        "logical_orientation_codes": list(nib.aff2axcodes(logical_affine)),
        "canonical_orientation_codes": ["R", "A", "S"],
        "logical_to_canonical_ras_transform": logical_to_ras.tolist(),
        "canonical_ras_to_logical_transform": ras_to_logical.tolist(),
        "voxel_size_mm_logical_axes": [float(value) for value in voxel],
        "twix_geometry": info,
        "interpolation_during_orientation_transform": False,
    }


def _dicom_reference(root: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Load the orientation-reference scanner DICOM recorded by the metadata stage.

    Args:
        root: Confirmed experiment run root.

    Returns:
        DICOM path, magnitude volume, and voxel-to-RAS affine.
    """

    record = _require_metadata(root)["dicom_references"][0]
    path = Path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Scanner DICOM changed after metadata validation: {path}")
    volume, affine = _enhanced_dicom_volume(path)
    return path, volume, affine


def prepare_references(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Create the native complex direct-FFT references and verify their orientation.

    Both cases share the native grid and the fully sampled sources, so one
    primary reference (from ``b``) and one shared-noise reference (from ``a``)
    serve every case. The canonical-RAS magnitude must match the scanner
    DICOM in world space before any NIfTI is written.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed references manifest.

    Raises:
        ValueError: If the DICOM orientation check fails.
    """

    import nibabel as nib

    metadata = _require_metadata(root)
    source = _require_complete(root, "source")
    csm = _require_complete(root, "csm")
    output = root / "preparation" / "references"
    output.mkdir(parents=True, exist_ok=True)
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    workers = int(config["runtime"]["fft_workers"])
    maps_base = Path(csm["native"]["base"])
    twix_path = Path(metadata["source_twix"]["path"])
    geometry = mprage_nifti_geometry(
        twix_path, int(metadata["source_twix"]["metadata"]["measurement_index"]), NATIVE_MATRIX
    )
    canonical_affine = np.asarray(geometry["canonical_ras_affine"], dtype=float)
    volume = source["volume"]
    split = volume.get("independent_reference")
    primary_path = split["path"] if split is not None else volume["path"]
    reference = _sense_direct_reference(
        np.load(primary_path, allow_pickle=False), maps_base, workers=workers
    )
    magnitude_ras = _apply_orientation(np.abs(reference).astype(np.float32), geometry["logical_to_canonical_ras_transform"])
    phase_ras = _apply_orientation(np.angle(reference).astype(np.float32), geometry["logical_to_canonical_ras_transform"])
    dicom_path, dicom_volume, dicom_affine = _dicom_reference(root)
    dicom_check = {
        "dicom": file_identity(dicom_path),
        **_dicom_orientation_check(magnitude_ras, canonical_affine, dicom_volume, dicom_affine),
    }
    del dicom_volume
    native_dir = output / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    complex_path = native_dir / "direct_fft_complex.npy"
    np.save(complex_path, reference, allow_pickle=False)
    magnitude_path = native_dir / "direct_fft_magnitude_ras.nii.gz"
    phase_path = native_dir / "direct_fft_phase_ras.nii.gz"
    nib.save(nib.Nifti1Image(magnitude_ras, canonical_affine), magnitude_path)
    nib.save(nib.Nifti1Image(phase_ras, canonical_affine), phase_path)
    record: dict[str, Any] = {
        "complex": file_identity(complex_path),
        "magnitude_nifti": file_identity(magnitude_path),
        "phase_nifti": file_identity(phase_path),
        "nifti_orientation": geometry,
        "dicom_orientation_check": dicom_check,
        "reference_source": "independent_noise_reference_kspace" if split is not None else "test source",
    }
    if split is not None:
        shared = _sense_direct_reference(np.load(volume["path"], allow_pickle=False), maps_base, workers=workers)
        shared_path = native_dir / "shared_noise_direct_fft_complex.npy"
        np.save(shared_path, shared, allow_pickle=False)
        record["shared_noise_reference"] = {
            "complex": file_identity(shared_path),
            "source": "test source; its noise is shared with every reconstruction input",
        }
    manifest = {
        "format_version": 1,
        "status": "complete",
        "operation": "references",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "combination": "complex SENSE combination with the shared test-source CSM",
        "native": record,
        "case_ids": validated["case_ids"],
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def prepare_synthstrip_brain_mask_candidate(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Create a SynthStrip brain-mask candidate awaiting explicit user approval.

    FreeSurfer ``mri_synthstrip`` runs on the DICOM-verified canonical-RAS
    reference magnitude. The mask is used only for metrics.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata with SynthStrip settings.
        root: Confirmed experiment run root.

    Returns:
        Candidate manifest with status ``candidate_awaiting_user_approval``, or
        the existing manifest when the stage already ran.

    Raises:
        RuntimeError: If ``mri_synthstrip`` writes no mask.
        ValueError: If the reference appears point-inverted relative to the
            DICOM, or the mask is empty, full, or off the reference grid.
    """

    import shlex

    import nibabel as nib
    from prepare_reference_brain_mask import make_mask_qc

    settings = validated["brain_mask_settings"]
    references = _require_complete(root, "references")
    input_path = Path(references["native"]["magnitude_nifti"]["path"])
    output = root / "preparation" / "brain_mask"
    reusable = _reuse_completed_operation(
        output / "manifest.json", validated, allowed_statuses=("candidate_awaiting_user_approval", "complete")
    )
    if reusable is not None:
        return reusable
    candidate_id = "synthstrip"
    candidate_dir = output / "candidates" / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    reference_image = nib.load(str(input_path))
    reference_values = np.asarray(reference_image.dataobj, dtype=np.float32)
    dicom_path, dicom_volume, dicom_affine = _dicom_reference(root)
    orientation_check = {
        "dicom": file_identity(dicom_path),
        **_choose_synthstrip_orientation(reference_values, reference_image.affine, dicom_volume, dicom_affine),
    }
    del dicom_volume
    if orientation_check["reverse_all_axes"]:
        raise ValueError("The DICOM-verified MPRAGE reference appears point-inverted at the SynthStrip stage.")
    mask_path = candidate_dir / "brain_mask_synthstrip_ras.nii.gz"
    command = [
        "mri_synthstrip",
        "-i",
        str(input_path),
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
    if (
        mask.shape != reference_image.shape
        or not np.allclose(mask_image.affine, reference_image.affine, atol=1e-4)
        or not np.any(mask)
        or np.all(mask)
    ):
        raise ValueError("SynthStrip mask is empty, full, or off the reference grid.")
    binary_path = candidate_dir / "brain_mask_binary_ras.nii.gz"
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), reference_image.affine), binary_path)
    qc_path = output / "qc" / f"brain_mask_candidate_{candidate_id}_overlay.png"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc = make_mask_qc(reference_values, mask, qc_path)
    voxel_volume_ml = float(np.prod(reference_image.header.get_zooms()[:3]) / 1000.0)
    manifest = {
        "format_version": 1,
        "status": "candidate_awaiting_user_approval",
        "operation": "brain_mask",
        "created_utc": utc_now(),
        "config_sha256": validated["config_sha256"],
        "candidate_ids": [candidate_id],
        "candidates": {
            candidate_id: {
                "candidate_id": candidate_id,
                "method": "FreeSurfer mri_synthstrip on the native R1 reference magnitude",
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
        },
        "candidate_method": {
            "name": "synthstrip_on_r1_reference",
            "freesurfer_home": settings["freesurfer_home"],
            "command": run,
            "usage": "metrics only; never a reconstruction input",
            "input_orientation_check": orientation_check,
        },
        "input": file_identity(input_path),
        "orientation": references["native"]["nifti_orientation"],
        "qc_implementation": file_identity(SCRIPT_ROOT / "prepare_reference_brain_mask.py"),
        "approved": False,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def approve_brain_mask(
    validated: Mapping[str, Any], root: Path, *, reviewer: str, decision: str, candidate_id: str
) -> dict[str, Any]:
    """Record the user's visual decision and freeze the approved mask.

    Args:
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        reviewer: Nonempty reviewer identity recorded in provenance.
        decision: Explicit decision; only ``approve`` freezes the mask.
        candidate_id: Reviewed candidate identifier.

    Returns:
        Completed approved-mask manifest.

    Raises:
        ValueError: If the decision, candidate, payload hash, or geometry differ
            from the review contract.
    """

    import nibabel as nib

    manifest_path = root / "preparation" / "brain_mask" / "manifest.json"
    manifest = load_json(manifest_path, "brain mask candidate manifest")
    if manifest.get("config_sha256") != validated["config_sha256"]:
        raise ValueError("The brain-mask candidate was created with another configuration.")
    if manifest.get("status") != "candidate_awaiting_user_approval":
        raise ValueError("Brain mask is not awaiting a user decision.")
    if decision != "approve" or not reviewer.strip():
        raise ValueError("Only an explicit approve decision with reviewer identity can freeze the mask.")
    if candidate_id not in manifest.get("candidates", {}):
        raise ValueError(f"Select one reviewed brain-mask candidate from {manifest.get('candidate_ids', [])}.")
    selected = manifest["candidates"][candidate_id]
    source = Path(selected["candidate_mask"]["path"])
    if sha256_file(source) != selected["candidate_mask"]["sha256"]:
        raise ValueError("Brain mask candidate changed after QC generation.")
    orientation = manifest["orientation"]
    source_image = nib.load(str(source))
    source_values = (np.asarray(source_image.dataobj) > 0.5).astype(np.uint8)
    if tuple(nib.aff2axcodes(source_image.affine)) != ("R", "A", "S"):
        raise ValueError("Approved brain-mask candidate must be stored in canonical RAS orientation.")
    if list(source_values.shape) != orientation["canonical_ras_shape"]:
        raise ValueError("Brain-mask candidate shape differs from the recorded canonical-RAS geometry.")
    logical_values = _apply_orientation(source_values, orientation["canonical_ras_to_logical_transform"]).astype(
        np.uint8, copy=False
    )
    if logical_values.shape != NATIVE_MATRIX or int(logical_values.sum()) != int(source_values.sum()):
        raise ValueError("Lossless brain-mask conversion back to MPRAGE logical space failed.")
    approved_dir = manifest_path.parent / "approved"
    approved_dir.mkdir(parents=True, exist_ok=True)
    approved_ras = approved_dir / "brain_mask_native_ras.nii.gz"
    approved_logical = approved_dir / "brain_mask_native_logical.nii.gz"
    shutil.copy2(source, approved_ras)
    nib.save(nib.Nifti1Image(logical_values, np.asarray(orientation["logical_affine"], dtype=float)), approved_logical)
    manifest.update(
        {
            "status": "complete",
            "approved": True,
            "approval": {
                "decision": decision,
                "reviewer": reviewer,
                "candidate_id": candidate_id,
                "candidate_method": selected["method"],
                "reviewed_qc_figure": selected["qc_figure"],
                "recorded_utc": utc_now(),
            },
            "approved_mask": {
                **file_identity(approved_logical),
                "array_space": "MPRAGE logical RO/LIN/PAR",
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


def prepare_cases(config: Mapping[str, Any], validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Synthesize pure-mask Wave k-space from the test source and bind case inputs.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed manifest indexing every prepared case manifest.

    Raises:
        ValueError: If a required stage is incomplete or the mask is not approved.
    """

    source = _require_complete(root, "source")
    operator = _require_complete(root, "theoretical_operator")
    _require_complete(root, "operator_validation")
    csm = _require_complete(root, "csm")
    references = _require_complete(root, "references")
    brain = _require_complete(root, "brain_mask")
    if brain.get("approved") is not True:
        raise ValueError("Case preparation requires an explicitly approved brain mask.")
    run_manifest_path = root / "run_manifest.json"
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    output = root / "preparation" / "cases"
    reusable = _reuse_completed_operation(output / "manifest.json", validated)
    if reusable is not None:
        return reusable
    provenance = {
        "run_manifest": file_identity(run_manifest_path),
        "metadata_manifest": file_identity(root / "metadata" / "manifest.json"),
        **{
            f"{operation}_manifest": file_identity(stage_manifest_path(root, operation))
            for operation in ("source", "theoretical_operator", "operator_validation", "csm", "references", "brain_mask")
        },
        "bart": _bart_identity(bart),
        "implementation": {"workflow": file_identity(Path(__file__).resolve())},
    }
    workers = int(config["runtime"]["fft_workers"])
    # The coil-last NPY is loaded once (3.2 GB); per-coil reads from a memmap
    # would stride through the whole file for every coil.
    no_wave = np.load(source["volume"]["path"], allow_pickle=False)
    psf = np.asarray(open_cfl(operator["native"]["base"]), dtype=np.complex64).squeeze()
    noise_protocol = {
        key: source["noise_protocol"][key]
        for key in ("protocol", "noise_profile", "test_noise_profile_factor", "reference_noise_profile_factor")
    }
    case_records = {}
    for case_id in validated["case_ids"]:
        mask, mask_metadata = case_mask(case_id)
        case_dir = output / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        mask_path = case_dir / "sampling_mask.npy"
        np.save(mask_path, mask, allow_pickle=False)
        wave_base = case_dir / "wave_kspace"
        target = create_cfl(wave_base, (EXTENDED_READOUT, *NATIVE_MATRIX[1:], VIRTUAL_COILS, 1))
        norm_squared = 0.0
        for coil in range(VIRTUAL_COILS):
            full = synthesize_wave_from_no_wave_crop(
                np.asarray(no_wave[..., coil], dtype=np.complex64),
                psf,
                readout_oversampled=EXTENDED_READOUT,
                target_mask=None,
                fft_workers=workers,
            )
            masked, checks = apply_sampling_mask(full, mask)
            if not all(checks.values()):
                raise ValueError(f"{case_id} sampling checks failed on coil {coil + 1}.")
            target[..., coil, 0] = masked
            norm_squared += float(np.vdot(masked, masked).real)
        target.flush()
        del target
        wave_record = {**cfl_record(wave_base), "l2_norm": math.sqrt(norm_squared)}
        manifest = {
            "format_version": 1,
            "status": "complete",
            "case_id": case_id,
            "echo_id": VOLUME_ID,
            "geometry": case_geometry(case_id),
            "sampling_mask": {**mask_metadata, "path": str(mask_path), "file_sha256": sha256_file(mask_path)},
            "bart_inputs": {"maps": csm["native"], "psf": operator["native"], "wave_kspace": wave_record},
            "direct_fft_reference": {
                key: references["native"][key]
                for key in ("complex", "magnitude_nifti", "phase_nifti", "nifti_orientation", "dicom_orientation_check")
            },
            "brain_mask": brain["approved_mask"],
            "noise_protocol": noise_protocol,
            "provenance": provenance,
            "calibration_samples_merged_into_wave_kspace": False,
            "measured_wave_samples_used": False,
        }
        if "shared_noise_reference" in references["native"]:
            manifest["shared_noise_reference"] = references["native"]["shared_noise_reference"]
        case_manifest = case_dir / "manifest.json"
        write_json_atomic(case_manifest, manifest)
        case_records[case_id] = file_identity(case_manifest)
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


def validated_case_manifests(root: Path, *, verify_payloads: bool = True) -> dict[str, dict[str, Any]]:
    """Load every manifest-indexed, hash-bound prepared case.

    Args:
        root: Confirmed experiment run root.
        verify_payloads: Re-hash the BART inputs when true.

    Returns:
        Mapping from case identifier to its manifest path and parsed manifest.

    Raises:
        ValueError: If a manifest, mask, or BART input changed.
    """

    preparation = _require_complete(root, "cases")
    result = {}
    for case_id, record in preparation["cases"].items():
        if case_id not in MPRAGE_CASES:
            raise ValueError(f"Unsupported prepared case: {case_id}")
        path = Path(record["path"])
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Prepared case manifest changed: {path}")
        manifest = load_json(path, f"{case_id} manifest")
        if manifest.get("status") != "complete" or manifest.get("geometry") != case_geometry(case_id):
            raise ValueError(f"Prepared case is incomplete or its geometry changed: {case_id}")
        mask = np.load(manifest["sampling_mask"]["path"], allow_pickle=False)
        validate_pure_cartesian_image_lattice(mask, manifest["sampling_mask"])
        if verify_payloads:
            for input_record in manifest["bart_inputs"].values():
                base = Path(input_record["base"])
                if sha256_file(base.with_suffix(".cfl")) != input_record["payload_sha256"]:
                    raise ValueError(f"Prepared BART input changed: {base}")
        result[case_id] = {"path": path, "manifest": manifest}
    return result


def run_sweep(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path, *, resume: bool, validate_only: bool
) -> dict[str, Any]:
    """Validate or execute the coarse GPU BART Wave sweep.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        resume: Reuse only exact signature- and hash-matched completed jobs.
        validate_only: Validate inputs and job count without launching BART.

    Returns:
        Validation summary or completed sweep manifest.

    Raises:
        ValueError: If a stale completed-looking output would be overwritten or
            a BART output has the wrong shape or non-finite values.
    """

    cases = validated_case_manifests(root)
    bart = shutil.which(str(config["runtime"]["bart"]))
    if bart is None:
        raise FileNotFoundError(f"BART executable not found: {config['runtime']['bart']}")
    identity = _bart_identity(bart)
    settings = [dict(value) for value in validated["candidate_settings"]]
    expected_jobs = len(settings) * len(cases)
    if validate_only:
        return {"status": "validated_only", "sweep": "coarse", "job_count": expected_jobs}
    output_root = root / "reconstructions" / "coarse"
    records = []
    for case_id, case_record in cases.items():
        case = case_record["manifest"]
        for setting in settings:
            name = candidate_name(setting)
            output = output_root / case_id / name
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
                final_cfl = final_base.with_suffix(".cfl")
                final_hash = sha256_file(final_cfl) if final_cfl.is_file() else None
                if resume and completed_manifest_reusable(old, signature, final_hash):
                    records.append(file_identity(manifest_path))
                    continue
                if final_cfl.exists() or final_base.with_suffix(".hdr").exists():
                    raise ValueError(f"Refusing to overwrite stale completed-looking output: {final_base}")
            pending = {
                "format_version": 1,
                "status": "running",
                "sweep": "coarse",
                "case_id": case_id,
                "echo_id": VOLUME_ID,
                "setting": setting,
                "signature_sha256": signature,
                "signature": signature_payload,
                "started_utc": utc_now(),
            }
            write_json_atomic(manifest_path, pending)
            run = _run_logged(command, output / "bart.log")
            partial_base.with_suffix(".hdr").replace(final_base.with_suffix(".hdr"))
            partial_base.with_suffix(".cfl").replace(final_base.with_suffix(".cfl"))
            observed = read_shape(final_base)
            if observed[:3] != NATIVE_MATRIX or any(value != 1 for value in observed[3:]):
                raise ValueError(f"BART output shape {observed} differs from {NATIVE_MATRIX}.")
            if not np.isfinite(open_cfl(final_base)).all():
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
                    "output": cfl_record(final_base),
                }
            )
            write_json_atomic(manifest_path, pending)
            records.append(file_identity(manifest_path))
    sweep_manifest = {
        "format_version": 1,
        "status": "complete",
        "sweep": "coarse",
        "created_utc": utc_now(),
        "backend": "gpu",
        "bart": identity,
        "job_count": expected_jobs,
        "candidate_manifests": records,
    }
    write_json_atomic(output_root / "sweep_manifest.json", sweep_manifest)
    return sweep_manifest


def load_sweep(root: Path) -> tuple[Path, dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    """Load and hash-validate every candidate of the completed coarse sweep.

    Args:
        root: Confirmed experiment run root.

    Returns:
        Sweep manifest path, parsed manifest, and candidates keyed by
        ``(case_id, candidate_name)``.

    Raises:
        ValueError: If the sweep is incomplete or a candidate changed.
    """

    path = root / "reconstructions" / "coarse" / "sweep_manifest.json"
    manifest = load_json(path, "coarse sweep manifest")
    if manifest.get("status") != "complete":
        raise ValueError("The coarse sweep is not complete.")
    candidates = {}
    for record in manifest["candidate_manifests"]:
        candidate_path = Path(record["path"])
        if sha256_file(candidate_path) != record["sha256"]:
            raise ValueError(f"Candidate manifest changed: {candidate_path}")
        document = load_json(candidate_path, "candidate manifest")
        output = Path(document["output"]["base"])
        if sha256_file(output.with_suffix(".cfl")) != document["output"]["payload_sha256"]:
            raise ValueError(f"Candidate payload changed: {output}")
        key = (document["case_id"], candidate_name(document["setting"]))
        if key in candidates:
            raise ValueError(f"Sweep repeats candidate {key}.")
        candidates[key] = document
    return path, manifest, candidates


def export_sweep_nifti(validated: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Export every restored coarse candidate as canonical-RAS magnitude and phase NIfTI.

    Args:
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.

    Returns:
        Completed export manifest.

    Raises:
        ValueError: If a case reference lacks its passing DICOM orientation check.
    """

    import nibabel as nib

    sweep_path, _, candidates = load_sweep(root)
    sweep_identity = file_identity(sweep_path)
    cases = validated_case_manifests(root, verify_payloads=False)
    for case_id, entry in cases.items():
        if entry["manifest"]["direct_fft_reference"].get("dicom_orientation_check", {}).get("passed") is not True:
            raise ValueError(f"The {case_id} reference has no passing scanner-DICOM orientation check.")
    export_path = root / "reconstructions" / "coarse" / "nifti_export_manifest.json"
    if export_path.is_file():
        previous = load_json(export_path, "NIfTI export manifest")
        if (
            previous.get("status") == "complete"
            and previous.get("config_sha256") == validated["config_sha256"]
            and previous.get("export_version") == MPRAGE_NIFTI_EXPORT_VERSION
            and previous.get("sweep_manifest", {}).get("sha256") == sweep_identity["sha256"]
        ):
            _verify_embedded_hashes(previous)
            return previous
    records = []
    for key in sorted(candidates):
        case_id, name = key
        document = candidates[key]
        orientation = cases[case_id]["manifest"]["direct_fft_reference"]["nifti_orientation"]
        output_base = Path(document["output"]["base"])
        candidate_manifest_path = output_base.parent / "manifest.json"
        restoration = restoration_record(document)
        signature_payload = {
            "export_version": MPRAGE_NIFTI_EXPORT_VERSION,
            "candidate_manifest_sha256": sha256_file(candidate_manifest_path),
            "candidate_payload_sha256": document["output"]["payload_sha256"],
            "restoration": restoration,
            "orientation": orientation,
            "magnitude_display_normalization": {"method": "positive-finite-percentile", "percentile": 99.0},
        }
        signature = json_sha256(signature_payload)
        job_manifest_path = output_base.parent / "nifti_export_manifest.json"
        if job_manifest_path.is_file():
            previous_job = load_json(job_manifest_path, "candidate NIfTI export manifest")
            if previous_job.get("status") == "complete" and previous_job.get("signature_sha256") == signature:
                _verify_embedded_hashes(previous_job)
                records.append(file_identity(job_manifest_path))
                continue
        canonical = _apply_orientation(complex_candidate(document), orientation["logical_to_canonical_ras_transform"])
        magnitude, normalization = _normalize_magnitude_for_display(np.abs(canonical).astype(np.float32), percentile=99.0)
        phase = np.angle(canonical).astype(np.float32)
        affine = np.asarray(orientation["canonical_ras_affine"], dtype=float)
        magnitude_path = output_base.parent / "image_wave_magnitude_ras.nii.gz"
        phase_path = output_base.parent / "image_wave_phase_ras.nii.gz"
        magnitude_image = nib.Nifti1Image(magnitude, affine)
        magnitude_image.header["cal_min"] = 0.0
        magnitude_image.header["cal_max"] = float(np.percentile(magnitude, 99.5))
        phase_image = nib.Nifti1Image(phase, affine)
        phase_image.header["cal_min"] = -math.pi
        phase_image.header["cal_max"] = math.pi
        for image in (magnitude_image, phase_image):
            image.set_qform(affine, code=1)
            image.set_sform(affine, code=1)
        _save_nifti_atomic(magnitude_image, magnitude_path)
        _save_nifti_atomic(phase_image, phase_path)
        job_manifest = {
            "format_version": 1,
            "status": "complete",
            "created_utc": utc_now(),
            "case_id": case_id,
            "echo_id": VOLUME_ID,
            "candidate_name": name,
            "setting": document["setting"],
            "signature_sha256": signature,
            "signature": signature_payload,
            "bart_wave_restoration": restoration,
            "source_candidate_manifest": file_identity(candidate_manifest_path),
            "magnitude_nifti": {**file_identity(magnitude_path), "orientation": "RAS", "normalization": normalization},
            "phase_nifti": {**file_identity(phase_path), "orientation": "RAS", "units": "radians"},
        }
        write_json_atomic(job_manifest_path, job_manifest)
        records.append(file_identity(job_manifest_path))
    manifest = {
        "format_version": 1,
        "status": "complete",
        "created_utc": utc_now(),
        "sweep": "coarse",
        "config_sha256": validated["config_sha256"],
        "export_version": MPRAGE_NIFTI_EXPORT_VERSION,
        "bart_output_convention_version": MPRAGE_BART_OUTPUT_CONVENTION_VERSION,
        "sweep_manifest": sweep_identity,
        "candidate_count": len(records),
        "stored_orientation": "canonical RAS",
        "magnitude_display_normalization": "positive-voxel p99 mapped to 1, matching the MPRAGE export convention",
        "quantitative_metrics_source": "restored complex BART CFL, not display-normalized NIfTI",
        "candidate_export_manifests": records,
    }
    write_json_atomic(export_path, manifest)
    return manifest


def data_consistency(candidate: np.ndarray, case: Mapping[str, Any], *, workers: int) -> dict[str, Any]:
    """Evaluate the Wave forward residual on the acquired samples of one case.

    Args:
        candidate: Restored complex reconstruction in logical order.
        case: Prepared case manifest.
        workers: Maximum SciPy FFT worker count.

    Returns:
        Normalized acquired-sample residual and outside-mask input checks.
    """

    mask = np.load(case["sampling_mask"]["path"], allow_pickle=False)
    maps = open_cfl(case["bart_inputs"]["maps"]["base"])
    psf = np.asarray(open_cfl(case["bart_inputs"]["psf"]["base"]), dtype=np.complex64).squeeze()
    measured = open_cfl(case["bart_inputs"]["wave_kspace"]["base"])
    error_squared = 0.0
    measured_squared = 0.0
    outside_nonzero = 0
    for coil in range(int(maps.shape[3])):
        sensitivity = np.asarray(maps[:, :, :, coil, 0, ...]).squeeze()
        no_wave = centered_fftn(np.asarray(candidate * sensitivity, dtype=np.complex64), axes=(0, 1, 2), workers=workers)
        predicted = synthesize_wave_from_no_wave_crop(
            no_wave, psf, readout_oversampled=psf.shape[0], target_mask=None, fft_workers=workers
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


def restoration_check(reference: np.ndarray, candidate: np.ndarray, brain: np.ndarray) -> dict[str, float]:
    """Verify the fixed BART restoration on the unregularized FISTA control.

    A wrong global phase convention shows up as a least-squares complex scale
    far from one (for example ``+/-i``); the check fails loudly instead.

    Args:
        reference: Complex reference image.
        candidate: Restored FISTA lambda-0 reconstruction.
        brain: Approved brain mask.

    Returns:
        Least-squares complex scale magnitude and phase.

    Raises:
        ValueError: If the phase or magnitude lies outside the accepted range.
    """

    ref = np.asarray(reference, dtype=np.complex128)[brain]
    cand = np.asarray(candidate, dtype=np.complex128)[brain]
    scale = complex(np.vdot(cand, ref) / np.vdot(cand, cand))
    record = {"least_squares_scale_magnitude": abs(scale), "least_squares_scale_phase_rad": math.atan2(scale.imag, scale.real)}
    low, high = RESTORATION_CHECK_SCALE_RANGE
    if abs(record["least_squares_scale_phase_rad"]) > RESTORATION_CHECK_MAXIMUM_PHASE_RAD or not low < abs(scale) < high:
        raise ValueError(f"BART restoration check failed on the FISTA control: {record}.")
    return record


def evaluate_sweep(
    config: Mapping[str, Any], validated: Mapping[str, Any], root: Path, *, reference_kind: str = "primary"
) -> dict[str, Any]:
    """Evaluate the coarse sweep without candidate ranking.

    Writes ``evaluation/<name>/metrics.json``, ``metrics.csv`` (GRE-compatible
    columns with ``echo_id`` ``echo-01``), and ``evaluation_manifest.json``.

    Args:
        config: Validated private workflow configuration.
        validated: Resolved configuration metadata.
        root: Confirmed experiment run root.
        reference_kind: ``primary`` (independent reference) or ``shared-noise``.

    Returns:
        Completed evaluation manifest with no automatic selection.
    """

    import nibabel as nib

    del validated
    sweep_path, _, candidates = load_sweep(root)
    cases = validated_case_manifests(root, verify_payloads=False)
    output = root / "evaluation" / _evaluation_name("coarse", reference_kind)
    output.mkdir(parents=True, exist_ok=True)
    workers = int(config["runtime"]["fft_workers"])
    records = []
    for case_id in sorted(cases):
        case = cases[case_id]["manifest"]
        reference = np.load(_case_reference_path(case, reference_kind), allow_pickle=False)
        brain = np.asarray(nib.load(case["brain_mask"]["path"]).dataobj) > 0.5
        noise_energy = _expected_reference_noise_energy(case, brain, reference_kind)
        signal_threshold = 0.05 * float(np.percentile(np.abs(reference[brain]), 99))
        phase_support = brain & (np.abs(reference) >= signal_threshold)
        names = sorted(name for key_case, name in candidates if key_case == case_id)
        for name in names:
            document = candidates[(case_id, name)]
            candidate = complex_candidate(document)
            if candidate.shape != reference.shape or candidate.shape != brain.shape:
                raise ValueError(f"Evaluation geometry mismatch for {case_id}/{name}.")
            metrics = {
                **_magnitude_metrics(reference, candidate, brain),
                **_complex_fidelity_metrics(reference, candidate, brain, noise_energy),
                **circular_phase_metrics(reference, candidate, phase_support),
                **data_consistency(candidate, case, workers=workers),
            }
            record = {
                "case_id": case_id,
                "echo_id": VOLUME_ID,
                "candidate_name": name,
                "setting": document["setting"],
                "candidate_manifest": {"path": str(Path(document["output"]["base"]).parent / "manifest.json")},
                "scaling": restoration_record(document),
                "metrics": metrics,
            }
            if document["setting"]["method"] == "fista_lambda0":
                record["restoration_check"] = restoration_check(reference, candidate, brain)
            records.append(record)
            print(f"evaluated {case_id}/{name}", flush=True)
    metrics_path = output / "metrics.json"
    write_json_atomic(metrics_path, {"per_volume": records})
    csv_path = output / "metrics.csv"
    metric_names = sorted({key for record in records for key in record["metrics"]})
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "echo_id", "method", "lambda", "block_size", *metric_names])
        writer.writeheader()
        for record in records:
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
        "sweep": "coarse",
        "reference_kind": reference_kind,
        "created_utc": utc_now(),
        "sweep_manifest": file_identity(sweep_path),
        "metrics": file_identity(metrics_path),
        "metrics_csv": file_identity(csv_path),
        "candidate_count": len(records),
        "bart_output_convention_version": MPRAGE_BART_OUTPUT_CONVENTION_VERSION,
        "automatic_selection_performed": False,
        "composite_score_computed": False,
    }
    write_json_atomic(output / "evaluation_manifest.json", manifest)
    return manifest


def plot_sweep(root: Path, *, reference_kind: str = "primary") -> dict[str, Any]:
    """Plot metric curves and fixed-window orthogonal views without winner markers.

    Args:
        root: Confirmed experiment run root.
        reference_kind: ``primary`` or ``shared-noise``.

    Returns:
        Completed figure manifest bound to its evaluation.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = _evaluation_name("coarse", reference_kind)
    evaluation_path = root / "evaluation" / name / "evaluation_manifest.json"
    evaluation = load_json(evaluation_path, "evaluation manifest")
    if evaluation.get("status") != "complete" or evaluation.get("automatic_selection_performed") is not False:
        raise ValueError("Plotting requires a completed non-ranking evaluation.")
    records = load_json(Path(evaluation["metrics"]["path"]), "evaluation metrics")["per_volume"]
    _, _, candidates = load_sweep(root)
    cases = validated_case_manifests(root, verify_payloads=False)
    output = root / "figures" / name
    curves_dir = output / "metric_curves"
    images_dir = output / "fixed_window"
    curves_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    curve_metrics = [
        "complex_nrmse_brain",
        "nrmse_brain",
        "ssim_brain",
        "normalized_acquired_data_residual",
        "median_absolute_error_rad",
        "background_energy_fraction",
    ]
    if records and "complex_nrmse_brain_reference_noise_removed" in records[0]["metrics"]:
        curve_metrics.insert(1, "complex_nrmse_brain_reference_noise_removed")
    figures = []
    for case_id in sorted(cases):
        case = cases[case_id]["manifest"]
        positive = sorted(
            (record for record in records if record["case_id"] == case_id and float(record["setting"]["lambda"]) > 0),
            key=lambda record: float(record["setting"]["lambda"]),
        )
        control = next(record for record in records if record["case_id"] == case_id and record["candidate_name"] == "fista_lambda-0")
        figure, axes = plt.subplots(len(curve_metrics), 1, figsize=(7, 2.8 * len(curve_metrics)))
        lambdas = [float(record["setting"]["lambda"]) for record in positive]
        for axis, metric in zip(axes, curve_metrics, strict=True):
            axis.plot(lambdas, [record["metrics"][metric] for record in positive], marker="o", label="wavelet")
            axis.axhline(control["metrics"][metric], color="0.5", linestyle="--", label="FISTA lambda 0")
            axis.set_xscale("log")
            axis.set_xlabel("lambda")
            axis.set_ylabel(metric)
            axis.grid(True, alpha=0.25)
        axes[0].legend()
        figure.suptitle(f"MPRAGE {case_id}, {reference_kind} reference: curves (no automatic selection)")
        figure.tight_layout()
        curve_path = curves_dir / f"{case_id}_curves.png"
        figure.savefig(curve_path, dpi=160)
        plt.close(figure)
        figures.append(file_identity(curve_path))

        reference = np.load(_case_reference_path(case, reference_kind), allow_pickle=False)
        window = float(np.percentile(np.abs(reference), 99.5))
        orientation = case["direct_fft_reference"]["nifti_orientation"]
        volumes = [("direct FFT", reference), ("FISTA lambda 0", complex_candidate(candidates[(case_id, "fista_lambda-0")]))]
        volumes += [
            (f"lambda {float(record['setting']['lambda']):g}", complex_candidate(candidates[(case_id, record["candidate_name"])]))
            for record in positive
        ]
        figure, axes = plt.subplots(3, len(volumes), figsize=(2.6 * len(volumes), 8), squeeze=False)
        shape = tuple(orientation["canonical_ras_shape"])
        for column, (label, volume) in enumerate(volumes):
            magnitude = np.abs(_apply_orientation(volume, orientation["logical_to_canonical_ras_transform"]))
            planes = (
                magnitude[shape[0] // 2, :, :].T,
                magnitude[:, shape[1] // 2, :].T,
                magnitude[:, :, shape[2] // 2].T,
            )
            for row, plane in enumerate(planes):
                axes[row, column].imshow(plane, cmap="gray", origin="lower", vmin=0, vmax=window)
                axes[row, column].axis("off")
            axes[0, column].set_title(label, fontsize=8)
        figure.suptitle(f"MPRAGE {case_id}: sagittal / coronal / axial, fixed window [0, {window:.4g}]")
        figure.tight_layout()
        image_path = images_dir / f"{case_id}_wavelet.png"
        figure.savefig(image_path, dpi=130)
        plt.close(figure)
        figures.append(file_identity(image_path))
    manifest = {
        "format_version": 1,
        "status": "complete",
        "sweep": "coarse",
        "created_utc": utc_now(),
        "evaluation_manifest": file_identity(evaluation_path),
        "figures": figures,
        "fixed_candidate_independent_windows": True,
        "automatic_winner_markers": False,
    }
    write_json_atomic(output / "figure_manifest.json", manifest)
    return manifest


OPERATIONS = (
    "validate-config",
    "inspect-metadata",
    "prepare-source",
    "prepare-operator",
    "validate-operator",
    "prepare-csm",
    "prepare-references",
    "prepare-brain-mask",
    "approve-brain-mask",
    "prepare-cases",
    "reconstruct",
    "export-nifti",
    "evaluate",
    "plot",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-oriented command-line interface.

    Returns:
        Argument parser for every validation, preparation, and review operation.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("operation", choices=OPERATIONS)
    parser.add_argument("--confirm-run-root", type=Path)
    parser.add_argument("--sweep", choices=("coarse",), default="coarse")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--reviewer")
    parser.add_argument("--decision", choices=("approve", "reject"))
    parser.add_argument("--brain-mask-candidate")
    parser.add_argument("--reference", choices=REFERENCE_KINDS, default="primary")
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
    if args.operation == "validate-config":
        print(json.dumps(validated, indent=2, sort_keys=True))
        return 0
    root = require_confirmed_root(validated, args.confirm_run_root)
    stages = {
        "inspect-metadata": inspect_metadata,
        "prepare-source": prepare_source,
        "prepare-operator": prepare_operator,
        "validate-operator": validate_operator_roundtrip,
        "prepare-csm": prepare_csm,
        "prepare-references": prepare_references,
        "prepare-brain-mask": prepare_synthstrip_brain_mask_candidate,
        "prepare-cases": prepare_cases,
    }
    if args.operation in stages:
        result = stages[args.operation](config, validated, root)
    elif args.operation == "approve-brain-mask":
        result = approve_brain_mask(
            validated,
            root,
            reviewer=args.reviewer or "",
            decision=args.decision or "",
            candidate_id=args.brain_mask_candidate or "",
        )
    elif args.operation == "reconstruct":
        result = run_sweep(config, validated, root, resume=args.resume, validate_only=args.validate_only)
    elif args.operation == "export-nifti":
        result = export_sweep_nifti(validated, root)
    elif args.operation == "evaluate":
        result = evaluate_sweep(config, validated, root, reference_kind=args.reference)
    elif args.operation == "plot":
        result = plot_sweep(root, reference_kind=args.reference)
    else:
        raise AssertionError(f"Unhandled operation: {args.operation}")
    print(json.dumps({"operation": args.operation, "status": result.get("status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
