"""Scientific contracts for the two-echo synthetic-Wave GRE sweep."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TOOL_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TOOL_ROOT.parents[1]
RETRO_TOOL_ROOT = REPOSITORY_ROOT / "tools" / "wave_retro_lr_recon"

import sys

if str(RETRO_TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(RETRO_TOOL_ROOT))

from wave_retro_lr.bart_io import bart_base  # noqa: E402
from wave_retro_lr.core import center_crop_bounds  # noqa: E402
from wave_retro_lr.sampling import (  # noqa: E402
    PURE_CARTESIAN_IMAGE_LATTICE,
    pure_cartesian_image_lattice_mask,
    validate_pure_cartesian_image_lattice,
)

WORKFLOW_NAME = "synthetic_wave_gre_regularization_sweep"
CASE_IDS = ("native_r3x1", "native_r3x2", "lin_low_resolution_r3x2")
NATIVE_R3X3_CASE_ID = "native_r3x3"
ECHO_IDS = ("echo-01", "echo-02")
NATIVE_MATRIX = (250, 250, 72)
NATIVE_FOV_MM = (220.0, 220.0, 180.0)
NATIVE_VOXEL_MM = (0.88, 0.88, 2.5)
SOURCE_MATRIX = (256, 256, 72)
SOURCE_TO_NATIVE_BOUNDS = ((3, 253), (3, 253), (0, 72))
LOW_RESOLUTION_MATRIX = (250, 148, 72)
LOW_RESOLUTION_LIN_BOUNDS = (51, 199)
EXTENDED_READOUT = 1000
VIRTUAL_COILS = 12
ECHO_TIMES_S = (0.010, 0.020)
COARSE_LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
LLR_BLOCK_SIZES = (4, 8, 16)


def _is_sha256(value: Any) -> bool:
    """Return whether a value is a lowercase hexadecimal SHA-256 digest.

    Args:
        value: Candidate digest value.

    Returns:
        True only for exactly 64 lowercase hexadecimal characters.
    """

    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


@dataclass(frozen=True)
class GreCase:
    """Describe one target geometry and pure sampling lattice."""

    case_id: str
    matrix_ro_lin_par: tuple[int, int, int]
    fov_mm_ro_lin_par: tuple[float, float, float]
    voxel_mm_ro_lin_par: tuple[float, float, float]
    crop_bounds_from_native: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    acceleration_lin_par: tuple[int, int]
    residue_lin_par: tuple[int, int]

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-native representation of the case.

        Returns:
            Geometry, crop, acceleration, and residue values using JSON lists.
        """

        return {
            "case_id": self.case_id,
            "matrix_ro_lin_par": list(self.matrix_ro_lin_par),
            "fov_mm_ro_lin_par": list(self.fov_mm_ro_lin_par),
            "voxel_mm_ro_lin_par": list(self.voxel_mm_ro_lin_par),
            "crop_bounds_from_native": [list(bounds) for bounds in self.crop_bounds_from_native],
            "acceleration_lin_par": list(self.acceleration_lin_par),
            "residue_lin_par": list(self.residue_lin_par),
        }


def case_definitions(*, include_native_r3x3: bool = False) -> dict[str, GreCase]:
    """Return immutable GRE geometry and sampling definitions.

    Args:
        include_native_r3x3: Include the manifest-defined native R3x3 extension.

    Returns:
        Mapping from stable case identifiers to validated case definitions.
    """

    native_crop = ((0, 250), (0, 250), (0, 72))
    low_crop = ((0, 250), LOW_RESOLUTION_LIN_BOUNDS, (0, 72))
    cases = {
        "native_r3x1": GreCase(
            "native_r3x1",
            NATIVE_MATRIX,
            NATIVE_FOV_MM,
            NATIVE_VOXEL_MM,
            native_crop,
            (3, 1),
            (2, 0),
        ),
        "native_r3x2": GreCase(
            "native_r3x2",
            NATIVE_MATRIX,
            NATIVE_FOV_MM,
            NATIVE_VOXEL_MM,
            native_crop,
            (3, 2),
            (2, 0),
        ),
        "lin_low_resolution_r3x2": GreCase(
            "lin_low_resolution_r3x2",
            LOW_RESOLUTION_MATRIX,
            NATIVE_FOV_MM,
            (
                NATIVE_FOV_MM[0] / LOW_RESOLUTION_MATRIX[0],
                NATIVE_FOV_MM[1] / LOW_RESOLUTION_MATRIX[1],
                NATIVE_FOV_MM[2] / LOW_RESOLUTION_MATRIX[2],
            ),
            low_crop,
            (3, 2),
            (2, 0),
        ),
    }
    if include_native_r3x3:
        cases[NATIVE_R3X3_CASE_ID] = GreCase(
            NATIVE_R3X3_CASE_ID,
            NATIVE_MATRIX,
            NATIVE_FOV_MM,
            NATIVE_VOXEL_MM,
            native_crop,
            (3, 3),
            (2, 0),
        )
    return cases


def native_r3x3_case() -> GreCase:
    """Return the GRE-specific native R3x3 sampling contract.

    Returns:
        Native 250x250x72 R3x3 case with residue derived from the GRE center.
    """

    return case_definitions(include_native_r3x3=True)[NATIVE_R3X3_CASE_ID]


def validate_geometry_contract() -> dict[str, Any]:
    """Validate exact source, native, and low-resolution crop geometry.

    Returns:
        JSON-native source, native, and per-case geometry metadata.

    Raises:
        AssertionError: If a centered crop or voxel-size invariant changes.
    """

    if center_crop_bounds(256, 250) != (3, 253):
        raise AssertionError("The 256-to-250 centered crop contract changed.")
    if center_crop_bounds(250, 148) != LOW_RESOLUTION_LIN_BOUNDS:
        raise AssertionError("The 250-to-148 LIN crop contract changed.")
    cases = case_definitions()
    if tuple(NATIVE_FOV_MM[i] / NATIVE_MATRIX[i] for i in range(3)) != NATIVE_VOXEL_MM:
        raise AssertionError("Native GRE voxel dimensions are inconsistent.")
    return {
        "source_matrix_ro_lin_par": list(SOURCE_MATRIX),
        "source_to_native_crop_bounds": [list(bounds) for bounds in SOURCE_TO_NATIVE_BOUNDS],
        "native_matrix_ro_lin_par": list(NATIVE_MATRIX),
        "native_fov_mm_ro_lin_par": list(NATIVE_FOV_MM),
        "native_voxel_mm_ro_lin_par": list(NATIVE_VOXEL_MM),
        "cases": {key: value.to_json() for key, value in cases.items()},
    }


def build_case_mask(case: GreCase) -> tuple[np.ndarray, dict[str, Any]]:
    """Build and validate a case's pure Cartesian image-lattice mask.

    Args:
        case: Target geometry, acceleration, and lattice residue.

    Returns:
        Boolean LIN/PAR mask and canonical validation metadata.
    """

    mask, metadata = pure_cartesian_image_lattice_mask(
        case.matrix_ro_lin_par[1:],
        acceleration_lin_par=case.acceleration_lin_par,
        residue_lin_par=case.residue_lin_par,
    )
    validate_pure_cartesian_image_lattice(mask, metadata)
    return mask, metadata


def expected_mask_records() -> dict[str, dict[str, Any]]:
    """Return exact mask metadata for every GRE case.

    Returns:
        Mapping from case identifier to count, coordinates, and logical hash.
    """

    return {case_id: build_case_mask(case)[1] for case_id, case in case_definitions().items()}


def validate_echo_counters(
    lines: Sequence[int],
    partitions: Sequence[int],
    echoes: Sequence[int],
    *,
    matrix_lin_par: tuple[int, int],
    echo_times_s: Sequence[float],
) -> list[dict[str, Any]]:
    """Validate duplicate-free fully sampled counters and bind echo times.

    Args:
        lines: TWIX LIN counters for all image acquisitions.
        partitions: TWIX PAR counters aligned with ``lines``.
        echoes: TWIX Eco counters aligned with ``lines``.
        matrix_lin_par: Required fully sampled logical PE matrix.
        echo_times_s: Positive echo times ordered by Eco counter.

    Returns:
        One acquisition-count and TE record per validated echo.

    Raises:
        ValueError: If counters, coverage, duplicates, or echo times are invalid.
    """

    lin = np.asarray(lines, dtype=np.int64)
    par = np.asarray(partitions, dtype=np.int64)
    eco = np.asarray(echoes, dtype=np.int64)
    times = tuple(float(value) for value in echo_times_s)
    if lin.shape != par.shape or lin.shape != eco.shape or len(times) < 1:
        raise ValueError("LIN, PAR, Eco counters and echo-time metadata are incompatible.")
    records = []
    expected_coordinates = int(matrix_lin_par[0] * matrix_lin_par[1])
    for echo_index, te_s in enumerate(times):
        selected = eco == echo_index
        coordinates = np.stack((lin[selected], par[selected]), axis=1)
        unique = np.unique(coordinates, axis=0)
        if selected.sum() != expected_coordinates or unique.shape[0] != expected_coordinates:
            raise ValueError(f"Echo {echo_index + 1} is not a duplicate-free fully sampled grid.")
        if set(unique[:, 0]) != set(range(matrix_lin_par[0])) or set(unique[:, 1]) != set(
            range(matrix_lin_par[1])
        ):
            raise ValueError(f"Echo {echo_index + 1} does not span the full LIN/PAR grid.")
        if not math.isfinite(te_s) or te_s <= 0:
            raise ValueError(f"Echo {echo_index + 1} has invalid TE {te_s}.")
        records.append(
            {
                "echo": echo_index + 1,
                "eco_counter": echo_index,
                "te_s": te_s,
                "acquisitions": int(selected.sum()),
            }
        )
    if set(np.unique(eco)) != set(range(len(times))):
        raise ValueError("TWIX contains undeclared or missing Eco counters.")
    return records


def crop_source_to_native(values: np.ndarray) -> np.ndarray:
    """Center-crop source k-space from 256x256x72 to 250x250x72.

    Args:
        values: Array beginning with source RO/LIN/PAR dimensions.

    Returns:
        Logical k-space view cropped by ``[3:253, 3:253, 0:72]``.
    """

    array = np.asarray(values)
    if array.shape[:3] != SOURCE_MATRIX:
        raise ValueError(f"Expected source RO/LIN/PAR {SOURCE_MATRIX}, received {array.shape}.")
    result = array[3:253, 3:253, :]
    if result.shape[:3] != NATIVE_MATRIX:
        raise AssertionError("Source-to-native crop produced the wrong matrix.")
    return result


def crop_native_for_case(values: np.ndarray, case: GreCase) -> np.ndarray:
    """Apply the exact native-to-case logical k-space crop.

    Args:
        values: Array beginning with native RO/LIN/PAR dimensions.
        case: Target case containing half-open native crop bounds.

    Returns:
        Logical k-space view on the case-specific grid.
    """

    array = np.asarray(values)
    if array.shape[:3] != NATIVE_MATRIX:
        raise ValueError(f"Expected native RO/LIN/PAR {NATIVE_MATRIX}, received {array.shape}.")
    slices = tuple(slice(start, stop) for start, stop in case.crop_bounds_from_native)
    result = array[slices]
    if result.shape[:3] != case.matrix_ro_lin_par:
        raise AssertionError("Native-to-case crop produced the wrong matrix.")
    return result


def theoretical_psf(
    delta_ky_index: np.ndarray,
    delta_kz_index: np.ndarray,
    *,
    nlin: int,
    npar: int,
    yflip: int,
    zflip: int,
) -> np.ndarray:
    """Evaluate one sequence-derived GRE Wave PSF on a target PE grid.

    Args:
        delta_ky_index: Sequence-derived normalized ky offset at each readout sample.
        delta_kz_index: Sequence-derived normalized kz offset at each readout sample.
        nlin: Target logical LIN dimension.
        npar: Target logical PAR dimension.
        yflip: Validated ky trajectory sign.
        zflip: Validated kz trajectory sign.

    Returns:
        Unit-magnitude complex64 PSF in ``(RO_os, LIN, PAR)`` order.
    """

    delta_ky = np.asarray(delta_ky_index, dtype=np.float64).reshape(-1)
    delta_kz = np.asarray(delta_kz_index, dtype=np.float64).reshape(-1)
    if delta_ky.shape != delta_kz.shape or delta_ky.size != EXTENDED_READOUT:
        raise ValueError("GRE trajectory vectors must both contain 1000 samples.")
    if yflip not in {-1, 1} or zflip not in {-1, 1}:
        raise ValueError("Wave trajectory flips must be -1 or +1.")
    y_norm = (np.arange(nlin, dtype=np.float64) - nlin / 2.0) / nlin
    z_norm = (np.arange(npar, dtype=np.float64) - npar / 2.0) / npar
    phase = (
        -2.0 * np.pi * yflip * delta_ky[:, None, None] * y_norm[None, :, None]
        -2.0 * np.pi * zflip * delta_kz[:, None, None] * z_norm[None, None, :]
    )
    psf = np.exp(1j * phase).astype(np.complex64)
    if psf.shape != (EXTENDED_READOUT, nlin, npar) or not np.isfinite(psf).all():
        raise ValueError("The theoretical GRE PSF is invalid.")
    return psf


def coarse_candidate_settings() -> list[dict[str, Any]]:
    """Return the fixed 21-job coarse setting list for one case and echo.

    Returns:
        One FISTA control, five Wavelet, and fifteen explicit LLR settings.
    """

    settings: list[dict[str, Any]] = [
        {"method": "fista_lambda0", "lambda": 0.0, "block_size": None}
    ]
    settings.extend(
        {"method": "wavelet", "lambda": value, "block_size": None}
        for value in COARSE_LAMBDAS
    )
    settings.extend(
        {"method": "llr", "lambda": value, "block_size": block}
        for block in LLR_BLOCK_SIZES
        for value in COARSE_LAMBDAS
    )
    return settings


def wavelet_only_candidate_settings(
    lambdas: Sequence[float],
) -> list[dict[str, Any]]:
    """Return one FISTA-r0 control followed by positive Wavelet candidates.

    Args:
        lambdas: Strictly increasing positive Wavelet regularization values.

    Returns:
        Deterministic candidate settings with no LLR entries.

    Raises:
        ValueError: If values are non-finite, non-positive, duplicated, or unsorted.
    """
    values = tuple(float(value) for value in lambdas)
    if (
        not values
        or any(not math.isfinite(value) or value <= 0.0 for value in values)
        or tuple(sorted(set(values))) != values
    ):
        raise ValueError("Wavelet lambdas must be unique, finite, positive, and increasing.")
    return [
        {"method": "fista_lambda0", "lambda": 0.0, "block_size": None},
        *(
            {"method": "wavelet", "lambda": value, "block_size": None}
            for value in values
        ),
    ]


def lambda_label(value: float) -> str:
    """Format a finite nonnegative lambda for deterministic path names.

    Args:
        value: Candidate regularization strength.

    Returns:
        Stable compact scientific-notation label.
    """

    if not math.isfinite(value) or value < 0:
        raise ValueError("Lambda must be finite and nonnegative.")
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.8e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def candidate_name(setting: Mapping[str, Any]) -> str:
    """Return a stable candidate directory name from an explicit setting.

    Args:
        setting: Method, lambda, and explicit optional LLR block size.

    Returns:
        Filesystem-safe deterministic candidate name.
    """

    method = str(setting["method"])
    label = lambda_label(float(setting["lambda"]))
    block = setting.get("block_size")
    if method == "fista_lambda0" and float(setting["lambda"]) == 0 and block is None:
        return "fista_lambda-0"
    if method == "wavelet" and float(setting["lambda"]) > 0 and block is None:
        return f"wavelet_lambda-{label}"
    if method == "llr" and float(setting["lambda"]) > 0 and int(block) in LLR_BLOCK_SIZES:
        return f"llr_block-{int(block)}_lambda-{label}"
    raise ValueError(f"Invalid GRE sweep setting: {dict(setting)}")


def build_wave_command(
    bart: str | Path,
    setting: Mapping[str, Any],
    *,
    maps: str | Path,
    psf: str | Path,
    kspace: str | Path,
    output: str | Path,
) -> list[str]:
    """Build an exact GPU BART Wave command for one GRE candidate.

    Args:
        bart: BART executable path or command.
        setting: Explicit FISTA, Wavelet, or LLR configuration.
        maps: Case-matched CSM basename.
        psf: Echo- and grid-matched theoretical PSF basename.
        kspace: Pure-mask synthetic-Wave k-space basename.
        output: Destination image basename.

    Returns:
        Exact argument vector using GPU FISTA, 100 iterations, and 1e-6 tolerance.
    """

    method = str(setting["method"])
    value = float(setting["lambda"])
    block = setting.get("block_size")
    candidate_name(setting)
    if method == "fista_lambda0":
        options = ["-g", "-w", "-f", "-r", "0"]
    elif method == "wavelet":
        options = ["-g", "-w", "-f", "-r", f"{value:.12g}"]
    else:
        options = [
            "-g",
            "-l",
            "-v",
            "-b",
            str(int(block)),
            "-f",
            "-r",
            f"{value:.12g}",
        ]
    return [
        str(bart),
        "wave",
        *options,
        "-i",
        "100",
        "-t",
        "1e-6",
        str(bart_base(maps)),
        str(bart_base(psf)),
        str(bart_base(kspace)),
        str(bart_base(output)),
    ]


def refinement_points(lower: float, upper: float) -> tuple[float, float]:
    """Return two logarithmic trisection points inside a reviewed bracket.

    Args:
        lower: Positive lower lambda endpoint.
        upper: Positive upper lambda endpoint greater than ``lower``.

    Returns:
        Two ordered interior lambda values in logarithmic space.
    """

    if not 0 < lower < upper or not all(math.isfinite(v) for v in (lower, upper)):
        raise ValueError("A refinement bracket must contain two positive increasing values.")
    ratio = upper / lower
    return lower * ratio ** (1.0 / 3.0), lower * ratio ** (2.0 / 3.0)


def apply_sampling_mask(
    full_wave: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a pure PE mask and prove acquired equality and outside zeros.

    Args:
        full_wave: Full synthetic-Wave data in RO_os/LIN/PAR[/COIL] order.
        mask: Boolean pure image-lattice mask in LIN/PAR order.

    Returns:
        Masked complex64 data and exact equality, zero, and finite checks.
    """

    source = np.asarray(full_wave, dtype=np.complex64)
    logical_mask = np.asarray(mask)
    if source.ndim not in {3, 4} or logical_mask.dtype != np.bool_:
        raise ValueError("Wave data must be 3-D/4-D and the mask must be boolean.")
    if source.shape[1:3] != logical_mask.shape or not np.isfinite(source).all():
        raise ValueError("Wave data and pure sampling mask are incompatible.")
    output = np.zeros_like(source)
    output[:, logical_mask, ...] = source[:, logical_mask, ...]
    acquired_equal = np.array_equal(output[:, logical_mask, ...], source[:, logical_mask, ...])
    outside_zero = int(np.count_nonzero(output[:, ~logical_mask, ...])) == 0
    if not acquired_equal or not outside_zero:
        raise AssertionError("Pure-mask application failed its exact equality contract.")
    return output, {
        "acquired_samples_equal_full_wave_bitwise": acquired_equal,
        "unacquired_samples_are_exact_zero": outside_zero,
        "finite": bool(np.isfinite(output).all()),
    }


def bart_wave_restoration_factor(
    image_shape: Sequence[int],
    kspace_norm: float,
    encoding_shape: Sequence[int],
) -> complex:
    """Calculate the fixed BART-Wave scale and phase convention correction.

    Args:
        image_shape: Even GRE logical image shape in RO/LIN/PAR order.
        kspace_norm: Positive L2 norm removed internally by BART ``wave``.
        encoding_shape: BART Wave FFT grid in extended-RO/LIN/PAR order.

    Returns:
        Complex factor restoring unitary centered-FFT scale and phase.
    """

    logical = tuple(int(value) for value in image_shape)
    encoded = tuple(int(value) for value in encoding_shape)
    if len(logical) != 3 or len(encoded) != 3 or any(value <= 0 for value in logical + encoded):
        raise ValueError("BART Wave restoration shapes must contain three positive dimensions.")
    if any(value % 2 for value in logical + encoded):
        raise ValueError("The validated GRE BART Wave restoration requires even dimensions.")
    if encoded[0] < logical[0] or encoded[1:] != logical[1:]:
        raise ValueError("BART Wave encoding and image shapes have incompatible LIN/PAR geometry.")
    if not math.isfinite(kspace_norm) or kspace_norm <= 0:
        raise ValueError("BART input k-space norm must be positive and finite.")

    # BART wave divides its input by this norm and uses an unnormalized FFT on
    # the extended encoding grid. Its fftmod convention contributes a fixed
    # +/-i phase for the supported even GRE LIN sizes.
    amplitude = kspace_norm * math.sqrt(math.prod(encoded))
    phase = 1j * ((-1) ** (logical[1] // 2))
    return complex(amplitude * phase)


def restore_bart_normalization(
    image: np.ndarray,
    kspace_norm: float,
    encoding_shape: Sequence[int],
) -> np.ndarray:
    """Restore BART ``wave`` output to the synthetic-input convention.

    Args:
        image: Complex BART reconstruction on normalized input scale.
        kspace_norm: Recorded positive L2 norm of the BART k-space input.
        encoding_shape: BART Wave FFT grid in extended-RO/LIN/PAR order.

    Returns:
        Finite complex64 reconstruction on restored scale and global phase.
    """

    values = np.asarray(image, dtype=np.complex64)
    if values.ndim != 3:
        raise ValueError("BART Wave restoration requires a three-dimensional image.")
    factor = bart_wave_restoration_factor(values.shape, kspace_norm, encoding_shape)
    restored = values * np.complex64(factor)
    if not np.isfinite(restored).all():
        raise ValueError("Restored BART image contains non-finite values.")
    return restored


def fit_shared_echo1_scale(reference_echo1: np.ndarray, candidate_echo1: np.ndarray) -> float:
    """Fit one positive echo-1 scale for optional shared convention correction.

    Args:
        reference_echo1: Complex echo-1 direct-FFT reference.
        candidate_echo1: Complex echo-1 control reconstruction.

    Returns:
        Nonnegative least-squares scalar to apply unchanged to both echoes.
    """

    reference = np.asarray(reference_echo1, dtype=np.complex64)
    candidate = np.asarray(candidate_echo1, dtype=np.complex64)
    if reference.shape != candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Shared scaling inputs must be matching finite complex arrays.")
    denominator = float(np.vdot(candidate, candidate).real)
    if denominator <= 0:
        raise ValueError("Shared scaling candidate has zero energy.")
    return max(0.0, float(np.vdot(candidate, reference).real / denominator))


def circular_phase_metrics(
    reference: np.ndarray, candidate: np.ndarray, support: np.ndarray
) -> dict[str, float]:
    """Compute raw circular phase-error summaries in a fixed support.

    Args:
        reference: Complex reference image.
        candidate: Complex candidate image on the same grid and scale.
        support: Fixed reference-derived brain-and-signal support.

    Returns:
        Circular mean, dispersion, and robust absolute-error summaries.
    """

    ref = np.asarray(reference, dtype=np.complex64)
    cand = np.asarray(candidate, dtype=np.complex64)
    selected = np.asarray(support, dtype=bool)
    if ref.shape != cand.shape or ref.shape != selected.shape or not np.any(selected):
        raise ValueError("Phase metric arrays and nonempty support must match.")
    error = np.angle(cand[selected] * np.conj(ref[selected])).astype(np.float64)
    mean_vector = np.mean(np.exp(1j * error))
    absolute = np.abs(error)
    return {
        "circular_mean_error_rad": float(np.angle(mean_vector)),
        "circular_dispersion": float(1.0 - abs(mean_vector)),
        "median_absolute_error_rad": float(np.median(absolute)),
        "p95_absolute_error_rad": float(np.percentile(absolute, 95)),
    }


def inter_echo_metrics(
    reference_echo1: np.ndarray,
    reference_echo2: np.ndarray,
    candidate_echo1: np.ndarray,
    candidate_echo2: np.ndarray,
    support: np.ndarray,
    *,
    delta_te_s: float,
) -> dict[str, float]:
    """Measure magnitude-ratio and wrapped/unwrapped delta-B0 preservation.

    Args:
        reference_echo1: Complex direct-FFT reference for echo 1.
        reference_echo2: Complex direct-FFT reference for echo 2.
        candidate_echo1: Complex reconstruction for echo 1.
        candidate_echo2: Complex reconstruction for echo 2.
        support: Fixed reference-derived brain-and-signal support.
        delta_te_s: Validated positive echo-time separation in seconds.

    Returns:
        Ratio bias/spread and wrapped/unwrapped field-consistency metrics.
    """

    from skimage.restoration import unwrap_phase

    arrays = [
        np.asarray(value, dtype=np.complex64)
        for value in (reference_echo1, reference_echo2, candidate_echo1, candidate_echo2)
    ]
    selected = np.asarray(support, dtype=bool)
    if any(value.shape != selected.shape for value in arrays) or not np.any(selected):
        raise ValueError("Inter-echo arrays and nonempty support must match.")
    if not math.isfinite(delta_te_s) or delta_te_s <= 0:
        raise ValueError("Delta TE must be positive and finite.")
    reference1, reference2, candidate1, candidate2 = arrays
    r1, r2, c1, c2 = (value[selected] for value in arrays)
    floor = np.finfo(np.float32).eps
    ref_ratio = np.abs(r2) / np.maximum(np.abs(r1), floor)
    cand_ratio = np.abs(c2) / np.maximum(np.abs(c1), floor)
    ratio_error = cand_ratio - ref_ratio
    ref_phase_volume = np.angle(reference2 * np.conj(reference1))
    cand_phase_volume = np.angle(candidate2 * np.conj(candidate1))
    ref_phase = ref_phase_volume[selected]
    cand_phase = cand_phase_volume[selected]
    phase_error = np.angle(np.exp(1j * (cand_phase - ref_phase)))
    b0_error = phase_error / (2.0 * np.pi * delta_te_s)
    ref_std = float(np.std(ref_phase))
    cand_std = float(np.std(cand_phase))
    correlation = (
        float(np.corrcoef(ref_phase, cand_phase)[0, 1])
        if ref_phase.size > 1 and ref_std > 0 and cand_std > 0
        else math.nan
    )
    ref_unwrapped = unwrap_phase(np.ma.array(ref_phase_volume, mask=~selected))
    cand_unwrapped = unwrap_phase(np.ma.array(cand_phase_volume, mask=~selected))
    unwrapped_ref_hz = np.asarray(ref_unwrapped[selected], dtype=np.float64) / (
        2.0 * np.pi * delta_te_s
    )
    unwrapped_cand_hz = np.asarray(cand_unwrapped[selected], dtype=np.float64) / (
        2.0 * np.pi * delta_te_s
    )
    unwrapped_error = unwrapped_cand_hz - unwrapped_ref_hz
    unwrapped_reference_norm = float(np.linalg.norm(unwrapped_ref_hz))
    unwrapped_correlation = (
        float(np.corrcoef(unwrapped_ref_hz, unwrapped_cand_hz)[0, 1])
        if unwrapped_ref_hz.size > 1
        and float(np.std(unwrapped_ref_hz)) > 0
        and float(np.std(unwrapped_cand_hz)) > 0
        else math.nan
    )
    return {
        "magnitude_ratio_bias": float(np.median(ratio_error)),
        "magnitude_ratio_mad": float(np.median(np.abs(ratio_error - np.median(ratio_error)))),
        "wrapped_delta_b0_bias_hz": float(np.median(b0_error)),
        "wrapped_delta_b0_mae_hz": float(np.mean(np.abs(b0_error))),
        "wrapped_phase_difference_correlation": correlation,
        "unwrapped_delta_b0_bias_hz": float(np.median(unwrapped_error)),
        "unwrapped_delta_b0_mae_hz": float(np.mean(np.abs(unwrapped_error))),
        "unwrapped_delta_b0_nrmse": (
            float(np.linalg.norm(unwrapped_error) / unwrapped_reference_norm)
            if unwrapped_reference_norm > 0
            else math.nan
        ),
        "unwrapped_delta_b0_correlation": unwrapped_correlation,
        "unwrap_nonfinite_fraction": float(np.mean(~np.isfinite(unwrapped_error))),
    }


def json_sha256(payload: Any) -> str:
    """Hash one JSON-compatible value using canonical serialization.

    Args:
        payload: JSON-compatible value whose logical identity is required.

    Returns:
        Lowercase canonical JSON SHA-256 digest.
    """

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def completed_manifest_reusable(
    manifest: Mapping[str, Any], signature_sha256: str, output_sha256: str | None
) -> bool:
    """Return whether a completed job exactly matches its signature and output hash.

    Args:
        manifest: Existing reconstruction job manifest.
        signature_sha256: Expected complete command/input signature.
        output_sha256: Current output payload hash, or ``None`` when missing.

    Returns:
        True only when status, signature, and output hash all match.
    """

    if manifest.get("status") != "complete" or manifest.get("signature_sha256") != signature_sha256:
        return False
    recorded = manifest.get("output", {}).get("payload_sha256")
    return isinstance(recorded, str) and output_sha256 == recorded


NOISE_CONTROLLED_CASE_IDS = ("native_r3x1", NATIVE_R3X3_CASE_ID)
# NIfTI array-axis conventions. The legacy convention reuses the measured
# Pulseq Wave-GRE affine flips; on the product AdjGre source it yields a
# point-inverted world image. It stays the default so that every existing
# configuration and run root keeps its exact geometry. The product convention
# must be selected explicitly and is verified against the scanner DICOM.
NIFTI_ARRAY_AXIS_CONVENTION_FIELD = "nifti_array_axis_convention"
LEGACY_NIFTI_ARRAY_AXIS_CONVENTION = "measured_wave_legacy"
PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION = "product_adjgre"
NIFTI_ARRAY_AXIS_CONVENTIONS = (
    LEGACY_NIFTI_ARRAY_AXIS_CONVENTION,
    PRODUCT_ADJGRE_NIFTI_ARRAY_AXIS_CONVENTION,
)
AIR_NOISE_PROFILE_DEFAULTS = {
    "threshold_fraction": 0.1,
    "smoothing_voxels": 9,
    "dilation_voxels": 12,
    "smoothing_positions": 9,
}
# A case extension adds cases to a finished format-version-4 run without
# touching its files. It reuses the run's prepared noise split, operator, CSM,
# references, and approved mask, and writes only below its own directories.
CASE_EXTENSION_FIELD = "case_extension"
R3X2_CASE_EXTENSION_NAME = "r3x2_cases"
CASE_EXTENSION_CASE_IDS = {R3X2_CASE_EXTENSION_NAME: ("native_r3x2", "lin_low_resolution_r3x2")}


def case_extension_sweep_name(name: str) -> str:
    """Return the reconstruction/evaluation sweep name of one case extension.

    Args:
        name: Validated case-extension name, for example ``r3x2_cases``.

    Returns:
        ``coarse_<name>``; it names the extension's reconstruction,
        evaluation, and figure directories next to the run's ``coarse`` ones.
    """

    return f"coarse_{name}"


def validate_case_extension(config: Mapping[str, Any], base_lambdas: Sequence[float]) -> dict[str, Any] | None:
    """Validate the optional ``case_extension`` block of a format-version-4 configuration.

    An extension configuration is the finished run's configuration plus this
    block. The block names the extension, its cases, the hash-bound base
    configuration, and optional extra Wavelet lambdas that extend the run's
    grid additively for the new cases only.

    Args:
        config: Parsed GRE sweep configuration.
        base_lambdas: The run's validated Wavelet lambda grid.

    Returns:
        ``None`` without the block; otherwise the name, case ids, base
        configuration binding, sweep name, extra lambdas, and the extension's
        FISTA-r0 plus Wavelet candidate settings.

    Raises:
        ValueError: If the block appears outside format version 4, names an
            unknown extension or other cases, lacks an absolute base path and
            SHA-256, or lists extra lambdas that are invalid or already in the grid.
    """

    if CASE_EXTENSION_FIELD not in config:
        return None
    if config.get("format_version") != 4:
        raise ValueError(f"{CASE_EXTENSION_FIELD} is only accepted by format_version 4.")
    block = config[CASE_EXTENSION_FIELD]
    if not isinstance(block, Mapping) or set(block) - {
        "name",
        "case_ids",
        "base_config",
        "additional_wavelet_lambdas",
    }:
        raise ValueError(f"{CASE_EXTENSION_FIELD} accepts name, case_ids, base_config, additional_wavelet_lambdas.")
    name = block.get("name")
    if name not in CASE_EXTENSION_CASE_IDS:
        raise ValueError(f"{CASE_EXTENSION_FIELD}.name must be one of {sorted(CASE_EXTENSION_CASE_IDS)}.")
    if block.get("case_ids") != list(CASE_EXTENSION_CASE_IDS[name]):
        raise ValueError(f"{CASE_EXTENSION_FIELD}.case_ids must be {list(CASE_EXTENSION_CASE_IDS[name])}.")
    base = block.get("base_config")
    if (
        not isinstance(base, Mapping)
        or set(base) != {"path", "sha256"}
        or not Path(str(base.get("path", ""))).expanduser().is_absolute()
        or not _is_sha256(base.get("sha256"))
    ):
        raise ValueError(f"{CASE_EXTENSION_FIELD}.base_config requires an absolute path and SHA-256.")
    extra = tuple(float(value) for value in block.get("additional_wavelet_lambdas", ()))
    if extra and (set(extra) & {float(value) for value in base_lambdas}):
        raise ValueError("additional_wavelet_lambdas must not repeat lambdas of the run's grid.")
    if extra:
        wavelet_only_candidate_settings(extra)
    lambdas = sorted({float(value) for value in base_lambdas} | set(extra))
    return {
        "name": name,
        "case_ids": list(CASE_EXTENSION_CASE_IDS[name]),
        "base_config": {"path": str(base["path"]), "sha256": str(base["sha256"])},
        "sweep_name": case_extension_sweep_name(name),
        "additional_wavelet_lambdas": list(extra),
        "wavelet_lambdas": lambdas,
        "candidate_settings": wavelet_only_candidate_settings(lambdas),
    }


def validate_noise_protocol(noise: Any) -> dict[str, Any]:
    """Validate the format-version-4 noise protocol.

    Args:
        noise: Parsed ``noise`` configuration object. ``prewhitening`` must be
            true. ``independent_reference`` is either ``null`` (the source
            itself is the reference, as in earlier sweeps) or an object with a
            positive ``alpha`` and a nonnegative integer ``seed``.
            ``air_noise_profile`` optionally overrides the air-voxel noise
            estimator settings.

    Returns:
        Normalized protocol with explicit estimator settings and, when split,
        the test/reference noise-variance factors.

    Raises:
        ValueError: If a field is missing, has the wrong type, or is out of range.
    """

    if not isinstance(noise, Mapping) or noise.get("prewhitening") is not True:
        raise ValueError("format_version 4 requires noise.prewhitening = true.")
    split = noise.get("independent_reference")
    normalized: dict[str, Any] = {"prewhitening": True, "independent_reference": None}
    if split is not None:
        if not isinstance(split, Mapping):
            raise ValueError("noise.independent_reference must be null or an object.")
        alpha = float(split.get("alpha", math.nan))
        seed = split.get("seed")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("noise.independent_reference.alpha must be finite and positive.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("noise.independent_reference.seed must be a nonnegative integer.")
        normalized["independent_reference"] = {
            "alpha": alpha,
            "seed": seed,
            "test_noise_variance_factor": 1.0 + alpha**2,
            "reference_noise_variance_factor": 1.0 + 1.0 / alpha**2,
        }
    profile = dict(AIR_NOISE_PROFILE_DEFAULTS)
    overrides = noise.get("air_noise_profile", {})
    if not isinstance(overrides, Mapping) or set(overrides) - set(profile):
        raise ValueError(f"noise.air_noise_profile accepts only {sorted(profile)}.")
    profile.update(overrides)
    if not 0.0 < float(profile["threshold_fraction"]) < 1.0 or any(
        int(profile[key]) < 1 for key in ("smoothing_voxels", "dilation_voxels", "smoothing_positions")
    ):
        raise ValueError("noise.air_noise_profile settings are out of range.")
    normalized["air_noise_profile"] = profile
    return normalized


def validate_nifti_array_axis_convention(config: Mapping[str, Any]) -> str:
    """Resolve the optional NIfTI array-axis convention of one configuration.

    Args:
        config: Parsed GRE sweep configuration. The optional
            ``nifti_array_axis_convention`` field names one entry of
            ``NIFTI_ARRAY_AXIS_CONVENTIONS``.

    Returns:
        The configured convention, or the legacy measured-Wave convention when
        the field is absent.

    Raises:
        ValueError: If the field names an unknown convention, or appears in a
            format-version 1-3 configuration. Those historical formats reuse
            artifacts written under the legacy geometry and stay frozen on it.
    """

    if NIFTI_ARRAY_AXIS_CONVENTION_FIELD not in config:
        return LEGACY_NIFTI_ARRAY_AXIS_CONVENTION
    if config.get("format_version") != 4:
        raise ValueError(
            f"{NIFTI_ARRAY_AXIS_CONVENTION_FIELD} is only accepted by format_version 4; "
            "historical formats keep the legacy GRE NIfTI geometry."
        )
    value = config[NIFTI_ARRAY_AXIS_CONVENTION_FIELD]
    if value not in NIFTI_ARRAY_AXIS_CONVENTIONS:
        raise ValueError(
            f"{NIFTI_ARRAY_AXIS_CONVENTION_FIELD} must be one of {list(NIFTI_ARRAY_AXIS_CONVENTIONS)}, "
            f"got {value!r}."
        )
    return str(value)


def validate_synthstrip_brain_mask(brain: Any) -> dict[str, Any]:
    """Validate the format-version-4 SynthStrip brain-mask candidate settings.

    Args:
        brain: Parsed ``brain_mask`` configuration object.

    Returns:
        Normalized SynthStrip settings: FreeSurfer installation, border, threads.

    Raises:
        ValueError: If the method, source image, or tool settings are invalid.
    """

    if (
        not isinstance(brain, Mapping)
        or brain.get("method") != "synthstrip"
        or brain.get("source_case") != "native_r3x1"
        or brain.get("source_echo") != 1
    ):
        raise ValueError(
            "format_version 4 requires a SynthStrip brain mask computed on the native_r3x1 echo-1 reference."
        )
    home = Path(str(brain.get("freesurfer_home", ""))).expanduser()
    border = float(brain.get("border_mm", math.nan))
    threads = brain.get("threads")
    if not home.is_absolute() or not math.isfinite(border) or not isinstance(threads, int) or threads < 1:
        raise ValueError("brain_mask requires an absolute freesurfer_home, finite border_mm, and threads >= 1.")
    return {
        "method": "synthstrip",
        "source_case": "native_r3x1",
        "source_echo": 1,
        "freesurfer_home": str(home),
        "border_mm": border,
        "threads": threads,
    }


def validate_config_document(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the immutable local GRE sweep configuration fields.

    Args:
        config: Parsed ignored local configuration document.

    Returns:
        Resolved output identity, geometry, masks, NIfTI array-axis convention
        (legacy when not configured), and exact coarse job count.
    """

    format_version = config.get("format_version")
    if format_version not in {1, 2, 3, 4} or config.get("workflow") != WORKFLOW_NAME:
        raise ValueError("Unsupported GRE sweep configuration schema.")
    nifti_array_axis_convention = validate_nifti_array_axis_convention(config)
    geometry = config.get("geometry")
    if not isinstance(geometry, Mapping):
        raise ValueError("geometry must be an object.")
    expected = {
        "source_matrix_ro_lin_par": list(SOURCE_MATRIX),
        "native_matrix_ro_lin_par": list(NATIVE_MATRIX),
        "fov_mm_ro_lin_par": list(NATIVE_FOV_MM),
        "extended_wave_readout": EXTENDED_READOUT,
        "low_resolution_matrix_ro_lin_par": list(LOW_RESOLUTION_MATRIX),
    }
    for key, value in expected.items():
        if geometry.get(key) != value:
            raise ValueError(f"geometry.{key} must equal {value!r}.")
    if config.get("runtime", {}).get("backend") != "gpu":
        raise ValueError("The approved GRE sweep backend is fixed to GPU.")
    sweep = config.get("sweep", {})
    if format_version in {3, 4}:
        if sweep.get("mode") != "wavelet_only":
            raise ValueError("Format-versions 3 and 4 are restricted to a Wavelet-only sweep.")
        wavelet_lambdas = tuple(float(v) for v in sweep.get("wavelet_lambdas", ()))
        wavelet_only_candidate_settings(wavelet_lambdas)
        # Version 4 selects lambda under a new noise protocol, so its grid is
        # not tied to the version-3 range of the unwhitened reassessment.
        if format_version == 3 and (wavelet_lambdas[0] != 0.005 or wavelet_lambdas[-1] != 0.03):
            raise ValueError("GRE Wavelet lambdas must span the approved [0.005, 0.03] range.")
        if "llr_lambdas" in sweep or "llr_blocks" in sweep:
            raise ValueError("Wavelet-only sweep configuration must not contain LLR settings.")
    else:
        wavelet_lambdas = COARSE_LAMBDAS
        if tuple(float(v) for v in sweep.get("wavelet_lambdas", ())) != COARSE_LAMBDAS:
            raise ValueError("The Wavelet lambda grid differs from the approved contract.")
        if tuple(float(v) for v in sweep.get("llr_lambdas", ())) != COARSE_LAMBDAS:
            raise ValueError("The LLR lambda grid differs from the approved contract.")
        if tuple(int(v) for v in sweep.get("llr_blocks", ())) != LLR_BLOCK_SIZES:
            raise ValueError("The LLR block list differs from the approved contract.")
    if config.get("sampling", {}).get("mask_kind") != PURE_CARTESIAN_IMAGE_LATTICE:
        raise ValueError("Historical ACS-union masks are forbidden.")
    if config.get("sampling", {}).get("residue_lin_par") != [2, 0]:
        raise ValueError("The approved GRE LIN/PAR sampling residue is [2, 0].")
    compression = config.get("coil_compression", {})
    virtual_coils = compression.get("virtual_coils")
    expected_virtual_coils = 24 if format_version in {3, 4} else VIRTUAL_COILS
    if (
        compression.get("physical_coils") != 44
        or virtual_coils != expected_virtual_coils
        or compression.get("covariance") != "trace_balanced_across_two_echoes"
        or int(compression.get("partition_chunk", 0)) < 1
        or int(compression.get("readout_step", 0)) < 1
    ):
        raise ValueError(
            f"The shared 44-to-{expected_virtual_coils} two-echo coil-compression contract changed."
        )
    csm = config.get("csm", {})
    if (
        csm.get("calibration_echo") != 1
        or csm.get("calibration_size_ro_lin_par") != [250, 32, 32]
        or csm.get("ecalib_maps") != 1
        or not math.isclose(float(csm.get("ecalib_crop", math.nan)), 0.6)
        or csm.get("shared_across_echoes") is not True
    ):
        raise ValueError("The approved shared echo-1 CSM calibration contract changed.")
    brain = config.get("brain_mask", {})
    if format_version == 4:
        brain_settings = validate_synthstrip_brain_mask(brain)
    elif (
        brain.get("source_case") != "native_r3x1"
        or brain.get("source_echo") != 1
        or not math.isclose(float(brain.get("fractional_intensity_threshold", math.nan)), 0.3)
        or not math.isclose(float(brain.get("vertical_gradient", math.nan)), 0.0)
        or brain.get("robust_center") is not True
        or brain.get("dilation_voxels") != 0
    ):
        raise ValueError("The approved fixed native echo-1 BET candidate contract changed.")
    if sweep.get("iterations") != 100 or not math.isclose(
        float(sweep.get("tolerance", math.nan)), 1e-6, rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError("The approved BART iteration/tolerance contract changed.")
    if int(config.get("runtime", {}).get("fft_workers", 0)) < 1:
        raise ValueError("runtime.fft_workers must be positive.")
    output_parent = Path(str(config.get("output_parent", ""))).expanduser()
    run_name = str(config.get("run_name", ""))
    if (
        not output_parent.is_absolute()
        or not output_parent.is_dir()
        or not run_name
        or Path(run_name).name != run_name
    ):
        raise ValueError("The approved output parent and simple run name are required.")
    active_cases = case_definitions()
    if format_version == 2:
        extension = config.get("native_r3x3_extension")
        if not isinstance(extension, Mapping):
            raise ValueError("format_version 2 requires native_r3x3_extension.")
        if extension.get("case_ids") != [NATIVE_R3X3_CASE_ID]:
            raise ValueError("The extension is restricted to native_r3x3 only.")
        if extension.get("base_case_id") != "native_r3x1":
            raise ValueError("native_r3x3 must be an exact subset of native_r3x1.")
        if extension.get("shared_lambda_across_echoes") is not True:
            raise ValueError("The R3x3 extension requires one shared lambda across echoes.")
        reuse = extension.get("reuse_manifests")
        required_reuse = {"source", "theoretical_operator", "csm", "references", "brain_mask", "cases"}
        if not isinstance(reuse, Mapping) or set(reuse) != required_reuse:
            raise ValueError(f"reuse_manifests must contain exactly {sorted(required_reuse)}.")
        for label, record in reuse.items():
            if (
                not isinstance(record, Mapping)
                or not Path(str(record.get("path", ""))).expanduser().is_absolute()
                or not _is_sha256(record.get("sha256"))
            ):
                raise ValueError(f"reuse_manifests.{label} requires an absolute path and SHA-256.")
        active_cases = {NATIVE_R3X3_CASE_ID: native_r3x3_case()}
    elif format_version == 3:
        if config.get("case_ids") != ["native_r3x1"]:
            raise ValueError("The one-shot Wavelet sweep is restricted to native_r3x1.")
        reused_mask = config.get("reused_brain_mask")
        if (
            not isinstance(reused_mask, Mapping)
            or not Path(str(reused_mask.get("path", ""))).expanduser().is_absolute()
            or not _is_sha256(reused_mask.get("sha256"))
        ):
            raise ValueError("reused_brain_mask requires an absolute path and SHA-256.")
        active_cases = {"native_r3x1": case_definitions()["native_r3x1"]}
    elif format_version == 4:
        case_ids = config.get("case_ids")
        if (
            not isinstance(case_ids, list)
            or not case_ids
            or len(set(case_ids)) != len(case_ids)
            or not set(case_ids) <= set(NOISE_CONTROLLED_CASE_IDS)
            or "native_r3x1" not in case_ids
        ):
            # native_r3x1 carries the echo-1 reference used for the brain mask.
            raise ValueError(
                f"format_version 4 case_ids must be a subset of {list(NOISE_CONTROLLED_CASE_IDS)} "
                "that includes native_r3x1."
            )
        if "reused_brain_mask" in config:
            raise ValueError("format_version 4 derives and approves its own brain mask.")
        definitions = case_definitions(include_native_r3x3=True)
        active_cases = {case_id: definitions[case_id] for case_id in case_ids}
    settings = (
        wavelet_only_candidate_settings(wavelet_lambdas)
        if format_version in {3, 4}
        else coarse_candidate_settings()
    )
    extension = validate_case_extension(config, wavelet_lambdas)
    return {
        CASE_EXTENSION_FIELD: extension,
        "output_parent": str(output_parent),
        "run_name": run_name,
        "run_root": str(output_parent / run_name),
        "geometry": validate_geometry_contract(),
        "case_ids": list(active_cases),
        "case_definitions": {key: value.to_json() for key, value in active_cases.items()},
        "masks": {key: build_case_mask(value)[1] for key, value in active_cases.items()},
        "format_version": int(format_version),
        "noise": validate_noise_protocol(config.get("noise")) if format_version == 4 else None,
        "brain_mask_settings": brain_settings if format_version == 4 else None,
        NIFTI_ARRAY_AXIS_CONVENTION_FIELD: nifti_array_axis_convention,
        "virtual_coils": int(virtual_coils),
        "wavelet_lambdas": list(wavelet_lambdas),
        "candidate_settings": settings,
        "coarse_jobs_per_group": len(settings),
        "coarse_job_count": len(active_cases) * len(ECHO_IDS) * len(settings),
    }
