"""Measured Wave-TSE retrospective undersampling and PE-low-resolution cases.

The normal reconstruction of a Wave-TSE scan is the command line of the pinned
``external/wave-tse`` submodule, run unchanged into ``OUTPUT_ROOT/vccN/normal``.
This module derives retrospective cases from the same measured scan, which
must be fully sampled along PE (Ry 1):

* a native-grid case keeps one regular lattice of the measured PE lines
  (acceleration R at the measured resolution); and
* the PE-low-resolution case keeps the centered PE lines of a coarser PE grid
  at unchanged FOV and then the same kind of lattice.

Every case is solved by the group solver of the pinned implementation
(lambda-0 CG-SENSE through the Wave operator). Only its group data loader is
replaced for the duration of the solve: the replacement reads the retained
measured lines and places them on the case grid. Noise whitening, coil
compression, the Wave PSF coefficients and the slice mapping are those of the
normal calibration. The Wave PSF is evaluated directly on the case PE grid,
and the low-resolution coil maps are estimated from the same 3D ACS on that
grid by the pinned ESPIRiT implementation.

The retained lines keep the slice phases of the measured scan. A blipped-CAIPI
pattern designed for Ry 1 is therefore not the pattern of a prospective scan
at the retrospective acceleration; each case records the inter-band phase step
that its retained lines actually carry.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .core import PE_MATRIX_MULTIPLE, center_crop_bounds
from .standard import standard_variant_root, validate_virtual_coils


TOOL = "wave_retro_lr.tse"
PINNED_WAVE_TSE = Path("external") / "wave-tse"
WAVE_TSE_RECON_SCRIPT = Path("recon") / "recon_wave_tse_from_twix_nifti.py"
_UPSTREAM_MODULE = "recon_wave_tse_from_twix_nifti"

TSE_DEFAULT_VIRTUAL_COILS = 20
TSE_DEFAULT_ESPIRIT_CROP = 0.8
TSE_DEFAULT_LR_PE_RESOLUTION_MM = 1.0
TSE_DEFAULT_MAX_ITERATIONS = 800
TSE_DEFAULT_TOLERANCE = 1e-6
TSE_DEFAULT_MIN_FREE_GIB = 10.0

NATIVE_GRID = "native"
LOW_RESOLUTION_GRID = "lin-low-resolution"
TSE_GRIDS = (NATIVE_GRID, LOW_RESOLUTION_GRID)
# Default retrospective batch: native-grid R 2, 3 and 4. The PE-low-resolution
# R 2 case is disabled (commented out below); it still runs on request
# (--case lin-low-resolution:R) and is collected when present.
TSE_RETRO_CASE_SPECS = (
    (NATIVE_GRID, 2),
    (NATIVE_GRID, 3),
    (NATIVE_GRID, 4),
    # (LOW_RESOLUTION_GRID, 2),
)
RETRO_CASE_REPORT = "retro_case.json"
# Decimals of derived floating-point values in the exactly compared case report.
REPORT_DECIMALS = 6
LINE_LATTICE_MASK_KIND = "regular_pe_line_lattice"
APPENDED_CALIBRATION_SOURCE = "appended to the TSE"


@dataclass(frozen=True)
class TseRetroCase:
    """One retrospective Wave-TSE case on its PE grid.

    Attributes:
        case_id: Directory name of the case below ``vccN/retro``.
        grid: ``native`` or ``lin-low-resolution``.
        multiband: SMS factor of the measured scan.
        acceleration: Retrospective PE acceleration on the case grid.
        source_ny: Measured PE matrix size.
        target_ny: PE matrix size of the case grid.
        crop_start: First measured LIN index of the case grid.
        residue: Lattice residue of the retained lines on the case grid.
        fov_y_mm: Phase-encoding FOV, unchanged by the case [mm].
        requested_pe_resolution_mm: Requested low-resolution PE spacing [mm];
            ``None`` for a native-grid case.
    """

    case_id: str
    grid: str
    multiband: int
    acceleration: int
    source_ny: int
    target_ny: int
    crop_start: int
    residue: int
    fov_y_mm: float
    requested_pe_resolution_mm: float | None

    @property
    def crop_stop(self) -> int:
        """Return the measured LIN index one past the case grid."""

        return self.crop_start + self.target_ny

    @property
    def pe_resolution_mm(self) -> float:
        """Return the achieved PE voxel size of the case grid [mm]."""

        return self.fov_y_mm / self.target_ny

    @property
    def target_lines(self) -> np.ndarray:
        """Return the retained PE lines as indices of the case grid."""

        return np.arange(self.residue, self.target_ny, self.acceleration, dtype=np.int64)

    @property
    def source_lines(self) -> np.ndarray:
        """Return the retained PE lines as measured LIN indices."""

        return self.target_lines + self.crop_start

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-native definition of the case.

        Returns:
            Case identity, grid, lattice and achieved PE resolution.
        """

        return {
            "case_id": self.case_id,
            "grid": self.grid,
            "multiband": self.multiband,
            "acceleration": self.acceleration,
            "source_pe_matrix": self.source_ny,
            "target_pe_matrix": self.target_ny,
            "source_lin_crop": [self.crop_start, self.crop_stop],
            "lattice_residue": self.residue,
            "pe_fov_mm": self.fov_y_mm,
            "requested_pe_resolution_mm": self.requested_pe_resolution_mm,
            "achieved_pe_resolution_mm": self.pe_resolution_mm,
        }


def format_resolution_mm(value: float) -> str:
    """Format a resolution for a case name, with ``p`` as the decimal point.

    Args:
        value: Resolution [mm].

    Returns:
        Compact text such as ``1``, ``1p5`` or ``0p75``.
    """

    return f"{round(float(value), 2):.2f}".rstrip("0").rstrip(".").replace(".", "p")


def normal_geometry_id(multiband: int, acceleration: int) -> str:
    """Return the geometry label of a measured (normal) reconstruction.

    Args:
        multiband: SMS factor of the scan.
        acceleration: Prospective PE acceleration of the scan.

    Returns:
        Label such as ``native_mb2xr1``.
    """

    return f"native_mb{int(multiband)}xr{int(acceleration)}"


def retro_case_id(
    grid: str,
    multiband: int,
    acceleration: int,
    lr_pe_resolution_mm: float = TSE_DEFAULT_LR_PE_RESOLUTION_MM,
) -> str:
    """Return the directory name of a retrospective case.

    Args:
        grid: ``native`` or ``lin-low-resolution``.
        multiband: SMS factor of the measured scan.
        acceleration: Retrospective PE acceleration.
        lr_pe_resolution_mm: Requested PE spacing of the low-resolution grid.

    Returns:
        ``native_mb2xr3`` or, for the low-resolution grid, ``lr_pe_1mm_mb2xr2``.

    Raises:
        ValueError: For an unknown grid.
    """

    if grid == NATIVE_GRID:
        return normal_geometry_id(multiband, acceleration)
    if grid == LOW_RESOLUTION_GRID:
        return (
            f"lr_pe_{format_resolution_mm(lr_pe_resolution_mm)}mm_"
            f"mb{int(multiband)}xr{int(acceleration)}"
        )
    raise ValueError(f"Wave-TSE retrospective grid must be one of {TSE_GRIDS}; got {grid!r}.")


def low_resolution_pe_matrix(ny: int, fov_y_mm: float, resolution_mm: float) -> int:
    """Return the PE matrix of the low-resolution grid.

    Args:
        ny: Measured PE matrix size.
        fov_y_mm: Phase-encoding FOV [mm].
        resolution_mm: Requested PE voxel size [mm].

    Returns:
        The matrix size nearest ``fov / resolution`` that is divisible by
        ``PE_MATRIX_MULTIPLE``.

    Raises:
        ValueError: If the request is not positive and finite, or the rounded
            grid is not coarser than the measured one.
    """

    if not math.isfinite(resolution_mm) or resolution_mm <= 0:
        raise ValueError(f"Low-resolution PE spacing must be positive and finite; got {resolution_mm}.")
    target = PE_MATRIX_MULTIPLE * int(
        math.floor(float(fov_y_mm) / resolution_mm / PE_MATRIX_MULTIPLE + 0.5)
    )
    if not PE_MATRIX_MULTIPLE <= target < int(ny):
        raise ValueError(
            f"A PE spacing of {resolution_mm:g} mm gives {target} lines over {fov_y_mm:g} mm, "
            f"which is not coarser than the measured {int(ny)} lines "
            f"({float(fov_y_mm) / int(ny):g} mm); request a larger --lr-pe-resolution-mm."
        )
    return target


def plan_tse_retro_case(
    grid: str,
    acceleration: int,
    *,
    multiband: int,
    ny: int,
    fov_y_mm: float,
    lr_pe_resolution_mm: float = TSE_DEFAULT_LR_PE_RESOLUTION_MM,
) -> TseRetroCase:
    """Resolve one retrospective case for a measured geometry.

    The case grid keeps the measured ky = 0 line at its centered-FFT index
    ``N // 2``, and the lattice residue ``(N // 2) mod R`` keeps that line
    among the retained ones, as the prospective generators do.

    Args:
        grid: ``native`` or ``lin-low-resolution``.
        acceleration: Retrospective PE acceleration, at least 2.
        multiband: SMS factor of the measured scan.
        ny: Measured PE matrix size.
        fov_y_mm: Phase-encoding FOV [mm].
        lr_pe_resolution_mm: Requested PE spacing of the low-resolution grid.

    Returns:
        Resolved case.

    Raises:
        ValueError: For an unknown grid, an acceleration below 2 or a case
            grid with fewer than two retained lines.
    """

    factor = int(acceleration)
    if factor != acceleration or factor < 2:
        raise ValueError(f"Retrospective acceleration must be an integer of at least 2; got {acceleration}.")
    if int(multiband) < 1 or int(ny) < 1:
        raise ValueError("Multiband factor and PE matrix must be positive.")
    case_id = retro_case_id(grid, multiband, factor, lr_pe_resolution_mm)
    target_ny = (
        int(ny)
        if grid == NATIVE_GRID
        else low_resolution_pe_matrix(int(ny), fov_y_mm, lr_pe_resolution_mm)
    )
    crop_start, _ = center_crop_bounds(int(ny), target_ny)
    case = TseRetroCase(
        case_id=case_id,
        grid=grid,
        multiband=int(multiband),
        acceleration=factor,
        source_ny=int(ny),
        target_ny=target_ny,
        crop_start=crop_start,
        residue=(target_ny // 2) % factor,
        fov_y_mm=float(fov_y_mm),
        requested_pe_resolution_mm=(
            None if grid == NATIVE_GRID else float(lr_pe_resolution_mm)
        ),
    )
    if case.target_lines.size < 2:
        raise ValueError(f"Case {case_id} retains fewer than two PE lines.")
    return case


def array_sha256(values: Any) -> str:
    """Hash the dtype, shape and C-order values of an array.

    Args:
        values: NumPy-compatible array.

    Returns:
        Lowercase SHA-256 digest.
    """

    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def retro_encoding(encoding: Mapping[str, Any], case: TseRetroCase) -> dict[str, np.ndarray]:
    """Derive the encoding tables of a case from the measured ones.

    Args:
        encoding: Measured encoding of the pinned audit: ``phase`` (group,
            band, Ny), ``mask`` (group, Ny), ``mapping`` and ``pairs``.
        case: Retrospective case.

    Returns:
        Tables in the same format on the case grid: the measured slice phases
        of the retained grid lines, and a mask (group, target Ny) that is one
        on the case lattice.

    Raises:
        ValueError: If the tables do not have the measured PE size or the
            measured scan is not fully sampled in every slice group.
    """

    phase = np.asarray(encoding["phase"])
    mask = np.asarray(encoding["mask"])
    if phase.shape[-1] != case.source_ny or mask.shape[-1] != case.source_ny:
        raise ValueError("Measured encoding tables do not have the PE size of the case.")
    if mask.ndim != 2 or phase.shape[0] != mask.shape[0]:
        raise ValueError("Measured encoding tables have unexpected dimensions.")
    if not np.all(mask == 1):
        raise ValueError(
            "Retrospective Wave-TSE cases need a source that is fully sampled along PE in "
            "every slice group (Ry 1, no missing ADCs)."
        )
    case_mask = np.zeros((mask.shape[0], case.target_ny), np.float32)
    case_mask[:, case.target_lines] = 1
    return {
        "phase": np.ascontiguousarray(phase[..., case.crop_start:case.crop_stop]),
        "mask": case_mask,
        "mapping": np.array(encoding["mapping"], copy=True),
        "pairs": np.array(encoding["pairs"], copy=True),
    }


def inter_band_phase_pattern(phase: np.ndarray, lines: Sequence[int]) -> dict[str, Any]:
    """Describe the slice-phase step between consecutive retained PE lines.

    For two bands the phase of band 1 relative to band 0 advances by a fixed
    step from one retained line to the next. A step of 0 leaves the bands
    unshifted, a step of pi shifts them by half the aliased FOV.

    Args:
        phase: Slice phases (group, band, Ny) on the case grid.
        lines: Retained PE lines of the case grid, ascending.

    Returns:
        ``bands``, and for two or more bands the median absolute step [rad],
        its largest deviation over all groups and lines, the equivalent shift
        as a fraction of the aliased FOV and a plain-language summary. The
        numbers are rounded to six decimals so that a rerun on another host
        writes the same case report.
    """

    values = np.asarray(phase, dtype=np.complex128)
    bands = int(values.shape[1])
    if bands < 2:
        return {"bands": bands, "summary": "single band: no inter-band phase"}
    index = np.asarray(lines, dtype=np.int64)
    relative = values[:, 1:, index] * np.conj(values[:, :1, index])
    steps = np.abs(np.angle(relative[..., 1:] * np.conj(relative[..., :-1])))
    median = float(np.median(steps))
    step = round(median, REPORT_DECIMALS)
    fraction = round(step / (2 * math.pi), REPORT_DECIMALS)
    if fraction < 1e-3:
        summary = "no CAIPI shift: the bands alias onto each other without an in-plane shift"
    else:
        summary = f"CAIPI shift of {fraction:.3f} of the aliased FOV between adjacent bands"
    return {
        "bands": bands,
        "inter_band_phase_step_rad": step,
        "max_deviation_rad": round(float(np.max(np.abs(steps - median))), REPORT_DECIMALS),
        "shift_fraction_of_aliased_fov": fraction,
        "summary": summary,
    }


def low_resolution_calibration_meta(meta: Mapping[str, Any], case: TseRetroCase) -> dict[str, Any]:
    """Return the appended-calibration metadata on the low-resolution PE grid.

    The grid is a centered crop of the measured PE lines, so the physical ky
    index of every ACS line moves by the crop start and nothing else changes.

    Args:
        meta: Appended-calibration metadata of the pinned implementation.
        case: Low-resolution case.

    Returns:
        Copy of ``meta`` with ``Ny`` and the one-based ``acsKyIndices`` of the
        case grid.

    Raises:
        ValueError: If an ACS line lies outside the case grid.
    """

    ky = np.asarray(meta["acsKyIndices"], dtype=np.int64) - case.crop_start
    if ky.min() < 1 or ky.max() > case.target_ny:
        raise ValueError(
            f"The ACS ky lines do not fit on the {case.target_ny}-line grid of {case.case_id}."
        )
    derived = dict(meta)
    derived["Ny"] = case.target_ny
    derived["acsKyIndices"] = ky
    return derived


def pe_index_map(source_ny: int, target_ny: int) -> tuple[float, float]:
    """Return the map from an exported case PE index to the exported native one.

    The exports flip the PE axis, and both grids hold ky-centered images whose
    y = 0 voxel is the centered-FFT index ``N // 2``. With the size ratio
    ``s = Ny / target Ny`` the flipped indices are related by
    ``native = s * case + offset``; for even sizes the offset is ``s - 1``.

    Args:
        source_ny: Measured PE matrix size.
        target_ny: PE matrix size of the case grid.

    Returns:
        ``(scale, offset)`` of that affine index map.
    """

    scale = int(source_ny) / int(target_ny)
    native_zero = int(source_ny) - 1 - int(source_ny) // 2
    case_zero = int(target_ny) - 1 - int(target_ny) // 2
    return scale, native_zero - scale * case_zero


def native_pe_index_map(case: TseRetroCase) -> tuple[float, float]:
    """Return :func:`pe_index_map` of one retrospective case.

    Args:
        case: Retrospective case.

    Returns:
        ``(scale, offset)`` from the exported case PE index to the native one.
    """

    return pe_index_map(case.source_ny, case.target_ny)


def repository_root() -> Path:
    """Return the root of the enclosing parent repository."""

    return Path(__file__).resolve().parents[3]


def wave_tse_recon_script() -> Path:
    """Return the pinned wave-tse reconstruction script.

    Returns:
        Absolute path of ``external/wave-tse/recon/recon_wave_tse_from_twix_nifti.py``.

    Raises:
        FileNotFoundError: If the submodule is not initialized.
    """

    script = repository_root() / PINNED_WAVE_TSE / WAVE_TSE_RECON_SCRIPT
    if not script.is_file():
        raise FileNotFoundError(
            f"Pinned wave-tse implementation not found: {script}. Initialize it with "
            f"'git submodule update --init {PINNED_WAVE_TSE.as_posix()}'."
        )
    return script


def load_wave_tse_recon() -> Any:
    """Import the pinned wave-tse reconstruction module without running its CLI.

    The module imports its helpers as the top-level package ``utils`` of its
    own folder, so it is imported under its real name with that folder first
    on ``sys.path``; worker processes of the pinned ESPIRiT step can then
    import it too. A process that already holds another ``utils`` package
    cannot load it.

    Returns:
        The imported module.

    Raises:
        FileNotFoundError: If the submodule is not initialized.
        ImportError: If another ``utils`` package or another copy of the
            module is already imported.
    """

    script = wave_tse_recon_script()
    recon_root = script.parent
    loaded = sys.modules.get(_UPSTREAM_MODULE)
    if loaded is not None:
        if Path(getattr(loaded, "__file__", "")).resolve() != script:
            raise ImportError(f"Another copy of {_UPSTREAM_MODULE} is already imported.")
        return loaded
    foreign = sys.modules.get("utils")
    if foreign is not None:
        locations = [Path(item).resolve() for item in getattr(foreign, "__path__", [])]
        if recon_root / "utils" not in locations:
            raise ImportError(
                "Another top-level 'utils' package is already imported; run the Wave-TSE "
                "adapter in its own Python process."
            )
    if str(recon_root) in sys.path:
        sys.path.remove(str(recon_root))
    sys.path.insert(0, str(recon_root))
    return importlib.import_module(_UPSTREAM_MODULE)


def _load_json(path: Path) -> dict[str, Any]:
    """Load one JSON object.

    Args:
        path: Existing JSON file.

    Returns:
        Parsed mapping.

    Raises:
        ValueError: If the top-level value is not an object.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_folders(up: Any, root: Path) -> dict[str, Path]:
    """Return the typed artifact folders of an existing pinned output folder.

    Args:
        up: Pinned wave-tse module.
        root: Existing output folder.

    Returns:
        Mapping of ``arrays``, ``cache``, ``nifti``, ``figures``, ``reports``
        and ``logs`` to their paths; nothing is created.
    """

    return {name: root / name for name in up.ARTIFACT_FOLDERS}


@dataclass
class TseNormalContext:
    """Validated normal calibration of one measured Wave-TSE scan.

    Attributes:
        up: Pinned wave-tse module.
        scan: Header-only TWIX measurement.
        meta: Appended-calibration metadata.
        record_index: Record index of the calibration stream.
        basis: Coil-compression basis (coil, virtual coil).
        cal_encoding: Calibration trajectory evidence.
        encoding: Measured encoding tables.
        audit: Acquisition audit.
        psf_fit: Wave PSF coefficients, or ``None`` without Wave.
        manifest: Input manifest of the normal folder.
        standard_root: ``OUTPUT_ROOT/vccN``.
        folders: Typed folders of the normal reconstruction.
        calibration_folders: Typed folders of its calibration.
    """

    up: Any
    scan: Any
    meta: dict[str, Any]
    record_index: Any
    basis: np.ndarray
    cal_encoding: dict[str, np.ndarray]
    encoding: dict[str, np.ndarray]
    audit: dict[str, Any]
    psf_fit: dict[str, np.ndarray] | None
    manifest: dict[str, Any]
    standard_root: Path
    folders: dict[str, Path]
    calibration_folders: dict[str, Path]


def load_tse_normal_context(
    twix: str | Path,
    output_root: str | Path,
    seq: str | Path,
    *,
    virtual_coils: int = TSE_DEFAULT_VIRTUAL_COILS,
    peorder: str | Path | None = None,
) -> TseNormalContext:
    """Open the measured scan and load its completed normal calibration.

    The audit, coil basis, coil maps and Wave PSF fit are read from
    ``OUTPUT_ROOT/vccN/normal``, where the pinned command line wrote them;
    nothing is recomputed here. The single-band slice-mapping check is a
    separate step, :func:`verify_single_band_mapping`.

    Args:
        twix: Measured Wave-TSE TWIX file.
        output_root: User-selected reconstruction root.
        seq: Matching Pulseq file with the appended calibration.
        virtual_coils: Virtual-coil count of the ``vccN`` tree.
        peorder: Optional ``*_PEorder.mat`` sidecar; found beside the
            sequence otherwise.

    Returns:
        Validated normal context.

    Raises:
        FileNotFoundError: If the normal calibration is absent or incomplete.
        ValueError: If the normal folder belongs to other inputs or another
            calibration type, or a saved calibration result is invalid.
    """

    from scipy.io import loadmat

    up = load_wave_tse_recon()
    count = validate_virtual_coils(virtual_coils)
    standard_root = standard_variant_root(output_root, count)
    normal_dir = standard_root / "normal"
    manifest_path = normal_dir / "reports" / "input_manifest.json"
    hint = (
        "Run the normal audit and calibration into this root first "
        "(scripts/sample_tse_normal_recon.sh or scripts/sample_tse_retro_lr_recon.sh)."
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No normal Wave-TSE reconstruction at {normal_dir}. {hint}")
    manifest = _load_json(manifest_path)
    inputs = up.resolve_inputs(
        SimpleNamespace(
            tse_twix=Path(twix).expanduser(),
            tse_seq=Path(seq).expanduser(),
            tse_peorder=None if peorder is None else Path(peorder).expanduser(),
            calibration_twix=None,
        )
    )
    described = json.loads(json.dumps(up.json_ready(up.describe_inputs(inputs["tse"]))))
    if manifest.get("tse") != described:
        raise ValueError(
            f"The normal reconstruction at {normal_dir} was made from other TWIX, sequence "
            "or sidecar files than the ones given."
        )
    settings = manifest.get("calibration_settings", {})
    if settings.get("source") != APPENDED_CALIBRATION_SOURCE:
        raise ValueError(
            "Retrospective Wave-TSE cases need the calibration appended to the TSE; a "
            "separate mixed calibration is not supported."
        )
    if int(settings.get("virtual_coils", 0)) != count:
        raise ValueError(f"The normal calibration at {normal_dir} does not use {count} virtual coils.")

    folders = _artifact_folders(up, normal_dir)
    calibration_folders = _artifact_folders(up, normal_dir / "calibration")
    pe = loadmat(inputs["tse"]["peorder"], simplify_cells=True)
    meta = up.load_appended_metadata(pe)
    required = [
        calibration_folders["cache"] / "calibration_encoding.npz",
        calibration_folders["cache"] / "global_coil_basis.npy",
        folders["cache"] / "encoding.npz",
        folders["reports"] / "acquisition_audit.json",
    ]
    for physical in range(int(meta["Nslices"])):
        required.append(calibration_folders["cache"] / f"csm_slice_{physical:02d}.npy")
        required.append(calibration_folders["arrays"] / f"csm_diagnostics_{physical:02d}.npz")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"The normal calibration at {normal_dir} is incomplete ({len(missing)} files "
            f"missing, first: {missing[0]}). {hint}"
        )
    audit = _load_json(folders["reports"] / "acquisition_audit.json")
    with np.load(folders["cache"] / "encoding.npz", allow_pickle=False) as saved:
        encoding = {key: saved[key] for key in saved.files}
    with np.load(calibration_folders["cache"] / "calibration_encoding.npz", allow_pickle=False) as saved:
        cal_encoding = {key: saved[key] for key in saved.files}
    basis = np.load(calibration_folders["cache"] / "global_coil_basis.npy")

    psf_fit = None
    if audit["wave"]:
        fit_settings = manifest.get("settings", {})
        tag = up.psf_tag(
            fit_settings.get("psf_fit_range"),
            bool(fit_settings.get("psf_low_amplitude_c_fallback", False)),
            "yz" if up.wave_axes(audit)[1] else "y",
        )
        report_path = calibration_folders["reports"] / f"wave_coefficient_fit_{tag}.json"
        coefficient_path = calibration_folders["cache"] / f"wave_coefficients_{tag}.npz"
        if not report_path.is_file() or not coefficient_path.is_file():
            raise FileNotFoundError(f"No Wave PSF fit {tag} in the normal calibration. {hint}")
        if not _load_json(report_path).get("validation_passed", False):
            raise ValueError(f"The Wave PSF fit {tag} of the normal calibration did not pass: {report_path}")
        with np.load(coefficient_path, allow_pickle=False) as saved:
            psf_fit = {key: saved[key] for key in saved.files}

    scan = up.open_twix(inputs["tse"]["twix"])
    record_index = up.index_appended_stream(scan, meta)
    return TseNormalContext(
        up=up,
        scan=scan,
        meta=meta,
        record_index=record_index,
        basis=basis,
        cal_encoding=cal_encoding,
        encoding=encoding,
        audit=audit,
        psf_fit=psf_fit,
        manifest=manifest,
        standard_root=standard_root,
        folders=folders,
        calibration_folders=calibration_folders,
    )


def verify_single_band_mapping(context: TseNormalContext) -> None:
    """Run the pinned slice-mapping check of single-band data.

    The pinned check compares the stated slice order of the coil maps with the
    reversed one on the measured TSE slices. It writes its evidence into the
    normal folder once and validates the saved result afterwards; multiband
    data are checked by the calibration audit and need nothing here.

    Args:
        context: Normal calibration of the measured scan.

    Raises:
        ValueError: If the pinned check rejects the slice mapping.

    Side Effects:
        May write the mapping evidence of the pinned check below
        ``vccN/normal``.
    """

    if int(context.audit["MB"]) != 1:
        return
    context.up.verify_mb1_calibration_mapping(
        context.scan, context.basis, context.meta, context.calibration_folders,
        context.folders, context.encoding, context.cal_encoding, context.psf_fit, context.audit,
    )


def make_retro_group_loader(up: Any, case: TseRetroCase) -> Any:
    """Build the group data loader of a retrospective case.

    The loader has the signature of the pinned ``load_group_data``. It reads
    only the retained measured lines of the slice group, compresses them with
    the shared basis and places them at their PE index of the case grid.

    Args:
        up: Pinned wave-tse module (its ``read_records`` reads the samples).
        case: Retrospective case.

    Returns:
        Callable ``(scan, group, basis, encoding, nx_os, ny) -> (data, raw_sli)``
        with ``data`` complex64 (virtual coil, Nx_os, target Ny), zero on the
        lines outside the case lattice.
    """

    def load_group_data(
        scan: Any, group: int, basis: np.ndarray, encoding: Mapping[str, Any], nx_os: int, ny: int
    ) -> tuple[np.ndarray, int]:
        """Return the retained measured lines of one slice group on the case grid.

        Args:
            scan: Header-only TWIX measurement.
            group: Zero-based slice group.
            basis: Coil-compression basis (coil, virtual coil).
            encoding: Case encoding tables of :func:`retro_encoding`.
            nx_os: Oversampled readout size.
            ny: PE matrix size of the case grid.

        Returns:
            ``(data, raw_sli)``.

        Raises:
            ValueError: If the case grid, the measured lines and the case mask
                disagree, or the data are empty or nonfinite.
        """

        if int(ny) != case.target_ny:
            raise ValueError(f"Case {case.case_id} was asked for a {ny}-line grid.")
        sli = int(np.flatnonzero(np.asarray(encoding["mapping"]) == group)[0])
        stream = scan.image
        indices = np.flatnonzero(np.asarray(stream.Sli, int) == sli)
        target = np.asarray(stream.Lin, int)[indices] - case.crop_start
        wanted = np.flatnonzero(np.asarray(encoding["mask"])[group] > 0)
        keep = np.isin(target, wanted)
        if not np.array_equal(np.sort(target[keep]), wanted):
            raise ValueError(f"Measured lines of group {group} do not cover the lattice of {case.case_id}.")
        values = up.read_records(stream, indices[keep]) @ basis
        if not np.isfinite(values).all() or not np.any(values):
            raise ValueError(f"Empty or nonfinite measured group {group}")
        data = np.zeros((basis.shape[1], int(nx_os), int(ny)), np.complex64)
        data[:, :, target[keep]] = values.transpose(2, 0, 1)
        return data, sli

    return load_group_data


@contextlib.contextmanager
def retro_group_loader(up: Any, case: TseRetroCase) -> Iterator[None]:
    """Replace the pinned group data loader while a retrospective case is solved.

    Args:
        up: Pinned wave-tse module.
        case: Retrospective case.

    Yields:
        None; the pinned loader is restored afterwards, also on an error.
    """

    measured = up.load_group_data
    up.load_group_data = make_retro_group_loader(up, case)
    try:
        yield
    finally:
        up.load_group_data = measured


def low_resolution_stack_center(
    up: Any, scan: Any, audit: Mapping[str, Any], native_shape: Sequence[int], case: TseRetroCase
) -> list[float]:
    """Return the stack center that registers a low-resolution export to the native one.

    The pinned export places the center of the array at the stack center.
    The y = 0 voxel of a ky-centered image is half a voxel away from the
    array center, so two PE voxel sizes need two centers to describe the
    same anatomy. The result is verified against the native affine composed
    with :func:`native_pe_index_map`.

    Args:
        up: Pinned wave-tse module.
        scan: Header-only TWIX measurement (geometry source).
        audit: Acquisition audit of the measured scan.
        native_shape: Native volume shape (Nx, Ny, slices).
        case: Retrospective case.

    Returns:
        Scanner-coordinate stack center [mm] (sag, cor, tra) of the case export.

    Raises:
        ValueError: If the resulting affine does not reproduce the native
            voxel positions.
    """

    native_affine, _ = up.nifti_affine(scan, dict(audit), tuple(native_shape))
    scale, offset = native_pe_index_map(case)
    index_map = np.eye(4)
    index_map[1, 1], index_map[1, 3] = scale, offset
    expected = native_affine @ index_map

    case_shape = (int(native_shape[0]), case.target_ny, int(native_shape[2]))
    voxel = [float(audit["voxel_mm"][0]), case.pe_resolution_mm, float(audit["voxel_mm"][2])]
    center = np.asarray(audit["center_sct_mm"], float)

    def affine_for(center_sct: np.ndarray) -> np.ndarray:
        """Return the case affine for one stack center."""

        derived = dict(audit, voxel_mm=voxel, center_sct_mm=center_sct.tolist())
        return np.asarray(up.nifti_affine(scan, derived, case_shape)[0], float)

    # The translation is linear in the stack center: probe its Jacobian
    # instead of assuming the scanner-to-RAS convention.
    base = affine_for(center)
    jacobian = np.stack(
        [affine_for(center + unit)[:3, 3] - base[:3, 3] for unit in np.eye(3)], axis=1
    )
    # Rounded to nanometers: the case report and the export geometry are
    # compared exactly on a rerun, also on a host with another linear algebra.
    shifted = np.round(
        center + np.linalg.solve(jacobian, expected[:3, 3] - base[:3, 3]), REPORT_DECIMALS
    )
    if not np.allclose(affine_for(shifted), expected, rtol=0, atol=1e-4):
        raise ValueError(f"The export geometry of {case.case_id} does not register to the native grid.")
    return shifted.tolist()


def _validate_solver_settings(
    espirit_crop: float, max_iterations: int, tolerance: float, min_free_gib: float
) -> None:
    """Validate the solver settings shared by every retrospective case.

    Raises:
        ValueError: For a crop outside [0, 1), a nonpositive iteration budget,
            a tolerance outside (0, 1) or a negative free-space limit.
    """

    if not 0 <= float(espirit_crop) < 1:
        raise ValueError("--espirit-crop must lie in [0, 1).")
    if int(max_iterations) < 1:
        raise ValueError("--max-iterations must be positive.")
    if not 0 < float(tolerance) < 1:
        raise ValueError("--tolerance must lie in (0, 1).")
    if float(min_free_gib) < 0:
        raise ValueError("--min-free-gib must be nonnegative.")


def _ensure_case_encoding(up: Any, path: Path, encoding: Mapping[str, np.ndarray]) -> None:
    """Save the case encoding once and require a saved one to be identical.

    Args:
        up: Pinned wave-tse module.
        path: ``cache/encoding.npz`` of the case.
        encoding: Case encoding tables.

    Raises:
        ValueError: If the saved tables differ.
    """

    if not path.exists():
        up.save_npz(path, **encoding)
        return
    with np.load(path, allow_pickle=False) as saved:
        same = set(saved.files) == set(encoding) and all(
            np.array_equal(saved[key], encoding[key]) for key in encoding
        )
    if not same:
        raise ValueError(f"Existing case encoding differs: {path}")


def _prepare_low_resolution_maps(
    context: TseNormalContext,
    case: TseRetroCase,
    case_meta: Mapping[str, Any],
    case_dir: Path,
    csm_device: int,
    csm_workers: int,
) -> dict[str, Path]:
    """Estimate the coil maps of the low-resolution grid once.

    Args:
        context: Normal calibration.
        case: Low-resolution case.
        case_meta: Calibration metadata on the case grid.
        case_dir: Case folder; the maps go to its ``calibration`` subfolder.
        csm_device: SigPy device of ESPIRiT (-1 for CPU).
        csm_workers: Parallel CPU processes of ESPIRiT.

    Returns:
        Typed folders of the case calibration, holding
        ``cache/csm_slice_XX.npy``, ``arrays/csm_diagnostics_XX.npz`` and a
        byte-identical copy of the normal coil basis.

    Raises:
        ValueError: If the copied basis differs from the normal one or the
            pinned estimation rejects partial or invalid maps.
    """

    up = context.up
    folders = up.output_folders(case_dir / "calibration")
    source = context.calibration_folders["cache"] / "global_coil_basis.npy"
    copy = folders["cache"] / "global_coil_basis.npy"
    if not copy.exists():
        shutil.copyfile(source, copy)
    if _file_sha256(copy) != _file_sha256(source):
        raise ValueError(f"Coil basis of {case.case_id} differs from the normal calibration: {copy}")
    up.estimate_acs_maps(
        context.scan, context.record_index, case_meta, context.basis, folders, csm_device, csm_workers
    )
    return folders


def reconstruct_tse_retro_case(
    twix: str | Path,
    output_root: str | Path,
    seq: str | Path,
    *,
    grid: str,
    acceleration: int,
    virtual_coils: int = TSE_DEFAULT_VIRTUAL_COILS,
    espirit_crop: float = TSE_DEFAULT_ESPIRIT_CROP,
    lr_pe_resolution_mm: float = TSE_DEFAULT_LR_PE_RESOLUTION_MM,
    device: str = "cpu",
    csm_device: int = -1,
    csm_workers: int = 1,
    threads: int | None = None,
    max_iterations: int = TSE_DEFAULT_MAX_ITERATIONS,
    tolerance: float = TSE_DEFAULT_TOLERANCE,
    min_free_gib: float = TSE_DEFAULT_MIN_FREE_GIB,
    peorder: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare and reconstruct one retrospective Wave-TSE case.

    Args:
        twix: Measured Wave-TSE TWIX file, fully sampled along PE.
        output_root: Reconstruction root that holds ``vccN/normal``.
        seq: Matching Pulseq file with the appended calibration.
        grid: ``native`` or ``lin-low-resolution``.
        acceleration: Retrospective PE acceleration.
        virtual_coils: Virtual-coil count of the ``vccN`` tree.
        espirit_crop: ESPIRiT eigenvalue crop of the coil maps; 0 keeps the
            unit-RSS maps of the whole FOV.
        lr_pe_resolution_mm: Requested PE spacing of the low-resolution grid.
        device: Torch device of the solver (``cpu`` or ``cuda``).
        csm_device: SigPy device of the low-resolution ESPIRiT (-1 for CPU).
        csm_workers: Parallel CPU processes of that ESPIRiT.
        threads: CPU threads for PyTorch, or ``None`` for its default.
        max_iterations: CG-SENSE iteration budget per slice group.
        tolerance: Relative CG-SENSE residual tolerance.
        min_free_gib: Free space required below the case folder [GiB].
        peorder: Optional ``*_PEorder.mat`` sidecar.

    Returns:
        Summary with the case definition, the case folder, the solver tag and
        the NIfTI paths.

    Raises:
        FileNotFoundError: If the normal calibration is absent or incomplete.
        ValueError: If the inputs or settings do not match the normal folder
            or a saved case, the source is not fully sampled, or a pinned
            numerical gate fails.
        RuntimeError: If CUDA is requested but unavailable, or the disk is
            nearly full.

    Side Effects:
        Writes ``OUTPUT_ROOT/vccN/retro/<case>/{arrays,cache,nifti,figures,
        reports,logs}`` (and ``calibration`` for the low-resolution grid).
        Nothing is overwritten; a rerun with the same inputs and settings
        resumes from the saved checkpoints.
    """

    _validate_solver_settings(espirit_crop, max_iterations, tolerance, min_free_gib)
    if int(csm_workers) < 1 or (int(csm_workers) > 1 and int(csm_device) >= 0):
        raise ValueError("--csm-workers must be positive and needs --csm-device -1 when above 1.")
    context = load_tse_normal_context(
        twix, output_root, seq, virtual_coils=virtual_coils, peorder=peorder
    )
    up, meta, audit = context.up, context.meta, context.audit
    import torch

    if threads is not None:
        torch.set_num_threads(int(threads))
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    if int(audit.get("Ry", 0)) != 1 or audit.get("missing_final_adcs"):
        raise ValueError(
            f"Retrospective Wave-TSE cases need a fully sampled Ry 1 scan; this one has "
            f"Ry {audit.get('Ry')} and {len(audit.get('missing_final_adcs') or [])} missing ADCs."
        )
    nx, ny, nslices = int(meta["Nx"]), int(meta["Ny"]), int(meta["Nslices"])
    case = plan_tse_retro_case(
        grid,
        acceleration,
        multiband=int(audit["MB"]),
        ny=ny,
        fov_y_mm=float(meta["fov"][1]) * 1e3,
        lr_pe_resolution_mm=lr_pe_resolution_mm,
    )
    case_dir = context.standard_root / "retro" / case.case_id
    folders = up.output_folders(case_dir)
    up.start_log(folders)
    up.require_free_space(folders["arrays"], min_free_gib)
    up.record_source_digest(folders)
    adapter = {f"{TOOL.replace('.', '/')}.py": _file_sha256(Path(__file__).resolve())}
    adapter_key = hashlib.sha256(json.dumps(adapter, sort_keys=True).encode()).hexdigest()[:12]
    up.ensure_json(folders["reports"] / f"adapter_source_{adapter_key}.json", adapter)
    # After the Ry 1 gate and inside the case log: slice order of the coil maps.
    verify_single_band_mapping(context)

    # Encoding and geometry of the case grid.
    case_encoding = retro_encoding(context.encoding, case)
    low_resolution = case.grid == LOW_RESOLUTION_GRID
    case_meta = low_resolution_calibration_meta(meta, case) if low_resolution else meta
    center = (
        low_resolution_stack_center(up, context.scan, audit, (nx, ny, nslices), case)
        if low_resolution
        else list(audit["center_sct_mm"])
    )
    case_audit = json.loads(json.dumps(audit))
    case_audit["matrix"] = [nx, case.target_ny, nslices]
    case_audit["voxel_mm"] = [float(audit["voxel_mm"][0]), case.pe_resolution_mm, float(audit["voxel_mm"][2])]
    case_audit["center_sct_mm"] = center

    normal_cache = context.calibration_folders["cache"]
    report = {
        "format_version": 1,
        "tool": TOOL,
        "case": case.to_json(),
        "source": {
            "tse": context.manifest["tse"],
            "measured_multiband": int(audit["MB"]),
            "measured_ry": int(audit["Ry"]),
            "wave": bool(audit["wave"]),
            "measured_matrix": list(audit["matrix"]),
            "measured_voxel_mm": list(audit["voxel_mm"]),
        },
        "normal_calibration": {
            "virtual_coils": int(context.basis.shape[1]),
            "coil_basis_sha256": _file_sha256(normal_cache / "global_coil_basis.npy"),
            "calibration_encoding_sha256": _file_sha256(normal_cache / "calibration_encoding.npz"),
            "encoding_sha256": _file_sha256(context.folders["cache"] / "encoding.npz"),
            "wave_psf_coefficients_sha256": (
                None
                if context.psf_fit is None
                else {key: array_sha256(value) for key, value in sorted(context.psf_fit.items())}
            ),
        },
        "sampling": {
            "mask_kind": LINE_LATTICE_MASK_KIND,
            "construction": "measured PE lines of the case grid on one regular lattice; "
                            "no interpolation, forward simulation or calibration lines",
            "retained_line_count": int(case.target_lines.size),
            "full_grid_line_count": case.target_ny,
            "retained_source_lin": case.source_lines.tolist(),
            "mask_sha256": array_sha256(case_encoding["mask"]),
        },
        "inter_band_phase": inter_band_phase_pattern(case_encoding["phase"], case.target_lines),
        "geometry": {
            "matrix": case_audit["matrix"],
            "voxel_mm": case_audit["voxel_mm"],
            "center_sct_mm": center,
            "registration": "the export shares the voxel positions of the normal export"
            + (" (stack center moved by half the PE voxel-size difference)" if low_resolution else ""),
        },
        "wave_psf": "calibrated coefficients of the normal calibration, evaluated on the case PE grid",
        "coil_maps": (
            "3D-ACS ESPIRiT of the pinned implementation on the case PE grid (calibration/)"
            if low_resolution
            else "maps of the normal calibration"
        ),
        # Folder-wide solver settings, as in the input manifest of the pinned
        # command line; ESPIRiT crops are tagged and may share the folder.
        "solver": {
            "name": up.SOLVER_TAG,
            "max_iterations": int(max_iterations),
            "tolerance": float(tolerance),
        },
    }
    up.ensure_json(folders["reports"] / RETRO_CASE_REPORT, report)
    _ensure_case_encoding(up, folders["cache"] / "encoding.npz", case_encoding)
    calibration_folders = (
        _prepare_low_resolution_maps(context, case, case_meta, case_dir, int(csm_device), int(csm_workers))
        if low_resolution
        else context.calibration_folders
    )

    # Solve with the pinned group solver; only the data loader is the case's.
    tag = up.solver_tag(float(espirit_crop))
    if espirit_crop > 0:
        up.ensure_json(folders["reports"] / f"{tag}_settings.json", up.crop_settings(float(espirit_crop)))
    args = SimpleNamespace(
        device=str(device),
        max_iterations=int(max_iterations),
        tolerance=float(tolerance),
        min_free_gib=float(min_free_gib),
        espirit_crop=float(espirit_crop),
    )
    up.LOGGER.info(
        "Retrospective case %s: %d of %d PE lines, PE voxel %.4g mm; %s",
        case.case_id, case.target_lines.size, case.target_ny, case.pe_resolution_mm,
        report["inter_band_phase"]["summary"],
    )
    with retro_group_loader(up, case):
        image, group_reports = up.reconstruct_groups(
            context.scan, case_meta, context.basis, calibration_folders, folders, case_encoding,
            context.cal_encoding, context.psf_fit, case_audit, args,
        )
    up.export_volume(image, context.scan, case_audit, folders, tag)
    residuals = [float(item["relative_data_residual"]) for item in group_reports]
    iterations = [int(item["solver"].get("iterations", 0)) for item in group_reports]
    nifti = {part: f"nifti/{tag}_{part}.nii.gz" for part in ("magnitude", "phase")}
    completed = {
        "case_id": case.case_id,
        "groups": len(group_reports),
        "shape": list(image.shape),
        "voxel_size_mm": case_audit["voxel_mm"],
        "volume_sha256": _file_sha256(folders["arrays"] / f"{tag}_complex_physical_slices.npy"),
        "relative_data_residual_min_median_max": [min(residuals), float(np.median(residuals)), max(residuals)],
        "solver_iterations_min_median_max": [min(iterations), float(np.median(iterations)), max(iterations)],
        "espirit_crop": float(espirit_crop),
        "nifti": nifti,
    }
    up.ensure_json(folders["reports"] / f"{tag}_completed.json", completed)
    up.LOGGER.info("Retrospective case %s complete: %s", case.case_id, folders["nifti"] / f"{tag}_magnitude.nii.gz")
    return {
        "case": case.to_json(),
        "case_directory": str(case_dir),
        "tag": tag,
        "nifti": {part: str(case_dir / name) for part, name in nifti.items()},
    }
