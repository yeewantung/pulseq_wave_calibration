"""Collect validated Wave-TSE magnitude and phase NIfTIs without masking.

Sources are the typed output folders of the pinned wave-tse implementation:
``OUTPUT_ROOT/vccN/normal`` (an MB1 or MB2 scan) and
``OUTPUT_ROOT/vccN/retro/<case>`` (measured-multiband cases and, for an MB1
scan, synthetic MB2 cases). Every
solution of a folder carries a file tag (``lambda0``, ``lambda0_crop0p8``, an
L1 tag, ...) and is complete once ``reports/<tag>_completed.json`` exists; each
tag becomes one branch of the collection. The NIfTI files are copied byte for
byte, and one JSON sidecar per file states what the image is.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import tempfile
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np

from .bart_io import sha256_file
from .standard import STANDARD_VARIANT_PATTERN
from .tse import (
    RETRO_CASE_REPORT,
    SYNTHETIC_MB2_GRID,
    default_retro_case_specs,
    normal_geometry_id,
    pe_index_map,
)


COLLECTION_BUILDER = "wave_retro_lr.tse_nifti_collection"
NORMAL_LOCATION = Path("normal")
RETRO_LOCATION = Path("retro")
COMPLETED_SUFFIX = "_completed.json"
# Image part of the pinned export and its label in a collection file name.
IMAGE_PARTS = (("magnitude", "mag"), ("phase", "phase"))
AFFINE_TOLERANCE_MM = 1e-3


def build_tse_nifti_collection(
    output_root: str | Path,
    *,
    require_retro: bool = False,
) -> dict[str, Any]:
    """Copy complete Wave-TSE NIfTI sets into one unmasked collection.

    Args:
        output_root: Reconstruction root that holds ``vccN/normal`` and the
            optional ``vccN/retro/<case>`` folders.
        require_retro: Require the default retrospective batch of the
            measured multiband factor to be complete in every ``vccN`` tree
            (MB1: native and synthetic MB2 R 2, 3 and 4; MB2: native R 3 and
            5), and every started retrospective case to be complete.

    Returns:
        JSON-native collection manifest installed with the copied files.

    Raises:
        FileExistsError: If an existing collection is not owned by this builder
            or its manifested files have changed.
        FileNotFoundError: If required reconstruction outputs are absent, or a
            previously collected group can no longer be found.
        ValueError: If reports, NIfTIs or provenance are incomplete or
            inconsistent.

    Side Effects:
        Creates or atomically refreshes ``OUTPUT_ROOT/nifti_collection``. The
        reconstruction outputs are only read; no mask or masked derivative is
        generated.
    """

    source_root = Path(output_root).expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Wave-TSE reconstruction root does not exist: {source_root}")
    destination = source_root / "nifti_collection"
    previous_manifest = _validate_existing_collection(destination)

    variants = _discover_collection_variants(source_root, require_retro=require_retro)
    discovered_groups = {
        _group_id(variant["collection_id"], record["branch"], record["geometry_id"])
        for variant in variants
        for record in variant["sources"]
    }
    previous_groups = _previous_groups(previous_manifest)
    missing_previous = sorted(previous_groups - discovered_groups)
    if missing_previous:
        raise FileNotFoundError(
            "Previously collected Wave-TSE reconstruction groups are no longer "
            "discoverable; refusing to remove them during synchronization: "
            f"{missing_previous}."
        )

    staging = Path(tempfile.mkdtemp(prefix=".nifti_collection-", dir=source_root))
    try:
        # A temporary directory is private; the collection is as readable as its root.
        staging.chmod(stat.S_IMODE(source_root.stat().st_mode))
        variant_records: list[dict[str, Any]] = []
        flattened_cases: list[dict[str, Any]] = []
        for variant in variants:
            target = staging / variant["collection_id"]
            target.mkdir(parents=True)
            subtree = _materialize_variant(target, source_root, destination, variant)
            subtree_manifest = target / "manifest.json"
            _write_json(subtree_manifest, subtree)
            for case in subtree["cases"]:
                flattened_cases.append(dict(case, collection_id=variant["collection_id"]))
            variant_records.append(
                {
                    "collection_id": variant["collection_id"],
                    "kind": "standard_pca",
                    "collection_relative": variant["collection_id"],
                    "source_contract": variant["source_contract"],
                    "subtree_manifest": {
                        "path": str(subtree_manifest.relative_to(staging)),
                        "sha256": sha256_file(subtree_manifest),
                    },
                    "case_groups": sorted(
                        f"{record['branch']}:{record['geometry_id']}"
                        for record in variant["sources"]
                    ),
                }
            )
        owned_files = {
            str(path.relative_to(staging)): sha256_file(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "format_version": 1,
            "builder": COLLECTION_BUILDER,
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_output_root": str(source_root),
            "collection_directory": str(destination),
            "collection_layout": "vccN/original_nifti/<branch>/{normal,retro/<case>}",
            "variants": variant_records,
            "cases": flattened_cases,
            "case_branch_count": len(flattened_cases),
            "nifti_count": sum(len(record["files"]) for record in flattened_cases),
            "owned_files": owned_files,
            "synchronization": {
                "mode": "initial_build" if previous_manifest is None else "atomic_source_sync",
                "previous_case_groups": sorted(previous_groups),
                "discovered_case_groups": sorted(discovered_groups),
                "retained_case_groups": sorted(previous_groups & discovered_groups),
                "added_case_groups": sorted(discovered_groups - previous_groups),
                "no_longer_discovered_case_groups": missing_previous,
            },
            "scientific_scope": _scientific_scope(),
        }
        _write_json(staging / "manifest.json", manifest)
        _replace_owned_collection(staging, destination)
    except BaseException:
        # Also on an interrupt: no partial staging folder is left in the root.
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def collection_suffix(tag: str) -> str:
    """Return the file-name suffix of one reconstruction branch.

    Args:
        tag: File tag of the pinned implementation, such as ``lambda0_crop0p8``.

    Returns:
        ``WaveTSE`` followed by the tag in camel case (``WaveTSELambda0Crop0p8``).

    Raises:
        ValueError: If the tag holds no letter or digit.
    """

    tokens = [token for token in re.split(r"[^A-Za-z0-9]+", str(tag)) if token]
    if not tokens:
        raise ValueError(f"Invalid Wave-TSE reconstruction tag: {tag!r}")
    return "WaveTSE" + "".join(token[:1].upper() + token[1:] for token in tokens)


def collection_stem(geometry_id: str, wave: bool, part_label: str, tag: str) -> str:
    """Return the file stem of one collected NIfTI and its sidecar.

    Args:
        geometry_id: Case label, such as ``native_mb2xr3``.
        wave: Whether the readout carries Wave gradients.
        part_label: ``mag`` or ``phase``.
        tag: File tag of the reconstruction branch.

    Returns:
        Stem such as ``sub-native_mb2xr3_acq-wave_part-mag_WaveTSELambda0Crop0p8``.
    """

    acquisition = "wave" if wave else "cartesian"
    return f"sub-{geometry_id}_acq-{acquisition}_part-{part_label}_{collection_suffix(tag)}"


def _scientific_scope() -> dict[str, bool]:
    """Return the statement of what the collection does and does not contain."""

    return {
        "canonical_reconstruction_outputs_modified": False,
        "nifti_copied_byte_for_byte": True,
        "sidecars_generated_by_collection": True,
        "magnitude_and_wrapped_phase_included": True,
        "masking_applied": False,
        "masked_derivatives_generated": False,
        "quantitative_complex_arrays_copied": False,
    }


def _group_id(collection_id: str, branch: str, geometry_id: str) -> str:
    """Return the stable identifier of one collected variant/branch/geometry."""

    return f"{collection_id}:{branch}:{geometry_id}"


def _previous_groups(manifest: Mapping[str, Any] | None) -> set[str]:
    """Read the group identifiers of a previous collection.

    Args:
        manifest: Validated prior collection manifest, if present.

    Returns:
        Variant/branch/geometry identifiers.
    """

    if manifest is None:
        return set()
    return {
        _group_id(case["collection_id"], case["branch"], case["geometry_id"])
        for case in manifest.get("cases", [])
    }


def _discover_collection_variants(
    root: Path, *, require_retro: bool
) -> list[dict[str, Any]]:
    """Discover every ``vccN`` Wave-TSE source tree of a reconstruction root.

    Args:
        root: User-selected top-level reconstruction root.
        require_retro: Whether every tree must hold the default retrospective
            batch.

    Returns:
        Collection-variant records ordered by virtual-coil count.

    Raises:
        FileNotFoundError: If no tree holds a normal Wave-TSE reconstruction.
    """

    candidates = []
    for directory in root.iterdir():
        match = STANDARD_VARIANT_PATTERN.fullmatch(directory.name)
        if match is not None and directory.is_dir():
            candidates.append((int(match.group(1)), directory))
    variants = [
        _discover_variant(root, directory, count, require_retro=require_retro)
        for count, directory in sorted(candidates)
        if (directory / NORMAL_LOCATION / "reports" / "input_manifest.json").is_file()
    ]
    if not variants:
        raise FileNotFoundError(f"No vccN Wave-TSE reconstruction found in {root}.")
    return variants


def _discover_variant(
    root: Path, directory: Path, count: int, *, require_retro: bool
) -> dict[str, Any]:
    """Validate the complete normal and retrospective branches of one tree.

    Args:
        root: Top-level reconstruction root (for relative provenance paths).
        directory: ``OUTPUT_ROOT/vccN``.
        count: Virtual-coil count named by the directory.
        require_retro: Whether the default retrospective batch is required.

    Returns:
        Variant record with its validated ``sources`` and ``source_contract``.

    Raises:
        FileNotFoundError: If the normal reconstruction or a required
            retrospective case is absent or incomplete.
        ValueError: If a folder belongs to other inputs, another coil count or
            another geometry than it states.
    """

    normal_dir = directory / NORMAL_LOCATION
    manifest_path = normal_dir / "reports" / "input_manifest.json"
    audit_path = normal_dir / "reports" / "acquisition_audit.json"
    input_manifest = _load_json(manifest_path)
    virtual_coils = input_manifest.get("calibration_settings", {}).get("virtual_coils")
    if virtual_coils != count:
        raise ValueError(
            f"{directory.name}/normal was calibrated with {virtual_coils} virtual coils."
        )
    if not audit_path.is_file():
        raise FileNotFoundError(f"The normal Wave-TSE audit is missing: {audit_path}")
    audit = _load_json(audit_path)
    acquisition = _acquisition_record(audit, count)
    matrix = [int(value) for value in audit["matrix"]]
    voxel_mm = [float(value) for value in audit["voxel_mm"]]

    # Normal: the measured scan at its prospective acceleration.
    normal_tags = _completed_tags(normal_dir / "reports")
    if not normal_tags:
        raise FileNotFoundError(
            f"No completed normal Wave-TSE reconstruction in {normal_dir}; run "
            "scripts/sample_tse_normal_recon.sh first."
        )
    geometry_id = normal_geometry_id(audit["MB"], audit["Ry"])
    sources = [
        _validate_branch(
            normal_dir,
            tag,
            geometry_id=geometry_id,
            case_location=NORMAL_LOCATION,
            matrix=matrix,
            voxel_mm=voxel_mm,
            acquisition=dict(
                acquisition,
                pe_acceleration=int(audit["Ry"]),
                retrospective=False,
                synthetic_multiband=False,
            ),
            case=None,
        )
        for tag in normal_tags
    ]
    _require_shared_geometry(sources, geometry_id)
    normal_affine = np.asarray(sources[0]["affine"], float)

    # Retrospective cases derived from the same measured scan.
    basis_path = normal_dir / "calibration" / "cache" / "global_coil_basis.npy"
    basis_sha256 = sha256_file(basis_path) if basis_path.is_file() else None
    complete_cases: set[tuple[str, int]] = set()
    retro_root = directory / RETRO_LOCATION
    case_directories = (
        sorted(path for path in retro_root.iterdir() if path.is_dir())
        if retro_root.is_dir()
        else []
    )
    for case_dir in case_directories:
        report_path = case_dir / "reports" / RETRO_CASE_REPORT
        if not report_path.is_file():
            continue
        report = _load_json(report_path)
        case = _validate_retro_report(
            report, case_dir, input_manifest, audit, basis_sha256
        )
        tags = _completed_tags(case_dir / "reports")
        if not tags:
            if require_retro:
                raise FileNotFoundError(
                    f"Retrospective Wave-TSE case {case_dir.name} has no completed "
                    f"reconstruction in {case_dir}."
                )
            continue
        case_sources = [
            _validate_branch(
                case_dir,
                tag,
                geometry_id=case["case_id"],
                case_location=RETRO_LOCATION / case["case_id"],
                matrix=[int(value) for value in report["geometry"]["matrix"]],
                voxel_mm=[float(value) for value in report["geometry"]["voxel_mm"]],
                acquisition=dict(
                    acquisition,
                    multiband=int(case["multiband"]),
                    pe_acceleration=int(case["acceleration"]),
                    retrospective=True,
                    synthetic_multiband=case["grid"] == SYNTHETIC_MB2_GRID,
                ),
                case=report,
            )
            for tag in tags
        ]
        _require_shared_geometry(case_sources, case["case_id"])
        _require_registration(case_sources[0], normal_affine, case)
        sources.extend(case_sources)
        complete_cases.add((str(case["grid"]), int(case["acceleration"])))
    if require_retro:
        absent = [
            f"{grid} R{acceleration}"
            for grid, acceleration in default_retro_case_specs(int(audit["MB"]))
            if (grid, acceleration) not in complete_cases
        ]
        if absent:
            raise FileNotFoundError(
                f"{directory.name} has no complete retrospective Wave-TSE case for {absent}; "
                "run scripts/sample_tse_retro_lr_recon.sh first."
            )

    return {
        "collection_id": directory.name,
        "sources": sources,
        "source_contract": {
            "virtual_coils": count,
            "physical_coils": audit.get("physical_coils"),
            "measured_geometry_id": geometry_id,
            "acquisition": acquisition,
            "inputs": input_manifest.get("tse"),
            "calibration_settings": input_manifest.get("calibration_settings"),
            "input_manifest": str(manifest_path.relative_to(root)),
            "input_manifest_sha256": sha256_file(manifest_path),
            "acquisition_audit": str(audit_path.relative_to(root)),
            "acquisition_audit_sha256": sha256_file(audit_path),
            "coil_basis_sha256": basis_sha256,
        },
    }


def _acquisition_record(audit: Mapping[str, Any], virtual_coils: int) -> dict[str, Any]:
    """Return the measured-scan facts that every sidecar of a tree repeats.

    Args:
        audit: Acquisition audit of the pinned implementation.
        virtual_coils: Virtual-coil count of the tree.

    Returns:
        Multiband factor, measured acceleration, Wave axes, timing, measured
        matrix and voxel size, and the coil counts. A synthetic MB2 case
        replaces ``multiband`` by 2; ``measured_multiband`` stays that of the
        scan.
    """

    return {
        "multiband": int(audit["MB"]),
        "measured_multiband": int(audit["MB"]),
        "measured_pe_acceleration": int(audit["Ry"]),
        "wave": bool(audit["wave"]),
        "wave_y": bool(audit.get("wave_y", False)),
        "wave_z": bool(audit.get("wave_z", False)),
        "echo_time_s": audit.get("te_s"),
        "repetition_time_s": audit.get("tr_s"),
        "echo_spacing_s": audit.get("esp_s"),
        "measured_matrix": [int(value) for value in audit["matrix"]],
        "measured_voxel_size_mm": [float(value) for value in audit["voxel_mm"]],
        "physical_coils": audit.get("physical_coils"),
        "virtual_coils": int(virtual_coils),
    }


def _completed_tags(reports: Path) -> list[str]:
    """List the reconstruction tags that a reports folder marks as complete.

    Args:
        reports: ``reports`` folder of a normal or retrospective case.

    Returns:
        Sorted file tags with a ``<tag>_completed.json`` record.
    """

    if not reports.is_dir():
        return []
    return sorted(
        path.name[: -len(COMPLETED_SUFFIX)]
        for path in reports.glob(f"*{COMPLETED_SUFFIX}")
        if path.is_file() and len(path.name) > len(COMPLETED_SUFFIX)
    )


def _validate_retro_report(
    report: Mapping[str, Any],
    case_dir: Path,
    input_manifest: Mapping[str, Any],
    audit: Mapping[str, Any],
    basis_sha256: str | None,
) -> dict[str, Any]:
    """Check that a retrospective case belongs to the normal folder beside it.

    Args:
        report: ``reports/retro_case.json`` of the case.
        case_dir: Case folder.
        input_manifest: Input manifest of the normal folder.
        audit: Acquisition audit of the normal folder.
        basis_sha256: Digest of the normal coil basis, when it still exists.

    Returns:
        The case definition of the report.

    Raises:
        ValueError: If the case names another folder, another measured scan,
            another coil basis, a multiband factor that its kind does not
            give (synthetic MB2 needs an MB1 scan) or a geometry that its
            definition does not give.
    """

    case = dict(report.get("case", {}))
    if case.get("case_id") != case_dir.name:
        raise ValueError(f"Retrospective case report does not describe its folder: {case_dir}")
    source = report.get("source", {})
    if source.get("tse") != input_manifest.get("tse"):
        raise ValueError(
            f"Retrospective case {case_dir.name} was made from other inputs than the normal "
            "reconstruction beside it."
        )
    if int(source.get("measured_ry", 0)) != int(audit["Ry"]) or int(
        source.get("measured_multiband", 0)
    ) != int(audit["MB"]):
        raise ValueError(f"Retrospective case {case_dir.name} states another measured geometry.")
    synthetic = case.get("grid") == SYNTHETIC_MB2_GRID
    expected_multiband = 2 if synthetic else int(audit["MB"])
    if (
        int(case.get("multiband", 0)) != expected_multiband
        or int(case.get("source_multiband", audit["MB"])) != int(audit["MB"])
        or (synthetic and (int(audit["MB"]) != 1 or "synthetic_mb2" not in report))
    ):
        raise ValueError(
            f"Retrospective case {case_dir.name} states a multiband factor that its kind and "
            "the measured scan do not give."
        )
    recorded = report.get("normal_calibration", {}).get("coil_basis_sha256")
    if basis_sha256 is not None and recorded != basis_sha256:
        raise ValueError(
            f"Retrospective case {case_dir.name} was made with another coil basis than the "
            "normal calibration beside it."
        )
    matrix = [int(value) for value in audit["matrix"]]
    expected = [matrix[0], int(case["target_pe_matrix"]), matrix[2]]
    if (
        int(case["source_pe_matrix"]) != matrix[1]
        or [int(value) for value in report["geometry"]["matrix"]] != expected
    ):
        raise ValueError(f"Retrospective case {case_dir.name} states an inconsistent matrix.")
    return case


def _validate_branch(
    case_dir: Path,
    tag: str,
    *,
    geometry_id: str,
    case_location: Path,
    matrix: Sequence[int],
    voxel_mm: Sequence[float],
    acquisition: Mapping[str, Any],
    case: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate one completed reconstruction tag of one case folder.

    Args:
        case_dir: Normal or retrospective case folder.
        tag: File tag of the solution.
        geometry_id: Case label of the collection.
        case_location: Location of the case below ``vccN``.
        matrix: Expected volume shape (readout, PE, slice).
        voxel_mm: Expected voxel size [mm].
        acquisition: Acquisition record of the sidecars.
        case: ``retro_case.json`` of a retrospective case, ``None`` for the
            normal reconstruction.

    Returns:
        Source record with the validated NIfTI files, the shared shape and
        affine, and the report files that document the solution.

    Raises:
        FileNotFoundError: If a NIfTI or geometry report of the tag is absent.
        ValueError: If the reports, the saved complex volume and the NIfTIs
            disagree.
    """

    reports = case_dir / "reports"
    completed_path = reports / f"{tag}{COMPLETED_SUFFIX}"
    geometry_path = reports / f"{tag}_nifti_geometry.json"
    completed = _load_json(completed_path)
    if not geometry_path.is_file():
        raise FileNotFoundError(f"Missing NIfTI geometry report: {geometry_path}")
    geometry = _load_json(geometry_path)
    shape = [int(value) for value in completed["shape"]]
    if shape != [int(value) for value in matrix]:
        raise ValueError(f"Completed record and case geometry disagree on the shape: {completed_path}")
    if not np.allclose(completed["voxel_size_mm"], voxel_mm, rtol=0.0, atol=1e-6):
        raise ValueError(f"Completed record and case geometry disagree on the voxel size: {completed_path}")
    affine = np.asarray(geometry["affine_ras"], float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or geometry.get("readback_exact") is not True:
        raise ValueError(f"Invalid NIfTI geometry report: {geometry_path}")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.allclose(spacing, voxel_mm, rtol=0.0, atol=AFFINE_TOLERANCE_MM):
        raise ValueError(f"The NIfTI affine does not have the voxel size of the case: {geometry_path}")

    # The saved complex volume is optional evidence: check it when it is kept.
    volume = case_dir / "arrays" / f"{tag}_complex_physical_slices.npy"
    volume_verified = volume.is_file()
    if volume_verified and sha256_file(volume) != completed.get("volume_sha256"):
        raise ValueError(f"The complex volume changed after its completion record: {volume}")

    files = []
    for part, label in IMAGE_PARTS:
        nifti_path = case_dir / "nifti" / f"{tag}_{part}.nii.gz"
        if not nifti_path.is_file():
            raise FileNotFoundError(f"Missing Wave-TSE NIfTI: {nifti_path}")
        part_shape, part_affine = _validate_nifti(nifti_path, part)
        if list(part_shape) != shape or not np.allclose(
            part_affine, affine, rtol=0.0, atol=AFFINE_TOLERANCE_MM
        ):
            raise ValueError(f"NIfTI shape or affine differs from its geometry report: {nifti_path}")
        files.append({"image_part": part, "part_label": label, "source_nifti": nifti_path})

    # The pinned implementation states a nonzero crop in the completion record
    # (plain solutions) or only in the settings record (L1, water/fat); a tag
    # that states none was solved on the uncropped maps.
    settings_path = reports / f"{tag}_settings.json"
    espirit_crop = completed.get("espirit_crop")
    if espirit_crop is None:
        settings = _load_json(settings_path) if settings_path.is_file() else {}
        espirit_crop = settings.get("espirit_crop", 0.0)
    espirit_crop = float(espirit_crop)
    report_paths = {"completed": completed_path, "nifti_geometry": geometry_path}
    if settings_path.is_file():
        report_paths["settings"] = settings_path
    if case is not None:
        report_paths["retro_case"] = reports / RETRO_CASE_REPORT
    return {
        "geometry_id": geometry_id,
        "branch": tag,
        "case_location": case_location,
        "acquisition": dict(acquisition),
        "case": None if case is None else dict(case),
        "shape_xyz": shape,
        "voxel_size_mm": [float(value) for value in voxel_mm],
        "affine": affine.tolist(),
        "axis_codes": list(nib.aff2axcodes(affine)),
        "espirit_crop": espirit_crop,
        "groups": completed.get("groups"),
        "relative_data_residual_min_median_max": completed.get("relative_data_residual_min_median_max"),
        "volume_sha256": completed.get("volume_sha256"),
        "volume_sha256_verified": volume_verified,
        "files": files,
        "reports": report_paths,
    }


def _validate_nifti(path: Path, part: str) -> tuple[tuple[int, ...], np.ndarray]:
    """Validate one finite real three-dimensional NIfTI of the pinned export.

    Args:
        path: Source NIfTI path.
        part: ``magnitude`` or ``phase``.

    Returns:
        Image shape and affine matrix.

    Raises:
        ValueError: If the samples are not finite real 3D values in the range
            of the image part, or the affine is not finite.
    """

    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3 or np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError(f"The Wave-TSE collection needs finite real 3D NIfTI data: {path}")
    if not np.isfinite(image.affine).all():
        raise ValueError(f"The Wave-TSE collection needs a finite NIfTI affine: {path}")
    if part == "magnitude" and (data.min() < 0 or not np.any(data)):
        raise ValueError(f"Magnitude NIfTI is empty or negative: {path}")
    if part == "phase" and float(np.max(np.abs(data))) > math.pi + 1e-4:
        raise ValueError(f"Phase NIfTI exceeds the wrapped range: {path}")
    return tuple(int(value) for value in data.shape), np.asarray(image.affine, float)


def _require_shared_geometry(sources: Sequence[Mapping[str, Any]], geometry_id: str) -> None:
    """Require every branch of one case to share shape and affine.

    Args:
        sources: Validated branch records of one case.
        geometry_id: Case label used in the error.

    Raises:
        ValueError: If two branches of the case differ in NIfTI geometry.
    """

    reference = sources[0]
    for record in sources[1:]:
        if record["shape_xyz"] != reference["shape_xyz"] or not np.allclose(
            record["affine"], reference["affine"], rtol=0.0, atol=AFFINE_TOLERANCE_MM
        ):
            raise ValueError(f"Wave-TSE branches disagree on the NIfTI geometry of {geometry_id}.")


def _require_registration(
    source: Mapping[str, Any], normal_affine: np.ndarray, case: Mapping[str, Any]
) -> None:
    """Require a retrospective export to share the voxel positions of the normal one.

    A native-grid case has the affine of the normal export. A low-resolution
    case has it composed with the PE index map of the two centered grids.

    Args:
        source: Validated branch record of the case.
        normal_affine: Affine of the normal export.
        case: Case definition of ``retro_case.json``.

    Raises:
        ValueError: If the case export is not registered to the normal one.
    """

    scale, offset = pe_index_map(int(case["source_pe_matrix"]), int(case["target_pe_matrix"]))
    index_map = np.eye(4)
    index_map[1, 1], index_map[1, 3] = scale, offset
    expected = np.asarray(normal_affine, float) @ index_map
    if not np.allclose(source["affine"], expected, rtol=0.0, atol=AFFINE_TOLERANCE_MM):
        raise ValueError(
            f"Retrospective case {case['case_id']} is not registered to the normal export."
        )


def _sidecar(
    source: Mapping[str, Any],
    image_part: str,
    source_root: Path,
    nifti_source: Path,
    nifti_sha256: str,
) -> dict[str, Any]:
    """Build the JSON sidecar of one collected NIfTI.

    Args:
        source: Validated branch record.
        image_part: ``magnitude`` or ``phase``.
        source_root: Reconstruction root (for relative provenance paths).
        nifti_source: Source NIfTI that was copied.
        nifti_sha256: Digest shared by the source and the copy.

    Returns:
        JSON-native description of the image: case, branch, geometry,
        acquisition, solver evidence and source files.
    """

    case = source["case"]
    sidecar: dict[str, Any] = {
        "sequence": "Wave-TSE" if source["acquisition"]["wave"] else "TSE",
        "geometry_id": source["geometry_id"],
        "reconstruction_branch": source["branch"],
        "image_part": image_part,
        "units": "arbitrary" if image_part == "magnitude" else "rad",
        "matrix": source["shape_xyz"],
        "voxel_size_mm": source["voxel_size_mm"],
        "affine_ras": source["affine"],
        "axis_codes": source["axis_codes"],
        "interpolation": False,
        "masking_applied": False,
        **source["acquisition"],
        "espirit_crop": source["espirit_crop"],
        "slice_groups": source["groups"],
        "relative_data_residual_min_median_max": source["relative_data_residual_min_median_max"],
        "complex_volume_sha256": source["volume_sha256"],
        "complex_volume_sha256_verified": source["volume_sha256_verified"],
        "source_nifti": str(nifti_source.relative_to(source_root)),
        "source_nifti_sha256": nifti_sha256,
        "source_reports": {
            name: {
                "path": str(path.relative_to(source_root)),
                "sha256": sha256_file(path),
            }
            for name, path in sorted(source["reports"].items())
        },
    }
    if case is not None:
        sidecar["retrospective_case"] = case["case"]
        sidecar["retrospective_sampling"] = {
            key: case["sampling"][key]
            for key in ("mask_kind", "retained_line_count", "full_grid_line_count", "mask_sha256")
            if key in case.get("sampling", {})
        }
        sidecar["inter_band_phase"] = case.get("inter_band_phase")
        if "synthetic_mb2" in case:
            sidecar["synthetic_mb2"] = {
                key: case["synthetic_mb2"][key]
                for key in (
                    "pairing",
                    "physical_pairs_0based",
                    "band_separation_mm_min_max",
                    "caipi_shift_fraction_of_fov",
                    "caipi_convention",
                    "wave_axes",
                    "noise",
                )
                if key in case["synthetic_mb2"]
            }
    return sidecar


def _materialize_variant(
    target: Path,
    source_root: Path,
    destination: Path,
    variant: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy the validated sources of one tree and build its manifest.

    Args:
        target: Empty ``vccN`` folder of the staged collection.
        source_root: Reconstruction root (for relative provenance paths).
        destination: Final collection directory.
        variant: Variant record of :func:`_discover_variant`.

    Returns:
        JSON-native manifest of the ``vccN`` subtree; its paths are relative
        to ``target``.

    Raises:
        RuntimeError: If a copied NIfTI differs from its source.

    Side Effects:
        Copies the NIfTIs and writes their sidecars below
        ``target/original_nifti/<branch>/{normal,retro/<case>}``.
    """

    case_records: list[dict[str, Any]] = []
    owned_files: dict[str, str] = {}
    for source in variant["sources"]:
        leaf = target / "original_nifti" / str(source["branch"]) / Path(source["case_location"])
        leaf.mkdir(parents=True)
        file_records: list[dict[str, Any]] = []
        for item in source["files"]:
            nifti_source = Path(item["source_nifti"])
            stem = collection_stem(
                source["geometry_id"], source["acquisition"]["wave"], item["part_label"], source["branch"]
            )
            nifti_target = leaf / f"{stem}.nii.gz"
            sidecar_target = leaf / f"{stem}.json"
            shutil.copy2(nifti_source, nifti_target)
            nifti_hash = sha256_file(nifti_target)
            if nifti_hash != sha256_file(nifti_source):
                raise RuntimeError(f"Wave-TSE NIfTI copy hash mismatch: {nifti_source}")
            _write_json(
                sidecar_target,
                _sidecar(source, item["image_part"], source_root, nifti_source, nifti_hash),
            )
            sidecar_hash = sha256_file(sidecar_target)
            owned_files[str(nifti_target.relative_to(target))] = nifti_hash
            owned_files[str(sidecar_target.relative_to(target))] = sidecar_hash
            file_records.append(
                {
                    "image_part": item["image_part"],
                    "shape_xyz": source["shape_xyz"],
                    "source_nifti": str(nifti_source.relative_to(source_root)),
                    "source_nifti_sha256": nifti_hash,
                    "collection_nifti": str(nifti_target.relative_to(target)),
                    "collection_sidecar": str(sidecar_target.relative_to(target)),
                    "collection_sidecar_sha256": sidecar_hash,
                }
            )
        case_records.append(
            {
                "geometry_id": source["geometry_id"],
                "branch": source["branch"],
                "case_location": Path(source["case_location"]).as_posix(),
                "retrospective": source["case"] is not None,
                "pe_acceleration": source["acquisition"]["pe_acceleration"],
                "multiband": source["acquisition"]["multiband"],
                "synthetic_multiband": source["acquisition"]["synthetic_multiband"],
                "shape_xyz": source["shape_xyz"],
                "voxel_size_mm": source["voxel_size_mm"],
                "espirit_crop": source["espirit_crop"],
                "source_reports": {
                    name: str(path.relative_to(source_root))
                    for name, path in sorted(source["reports"].items())
                },
                "files": file_records,
            }
        )
    return {
        "format_version": 1,
        "builder": COLLECTION_BUILDER,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_output_root": str(source_root),
        "collection_directory": str(destination / variant["collection_id"]),
        "collection_id": variant["collection_id"],
        "source_contract": variant["source_contract"],
        "scientific_scope": _scientific_scope(),
        "case_branch_count": len(case_records),
        "nifti_count": sum(len(record["files"]) for record in case_records),
        "cases": case_records,
        "owned_files": owned_files,
    }


def _load_json(path: Path) -> dict[str, Any]:
    """Load and validate one JSON object.

    Args:
        path: Existing JSON path.

    Returns:
        Parsed top-level mapping.

    Raises:
        ValueError: If the top-level JSON value is not an object.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one deterministic JSON object.

    Args:
        path: Destination JSON path inside the staging directory.
        payload: JSON-compatible mapping.

    Side Effects:
        Creates or replaces ``path``.
    """

    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_existing_collection(collection: Path) -> dict[str, Any] | None:
    """Validate and return an intact collection owned by this builder.

    Args:
        collection: Intended ``OUTPUT_ROOT/nifti_collection`` directory.

    Returns:
        Validated prior manifest, or ``None`` when no collection exists.

    Raises:
        FileExistsError: If the path is not a directory, is unmanifested, was
            built by another utility, or differs from its owned-file hashes.
    """

    if not collection.exists() and not collection.is_symlink():
        return None
    if collection.is_symlink() or not collection.is_dir():
        raise FileExistsError(f"Refusing to replace non-directory collection: {collection}")
    manifest_path = collection / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileExistsError(f"Existing collection is not owned by the Wave-TSE tool: {collection}")
    manifest = _load_json(manifest_path)
    if manifest.get("builder") != COLLECTION_BUILDER:
        raise FileExistsError(f"Existing collection has a different builder: {collection}")
    owned = manifest.get("owned_files")
    if not isinstance(owned, Mapping) or not owned:
        raise FileExistsError("Existing Wave-TSE collection manifest has no owned-file hashes.")
    expected_paths = {"manifest.json", *(str(path) for path in owned)}
    actual_paths = {
        str(path.relative_to(collection))
        for path in collection.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual_paths != expected_paths:
        raise FileExistsError(
            f"Existing Wave-TSE collection has added or missing files: {collection}"
        )
    for relative_path, expected_hash in owned.items():
        path = collection / str(relative_path)
        if path.is_symlink() or not path.is_file():
            raise FileExistsError(f"Existing Wave-TSE collection file is invalid: {path}")
        if sha256_file(path) != str(expected_hash):
            raise FileExistsError(
                f"Existing Wave-TSE collection file changed since its manifest: {path}"
            )
    return manifest


def _replace_owned_collection(staging: Path, collection: Path) -> None:
    """Install a staged collection atomically while keeping a rollback copy.

    Args:
        staging: Complete new collection beside ``collection``.
        collection: Final ``OUTPUT_ROOT/nifti_collection`` path.

    Side Effects:
        Replaces only a collection already validated as owned by this builder.
        The old tree stays as a temporary sibling until installation succeeds;
        if it cannot be removed afterwards, a ``RuntimeWarning`` names it and
        the installed collection stays valid.
    """

    if not collection.exists():
        os.replace(staging, collection)
        return
    backup = collection.with_name(f".{collection.name}-backup-{uuid.uuid4().hex}")
    os.replace(collection, backup)
    try:
        os.replace(staging, collection)
    except BaseException:
        os.replace(backup, collection)
        raise
    # The new collection is installed; a file that is still open elsewhere
    # (for example on NFS) may keep the old tree from being removed.
    try:
        shutil.rmtree(backup)
    except OSError as error:
        warnings.warn(
            f"The new collection is installed, but the previous one could not be removed "
            f"({error}); delete it manually: {backup}",
            RuntimeWarning,
            stacklevel=2,
        )
