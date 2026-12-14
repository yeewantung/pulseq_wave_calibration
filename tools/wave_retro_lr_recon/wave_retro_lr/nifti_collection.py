"""Build canonical MPRAGE NIfTI collections with optional head masking."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    label,
)

from .bart_io import sha256_file
from .reconstruction_state import validate_completed_reconstruction_manifest
from .standard import (
    validate_prepared_artifact_records,
    validate_standard_pca_manifest,
)


COLLECTION_BUILDER = "wave_retro_lr.nifti_collection"
RECONSTRUCTION_BRANCHES = ("fista_r0", "optimal_wavelet")
MASK_BRANCH_PREFERENCE = (
    "rovir_optimal_wavelet",
    "rovir_fista_r0",
    "wavelet_selected_vcc24",
    # A standard tree holds one whitening state, so at most one of the two
    # selected VCC24 branches exists in a variant.
    "wavelet_selected_prewhitened_vcc24",
    "wavelet_prewhitening_unvalidated",
    "wavelet_candidate",
    "wavelet_transferred_vcc12",
    "optimal_wavelet",
    "fista_r0",
)
REQUIRED_RETRO_CASES = (
    "native_r3x2",
    "lr_x_1p5mm_r3x2",
    "lr_y_1p5mm_r3x2",
    "lr_xy_1p25mm_r3x2",
)
OPTIONAL_RETRO_CASES = (
    "native_r3x3",
)
STANDARD_DEFAULT_RETRO_CASES = (
    "native_r3x2",
    "lr_y_1p5mm_r3x2",
    "native_r3x3",
)
RETRO_CASES = (*REQUIRED_RETRO_CASES, *OPTIONAL_RETRO_CASES)


@dataclass(frozen=True)
class HeadMaskParameters:
    """Configure conservative whole-head foreground extraction.

    Attributes:
        relative_threshold: Minimum foreground threshold as a fraction of the
            smoothed positive-voxel 99th percentile.
        core_relative_threshold: Higher relative threshold used to identify a
            trusted central head component for optional distance-limited growth.
        maximum_growth_distance_mm: Maximum physical distance that low-threshold
            foreground may extend beyond the trusted core; zero disables this
            constraint.
        background_mad_multiplier: Robust boundary-noise multiplier added to
            the boundary median.
        smoothing_mm: Gaussian smoothing standard deviation in millimetres.
        boundary_width_mm: Physical width of the boundary shell used to
            estimate background noise.
        opening_radius_mm: Physical radius used to remove narrow foreground
            bridges and protrusions before connected-component selection.
        closing_radius_mm: Physical radius used to connect nearby head tissue.
        dilation_radius_mm: Physical radius added after hole filling so the
            mask conservatively retains the outer head surface.
    """

    relative_threshold: float = 0.02
    core_relative_threshold: float = 0.05
    maximum_growth_distance_mm: float = 12.0
    background_mad_multiplier: float = 6.0
    smoothing_mm: float = 1.0
    boundary_width_mm: float = 5.0
    opening_radius_mm: float = 0.0
    closing_radius_mm: float = 1.5
    dilation_radius_mm: float = 0.0


def build_mprage_nifti_collection(
    output_root: str | Path,
    *,
    require_retro: bool = False,
    include_head_mask: bool = False,
    parameters: HeadMaskParameters | None = None,
) -> dict[str, Any]:
    """Create preferred-magnitude MPRAGE trees and optional masked derivatives.

    Args:
        output_root: Reconstruction root containing branch-specific normal and,
            when available, retrospective canonical NIfTI directories.
        require_retro: Whether at least one collected variant must provide its
            complete retrospective case contract. Normal-only variants remain
            additive when another standard or ROVir variant satisfies the gate.
        include_head_mask: Whether to generate whole-head masks and masked
            presentation derivatives. The default stores original NIfTIs only.
        parameters: Optional whole-head mask extraction parameters, used only
            when ``include_head_mask`` is true.

    Returns:
        JSON-native collection manifest written below ``nifti_collection``.

    Raises:
        FileNotFoundError: If required canonical NIfTI inputs are absent.
        FileExistsError: If an existing collection is not owned by this tool.
        ValueError: If NIfTIs, sidecars, mask parameters, or grids are invalid.

    Side Effects:
        Replaces a prior tool-owned ``nifti_collection`` atomically after the
        complete replacement has been built in a sibling staging directory.
        Canonical reconstruction outputs are never modified. Complete metal
        pairs replace matched same-VCC cases without renaming. Otherwise,
        source-bound N4 magnitudes are preferred and phase stays canonical.
        Every selection is recorded with exact provenance in the manifest.
    """
    root = Path(output_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Reconstruction output root does not exist: {root}")
    mask_parameters = parameters or HeadMaskParameters()
    if include_head_mask:
        _validate_parameters(mask_parameters)

    collection = root / "nifti_collection"
    previous_manifest = _validate_existing_collection(collection)
    previous_owned = (
        set(_manifest_owned_files(previous_manifest))
        if previous_manifest is not None
        else set()
    )
    previous_had_head_mask_outputs = any(
        path.startswith("head_masked_nifti/")
        or "/head_masked_nifti/" in path
        or path.startswith("masks/")
        or "/masks/" in path
        for path in previous_owned
    )
    previous_storage = (
        previous_manifest.get("storage_policy", {})
        if previous_manifest is not None
        else {}
    )
    previous_head_policy = (
        previous_storage.get("head_mask_outputs", {})
        if isinstance(previous_storage, dict)
        else {}
    )
    historical_head_mask_outputs_removed = bool(
        isinstance(previous_head_policy, dict)
        and previous_head_policy.get("historical_outputs_removed", False)
    ) or (previous_had_head_mask_outputs and not include_head_mask)
    variants = _discover_collection_variants(root, previous_manifest=previous_manifest)
    from .metal_collection import reject_metal_downgrade
    reject_metal_downgrade(previous_manifest, variants)
    retro_requirement = _validate_collection_retro_requirement(
        variants, required=require_retro
    )
    discovered_groups = {
        f"{variant['collection_id']}:{branch}:{case}"
        for variant in variants
        for branch, cases in variant["sources"].items()
        for case in cases
    }
    previous_groups = _previous_variant_groups(previous_manifest)
    legacy_rovir_migrations = _legacy_rovir_group_migrations(
        previous_groups, discovered_groups
    )
    migrated_previous = set(legacy_rovir_migrations)
    migrated_discovered = set(legacy_rovir_migrations.values())
    missing_previous = sorted(
        previous_groups - discovered_groups - migrated_previous
    )
    if missing_previous:
        raise FileNotFoundError(
            "Previously collected reconstruction groups are no longer discoverable; "
            f"refusing to remove them during synchronization: {missing_previous}."
        )

    staging = Path(tempfile.mkdtemp(prefix=".nifti_collection-", dir=root))
    try:
        variant_records: list[dict[str, Any]] = []
        flattened_cases: list[dict[str, Any]] = []
        for variant in variants:
            target = staging / variant["collection_relative"]
            target.mkdir(parents=True, exist_ok=True)
            branch_sources = variant["sources"]
            normal_branches = [
                branch for branch, cases in branch_sources.items() if "normal" in cases
            ]
            mask_branch: str | None = None
            normal_magnitude: Path | None = None
            head_mask: nib.Nifti1Image | None = None
            mask_details: dict[str, Any] | None = None
            if include_head_mask:
                mask_branch = next(
                    branch
                    for branch in (*MASK_BRANCH_PREFERENCE, *normal_branches)
                    if branch in normal_branches
                )
                normal_magnitude = _select_normal_magnitude(
                    branch_sources[mask_branch]["normal"]
                )
                preferred = variant.get("pair_overrides", {}).get(str(normal_magnitude))
                if preferred is not None:
                    normal_magnitude = preferred["nifti"]
                normal_image, _ = _load_validated_nifti(normal_magnitude)
                head_mask, mask_details = create_whole_head_mask(
                    normal_image, mask_parameters
                )
            subtree = _materialize_collection(
                target,
                root,
                branch_sources,
                mask_branch,
                normal_magnitude,
                head_mask,
                mask_parameters,
                mask_details,
                variant["sampling_class"],
                include_head_mask=include_head_mask,
                pair_overrides=variant.get("pair_overrides"),
            )
            subtree["collection_id"] = variant["collection_id"]
            subtree["source_contract"] = variant["source_contract"]
            for case in subtree["cases"]:
                case["collection_id"] = variant["collection_id"]
                run_key = f"{case['branch']}:{case['case']}"
                if run_key in variant["run_manifests"]:
                    case["reconstruction_manifest"] = variant["run_manifests"][run_key]
                flattened_cases.append(case)
            relative = Path(variant["collection_relative"])
            if relative != Path("."):
                subtree_manifest = target / "manifest.json"
                _write_json(subtree_manifest, subtree)
                manifest_record = {
                    "path": str(subtree_manifest.relative_to(staging)),
                    "sha256": sha256_file(subtree_manifest),
                }
            else:
                manifest_record = None
            variant_records.append(
                {
                    "collection_id": variant["collection_id"],
                    "kind": variant["kind"],
                    "collection_relative": str(relative),
                    "source_contract": variant["source_contract"],
                    "subtree_manifest": manifest_record,
                    "case_groups": sorted(
                        f"{branch}:{case}"
                        for branch, cases in branch_sources.items()
                        for case in cases
                    ),
                    "head_mask": subtree["head_mask"],
                    "scientific_scope": subtree["scientific_scope"],
                }
            )
        n4_selected_count = sum(
            int(record["scientific_scope"]["n4_bias_corrected_magnitude_count"])
            for record in variant_records
        )
        metal_selected_count = sum(
            record["scientific_scope"]["metal_csm_selected_image_count"]
            for record in variant_records
        )
        owned_files = {
            str(path.relative_to(staging)): sha256_file(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "format_version": 8,
            "builder": COLLECTION_BUILDER,
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "collection_layout": "one top-level collection with legacy, vccN, and rovir variants",
            "variants": variant_records,
            "cases": flattened_cases,
            "owned_files": owned_files,
            "storage_policy": {
                "collection_payload": (
                    "original_and_head_masked_nifti"
                    if include_head_mask
                    else "original_nifti_only"
                ),
                "head_mask_outputs": {
                    "default": "omitted",
                    "requested": include_head_mask,
                    "status": "generated" if include_head_mask else "omitted_by_policy",
                    "removed_during_this_sync": (
                        previous_had_head_mask_outputs and not include_head_mask
                    ),
                    "historical_outputs_removed": historical_head_mask_outputs_removed,
                },
                "magnitude_selection": {
                    "default": "prefer_complete_metal_pair_else_source_bound_n4_magnitude_else_canonical",
                    "filenames_mark_n4": False,
                    "metadata_records_n4_provenance": True,
                    "n4_bias_corrected_magnitude_count": n4_selected_count,
                    "phase_selection": "matched_metal_phase_when_selected_else_canonical_unmodified",
                },
                "metal_csm_selection": {
                    "default": "prefer_complete_same_vcc_case_method",
                    "selected_image_count": metal_selected_count,
                    "existing_collection_names_preserved": True,
                    "source_reconstructions_modified": False,
                    "ordinary_n4_not_applied_to_metal": True,
                },
            },
            "retro_requirement": retro_requirement,
            "synchronization": {
                "mode": "initial_build" if previous_manifest is None else "atomic_source_sync",
                "previous_case_groups": sorted(previous_groups),
                "discovered_case_groups": sorted(discovered_groups),
                "retained_case_groups": sorted(previous_groups & discovered_groups),
                "added_case_groups": sorted(
                    discovered_groups - previous_groups - migrated_discovered
                ),
                "legacy_rovir_layout_migrations": legacy_rovir_migrations,
                "rovir_replacements": [],
                "no_longer_discovered_case_groups": missing_previous,
            },
        }
        # Preserve the established top-level fields when a historical VCC=12
        # tree is present. New variants still carry independent subtree masks.
        legacy = next(
            (
                record
                for record in variant_records
                if record["collection_id"] == "legacy_vcc12"
            ),
            None,
        )
        if legacy is not None:
            manifest["head_mask"] = legacy["head_mask"]
            manifest["scientific_scope"] = {
                "canonical_reconstruction_outputs_modified": False,
                "canonical_phase_niftis_copied_byte_for_byte": metal_selected_count == 0,
                "canonical_magnitude_niftis_copied_byte_for_byte": (
                    n4_selected_count == 0 and metal_selected_count == 0
                ),
                "original_niftis_copied_byte_for_byte": n4_selected_count == 0 and metal_selected_count == 0,
                "n4_bias_corrected_magnitudes_preferred_when_available": True,
                "n4_bias_corrected_magnitude_count": n4_selected_count,
                "metal_csm_selected_image_count": metal_selected_count,
                "head_mask_outputs_generated": include_head_mask,
                "same_whole_head_mask_applied_to_all_branches": include_head_mask,
                "standard_variants_and_rovir_are_additive": True,
            }
        _write_json(staging / "manifest.json", manifest)
        _replace_owned_collection(staging, collection)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def _discover_collection_variants(root: Path, previous_manifest: dict | None = None) -> list[dict[str, Any]]:
    """Discover legacy, count-specific, and canonical ROVir source trees.

    Args:
        root: User-selected reconstruction root.
        previous_manifest: Validated prior collection, used to retain names after source pruning.
    Returns:
        Ordered source-tree records ready for independent materialization.

    Raises:
        FileNotFoundError: If no complete normal source tree is discoverable.
        ValueError: If a ``vccN`` directory records another Ncc or changed
            preparation/reconstruction provenance.
    """

    variants: list[dict[str, Any]] = []
    legacy_normal = root / "normal" / "nifti"
    if legacy_normal.is_dir():
        sampling_class = _read_sampling_class(root)
        sources = _discover_case_sources(
            root,
            sampling_class=sampling_class,
            require_retro=False,
            required_case_ids=REQUIRED_RETRO_CASES,
            include_rovir=False,
        )
        normal_manifest = root / "normal" / "bart_inputs" / "manifest.json"
        source_manifest = (
            {
                "source_manifest": str(normal_manifest.relative_to(root)),
                "source_manifest_sha256": sha256_file(normal_manifest),
                "noise_prewhitening": _noise_prewhitening_summary(
                    _load_json(normal_manifest)
                ),
            }
            if normal_manifest.is_file()
            else {
                "source_manifest": None,
                "source_manifest_sha256": None,
                "legacy_manifest_unavailable": True,
                "noise_prewhitening": _noise_prewhitening_summary(None),
            }
        )
        variants.append(
            {
                "collection_id": "legacy_vcc12",
                "kind": "legacy_standard_pca",
                "collection_relative": Path("."),
                "sampling_class": sampling_class,
                "sources": sources,
                "run_manifests": {},
                "source_contract": {
                    "historical_root_level_vcc12": True,
                    **source_manifest,
                    "relabeled_or_modified": False,
                },
            }
        )

    count_variants = []
    for directory in root.iterdir():
        match = re.fullmatch(r"vcc([1-9][0-9]*)", directory.name)
        if match is None or not directory.is_dir():
            continue
        count_variants.append((int(match.group(1)), directory))
    for count, directory in sorted(count_variants):
        normal_manifest = directory / "normal" / "bart_inputs" / "manifest.json"
        normal_nifti = directory / "normal" / "nifti"
        metal_present = (root/f"vcc{count}_metal_csm").is_dir()
        if not normal_manifest.is_file() or (not normal_nifti.is_dir() and not metal_present):
            continue
        payload = _load_json(normal_manifest)
        compression = validate_standard_pca_manifest(
            payload, count, variant_name=directory.name
        )
        validate_prepared_artifact_records(
            normal_manifest.parent, payload.get("output_artifacts", {})
        )
        sampling_class = _read_sampling_class(directory)
        sources = _discover_case_sources(
            directory,
            sampling_class=sampling_class,
            require_retro=False,
            required_case_ids=STANDARD_DEFAULT_RETRO_CASES,
            include_rovir=False,
            allow_missing_normal=metal_present,
        )
        run_manifests = _validate_standard_run_manifests(directory, sources, count)
        variants.append(
            {
                "collection_id": directory.name,
                "kind": "standard_pca",
                "collection_relative": Path(directory.name),
                "sampling_class": sampling_class,
                "sources": sources,
                "run_manifests": run_manifests,
                "source_contract": {
                    "virtual_coils": count,
                    "physical_coils": int(compression["physical_coils"]),
                    "retained_energy": float(compression["retained_energy"]),
                    "compression_basis": dict(compression["basis"]),
                    "geometry": payload.get("geometry"),
                    "source": payload.get("source"),
                    "source_manifest": str(normal_manifest.relative_to(root)),
                    "source_manifest_sha256": sha256_file(normal_manifest),
                    "noise_prewhitening": _noise_prewhitening_summary(payload),
                },
            }
        )

    rovir_manifest = root / "normal" / "rovir" / "manifest.json"
    if rovir_manifest.is_file() and (root / "normal" / "rovir" / "nifti").is_dir():
        sampling_class, sampling_record = _read_rovir_sampling_class(root)
        sources = _discover_rovir_sources(root)
        variants.append(
            {
                "collection_id": "rovir",
                "kind": "canonical_rovir",
                "collection_relative": Path("rovir"),
                "sampling_class": sampling_class,
                "sources": sources,
                "run_manifests": {},
                "source_contract": {
                    "canonical_rovir_manifest": str(rovir_manifest.relative_to(root)),
                    "canonical_rovir_manifest_sha256": sha256_file(rovir_manifest),
                    "sampling_class_record": sampling_record,
                    "independent_of_standard_pca_counts": True,
                },
            }
        )
    from .metal_collection import merge_metal
    merge_metal(root, variants, previous_manifest)
    for variant in variants:
        if not any("normal" in cases for cases in variant["sources"].values()):
            raise FileNotFoundError(f"No complete normal branch for {variant['collection_id']}")
    if not variants:
        raise FileNotFoundError(
            f"No complete legacy, vccN, or canonical ROVir MPRAGE outputs found in {root}."
        )
    return variants


def _validate_collection_retro_requirement(
    variants: list[dict[str, Any]], *, required: bool
) -> dict[str, Any]:
    """Require one complete retro variant while retaining normal-only variants.

    Args:
        variants: Discovered legacy, count-specific, and ROVir source records.
        required: Whether the caller requested a complete retrospective set.

    Returns:
        JSON-native validation record identifying complete variants and each
        variant's contract-specific missing cases.

    Raises:
        FileNotFoundError: If required and no single variant satisfies its
            retrospective geometry contract.
        ValueError: If a variant record is malformed or has an unknown kind.
    """

    assessments: list[dict[str, Any]] = []
    complete_variants: list[str] = []
    for variant in variants:
        collection_id = variant.get("collection_id")
        kind = variant.get("kind")
        sources = variant.get("sources")
        if not isinstance(collection_id, str) or not isinstance(sources, dict):
            raise ValueError("Collection variant has an invalid retrospective contract.")
        if kind == "legacy_standard_pca":
            required_cases = REQUIRED_RETRO_CASES
        elif kind in {"standard_pca", "canonical_rovir"}:
            required_cases = STANDARD_DEFAULT_RETRO_CASES
        else:
            raise ValueError(f"Unsupported collection variant kind: {kind!r}")
        available_cases = {
            case
            for cases in sources.values()
            if isinstance(cases, dict)
            for case in cases
            if case != "normal"
        }
        missing_cases = [case for case in required_cases if case not in available_cases]
        complete = not missing_cases
        if complete:
            complete_variants.append(collection_id)
        assessments.append(
            {
                "collection_id": collection_id,
                "kind": kind,
                "required_cases": list(required_cases),
                "available_cases": sorted(available_cases),
                "missing_cases": missing_cases,
                "complete": complete,
            }
        )
    if required and not complete_variants:
        details = "; ".join(
            f"{record['collection_id']} missing {record['missing_cases']}"
            for record in assessments
        )
        raise FileNotFoundError(
            "No collection variant provides a complete required retrospective set: "
            + details
        )
    return {
        "requested": required,
        "scope": "at_least_one_complete_variant",
        "satisfied": bool(complete_variants) if required else None,
        "complete_variants": complete_variants,
        "variant_assessments": assessments,
        "normal_only_variants_are_additive": True,
    }


def _discover_rovir_sources(
    root: Path,
) -> dict[str, dict[str, list[tuple[Path, Path]]]]:
    """Discover canonical ROVir normal and retrospective NIfTI branches.

    Args:
        root: Top-level reconstruction root containing canonical ROVir output.

    Returns:
        Branch/case mapping without a redundant ``rovir_`` branch prefix.
    """

    sources: dict[str, dict[str, list[tuple[Path, Path]]]] = {}
    normal = root / "normal" / "rovir" / "nifti"
    for branch_directory in sorted(normal.iterdir(), key=lambda path: path.name):
        if branch_directory.is_dir():
            pairs = _discover_nifti_pairs(branch_directory)
            if pairs:
                sources.setdefault(branch_directory.name, {})["normal"] = pairs
    if not any("normal" in cases for cases in sources.values()):
        raise FileNotFoundError(f"Canonical ROVir normal NIfTIs are incomplete: {normal}")
    retro = root / "retro"
    if retro.is_dir():
        for case_directory in sorted(retro.iterdir(), key=lambda path: path.name):
            nifti = case_directory / "rovir" / "nifti"
            if not nifti.is_dir():
                continue
            for branch_directory in sorted(nifti.iterdir(), key=lambda path: path.name):
                if branch_directory.is_dir():
                    pairs = _discover_nifti_pairs(branch_directory)
                    if pairs:
                        sources.setdefault(branch_directory.name, {})[
                            case_directory.name
                        ] = pairs
    return sources


def _validate_standard_run_manifests(
    variant_root: Path,
    sources: dict[str, dict[str, list[tuple[Path, Path]]]],
    virtual_coils: int,
) -> dict[str, dict[str, Any]]:
    """Validate exact run provenance for all collected standard branches.

    Args:
        variant_root: Count-specific ``vccN`` source root.
        sources: Discovered canonical NIfTI mapping.
        virtual_coils: Expected count encoded by ``variant_root``.

    Returns:
        Run-manifest identities keyed by ``branch:case``.
    """

    records: dict[str, dict[str, Any]] = {}
    for branch, cases in sources.items():
        for case in cases:
            output = (
                variant_root / "normal" / "bart_output" / branch
                if case == "normal"
                else variant_root / "retro" / case / "bart_output" / branch
            )
            path = output / "reconstruction_manifest.json"
            manifest = validate_completed_reconstruction_manifest(path)
            request = manifest["request"]
            if (
                int(request.get("virtual_coils", 0)) != virtual_coils
                or request.get("case") != case
                or request.get("branch") != branch
            ):
                raise ValueError(f"Reconstruction manifest identity mismatch: {path}")
            records[f"{branch}:{case}"] = {
                "path": str(path.relative_to(variant_root)),
                "sha256": sha256_file(path),
                "profile": request["profile"],
                "method": request["method"],
                "lambda": request["regularization"],
                "prepared_manifest_sha256": request["prepared_manifest"]["sha256"],
            }
    return records


def _noise_prewhitening_summary(
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Summarize the receive-noise whitening contract of one source tree.

    Every branch of a source tree, including ``fista_r0``, inherits the
    whitening state of its normal inputs, so the summary is recorded once per
    collected variant rather than inferred from branch names.

    Args:
        manifest: Normal preparation manifest, or ``None`` when a historical
            root-level tree has no manifest.

    Returns:
        Recorded status, applied flag, and requested mode. Manifests without a
        ``noise_prewhitening`` record predate the feature and are reported as
        legacy unwhitened sources.
    """

    record = None if manifest is None else manifest.get("noise_prewhitening")
    if not isinstance(record, dict):
        return {
            "status": "legacy_unwhitened_source",
            "applied": False,
            "request_enabled": False,
        }
    request = record.get("request")
    return {
        "status": record.get("status"),
        "applied": record.get("applied") is True,
        "request_enabled": (
            request.get("enabled") if isinstance(request, dict) else None
        ),
    }


def _previous_variant_groups(manifest: dict[str, Any] | None) -> set[str]:
    """Read group identifiers from current or legacy collection manifests.

    Args:
        manifest: Validated prior collection manifest, if present.

    Returns:
        Stable variant/branch/case identifiers.
    """

    if manifest is None:
        return set()
    return {
        f"{case.get('collection_id', 'legacy_vcc12')}:{case['branch']}:{case['case']}"
        for case in manifest.get("cases", [])
    }


def _legacy_rovir_group_migrations(
    previous_groups: set[str], discovered_groups: set[str]
) -> dict[str, str]:
    """Map pre-redesign embedded ROVir groups to the canonical ROVir variant.

    Args:
        previous_groups: Case identifiers from the validated prior collection.
        discovered_groups: Case identifiers found in current source trees.

    Returns:
        Old-to-new group identifiers for exact ROVir layout migrations whose
        canonical replacement is currently discoverable.
    """

    migrations: dict[str, str] = {}
    prefix = "legacy_vcc12:rovir_"
    for previous in sorted(previous_groups):
        if not previous.startswith(prefix):
            continue
        branch_and_case = previous[len(prefix) :]
        replacement = f"rovir:{branch_and_case}"
        if replacement in discovered_groups:
            migrations[previous] = replacement
    return migrations


def create_whole_head_mask(
    magnitude_image: nib.spatialimages.SpatialImage,
    parameters: HeadMaskParameters | None = None,
) -> tuple[nib.Nifti1Image, dict[str, Any]]:
    """Extract one conservative whole-head mask from a normal magnitude image.

    Args:
        magnitude_image: Canonical-RAS, finite, real-valued 3D normal MPRAGE
            magnitude image.
        parameters: Optional physical and intensity mask parameters.

    Returns:
        A uint8 NIfTI mask on the input grid and JSON-native threshold,
        morphology, and coverage details.

    Raises:
        ValueError: If the image or parameters are invalid, or if foreground
            extraction produces an implausible empty or near-global mask.
    """
    config = parameters or HeadMaskParameters()
    _validate_parameters(config)
    data = _validated_image_data(magnitude_image, label_name="Normal magnitude")
    if np.any(data < 0):
        raise ValueError("Normal magnitude contains negative values.")
    zooms = _validated_zooms(magnitude_image)

    # Work in physical units so native and anisotropic inputs use the same mask rule.
    sigma_voxels = tuple(config.smoothing_mm / value for value in zooms)
    smoothed = gaussian_filter(data.astype(np.float32, copy=False), sigma=sigma_voxels)
    positive = smoothed[smoothed > 0]
    if positive.size == 0:
        raise ValueError("Normal magnitude contains no positive signal.")
    robust_signal = float(np.percentile(positive, 99.0))
    if not np.isfinite(robust_signal) or robust_signal <= 0:
        raise ValueError("Normal magnitude has no finite positive robust scale.")

    boundary = smoothed[_boundary_shell(smoothed.shape, zooms, config.boundary_width_mm)]
    boundary_median = float(np.median(boundary))
    boundary_mad = float(np.median(np.abs(boundary - boundary_median)))
    robust_sigma = 1.4826 * boundary_mad
    threshold = max(
        config.relative_threshold * robust_signal,
        boundary_median + config.background_mad_multiplier * robust_sigma,
    )

    # A high-confidence core can bound how far dim connected artifacts may grow.
    candidate = smoothed >= threshold
    core_threshold = max(threshold, config.core_relative_threshold * robust_signal)
    if config.maximum_growth_distance_mm > 0:
        core = _largest_component(smoothed >= core_threshold)
        core = binary_fill_holes(core)
        distance_from_core = distance_transform_edt(~core, sampling=zooms)
        candidate &= distance_from_core <= config.maximum_growth_distance_mm

    # Opening removes thin artifact bridges before closing low-signal scalp gaps.
    candidate = binary_opening(
        candidate, structure=_ellipsoid_structure(zooms, config.opening_radius_mm)
    )
    candidate = binary_closing(
        candidate, structure=_ellipsoid_structure(zooms, config.closing_radius_mm)
    )
    foreground = _largest_component(candidate)
    foreground = binary_fill_holes(foreground)
    foreground = binary_dilation(
        foreground, structure=_ellipsoid_structure(zooms, config.dilation_radius_mm)
    )
    foreground = np.asarray(foreground, dtype=bool)
    fraction = float(np.mean(foreground))
    if not 0.005 <= fraction <= 0.85:
        raise ValueError(
            "Whole-head mask coverage is implausible: "
            f"{fraction:.6f}; expected 0.005 through 0.85."
        )

    header = magnitude_image.header.copy()
    header.set_data_dtype(np.uint8)
    mask_image = nib.Nifti1Image(
        foreground.astype(np.uint8), magnitude_image.affine, header=header
    )
    details = {
        "algorithm": (
            "Gaussian smoothing; maximum of relative and robust boundary-noise "
            "thresholds; physical opening and closing; largest 26-connected "
            "component; 3D hole filling; physical dilation"
        ),
        "threshold": float(threshold),
        "core_threshold": float(core_threshold),
        "robust_signal_positive_p99": robust_signal,
        "boundary_median": boundary_median,
        "boundary_mad": boundary_mad,
        "boundary_robust_sigma": robust_sigma,
        "mask_voxels": int(np.count_nonzero(foreground)),
        "mask_fraction": fraction,
        "voxel_size_mm": [float(value) for value in zooms],
    }
    return mask_image, details


def resample_head_mask(
    mask_image: nib.spatialimages.SpatialImage,
    target_image: nib.spatialimages.SpatialImage,
) -> tuple[np.ndarray, str]:
    """Map a normal-grid whole-head mask to a target NIfTI grid.

    Args:
        mask_image: Binary whole-head mask in canonical-RAS physical space.
        target_image: Canonical-RAS image whose grid should receive the mask.

    Returns:
        Boolean target-grid mask and either ``same_grid`` or
        ``nearest_neighbor_physical_space`` as the mapping description.

    Raises:
        ValueError: If either grid is invalid or the mapped mask is empty.
    """
    _validated_image_data(mask_image, label_name="Head mask")
    _validated_image_data(target_image, label_name="Mask target")
    if mask_image.shape == target_image.shape and np.allclose(
        mask_image.affine, target_image.affine, rtol=1e-5, atol=1e-4
    ):
        mapped = np.asanyarray(mask_image.dataobj) > 0.5
        method = "same_grid"
    else:
        mapped_image = resample_from_to(mask_image, target_image, order=0, mode="constant", cval=0)
        mapped = np.asanyarray(mapped_image.dataobj) > 0.5
        method = "nearest_neighbor_physical_space"
    if not np.any(mapped):
        raise ValueError("Normal whole-head mask has no overlap with a target NIfTI grid.")
    return np.asarray(mapped, dtype=bool), method


def _validate_parameters(parameters: HeadMaskParameters) -> None:
    """Validate whole-head extraction parameters.

    Args:
        parameters: Parameter set to validate.

    Returns:
        None.

    Raises:
        ValueError: If a threshold or physical extent is outside its accepted
            nonnegative range.
    """
    if not 0 < parameters.relative_threshold < 1:
        raise ValueError("relative_threshold must be strictly between zero and one.")
    if not 0 < parameters.core_relative_threshold < 1:
        raise ValueError("core_relative_threshold must be strictly between zero and one.")
    if parameters.core_relative_threshold < parameters.relative_threshold:
        raise ValueError("core_relative_threshold must not be below relative_threshold.")
    if parameters.maximum_growth_distance_mm < 0:
        raise ValueError("maximum_growth_distance_mm must be nonnegative.")
    if parameters.background_mad_multiplier < 0:
        raise ValueError("background_mad_multiplier must be nonnegative.")
    for name in (
        "smoothing_mm",
        "boundary_width_mm",
        "opening_radius_mm",
        "closing_radius_mm",
        "dilation_radius_mm",
    ):
        if getattr(parameters, name) < 0:
            raise ValueError(f"{name} must be nonnegative.")
    if parameters.boundary_width_mm == 0:
        raise ValueError("boundary_width_mm must be positive.")


def _discover_case_sources(
    output_root: Path,
    *,
    sampling_class: str,
    require_retro: bool,
    required_case_ids: tuple[str, ...] = REQUIRED_RETRO_CASES,
    include_rovir: bool = True,
    allow_missing_normal: bool = False,
) -> dict[str, dict[str, list[tuple[Path, Path]]]]:
    """Discover complete canonical NIfTI/JSON pairs for available cases.

    Args:
        output_root: Existing reconstruction output root.
        sampling_class: Validated measured sampling class, ``R1`` or ``R3x1``.
        require_retro: Whether legacy cases and any present optional cases are
            mandatory.
        required_case_ids: Retrospective cases required independently of
            normal reconstruction branch names.
        include_rovir: Whether to discover canonical root-level ROVir siblings.
        allow_missing_normal: Defer the normal requirement until validated metal
            overlay. Used only for a count with a metal derivative directory.

    Returns:
        Mapping from every discovered reconstruction branch and case label to
        sorted NIfTI and JSON sidecar pairs.

    Raises:
        FileNotFoundError: If no normal source or a required retro source is
            available.
        ValueError: If a source path or NIfTI/sidecar pair is invalid.
    """
    if sampling_class not in {"R1", "R3x1"}:
        raise ValueError(f"Unsupported normal sampling class: {sampling_class!r}")
    sources: dict[str, dict[str, list[tuple[Path, Path]]]] = {}
    normal_root = output_root / "normal" / "nifti"
    if normal_root.exists() and not normal_root.is_dir():
        raise ValueError(f"Normal canonical NIfTI path is not a directory: {normal_root}")
    if normal_root.is_dir():
        for branch_directory in sorted(
            normal_root.iterdir(), key=lambda path: path.name
        ):
            if not branch_directory.is_dir():
                continue
            pairs = _discover_nifti_pairs(branch_directory)
            if pairs:
                sources.setdefault(branch_directory.name, {})["normal"] = pairs
    standard_normal_branches = {
        branch for branch, cases in sources.items() if "normal" in cases
    }
    if not standard_normal_branches and not allow_missing_normal:
        raise FileNotFoundError(
            f"No normal canonical NIfTI files found below: {normal_root}"
        )
    normal_rovir_root = output_root / "normal" / "rovir" / "nifti"
    if include_rovir and normal_rovir_root.is_dir():
        for branch_directory in sorted(normal_rovir_root.iterdir(), key=lambda path: path.name):
            if not branch_directory.is_dir():
                continue
            pairs = _discover_nifti_pairs(branch_directory)
            if pairs:
                sources.setdefault(f"rovir_{branch_directory.name}", {})["normal"] = pairs

    retro_root = output_root / "retro"
    if retro_root.exists() and not retro_root.is_dir():
        raise ValueError(f"Retrospective output path is not a directory: {retro_root}")
    if retro_root.is_dir():
        for case_directory in sorted(
            retro_root.iterdir(), key=lambda path: path.name
        ):
            nifti_root = case_directory / "nifti"
            if not case_directory.is_dir():
                continue
            if nifti_root.is_dir():
                for branch_directory in sorted(
                    nifti_root.iterdir(), key=lambda path: path.name
                ):
                    if not branch_directory.is_dir():
                        continue
                    pairs = _discover_nifti_pairs(branch_directory)
                    if pairs:
                        sources.setdefault(branch_directory.name, {})[
                            case_directory.name
                        ] = pairs
            rovir_nifti_root = case_directory / "rovir" / "nifti"
            if include_rovir and rovir_nifti_root.is_dir():
                for branch_directory in sorted(
                    rovir_nifti_root.iterdir(), key=lambda path: path.name
                ):
                    if not branch_directory.is_dir():
                        continue
                    pairs = _discover_nifti_pairs(branch_directory)
                    if pairs:
                        sources.setdefault(f"rovir_{branch_directory.name}", {})[
                            case_directory.name
                        ] = pairs

    if require_retro:
        for case in required_case_ids:
            available = any(case in cases for cases in sources.values())
            if not available:
                directory = output_root / "retro" / case / "nifti"
                raise FileNotFoundError(
                    f"No complete reconstruction branch found for required case "
                    f"{case}: {directory}"
                )

    branch_order = {
        branch: index for index, branch in enumerate(RECONSTRUCTION_BRANCHES)
    }
    ordered: dict[str, dict[str, list[tuple[Path, Path]]]] = {}
    for branch in sorted(
        sources, key=lambda name: (branch_order.get(name, len(branch_order)), name)
    ):
        cases = sources[branch]
        ordered[branch] = {
            case: cases[case]
            for case in sorted(cases, key=lambda name: (name != "normal", name))
        }
    return ordered


def _collection_synchronization(
    previous_manifest: dict[str, Any] | None,
    branch_sources: dict[str, dict[str, list[tuple[Path, Path]]]],
) -> dict[str, Any]:
    """Summarize case groups added by the current atomic collection sync.

    Args:
        previous_manifest: Validated prior collection manifest, when present.
        branch_sources: Complete currently discovered source mapping.

    Returns:
        Stable group identifiers for previous, discovered, retained, added, and
        no-longer-discovered collection groups.
    """
    previous = set()
    if previous_manifest is not None:
        previous = {
            f"{record['branch']}:{record['case']}"
            for record in previous_manifest.get("cases", [])
        }
    discovered = {
        f"{branch}:{case}"
        for branch, cases in branch_sources.items()
        for case in cases
    }
    return {
        "mode": "initial_build" if previous_manifest is None else "atomic_source_sync",
        "previous_case_groups": sorted(previous),
        "discovered_case_groups": sorted(discovered),
        "retained_case_groups": sorted(previous & discovered),
        "added_case_groups": sorted(discovered - previous),
        # Retain the legacy field for manifest compatibility. The additive
        # collection policy never replaces standard groups with ROVir groups.
        "rovir_replacements": [],
        "no_longer_discovered_case_groups": sorted(previous - discovered),
    }


def _read_sampling_class(output_root: Path) -> str:
    """Read the measured sampling class bound to the normal BART inputs.

    Args:
        output_root: Reconstruction root containing prepared normal inputs.

    Returns:
        Validated ``R1`` or ``R3x1`` sampling label.

    Raises:
        FileNotFoundError: If the sampling-class record is absent.
        ValueError: If the record contains an unsupported label.
    """
    path = output_root / "normal" / "bart_inputs" / "sampling_class.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Normal sampling-class record does not exist: {path}")
    sampling_class = path.read_text(encoding="utf-8").strip()
    if sampling_class not in {"R1", "R3x1"}:
        raise ValueError(f"Unsupported normal sampling class: {sampling_class!r}")
    return sampling_class


def _read_rovir_sampling_class(root: Path) -> tuple[str, dict[str, Any]]:
    """Read and cross-check sampling records owned by canonical ROVir.

    Args:
        root: Top-level reconstruction root containing ``normal/rovir``.

    Returns:
        Validated sampling label and exact path/hash provenance for every
        available matching ROVir record. The prepared BART-input record is
        selected when both supported records are present. Historical mixed
        trees may return the root-level standard record as a marked fallback.

    Raises:
        FileNotFoundError: If neither canonical ROVir nor a historical
            root-level standard tree has a sampling-class record.
        ValueError: If a record is unsupported or available records disagree.
    """
    candidates = (
        root / "normal" / "rovir" / "bart_inputs" / "sampling_class.txt",
        root / "normal" / "rovir" / "source_inputs" / "sampling_class.txt",
    )
    available = [path for path in candidates if path.is_file()]
    used_legacy_standard_fallback = False
    if not available:
        legacy_standard = root / "normal" / "bart_inputs" / "sampling_class.txt"
        if legacy_standard.is_file():
            available = [legacy_standard]
            used_legacy_standard_fallback = True
        else:
            raise FileNotFoundError(
                "Canonical ROVir sampling-class record does not exist; checked: "
                + ", ".join(str(path) for path in (*candidates, legacy_standard))
            )

    records: list[dict[str, str]] = []
    sampling_classes: set[str] = set()
    for path in available:
        sampling_class = path.read_text(encoding="utf-8").strip()
        if sampling_class not in {"R1", "R3x1"}:
            raise ValueError(
                f"Unsupported canonical ROVir sampling class in {path}: "
                f"{sampling_class!r}"
            )
        sampling_classes.add(sampling_class)
        records.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": sha256_file(path),
            }
        )
    if len(sampling_classes) != 1:
        details = ", ".join(
            f"{record['path']}={path.read_text(encoding='utf-8').strip()!r}"
            for record, path in zip(records, available)
        )
        raise ValueError(f"Canonical ROVir sampling-class records disagree: {details}")

    sampling_class = next(iter(sampling_classes))
    return sampling_class, {
        "value": sampling_class,
        "selected": records[0],
        "matching_records": records,
        "legacy_standard_fallback": used_legacy_standard_fallback,
    }


def _discover_nifti_pairs(directory: Path) -> list[tuple[Path, Path]]:
    """Find NIfTI files and require matching JSON sidecars.

    Args:
        directory: Canonical NIfTI directory, which may not yet exist.

    Returns:
        Sorted ``(nifti, json)`` pairs, or an empty list for a missing directory.

    Raises:
        ValueError: If any discovered NIfTI lacks its matching JSON sidecar or
            if two nested sources would flatten to the same filename.
    """
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise ValueError(f"Canonical NIfTI path is not a directory: {directory}")
    pairs: list[tuple[Path, Path]] = []
    names: set[str] = set()
    for nifti in sorted(directory.rglob("*.nii.gz")):
        sidecar = nifti.with_name(nifti.name[: -len(".nii.gz")] + ".json")
        if not sidecar.is_file():
            raise ValueError(f"Canonical NIfTI has no JSON sidecar: {nifti}")
        if nifti.name in names:
            raise ValueError(f"Flattened canonical NIfTI filename is duplicated: {nifti.name}")
        names.add(nifti.name)
        pairs.append((nifti.resolve(), sidecar.resolve()))
    return pairs


def _select_normal_magnitude(pairs: list[tuple[Path, Path]]) -> Path:
    """Select the unique normal magnitude NIfTI used to estimate the mask.

    Args:
        pairs: Normal canonical NIfTI and JSON pairs.

    Returns:
        Unique magnitude NIfTI path.

    Raises:
        ValueError: If the normal directory does not contain exactly one
            ``_part-mag_`` NIfTI.
    """
    matches = [nifti for nifti, _ in pairs if "_part-mag_" in nifti.name]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one normal '_part-mag_' NIfTI for head masking; "
            f"found {len(matches)}."
        )
    return matches[0]


def _load_validated_nifti(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    """Load one canonical-RAS, real, finite 3D NIfTI.

    Args:
        path: NIfTI path to load without modification.

    Returns:
        Loaded NIfTI image and its real-valued NumPy data.

    Raises:
        ValueError: If dimensionality, orientation, affine, or samples are invalid.
    """
    image = nib.load(str(path))
    data = _validated_image_data(image, label_name=str(path))
    return image, data


def _validated_image_data(
    image: nib.spatialimages.SpatialImage, *, label_name: str
) -> np.ndarray:
    """Validate a loaded NIfTI-like image and return its data.

    Args:
        image: Loaded spatial image to validate.
        label_name: Human-readable label used in validation errors.

    Returns:
        Finite, real-valued 3D NumPy array.

    Raises:
        ValueError: If the image is not nonempty 3D canonical RAS with a finite
            affine and finite real-valued samples.
    """
    if len(image.shape) != 3 or any(int(value) < 1 for value in image.shape):
        raise ValueError(f"{label_name} must be a nonempty 3D image: {image.shape}")
    if not np.isfinite(image.affine).all():
        raise ValueError(f"{label_name} has a non-finite affine.")
    axis_codes = tuple(str(value) for value in nib.aff2axcodes(image.affine))
    if axis_codes != ("R", "A", "S"):
        raise ValueError(f"{label_name} is not canonical RAS: {axis_codes}")
    data = np.asanyarray(image.dataobj)
    if np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError(f"{label_name} must contain finite real-valued samples.")
    _validated_zooms(image)
    return data


def _validated_zooms(image: nib.spatialimages.SpatialImage) -> tuple[float, float, float]:
    """Return validated positive spatial voxel sizes.

    Args:
        image: Spatial image whose first three zooms are inspected.

    Returns:
        Positive finite XYZ voxel sizes in millimetres.

    Raises:
        ValueError: If a spatial zoom is absent, non-finite, or nonpositive.
    """
    zooms = tuple(float(value) for value in image.header.get_zooms()[:3])
    if len(zooms) != 3 or not np.isfinite(zooms).all() or any(value <= 0 for value in zooms):
        raise ValueError(f"Invalid spatial voxel sizes: {zooms}")
    return zooms


def _boundary_shell(
    shape: tuple[int, ...], zooms: tuple[float, float, float], width_mm: float
) -> np.ndarray:
    """Construct a physical-width boundary shell for noise estimation.

    Args:
        shape: Three-dimensional image matrix.
        zooms: XYZ voxel sizes in millimetres.
        width_mm: Requested boundary-shell width in millimetres.

    Returns:
        Boolean array marking voxels near any image boundary.
    """
    shell = np.zeros(shape, dtype=bool)
    for axis, (size, spacing) in enumerate(zip(shape, zooms, strict=True)):
        width = max(1, min(int(np.ceil(width_mm / spacing)), max(1, size // 4)))
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(0, width)
        upper[axis] = slice(size - width, size)
        shell[tuple(lower)] = True
        shell[tuple(upper)] = True
    return shell


def _ellipsoid_structure(
    zooms: tuple[float, float, float], radius_mm: float
) -> np.ndarray:
    """Build a binary ellipsoid approximating a physical-radius ball.

    Args:
        zooms: XYZ voxel sizes in millimetres.
        radius_mm: Requested nonnegative physical radius.

    Returns:
        Three-dimensional boolean morphology footprint containing its centre.
    """
    if radius_mm == 0:
        return np.ones((1, 1, 1), dtype=bool)
    radii = tuple(max(1, int(np.ceil(radius_mm / spacing))) for spacing in zooms)
    coordinates = np.ogrid[tuple(slice(-radius, radius + 1) for radius in radii)]
    distance = np.zeros(tuple(2 * radius + 1 for radius in radii), dtype=np.float64)
    for coordinate, spacing in zip(coordinates, zooms, strict=True):
        distance += (coordinate * spacing / radius_mm) ** 2
    return distance <= 1.0


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Retain the largest 26-connected component of a binary array.

    Args:
        mask: Three-dimensional candidate foreground array.

    Returns:
        Boolean mask containing only the largest connected component.

    Raises:
        ValueError: If the candidate contains no foreground voxels.
    """
    components, count = label(mask, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("Whole-head threshold produced no foreground component.")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return components == int(np.argmax(sizes))


def _materialize_collection(
    staging: Path,
    output_root: Path,
    branch_sources: dict[str, dict[str, list[tuple[Path, Path]]]],
    mask_branch: str | None,
    normal_magnitude: Path | None,
    head_mask: nib.Nifti1Image | None,
    parameters: HeadMaskParameters,
    mask_details: dict[str, Any] | None,
    sampling_class: str,
    *,
    include_head_mask: bool,
    pair_overrides: dict | None = None,
) -> dict[str, Any]:
    """Write one complete collection into an empty staging directory.

    Args:
        staging: Empty temporary collection directory.
        output_root: Source reconstruction root used for relative provenance.
        branch_sources: Available canonical NIfTI/JSON pairs by reconstruction
            branch and case.
        mask_branch: Normal reconstruction branch used to derive the optional
            shared presentation mask.
        normal_magnitude: Normal magnitude path used to derive the optional mask.
        head_mask: Optional binary mask on the normal grid.
        parameters: Mask extraction parameters.
        mask_details: Optional calculated mask threshold and coverage metadata.
        sampling_class: Measured normal sampling class controlling available
            reconstruction branches.
        include_head_mask: Whether to write the mask and masked derivatives.
        pair_overrides: Validated metal selections keyed by canonical NIfTI path.

    Returns:
        JSON-native manifest describing all copied and masked files.

    Side Effects:
        Writes NIfTIs, sidecars, optional mask derivatives, and a manifest-ready
        record below ``staging``; source files remain read-only.
    """
    mask_record: dict[str, Any] = {
        "status": "not_requested",
        "generated": False,
        "default": "omitted",
    }
    if include_head_mask:
        if (
            mask_branch is None
            or normal_magnitude is None
            or head_mask is None
            or mask_details is None
        ):
            raise ValueError("Head-mask generation requires complete mask inputs.")
        mask_dir = staging / "masks"
        mask_dir.mkdir(parents=True)
        mask_path = mask_dir / "head_mask_from_normal.nii.gz"
        nib.save(head_mask, str(mask_path))
        mask_record = {
            "status": "generated",
            "generated": True,
            "source_nifti": str(normal_magnitude.relative_to(output_root)),
            "source_branch": mask_branch,
            "source_sha256": sha256_file(normal_magnitude),
            "collection_file": str(mask_path.relative_to(staging)),
            "collection_sha256": sha256_file(mask_path),
            "parameters": asdict(parameters),
            "details": mask_details,
            "intended_use": "presentation masking only; excluded from sweep evaluation",
            "bet_used": False,
        }
        mask_metadata = mask_dir / "head_mask_from_normal.json"
        _write_json(mask_metadata, mask_record)
        mask_record["metadata_file"] = str(mask_metadata.relative_to(staging))
        mask_record["metadata_sha256"] = sha256_file(mask_metadata)

    case_records: list[dict[str, Any]] = []
    for branch, case_sources in branch_sources.items():
        for case, pairs in case_sources.items():
            case_leaf = Path("normal") if case == "normal" else Path("retro") / case
            relative_leaf = Path(branch) / case_leaf
            original_dir = staging / "original_nifti" / relative_leaf
            original_dir.mkdir(parents=True)
            masked_dir = (
                staging / "head_masked_nifti" / relative_leaf
                if include_head_mask
                else None
            )
            if masked_dir is not None:
                masked_dir.mkdir(parents=True)
            files = [
                _materialize_pair(
                    nifti,
                    sidecar,
                    output_root,
                    staging,
                    original_dir,
                    masked_dir,
                    head_mask,
                    mask_record,
                    override=(pair_overrides or {}).get(str(nifti)),
                )
                for nifti, sidecar in pairs
            ]
            case_records.append(
                {
                    "branch": branch,
                    "case": case,
                    "file_count": len(files),
                    "files": files,
                }
            )

    n4_selected_count = sum(
        1
        for case in case_records
        for record in case["files"]
        if record["collection_source_selection"] == "n4_bias_corrected_magnitude"
    )
    metal_selected_count = sum(
        record["collection_source_selection"] == "metal_csm"
        for case in case_records for record in case["files"]
    )

    return {
        "format_version": 7,
        "builder": COLLECTION_BUILDER,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_scope": {
            "canonical_reconstruction_outputs_modified": False,
            "normal_sampling_class": sampling_class,
            "canonical_phase_niftis_copied_byte_for_byte": metal_selected_count == 0,
            "canonical_magnitude_niftis_copied_byte_for_byte": (
                n4_selected_count == 0 and metal_selected_count == 0
            ),
            "original_niftis_copied_byte_for_byte": n4_selected_count == 0 and metal_selected_count == 0,
            "n4_bias_corrected_magnitudes_preferred_when_available": True,
            "n4_bias_corrected_magnitude_count": n4_selected_count,
            "metal_csm_selected_image_count": metal_selected_count,
            "selected_niftis_copied_byte_for_byte": True,
            "head_mask_outputs_generated": include_head_mask,
            "whole_head_mask_source": (
                "recorded normal magnitude" if include_head_mask else None
            ),
            "whole_head_mask_source_branch": mask_branch,
            "same_whole_head_mask_applied_to_all_branches": include_head_mask,
            "whole_head_mask_backend": (
                "SciPy morphology; no BET" if include_head_mask else None
            ),
            "mask_resampling": (
                "nearest-neighbor in NIfTI physical space when grids differ"
                if include_head_mask
                else None
            ),
            "masked_outputs_for_presentation_only": include_head_mask,
            "masked_outputs_excluded_from_regularization_evaluation": include_head_mask,
            "coil_processing_selection": (
                "standard and ROVir case groups are retained independently"
            ),
        },
        "head_mask": mask_record,
        "cases": case_records,
    }


def _select_collection_source(
    canonical_nifti: Path,
    canonical_sidecar: Path,
    output_root: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Prefer a complete source-bound N4 magnitude without changing filenames.

    Args:
        canonical_nifti: Canonical reconstruction NIfTI discovered for one case.
        canonical_sidecar: Matching canonical JSON sidecar.
        output_root: Reconstruction root used to confine derivative provenance.

    Returns:
        Selected NIfTI, selected sidecar, and explicit selection provenance.
        Phase always returns the canonical pair. Magnitude returns its N4
        derivative only when a complete adjacent derivative tree exists.

    Raises:
        FileNotFoundError: If an advertised derivative is incomplete.
        ValueError: If its source binding, hashes, geometry, or confinement fails.
    """

    if "_part-mag_" not in canonical_nifti.name:
        return canonical_nifti, canonical_sidecar, {"selection": "canonical"}

    nifti_root = next(
        (parent for parent in canonical_nifti.parents if parent.name == "nifti"),
        None,
    )
    if nifti_root is None:
        raise ValueError(
            f"Canonical NIfTI is not below a nifti directory: {canonical_nifti}"
        )
    relative_parts = canonical_nifti.relative_to(nifti_root).parts
    if len(relative_parts) < 2:
        raise ValueError(
            f"Canonical magnitude lacks a branch below its nifti directory: {canonical_nifti}"
        )
    derivative = (
        nifti_root.parent / "n4_bias_corrected_nifti" / relative_parts[0]
    )
    if not derivative.exists():
        return canonical_nifti, canonical_sidecar, {"selection": "canonical"}
    if not derivative.is_dir():
        raise ValueError(f"N4 derivative path is not a directory: {derivative}")
    manifest_path = derivative / "metadata" / "n4_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"N4 derivative exists without its complete manifest: {manifest_path}"
        )
    manifest = _load_json(manifest_path)
    if manifest.get("status") != "mprage_n4_bias_correction_complete":
        raise ValueError(
            f"N4 derivative manifest has an unexpected status: {manifest_path}"
        )
    request_source = manifest.get("request", {}).get("source", {})
    magnitude_record = request_source.get("magnitude", {})
    sidecar_record = request_source.get("magnitude_sidecar", {})
    expected_source = {
        "path": str(canonical_nifti.resolve()),
        "size_bytes": canonical_nifti.stat().st_size,
        "sha256": sha256_file(canonical_nifti),
    }
    expected_sidecar = {
        "path": str(canonical_sidecar.resolve()),
        "size_bytes": canonical_sidecar.stat().st_size,
        "sha256": sha256_file(canonical_sidecar),
    }
    if magnitude_record != expected_source or sidecar_record != expected_sidecar:
        raise ValueError(
            f"N4 derivative is not bound to the selected canonical magnitude: {derivative}"
        )

    output_records = manifest.get("outputs")
    if not isinstance(output_records, list) or not output_records:
        raise ValueError(f"N4 derivative manifest has no output records: {manifest_path}")
    validated: dict[str, Path] = {}
    for record in output_records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"N4 derivative output record is malformed: {manifest_path}")
        path = (derivative / record["path"]).resolve()
        if derivative.resolve() not in path.parents:
            raise ValueError(f"N4 derivative output escapes its directory: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != record.get("size_bytes"):
            raise ValueError(f"N4 derivative output size changed: {path}")
        if sha256_file(path) != record.get("sha256"):
            raise ValueError(f"N4 derivative output hash changed: {path}")
        validated[str(record["path"])] = path
    corrected = [
        path
        for path in validated.values()
        if path.name.endswith("_desc-N4BiasCorrected.nii.gz")
    ]
    if len(corrected) != 1:
        raise ValueError(
            f"N4 derivative must contain exactly one corrected magnitude: {derivative}"
        )
    bias_fields = [
        path
        for path in validated.values()
        if path.name.endswith("_desc-N4BiasField.nii.gz")
    ]
    if len(bias_fields) != 1:
        raise ValueError(
            f"N4 derivative must contain exactly one multiplicative bias field: {derivative}"
        )
    selected_nifti = corrected[0]
    selected_sidecar = selected_nifti.with_name(
        selected_nifti.name.removesuffix(".nii.gz") + ".json"
    )
    if selected_sidecar not in validated.values():
        raise FileNotFoundError(
            f"Corrected N4 magnitude sidecar is not manifest-bound: {selected_sidecar}"
        )
    canonical_image, _ = _load_validated_nifti(canonical_nifti)
    selected_image, _ = _load_validated_nifti(selected_nifti)
    if selected_image.shape != canonical_image.shape or not np.allclose(
        selected_image.affine, canonical_image.affine, rtol=0.0, atol=1e-6
    ):
        raise ValueError("N4 corrected magnitude geometry differs from its canonical source.")
    if output_root.resolve() not in selected_nifti.parents:
        raise ValueError("N4 collection source lies outside the reconstruction root.")
    return selected_nifti, selected_sidecar, {
        "selection": "n4_bias_corrected_magnitude",
        "n4_provenance": {
            "manifest": str(manifest_path.relative_to(output_root)),
            "manifest_sha256": sha256_file(manifest_path),
            "mode": manifest.get("mode", "field_estimation"),
            "bias_field": str(bias_fields[0].relative_to(output_root)),
            "bias_field_sha256": sha256_file(bias_fields[0]),
            "request": manifest.get("request"),
            "validation": manifest.get("validation"),
        },
    }


def _materialize_pair(
    source_nifti: Path,
    source_sidecar: Path,
    output_root: Path,
    staging: Path,
    original_dir: Path,
    masked_dir: Path | None,
    head_mask: nib.Nifti1Image | None,
    mask_record: dict[str, Any],
    *,
    override: dict | None = None,
) -> dict[str, Any]:
    """Copy one preferred-source pair and write its masked derivative.

    Args:
        source_nifti: Canonical source NIfTI used to locate any N4 derivative.
        source_sidecar: Matching canonical JSON sidecar.
        output_root: Reconstruction root used for relative provenance paths.
        staging: Collection staging directory.
        original_dir: Destination leaf for byte-identical source copies.
        masked_dir: Optional destination leaf for masked derivatives.
        head_mask: Optional normal-grid binary whole-head mask.
        mask_record: Native mask provenance or omission record.
        override: Validated matched metal pair, bypassing ordinary N4 preference.

    Returns:
        JSON-native provenance and hash record for the copied and masked files.

    Side Effects:
        Copies the selected NIfTI/JSON pair under the canonical names and
        optionally writes one masked pair.
    """
    if override is None:
        selected_nifti, selected_sidecar, selection = _select_collection_source(
            source_nifti, source_sidecar, output_root
        )
    else:
        from .metal_collection import checked_file
        selected_nifti = checked_file(override["expected_nifti"], output_root)
        selected_sidecar = checked_file(override["expected_sidecar"], output_root)
        selection = override
    image, data = _load_validated_nifti(selected_nifti)
    if override is not None and source_nifti != selected_nifti:
        canonical, _ = _load_validated_nifti(source_nifti)
        if canonical.shape != image.shape or not np.allclose(canonical.affine, image.affine, rtol=0, atol=1e-6):
            raise ValueError("Metal replacement geometry differs from the canonical image")
    source_metadata = _load_json(selected_sidecar)
    output_name = override.get("output_name", source_nifti.name) if override is not None else source_nifti.name
    if Path(output_name).name != output_name or not output_name.endswith(".nii.gz"):
        raise ValueError("Invalid preferred collection output filename")
    original_nifti = original_dir / output_name
    original_sidecar = original_dir / (output_name.removesuffix(".nii.gz")+".json")
    shutil.copy2(selected_nifti, original_nifti)
    shutil.copy2(selected_sidecar, original_sidecar)
    if sha256_file(original_nifti) != sha256_file(selected_nifti):
        raise RuntimeError(f"Selected NIfTI copy hash mismatch: {selected_nifti}")
    if sha256_file(original_sidecar) != sha256_file(selected_sidecar):
        raise RuntimeError(f"Selected JSON copy hash mismatch: {selected_sidecar}")
    if override is not None:
        if (sha256_file(original_nifti) != override["expected_nifti"]["sha256"]
                or sha256_file(original_sidecar) != override["expected_sidecar"]["sha256"]):
            raise ValueError("Metal sources changed during collection copy")

    record = {
        "source_nifti": str(source_nifti.relative_to(output_root)),
        "source_nifti_sha256": sha256_file(source_nifti),
        "source_json": str(source_sidecar.relative_to(output_root)),
        "source_json_sha256": sha256_file(source_sidecar),
        "collection_source_selection": selection["selection"],
        "collected_source_nifti": str(selected_nifti.relative_to(output_root)),
        "collected_source_nifti_sha256": sha256_file(selected_nifti),
        "collected_source_json": str(selected_sidecar.relative_to(output_root)),
        "collected_source_json_sha256": sha256_file(selected_sidecar),
        "n4_provenance": selection.get("n4_provenance"),
        "metal_csm_provenance": selection.get("metal_csm_provenance"),
        "original_nifti": str(original_nifti.relative_to(staging)),
        "original_nifti_sha256": sha256_file(original_nifti),
        "original_json": str(original_sidecar.relative_to(staging)),
        "original_json_sha256": sha256_file(original_sidecar),
    }
    if masked_dir is None and head_mask is None:
        return record
    if masked_dir is None or head_mask is None or not mask_record.get("generated"):
        raise ValueError("Masked derivative materialization has incomplete inputs.")

    mapped_mask, mapping_method = resample_head_mask(head_mask, image)
    masked_data = np.where(mapped_mask, data, 0)
    header = image.header.copy()
    header.set_data_dtype(image.get_data_dtype())
    masked_image = nib.Nifti1Image(masked_data.astype(image.get_data_dtype()), image.affine, header)
    masked_nifti = masked_dir / original_nifti.name
    masked_sidecar = masked_dir / original_sidecar.name
    nib.save(masked_image, str(masked_nifti))
    masked_metadata = dict(source_metadata)
    masked_metadata.update(
        {
            "WholeHeadMaskApplied": True,
            "WholeHeadMaskPurpose": "presentation background suppression",
            "WholeHeadMaskSource": mask_record["source_nifti"],
            "WholeHeadMaskSHA256": mask_record["collection_sha256"],
            "WholeHeadMaskMapping": mapping_method,
            "WholeHeadMaskBETUsed": False,
            "CanonicalUnmaskedSource": str(source_nifti.relative_to(output_root)),
            "CanonicalUnmaskedSourceSHA256": sha256_file(source_nifti),
            "CollectedUnmaskedSource": str(selected_nifti.relative_to(output_root)),
            "CollectedUnmaskedSourceSHA256": sha256_file(selected_nifti),
        }
    )
    _write_json(masked_sidecar, masked_metadata)
    record.update({
        "masked_nifti": str(masked_nifti.relative_to(staging)),
        "masked_nifti_sha256": sha256_file(masked_nifti),
        "masked_json": str(masked_sidecar.relative_to(staging)),
        "masked_json_sha256": sha256_file(masked_sidecar),
        "mask_mapping": mapping_method,
        "masked_nonzero_voxels": int(np.count_nonzero(masked_data)),
    })
    return record


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk.

    Args:
        path: UTF-8 JSON file expected to contain an object.

    Returns:
        Parsed JSON mapping.

    Raises:
        ValueError: If the top-level JSON value is not an object.
    """
    from .relocation import read_json

    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON object with stable readable formatting.

    Args:
        path: Destination JSON path whose parent already exists.
        payload: JSON-native mapping to serialize.

    Returns:
        None.

    Side Effects:
        Creates or replaces ``path`` within the collection staging tree.
    """
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_existing_collection(collection: Path) -> dict[str, Any] | None:
    """Validate and return an existing collection owned by this utility.

    Args:
        collection: Intended final collection directory.

    Returns:
        The validated manifest, or ``None`` when no prior collection exists.

    Raises:
        FileExistsError: If the path is a symlink, non-directory, nonempty
            unmanifested directory, or a collection from another builder.
    """
    if not collection.exists():
        return None
    if collection.is_symlink() or not collection.is_dir():
        raise FileExistsError(f"Refusing to replace non-directory collection: {collection}")
    manifest = collection / "manifest.json"
    if not manifest.is_file():
        if any(collection.iterdir()):
            raise FileExistsError(f"Existing collection is not tool-owned: {collection}")
        return None
    payload = _load_json(manifest)
    if payload.get("builder") != COLLECTION_BUILDER:
        raise FileExistsError(f"Existing collection has a different builder: {collection}")
    expected = _manifest_owned_files(payload)
    actual = {
        str(path.relative_to(collection))
        for path in collection.rglob("*")
        if path.is_file() and path != manifest
    }
    if actual != set(expected):
        raise FileExistsError(
            "Existing tool-owned collection has added or missing files; "
            f"refusing replacement: {collection}"
        )
    for relative_path, expected_hash in expected.items():
        path = collection / relative_path
        if sha256_file(path) != expected_hash:
            raise FileExistsError(
                f"Existing collection file changed since its manifest: {path}"
            )
    return payload


def _manifest_owned_files(payload: dict[str, Any]) -> dict[str, str]:
    """Extract the complete owned-file hash map from a collection manifest.

    Args:
        payload: Previously written collection manifest mapping.

    Returns:
        Relative collection paths mapped to their recorded SHA-256 digests.

    Raises:
        FileExistsError: If the manifest lacks a required owned path or digest.
    """
    explicit = payload.get("owned_files")
    if isinstance(explicit, dict):
        owned = {str(path): str(digest) for path, digest in explicit.items()}
        if any(not path or len(digest) != 64 for path, digest in owned.items()):
            raise FileExistsError(
                "Existing collection manifest contains an invalid file hash."
            )
        return owned
    try:
        mask = payload["head_mask"]
        owned = {
            str(mask["collection_file"]): str(mask["collection_sha256"]),
            str(mask["metadata_file"]): str(mask["metadata_sha256"]),
        }
        file_fields = (
            ("original_nifti", "original_nifti_sha256"),
            ("original_json", "original_json_sha256"),
            ("masked_nifti", "masked_nifti_sha256"),
            ("masked_json", "masked_json_sha256"),
        )
        for case in payload["cases"]:
            for record in case["files"]:
                for path_key, hash_key in file_fields:
                    owned[str(record[path_key])] = str(record[hash_key])
    except (KeyError, TypeError) as exc:
        raise FileExistsError("Existing collection manifest is incomplete.") from exc
    if any(not path or len(digest) != 64 for path, digest in owned.items()):
        raise FileExistsError("Existing collection manifest contains an invalid file hash.")
    return owned


def _replace_owned_collection(staging: Path, collection: Path) -> None:
    """Atomically install a staged collection while retaining rollback safety.

    Args:
        staging: Complete staged directory on the destination filesystem.
        collection: Final tool-owned collection path.

    Returns:
        None.

    Side Effects:
        Renames the old collection to a temporary backup, installs the staged
        directory, then removes the replaced tool-owned backup.
    """
    if not collection.exists():
        os.replace(staging, collection)
        return
    backup = collection.with_name(f".{collection.name}-backup-{uuid.uuid4().hex}")
    os.replace(collection, backup)
    try:
        os.replace(staging, collection)
    except Exception:
        os.replace(backup, collection)
        raise
    shutil.rmtree(backup)
