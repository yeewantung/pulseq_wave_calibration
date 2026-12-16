#!/usr/bin/env python3
"""Prepare and reconstruct one retrospective Wave-TSE case from a measured Ry 1 scan.

An MB2 scan supports native or low-resolution R 3 and R 5; an MB1 scan
supports native or low-resolution R of at least 2 and synthetic MB2 cases.
With --l1-threshold-multiple, a native or synthetic MB2 case is also solved
with the L1-wavelet FISTA of the pinned implementation after lambda 0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

TOOL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.tse import (  # noqa: E402
    TSE_DEFAULT_ESPIRIT_CROP,
    TSE_DEFAULT_LR_PE_RESOLUTION_MM,
    TSE_DEFAULT_MAX_ITERATIONS,
    TSE_DEFAULT_MIN_FREE_GIB,
    TSE_DEFAULT_TOLERANCE,
    TSE_DEFAULT_VIRTUAL_COILS,
    TSE_GRIDS,
    add_l1_arguments,
    l1_settings_from_arguments,
    reconstruct_tse_retro_case,
)


def _parser() -> argparse.ArgumentParser:
    """Build the retrospective Wave-TSE command-line parser.

    Returns:
        Parser for the measured TWIX, the shared output root, the matching
        sequence and one case selection.
    """

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("twix", type=Path, help="Measured Wave-TSE TWIX file, fully sampled along PE.")
    parser.add_argument("output", type=Path, help="Reconstruction root that holds vccN/normal.")
    parser.add_argument("seq", type=Path, help="Matching Pulseq file with the appended calibration.")
    parser.add_argument(
        "--grid",
        choices=TSE_GRIDS,
        required=True,
        help="Case kind: the measured PE grid (native), the centered low-resolution crop, or "
        "synthetic MB2 data formed from the slices of an MB1 scan (CAIPI shift FOV/(2R)).",
    )
    parser.add_argument(
        "--acceleration",
        type=int,
        required=True,
        help="Retrospective PE acceleration on that grid (MB2 sources: 3 or 5).",
    )
    parser.add_argument(
        "--virtual-coils",
        type=int,
        default=TSE_DEFAULT_VIRTUAL_COILS,
        help="Virtual-coil count of the OUTPUT_ROOT/vccN tree.",
    )
    parser.add_argument(
        "--espirit-crop",
        type=float,
        default=TSE_DEFAULT_ESPIRIT_CROP,
        help="Zero the coil maps where the largest ESPIRiT eigenvalue is not above this value; 0 keeps the whole FOV.",
    )
    parser.add_argument(
        "--lr-pe-resolution-mm",
        type=float,
        default=TSE_DEFAULT_LR_PE_RESOLUTION_MM,
        help="Requested PE voxel size of the lin-low-resolution grid.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device of the solver (cpu or cuda).")
    parser.add_argument(
        "--csm-device",
        type=int,
        default=-1,
        help="SigPy device of the low-resolution ESPIRiT: -1 for CPU, a GPU index otherwise (needs CuPy).",
    )
    parser.add_argument(
        "--csm-workers", type=int, default=1, help="Parallel CPU processes of the low-resolution ESPIRiT."
    )
    parser.add_argument("--threads", type=int, help="CPU threads for PyTorch.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=TSE_DEFAULT_MAX_ITERATIONS,
        help="CG-SENSE iteration budget per slice group.",
    )
    parser.add_argument(
        "--tolerance", type=float, default=TSE_DEFAULT_TOLERANCE, help="Relative CG-SENSE residual tolerance."
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=TSE_DEFAULT_MIN_FREE_GIB,
        help="Stop before writing when the output filesystem has less free space.",
    )
    parser.add_argument(
        "--tse-peorder", type=Path, help="TSE *_PEorder.mat sidecar; found beside the sequence otherwise."
    )
    add_l1_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Reconstruct the requested retrospective case.

    Args:
        argv: Optional argument vector; ``None`` reads process arguments.

    Returns:
        Zero after the case is complete.
    """

    args = _parser().parse_args(argv)
    l1 = l1_settings_from_arguments(args)
    result = reconstruct_tse_retro_case(
        args.twix,
        args.output,
        args.seq,
        grid=args.grid,
        acceleration=args.acceleration,
        virtual_coils=args.virtual_coils,
        espirit_crop=args.espirit_crop,
        lr_pe_resolution_mm=args.lr_pe_resolution_mm,
        device=args.device,
        csm_device=args.csm_device,
        csm_workers=args.csm_workers,
        threads=args.threads,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        min_free_gib=args.min_free_gib,
        peorder=args.tse_peorder,
        l1=l1,
    )
    print(f"Retrospective Wave-TSE case complete: {result['case_directory']} ({result['tag']})")
    if "l1" in result:
        print(
            f"Retrospective Wave-TSE L1 complete: {result['case_directory']} ({result['l1']['tag']}; "
            f"FISTA converged in {result['l1']['fista_converged_groups']} of {result['l1']['groups']} groups)"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
