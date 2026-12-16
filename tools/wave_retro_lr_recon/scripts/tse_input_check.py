#!/usr/bin/env python3
"""Check that a Wave-TSE TWIX file and its sequence belong together before reconstruction.

The pinned wave-tse audit runs into a temporary folder (or an earlier passed
audit of the same files in OUTPUT_ROOT/vccN/normal is reused), so nothing is
written to the output root when the check fails. The detected acquisition
(MB1 or MB2, Ry, Wave axes) is printed to stderr. With --retro, the
retrospective cases are resolved for the measured multiband factor, checked
against the measured encoding (and, with --l1-threshold-multiple, against the
L1-wavelet solve) and printed to stdout as GRID:R, one per line. Options after
a "--" argument go unchanged to the pinned audit stage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

TOOL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.tse import (  # noqa: E402
    TSE_DEFAULT_LR_PE_RESOLUTION_MM,
    TSE_DEFAULT_VIRTUAL_COILS,
    TseInputError,
    add_l1_arguments,
    check_tse_inputs,
    l1_settings_from_arguments,
    parse_retro_case_spec,
    resolve_retro_cases,
)


def _parser() -> argparse.ArgumentParser:
    """Build the input-check command-line parser.

    Returns:
        Parser for the TWIX file, the sequence, the optional output root and
        the retrospective case selection.
    """

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("twix", type=Path, help="Measured Wave-TSE TWIX file (MB1 or MB2).")
    parser.add_argument("seq", type=Path, help="Pulseq sequence expected to have produced it.")
    parser.add_argument(
        "--tse-peorder", type=Path, help="TSE *_PEorder.mat sidecar; found beside the sequence otherwise."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Reconstruction root; an earlier normal folder must hold the same inputs.",
    )
    parser.add_argument(
        "--virtual-coils",
        type=int,
        default=TSE_DEFAULT_VIRTUAL_COILS,
        help=f"Virtual-coil count of the OUTPUT_ROOT/vccN tree (default {TSE_DEFAULT_VIRTUAL_COILS}).",
    )
    parser.add_argument(
        "--retro",
        action="store_true",
        help="Also resolve the retrospective cases and print them to stdout.",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="GRID:R",
        help="Requested retrospective case (with --retro); repeatable. Default: the batch of the "
        "measured multiband factor (MB1: native and synthetic-mb2 R 2, 3, 4; MB2: native R 3, 5).",
    )
    parser.add_argument(
        "--lr-pe-resolution-mm",
        type=float,
        default=TSE_DEFAULT_LR_PE_RESOLUTION_MM,
        help=f"PE voxel size of a lin-low-resolution case (default {TSE_DEFAULT_LR_PE_RESOLUTION_MM:g}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Parent of the temporary audit folder (default: the system temporary folder).",
    )
    # With --retro: the L1 options of the retrospective cases, checked here
    # before anything is written. The normal launcher passes L1 options to the
    # pinned command line after "--" instead.
    add_l1_arguments(parser)
    return parser


def split_pinned_options(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split the argument vector at the first ``--``.

    Args:
        argv: Arguments of this script.

    Returns:
        ``(own, pinned)``: the arguments of this script and the options that
        go unchanged to the pinned audit stage.
    """

    arguments = list(argv)
    if "--" not in arguments:
        return arguments, []
    index = arguments.index("--")
    return arguments[:index], arguments[index + 1:]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the input check and, with --retro, resolve the retrospective cases.

    Args:
        argv: Optional argument vector; ``None`` reads process arguments.

    Returns:
        Zero when the inputs belong together and every requested case is
        supported.

    Side Effects:
        Writes only a temporary folder, removed afterwards. Prints the
        detected acquisition to stderr and, with --retro, the cases to stdout.
    """

    own, pinned = split_pinned_options(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(own)
    if args.case and not args.retro:
        raise ValueError("--case needs --retro.")
    l1 = l1_settings_from_arguments(args)
    if l1 is not None and not args.retro:
        raise ValueError(
            "--l1-threshold-multiple needs --retro; for the normal reconstruction, pass it to the "
            "pinned command line after --."
        )
    specs = [parse_retro_case_spec(item) for item in args.case]
    check = check_tse_inputs(
        args.twix,
        args.seq,
        peorder=args.tse_peorder,
        output_root=args.output_root,
        virtual_coils=args.virtual_coils,
        extra_args=pinned,
        work_dir=args.work_dir,
    )
    print(f"Input check passed ({check.source}): {check.summary()}", file=sys.stderr)
    if not args.retro:
        return 0
    cases = resolve_retro_cases(
        check,
        specs,
        lr_pe_resolution_mm=args.lr_pe_resolution_mm,
        l1_wavelet_levels=None if l1 is None else l1.wavelet_levels,
    )
    for case, pattern in cases:
        shift = ""
        if case.multiband == 2:
            shift = f", CAIPI shift FOV/{2 * case.acceleration}"
        solve = "" if l1 is None else f"; lambda 0, then L1-wavelet C = {l1.threshold_multiple:g}"
        print(
            f"  case {case.grid}:{case.acceleration} -> retro/{case.case_id} "
            f"({case.target_lines.size} of {case.target_ny} PE lines{shift}; {pattern['summary']}{solve})",
            file=sys.stderr,
        )
        print(f"{case.grid}:{case.acceleration}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TseInputError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(3) from exc
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
