#!/usr/bin/env python3
"""Prepare native and direct-crop LR R3x2 Wave-MPRAGE BART inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

TOOL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.mprage import (  # noqa: E402
    DEFAULT_RETRO_CASE_IDS,
    MPRAGE_NOISE_PREWHITENING_DEFAULT,
    prepare_retro_mprage,
)
from wave_retro_lr.standard import DEFAULT_VIRTUAL_COILS  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI paths and prepare native plus retrospective MPRAGE inputs.

    Args:
        argv: Optional argument vector; ``None`` reads the process arguments.

    Returns:
        Zero after all BART input sets are ready.
    """
    args = _parser().parse_args(argv)
    prepare_retro_mprage(
        args.twix,
        args.output,
        args.seq,
        virtual_coils=args.virtual_coils,
        case_ids=DEFAULT_RETRO_CASE_IDS if args.case is None else args.case,
        psf_coefficient_processing=args.psf_coefficient_processing,
        psf_fit_kx_min=args.psf_fit_kx_min,
        psf_fit_kx_max=args.psf_fit_kx_max,
        psf_fit_y_min=args.psf_fit_y_min,
        psf_fit_y_max=args.psf_fit_y_max,
        psf_fit_z_min=args.psf_fit_z_min,
        psf_fit_z_max=args.psf_fit_z_max,
        noise_prewhitening=args.noise_prewhitening,
        standard_prewhitening_contract=True,
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    """Build the retrospective MPRAGE preparation command-line interface.

    Returns:
        Configured parser for TWIX, shared output root, and sequence paths.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("twix", type=Path, help="Wave-encoded Siemens TWIX file.")
    parser.add_argument(
        "output", type=Path, help="Same dataset output root used by the normal script."
    )
    parser.add_argument("seq", type=Path, help="Matching integrated Wave-MPRAGE sequence.")
    parser.add_argument(
        "--virtual-coils",
        type=int,
        default=DEFAULT_VIRTUAL_COILS,
        help="Standard-PCA channel count written below OUTPUT_ROOT/vccN.",
    )
    prewhitening = parser.add_mutually_exclusive_group()
    prewhitening.add_argument(
        "--noise-prewhitening",
        dest="noise_prewhitening",
        action="store_true",
        default=MPRAGE_NOISE_PREWHITENING_DEFAULT,
        help=(
            "Whiten receive noise with the TWIX noise-adjust scan before "
            "standard PCA (the standard MPRAGE default)."
        ),
    )
    prewhitening.add_argument(
        "-no-noise-prewhitening",
        "--no-noise-prewhitening",
        dest="noise_prewhitening",
        action="store_false",
        help=(
            "Select the legacy unwhitened contract, for example to resume an "
            "OUTPUT_ROOT/vccN tree prepared before whitening became the default."
        ),
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=(
            "native_r3x2",
            "lr_x_1p5mm_r3x2",
            "lr_y_1p5mm_r3x2",
            "lr_xy_1p25mm_r3x2",
        ),
        default=None,
        help="R3x2 case to prepare; repeat to override the reduced default set.",
    )
    parser.add_argument(
        "--psf-coefficient-processing",
        choices=("smooth", "sine-line"),
        default="sine-line",
        help=(
            "PSF coefficient processing. Sine-line selects its range automatically "
            "unless both manual kx bounds are supplied."
        ),
    )
    parser.add_argument(
        "--psf-fit-kx-min",
        type=int,
        help="Inclusive manual sine-line readout index; omit both bounds for automatic selection.",
    )
    parser.add_argument(
        "--psf-fit-kx-max",
        type=int,
        help="Exclusive manual sine-line readout index; omit both bounds for automatic selection.",
    )
    parser.add_argument(
        "--psf-fit-y-min", type=int, help="Inclusive manual sin-projection spatial index."
    )
    parser.add_argument(
        "--psf-fit-y-max", type=int, help="Exclusive manual sin-projection spatial index."
    )
    parser.add_argument(
        "--psf-fit-z-min", type=int, help="Inclusive manual cos-projection spatial index."
    )
    parser.add_argument(
        "--psf-fit-z-max", type=int, help="Exclusive manual cos-projection spatial index."
    )
    return parser


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
