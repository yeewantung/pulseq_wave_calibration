#!/usr/bin/env python3
"""Prepare native and exact LIN-cropped measured multi-echo GRE R3x2 inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

TOOL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_ROOT))

from wave_retro_lr.gre import (  # noqa: E402
    GRE_NOISE_PREWHITENING_DEFAULT,
    prepare_retro_gre,
)
from wave_retro_lr.standard import DEFAULT_VIRTUAL_COILS  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the retrospective GRE preparation CLI.

    Returns:
        Configured argument parser.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("twix", type=Path, help="Measured native R3x1 Wave-GRE TWIX file.")
    parser.add_argument("output", type=Path, help="Exact user-selected output root.")
    parser.add_argument("seq", type=Path, help="Matching integrated Wave-GRE sequence.")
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
        default=GRE_NOISE_PREWHITENING_DEFAULT,
        help=(
            "Whiten receive noise with the TWIX noise-adjust scan before "
            "standard PCA (the GRE default)."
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
        "--psf-coefficient-processing",
        choices=("smooth", "sine-line"),
        default="sine-line",
        help=(
            "PSF coefficient processing; sine-line uses automatic bounds when "
            "none are supplied."
        ),
    )
    parser.add_argument("--psf-fit-kx-min", type=int)
    parser.add_argument("--psf-fit-kx-max", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare retrospective GRE inputs from parsed command-line paths.

    Args:
        argv: Optional argument vector.

    Returns:
        Zero after successful preparation.
    """

    args = _parser().parse_args(argv)
    prepare_retro_gre(
        args.twix,
        args.output,
        args.seq,
        virtual_coils=args.virtual_coils,
        psf_coefficient_processing=args.psf_coefficient_processing,
        psf_fit_kx_min=args.psf_fit_kx_min,
        psf_fit_kx_max=args.psf_fit_kx_max,
        noise_prewhitening=args.noise_prewhitening,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
