#!/usr/bin/env bash
set -euo pipefail

# Collect existing Wave-TSE magnitude/phase NIfTIs; do not derive or apply a mask.

usage() {
    echo "Usage: $0 OUTPUT_ROOT [--require-retro]"
    echo "--require-retro requires the default retrospective batch of the measured multiband"
    echo "factor (MB1: native and synthetic-mb2 R2, R3, R4; MB2: native R3, R5)."
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
OUTPUT_ROOT="${1%/}"
shift

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }

python "$SCRIPT_DIR/build_tse_nifti_collection.py" \
    "$OUTPUT_ROOT" \
    "$@"
