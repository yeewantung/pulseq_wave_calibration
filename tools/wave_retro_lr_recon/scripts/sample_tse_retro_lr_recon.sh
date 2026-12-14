#!/usr/bin/env bash
set -euo pipefail

# Reconstruct retrospective Wave-TSE cases from one measured scan that is fully
# sampled along PE (Ry 1): native-grid R2, R3 and R4. The PE-low-resolution case
# is disabled in the default batch (see CASES below) and runs only on request
# (--case lin-low-resolution:R).

usage() {
    echo "Usage: $0 TWIX.dat OUTPUT_ROOT SEQUENCE.seq [--virtual-coils N] [--espirit-crop C] [-g]"
    echo "       [--lr-pe-resolution-mm VALUE] [--case GRID:R]..."
    echo "       [--tse-peorder PEORDER.mat] [--csm-device INDEX | --csm-workers N] [--threads N]"
    echo "       [--max-iterations N] [--tolerance VALUE] [--min-free-gib GIB]"
    echo "       [--psf-fit-range START STOP] [--psf-low-amplitude-c-fallback]"
    echo "Defaults: --virtual-coils 20, --espirit-crop 0.8, CPU, and the cases native:2 native:3"
    echo "native:4. A PE-low-resolution case is not part of the default batch; request it with"
    echo "--case lin-low-resolution:R (--lr-pe-resolution-mm, default 1). Repeat the calibration"
    echo "and solver options of the normal reconstruction of the same OUTPUT_ROOT."
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
TWIX_FILE="$1"; OUTPUT_ROOT="${2%/}"; SEQUENCE_FILE="$3"; shift 3
VIRTUAL_COILS=20; ESPIRIT_CROP="0.8"; USE_GPU=false; LR_PE_RESOLUTION_MM="1"
TSE_PEORDER=""; CSM_DEVICE="-1"; CSM_WORKERS=1; THREADS=""
MAX_ITERATIONS=800; TOLERANCE="1e-6"; MIN_FREE_GIB=10
PSF_FIT_START=""; PSF_FIT_STOP=""; PSF_C_FALLBACK=false
CASES=()
need_value() { [[ $# -ge 2 ]] || { echo "Error: $1 needs a value." >&2; exit 2; }; }
while (($#)); do
    case "$1" in
        --virtual-coils) need_value "$@"; VIRTUAL_COILS="$2"; shift 2 ;;
        --espirit-crop) need_value "$@"; ESPIRIT_CROP="$2"; shift 2 ;;
        --lr-pe-resolution-mm) need_value "$@"; LR_PE_RESOLUTION_MM="$2"; shift 2 ;;
        --case) need_value "$@"; CASES+=("$2"); shift 2 ;;
        --tse-peorder) need_value "$@"; TSE_PEORDER="$2"; shift 2 ;;
        --csm-device) need_value "$@"; CSM_DEVICE="$2"; shift 2 ;;
        --csm-workers) need_value "$@"; CSM_WORKERS="$2"; shift 2 ;;
        --threads) need_value "$@"; THREADS="$2"; shift 2 ;;
        --max-iterations) need_value "$@"; MAX_ITERATIONS="$2"; shift 2 ;;
        --tolerance) need_value "$@"; TOLERANCE="$2"; shift 2 ;;
        --min-free-gib) need_value "$@"; MIN_FREE_GIB="$2"; shift 2 ;;
        --psf-fit-range) [[ $# -ge 3 ]] || { echo "Error: --psf-fit-range needs START STOP." >&2; exit 2; }; PSF_FIT_START="$2"; PSF_FIT_STOP="$3"; shift 3 ;;
        --psf-low-amplitude-c-fallback) PSF_C_FALLBACK=true; shift ;;
        -g) USE_GPU=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$VIRTUAL_COILS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --virtual-coils must be a positive integer." >&2; exit 2; }
if ((${#CASES[@]} == 0)); then
    CASES=(native:2 native:3 native:4)
    # The PE-low-resolution R2 case is disabled in the default batch; uncomment to restore it.
    # CASES+=(lin-low-resolution:2)
fi
for case_spec in "${CASES[@]}"; do
    [[ "$case_spec" =~ ^(native|lin-low-resolution):([2-9]|[1-9][0-9]+)$ ]] || { echo "Error: --case must be native:R or lin-low-resolution:R with R of at least 2; got $case_spec" >&2; exit 2; }
done
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WAVE_TSE_RECON="$SCRIPT_DIR/../../../external/wave-tse/recon/recon_wave_tse_from_twix_nifti.py"
STANDARD_ROOT="$OUTPUT_ROOT/vcc$VIRTUAL_COILS"; NORMAL_ROOT="$STANDARD_ROOT/normal"; RETRO_ROOT="$STANDARD_ROOT/retro"
command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
[[ -f "$WAVE_TSE_RECON" ]] || { echo "Error: pinned wave-tse is missing; run 'git submodule update --init external/wave-tse' in the repository root." >&2; exit 2; }

# Normal audit and calibration (coil basis, coil maps, Wave PSF) with the
# pinned command line. Existing products of the same inputs and settings are
# validated and reused; the normal image itself is not reconstructed here.
CALIBRATION_ARGS=(--tse-twix "$TWIX_FILE" --tse-seq "$SEQUENCE_FILE" --output-dir "$NORMAL_ROOT" --stage calibration --virtual-coils "$VIRTUAL_COILS")
CALIBRATION_ARGS+=(--csm-device "$CSM_DEVICE" --csm-workers "$CSM_WORKERS" --max-iterations "$MAX_ITERATIONS" --tolerance "$TOLERANCE" --min-free-gib "$MIN_FREE_GIB")
[[ -n "$TSE_PEORDER" ]] && CALIBRATION_ARGS+=(--tse-peorder "$TSE_PEORDER")
[[ -n "$THREADS" ]] && CALIBRATION_ARGS+=(--threads "$THREADS")
[[ -n "$PSF_FIT_START" ]] && CALIBRATION_ARGS+=(--psf-fit-range "$PSF_FIT_START" "$PSF_FIT_STOP")
[[ "$PSF_C_FALLBACK" == true ]] && CALIBRATION_ARGS+=(--psf-low-amplitude-c-fallback)
python "$WAVE_TSE_RECON" "${CALIBRATION_ARGS[@]}"

# One process per case: every case reads only its retained measured lines.
CASE_ARGS=("$TWIX_FILE" "$OUTPUT_ROOT" "$SEQUENCE_FILE" --virtual-coils "$VIRTUAL_COILS" --espirit-crop "$ESPIRIT_CROP" --lr-pe-resolution-mm "$LR_PE_RESOLUTION_MM")
CASE_ARGS+=(--csm-device "$CSM_DEVICE" --csm-workers "$CSM_WORKERS" --max-iterations "$MAX_ITERATIONS" --tolerance "$TOLERANCE" --min-free-gib "$MIN_FREE_GIB")
[[ -n "$TSE_PEORDER" ]] && CASE_ARGS+=(--tse-peorder "$TSE_PEORDER")
[[ -n "$THREADS" ]] && CASE_ARGS+=(--threads "$THREADS")
[[ "$USE_GPU" == true ]] && CASE_ARGS+=(--device cuda)
for case_spec in "${CASES[@]}"; do
    python "$SCRIPT_DIR/tse_retro_recon.py" "${CASE_ARGS[@]}" --grid "${case_spec%%:*}" --acceleration "${case_spec##*:}"
done
echo "Retrospective Wave-TSE complete: $RETRO_ROOT (${CASES[*]})"
