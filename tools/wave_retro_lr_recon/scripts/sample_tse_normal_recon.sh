#!/usr/bin/env bash
set -euo pipefail

# Reconstruct one measured Wave-TSE scan, MB1 or MB2, with the pinned wave-tse
# command line into OUTPUT_ROOT/vccN/normal (audit, calibration and lambda-0
# CG-SENSE). The multiband factor, PE acceleration and Wave axes come from the
# data and the sequence; an input check first confirms that the sequence (and
# its PE-order sidecar) acquired the TWIX file and stops before anything is
# written to OUTPUT_ROOT otherwise.

usage() {
    echo "Usage: $0 TWIX.dat OUTPUT_ROOT SEQUENCE.seq [--virtual-coils N] [--espirit-crop C] [-g]"
    echo "       [--tse-peorder PEORDER.mat] [--csm-device INDEX | --csm-workers N] [--threads N]"
    echo "       [--max-iterations N] [--tolerance VALUE] [--min-free-gib GIB]"
    echo "       [--psf-fit-range START STOP] [--psf-low-amplitude-c-fallback]"
    echo "       [-- EXTRA_PINNED_OPTIONS...]"
    echo "MB1 and MB2 scans are both accepted; the sequence must be the one that acquired TWIX.dat."
    echo "Defaults: --virtual-coils 24, --espirit-crop 0.8, CPU. -g runs the solver on CUDA;"
    echo "--csm-device INDEX runs ESPIRiT on that GPU (needs CuPy). Options after -- go unchanged"
    echo "to the pinned command line, for example --l1-threshold-multiple 0.5."
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
TWIX_FILE="$1"; OUTPUT_ROOT="${2%/}"; SEQUENCE_FILE="$3"; shift 3
VIRTUAL_COILS=24; ESPIRIT_CROP="0.8"; USE_GPU=false
TSE_PEORDER=""; CSM_DEVICE="-1"; CSM_WORKERS=1; THREADS=""
MAX_ITERATIONS=800; TOLERANCE="1e-6"; MIN_FREE_GIB=10
PSF_FIT_START=""; PSF_FIT_STOP=""; PSF_C_FALLBACK=false
EXTRA_ARGS=()
need_value() { [[ $# -ge 2 ]] || { echo "Error: $1 needs a value." >&2; exit 2; }; }
while (($#)); do
    case "$1" in
        --virtual-coils) need_value "$@"; VIRTUAL_COILS="$2"; shift 2 ;;
        --espirit-crop) need_value "$@"; ESPIRIT_CROP="$2"; shift 2 ;;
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
        --) shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$VIRTUAL_COILS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --virtual-coils must be a positive integer." >&2; exit 2; }
# Options that this launcher sets itself cannot follow "--", also not as
# "--name=value" or as an abbreviation that the pinned parser would accept.
RESERVED_OPTIONS=(--output-dir --calibration-dir --calibration-twix --calibration-seq --calibration-labels --tse-twix --tse-seq --tse-peorder --stage --virtual-coils --espirit-crop --device --csm-device --csm-workers --threads --max-iterations --tolerance --min-free-gib --psf-fit-range --psf-low-amplitude-c-fallback)
for extra in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    [[ "$extra" == --?* ]] || continue
    extra_name="${extra%%=*}"
    for reserved in "${RESERVED_OPTIONS[@]}"; do
        if [[ "$reserved" == "$extra_name"* ]]; then echo "Error: $extra_name is set by this launcher ($reserved) and cannot follow --." >&2; exit 2; fi
    done
done
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WAVE_TSE_RECON="$SCRIPT_DIR/../../../external/wave-tse/recon/recon_wave_tse_from_twix_nifti.py"
NORMAL_ROOT="$OUTPUT_ROOT/vcc$VIRTUAL_COILS/normal"
command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
[[ -f "$WAVE_TSE_RECON" ]] || { echo "Error: pinned wave-tse is missing; run 'git submodule update --init external/wave-tse' in the repository root." >&2; exit 2; }

# Input check: the pinned audit runs into a temporary folder first (or an
# earlier passed audit of the same files is reused), so a TWIX file given with
# a sequence that did not acquire it stops here, before OUTPUT_ROOT is written.
CHECK_ARGS=("$TWIX_FILE" "$SEQUENCE_FILE" --output-root "$OUTPUT_ROOT" --virtual-coils "$VIRTUAL_COILS")
[[ -n "$TSE_PEORDER" ]] && CHECK_ARGS+=(--tse-peorder "$TSE_PEORDER")
python "$SCRIPT_DIR/tse_input_check.py" "${CHECK_ARGS[@]}" -- ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

RECON_ARGS=(--tse-twix "$TWIX_FILE" --tse-seq "$SEQUENCE_FILE" --output-dir "$NORMAL_ROOT" --virtual-coils "$VIRTUAL_COILS" --espirit-crop "$ESPIRIT_CROP")
RECON_ARGS+=(--csm-device "$CSM_DEVICE" --csm-workers "$CSM_WORKERS" --max-iterations "$MAX_ITERATIONS" --tolerance "$TOLERANCE" --min-free-gib "$MIN_FREE_GIB")
[[ -n "$TSE_PEORDER" ]] && RECON_ARGS+=(--tse-peorder "$TSE_PEORDER")
[[ -n "$THREADS" ]] && RECON_ARGS+=(--threads "$THREADS")
[[ -n "$PSF_FIT_START" ]] && RECON_ARGS+=(--psf-fit-range "$PSF_FIT_START" "$PSF_FIT_STOP")
[[ "$PSF_C_FALLBACK" == true ]] && RECON_ARGS+=(--psf-low-amplitude-c-fallback)
[[ "$USE_GPU" == true ]] && RECON_ARGS+=(--device cuda)

python "$WAVE_TSE_RECON" "${RECON_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
echo "Normal Wave-TSE complete: $NORMAL_ROOT/nifti"
