#!/usr/bin/env bash
# Run one resumable prewhitened, noise-controlled two-echo GRE Wavelet sweep.
#
# The R1 source is prewhitened, compressed 44-to-24, and (when configured)
# split into a test source a = y + alpha z and an independent reference
# b = y - z / alpha.  The run stops once for visual approval of the SynthStrip
# brain mask; rerunning the same command afterwards resumes from the
# completed stages.
#
# A configuration with a case_extension block instead extends a finished run
# with new cases (for example native_r3x2 and lin_low_resolution_r3x2). It
# reuses the run's noise split, operator, CSM, references, and approved mask
# read-only and writes only new directories named after the extension.
#
# Optional environment for shared hosts:
#   GRE_HEAVY_STAGE_LOCK   flock file taken around the memory-heavy preparation
#   GRE_MIN_FREE_GPU_MIB   free GPU memory required before each BART launch

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 CONFIG.local.json --confirm-run"
    echo "Runs preparation, pauses for brain-mask approval, then reconstructs and evaluates."
    echo "With a case_extension configuration: prepares, reconstructs, and evaluates the new cases only."
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }
[[ $# -eq 2 && "$2" == "--confirm-run" ]] || { usage >&2; exit 2; }
CONFIG="$(realpath -m "$1")"
ENTRY="$SCRIPT_DIR/gre_synthetic_wave_sweep.py"

command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
command -v bart >/dev/null || { echo "Error: bart is not on PATH." >&2; exit 2; }

python "$ENTRY" --config "$CONFIG" validate-config >/dev/null
read -r RUN_ROOT SPLIT EXTENSION < <(python - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

document = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if document.get("format_version") != 4:
    raise SystemExit("The noise-controlled GRE sweep requires format_version=4")
split = document["noise"].get("independent_reference") is not None
extension = (document.get("case_extension") or {}).get("name", "-")
print((Path(document["output_parent"]) / document["run_name"]).resolve(), int(split), extension)
PY
)
[[ -n "${RUN_ROOT:-}" ]] || { echo "Error: configuration check failed." >&2; exit 2; }

LOG_PREFIX="run"
[[ "$EXTENSION" != "-" ]] && LOG_PREFIX="$EXTENSION"
mkdir -p "$RUN_ROOT/logs"
exec > >(tee -a "$RUN_ROOT/logs/${LOG_PREFIX}_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

run_entry() {
    python "$ENTRY" --config "$CONFIG" "$@" --confirm-run-root "$RUN_ROOT"
}

evaluate_reference() {
    run_entry evaluate --sweep coarse --reference "$1"
    run_entry plot --sweep coarse --reference "$1"
    run_entry evaluate-shared-lambda --sweep coarse --reference "$1"
    run_entry plot-shared-lambda --sweep coarse --reference "$1"
}

# Case extension: time every stage and report its peak resident memory; the
# memory-heavy preparation optionally waits for a host-wide lock first.
extension_stage() {
    local label="$1"
    shift
    local command=(python "$ENTRY" --config "$CONFIG" "$@" --confirm-run-root "$RUN_ROOT")
    if [[ "$label" == heavy:* && -n "${GRE_HEAVY_STAGE_LOCK:-}" ]]; then
        echo "== $label: waiting for lock $GRE_HEAVY_STAGE_LOCK"
        command=(flock "$GRE_HEAVY_STAGE_LOCK" "${command[@]}")
    fi
    echo "== $label: start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    free -g | sed -n 1,2p
    /usr/bin/time -f "== $label: elapsed %e s, peak RSS %M KiB" "${command[@]}"
}

if [[ "$EXTENSION" != "-" ]]; then
    SWEEP="coarse_$EXTENSION"
    extension_stage heavy:prepare-case-extension prepare-case-extension
    nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv
    extension_stage reconstruct reconstruct --sweep "$SWEEP" --resume \
        --min-free-gpu-mib "${GRE_MIN_FREE_GPU_MIB:-0}"
    extension_stage export-nifti export-nifti --sweep "$SWEEP"
    REFERENCES=(primary)
    [[ "$SPLIT" == "1" ]] && REFERENCES+=(shared-noise)
    for REFERENCE in "${REFERENCES[@]}"; do
        extension_stage "evaluate $REFERENCE" evaluate --sweep "$SWEEP" --reference "$REFERENCE"
        extension_stage "plot $REFERENCE" plot --sweep "$SWEEP" --reference "$REFERENCE"
        extension_stage "evaluate-shared-lambda $REFERENCE" \
            evaluate-shared-lambda --sweep "$SWEEP" --reference "$REFERENCE"
        extension_stage "plot-shared-lambda $REFERENCE" \
            plot-shared-lambda --sweep "$SWEEP" --reference "$REFERENCE"
    done
    echo "GRE case extension $EXTENSION complete: $RUN_ROOT (sweep $SWEEP)"
    echo "No parameter winner was selected."
    exit 0
fi

run_entry inspect-metadata
run_entry prepare-source
run_entry prepare-operator
run_entry validate-operator
run_entry prepare-csm
run_entry prepare-references
run_entry prepare-brain-mask

MASK_STATUS="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' \
    "$RUN_ROOT/preparation/brain_mask/manifest.json")"
if [[ "$MASK_STATUS" != "complete" ]]; then
    echo "Paused: the SynthStrip brain mask awaits visual approval."
    echo "Review: $RUN_ROOT/preparation/brain_mask/qc/brain_mask_candidate_synthstrip_overlay.png"
    echo "Mask:   $RUN_ROOT/preparation/brain_mask/candidates/synthstrip/brain_mask_resampled_to_gre_ras.nii.gz"
    echo "Approve (same Python environment), then rerun this command:"
    echo "  python $ENTRY --config $CONFIG approve-brain-mask --confirm-run-root $RUN_ROOT \\"
    echo "      --decision approve --brain-mask-candidate synthstrip --reviewer YOUR_NAME"
    exit 0
fi

run_entry prepare-cases
run_entry reconstruct --sweep coarse --resume
run_entry export-nifti --sweep coarse
evaluate_reference primary
if [[ "$SPLIT" == "1" ]]; then
    evaluate_reference shared-noise
fi

echo "GRE noise-controlled shared-echo Wavelet sweep complete: $RUN_ROOT"
echo "Primary metrics use the independent-noise reference; *_shared_noise_reference repeats the historical design."
echo "No parameter winner was selected."
