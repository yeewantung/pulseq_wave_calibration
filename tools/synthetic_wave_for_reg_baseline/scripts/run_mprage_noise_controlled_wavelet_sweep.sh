#!/usr/bin/env bash
# Run one resumable prewhitened, noise-controlled synthetic-Wave MPRAGE Wavelet sweep.
#
# The 64-channel R1 product MPRAGE is prewhitened, compressed 64-to-24, and
# (when configured) split into a test source a = y + alpha z and an
# independent reference b = y - z / alpha.  The run stops once for visual
# approval of the SynthStrip brain mask; rerunning the same command afterwards
# resumes from the completed stages.
#
# Optional environment:
#   BART_ECALIB_LOCK  flock file shared with other memory-heavy jobs on the
#                     host.  When set, prepare-source and prepare-csm (BART
#                     ecalib) run under "flock $BART_ECALIB_LOCK".
#
# Every stage appends its wall time and peak RSS to logs/stage_resources.tsv.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 CONFIG.local.json --confirm-run [--new-run]"
    echo "Runs preparation, pauses for brain-mask approval, then reconstructs and evaluates."
    echo "--new-run refuses to start when the configured run root already exists."
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }
[[ $# -ge 2 && "$2" == "--confirm-run" ]] || { usage >&2; exit 2; }
NEW_RUN=0
if [[ $# -eq 3 ]]; then
    [[ "$3" == "--new-run" ]] || { usage >&2; exit 2; }
    NEW_RUN=1
elif [[ $# -gt 3 ]]; then
    usage >&2
    exit 2
fi
CONFIG="$(realpath -m "$1")"
ENTRY="$SCRIPT_DIR/mprage_noise_controlled_sweep.py"

command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
command -v bart >/dev/null || { echo "Error: bart is not on PATH." >&2; exit 2; }
command -v flock >/dev/null || { echo "Error: flock is not on PATH." >&2; exit 2; }
[[ -x /usr/bin/time ]] || { echo "Error: /usr/bin/time is required for stage accounting." >&2; exit 2; }

python "$ENTRY" --config "$CONFIG" validate-config >/dev/null
read -r RUN_ROOT SPLIT < <(python - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

document = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
split = document["noise"].get("independent_reference") is not None
print((Path(document["output_parent"]) / document["run_name"]).resolve(), int(split))
PY
)
[[ -n "${RUN_ROOT:-}" ]] || { echo "Error: configuration check failed." >&2; exit 2; }
if [[ "$NEW_RUN" == "1" && -e "$RUN_ROOT" ]]; then
    echo "Error: --new-run given but the run root already exists: $RUN_ROOT" >&2
    exit 2
fi

mkdir -p "$RUN_ROOT/logs"
exec > >(tee -a "$RUN_ROOT/logs/run_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
RESOURCES="$RUN_ROOT/logs/stage_resources.tsv"
[[ -f "$RESOURCES" ]] || printf 'utc\tstage\telapsed_s\tmax_rss_kb\texit_status\n' > "$RESOURCES"

# Run one workflow operation, optionally under the shared memory lock, and
# record its wall time and peak resident memory.
run_stage() {
    local locked="$1"
    local label="$2"
    shift 2
    local measure=(/usr/bin/time -a -o "$RESOURCES"
        -f "$(date -u +%Y-%m-%dT%H:%M:%SZ)\t$label\t%e\t%M\t%x")
    local command=(python "$ENTRY" --config "$CONFIG" "$@" --confirm-run-root "$RUN_ROOT")
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) start $label"
    if [[ "$locked" == "locked" && -n "${BART_ECALIB_LOCK:-}" ]]; then
        echo "   waiting for lock $BART_ECALIB_LOCK"
        flock "$BART_ECALIB_LOCK" "${measure[@]}" "${command[@]}"
    else
        "${measure[@]}" "${command[@]}"
    fi
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) done $label"
}

evaluate_reference() {
    run_stage free "evaluate-$1" evaluate --reference "$1"
    run_stage free "plot-$1" plot --reference "$1"
}

run_stage free inspect-metadata inspect-metadata
run_stage locked prepare-source prepare-source
run_stage free prepare-operator prepare-operator
run_stage free validate-operator validate-operator
run_stage locked prepare-csm prepare-csm
run_stage free prepare-references prepare-references
run_stage free prepare-brain-mask prepare-brain-mask

MASK_STATUS="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' \
    "$RUN_ROOT/preparation/brain_mask/manifest.json")"
if [[ "$MASK_STATUS" != "complete" ]]; then
    echo "Paused: the SynthStrip brain mask awaits visual approval."
    echo "Review: $RUN_ROOT/preparation/brain_mask/qc/brain_mask_candidate_synthstrip_overlay.png"
    echo "Mask:   $RUN_ROOT/preparation/brain_mask/candidates/synthstrip/brain_mask_binary_ras.nii.gz"
    echo "Approve (same Python environment), then rerun this command without --new-run:"
    echo "  python $ENTRY --config $CONFIG approve-brain-mask --confirm-run-root $RUN_ROOT \\"
    echo "      --decision approve --brain-mask-candidate synthstrip --reviewer YOUR_NAME"
    exit 0
fi

run_stage free prepare-cases prepare-cases
run_stage free reconstruct reconstruct --resume
run_stage free export-nifti export-nifti
evaluate_reference primary
if [[ "$SPLIT" == "1" ]]; then
    evaluate_reference shared-noise
fi

echo "MPRAGE noise-controlled Wavelet sweep complete: $RUN_ROOT"
echo "Primary metrics use the independent-noise reference; *_shared_noise_reference repeats the historical design."
echo "No parameter winner was selected."
