#!/usr/bin/env bash
# Run one resumable prewhitened, noise-controlled two-echo GRE Wavelet sweep.
#
# The R1 source is prewhitened, compressed 44-to-24, and (when configured)
# split into a test source a = y + alpha z and an independent reference
# b = y - z / alpha.  The run stops once for visual approval of the SynthStrip
# brain mask; rerunning the same command afterwards resumes from the
# completed stages.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 CONFIG.local.json --confirm-run"
    echo "Runs preparation, pauses for brain-mask approval, then reconstructs and evaluates."
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }
[[ $# -eq 2 && "$2" == "--confirm-run" ]] || { usage >&2; exit 2; }
CONFIG="$(realpath -m "$1")"
ENTRY="$SCRIPT_DIR/gre_synthetic_wave_sweep.py"

command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
command -v bart >/dev/null || { echo "Error: bart is not on PATH." >&2; exit 2; }

python "$ENTRY" --config "$CONFIG" validate-config >/dev/null
read -r RUN_ROOT SPLIT < <(python - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

document = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if document.get("format_version") != 4:
    raise SystemExit("The noise-controlled GRE sweep requires format_version=4")
split = document["noise"].get("independent_reference") is not None
print((Path(document["output_parent"]) / document["run_name"]).resolve(), int(split))
PY
)
[[ -n "${RUN_ROOT:-}" ]] || { echo "Error: configuration check failed." >&2; exit 2; }

mkdir -p "$RUN_ROOT/logs"
exec > >(tee -a "$RUN_ROOT/logs/run_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

run_entry() {
    python "$ENTRY" --config "$CONFIG" "$@" --confirm-run-root "$RUN_ROOT"
}

evaluate_reference() {
    run_entry evaluate --sweep coarse --reference "$1"
    run_entry plot --sweep coarse --reference "$1"
    run_entry evaluate-shared-lambda --sweep coarse --reference "$1"
    run_entry plot-shared-lambda --sweep coarse --reference "$1"
}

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
