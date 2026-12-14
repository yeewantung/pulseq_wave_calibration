#!/usr/bin/env bash
set -euo pipefail

# Custom mode uses the already prepared ROVir transform, never a new ROI fit.
for argument in "$@"; do
    if [[ "$argument" == --custom-csm || "$argument" == --custom-csm=* || "$argument" == --custom-prepare-only ]]; then
        [[ "${1:-}" == run ]] || { echo "Error: custom CSM requires ROVir run mode." >&2; exit 2; }
        SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
        exec python "$SCRIPT_DIR/mprage_custom_pipeline.py" --mode normal --rovir "${@:2}"
    fi
done

# Reconstruct prepared Wave-MPRAGE data with reviewed ROVir coils.

usage() {
    cat <<'EOF'
Usage:
  sample_mprage_rovir_recon.sh inspect TWIX.dat OUTPUT_ROOT SEQUENCE.seq [--noise-prewhitening | --no-noise-prewhitening]
  sample_mprage_rovir_recon.sh run TWIX.dat OUTPUT_ROOT SEQUENCE.seq --virtual-coils N [--noise-prewhitening | --no-noise-prewhitening] [--n4-bias-correction] [ROI options] [run options]

ROI options (choose exactly one mode):
  --use-recommended                       requires a prior inspect
  --null-box "ro=A:B,lin=C:D,par=E:F"   may run directly; repeat freely
  --null-box-file ROI_BOXES.json          may run directly

Run options:
  --noise-prewhitening   TWIX noise-scan prewhitening (default)
  --no-noise-prewhitening
                         legacy unwhitened contract, e.g. to resume or reuse a
                         source prepared without prewhitening
  --n4-bias-correction   create optional magnitude-only ANTs N4 derivatives
  --ecalib-crop VALUE    override normal ecalib crop or the MPRAGE default (0.6)
  -g                     use GPU for BART Wave only

BART must already be on PATH. Existing normal or vccN source inputs must match
the explicit sources. When none exist, inspect prepares a minimal ROVir-only
source/PSF anchor below OUTPUT_ROOT/normal/rovir.
EOF
}

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
STAGE="$1"
shift
if [[ "$STAGE" == "-h" || "$STAGE" == "--help" ]]; then usage; exit 0; fi
[[ "$STAGE" == "inspect" || "$STAGE" == "run" ]] || {
    echo "Error: command must be inspect or run." >&2
    usage >&2
    exit 2
}
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
TWIX_FILE="$1"
RECONSTRUCTION_ROOT="${2%/}"
SEQUENCE_FILE="$3"
shift 3
# ROVir prewhitens by default; --no-noise-prewhitening selects the legacy contract.
NOISE_PREWHITENING=true
N4_BIAS_CORRECTION=false
FILTERED_ARGS=()
for argument in "$@"; do
    if [[ "$argument" == "--noise-prewhitening" ]]; then
        NOISE_PREWHITENING=true
    elif [[ "$argument" == "-no-noise-prewhitening" || "$argument" == "--no-noise-prewhitening" ]]; then
        NOISE_PREWHITENING=false
    elif [[ "$argument" == "--n4-bias-correction" ]]; then
        N4_BIAS_CORRECTION=true
    else
        FILTERED_ARGS+=("$argument")
    fi
done
set -- "${FILTERED_ARGS[@]}"
[[ -d "$RECONSTRUCTION_ROOT" ]] || {
    echo "Error: selected reconstruction root does not exist: $RECONSTRUCTION_ROOT" >&2
    exit 2
}
RECONSTRUCTION_ROOT="$(cd -- "$RECONSTRUCTION_ROOT" && pwd -P)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKFLOW="$SCRIPT_DIR/mprage_rovir_workflow.py"
ROVIR_ROOT="$RECONSTRUCTION_ROOT/normal/rovir"
FEASIBILITY_ROOT="$ROVIR_ROOT/feasibility"
echo "ROVir reconstruction root: $RECONSTRUCTION_ROOT"

command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
command -v bart >/dev/null || { echo "Error: bart is not on PATH; follow SETUP.md." >&2; exit 2; }
PREPARE_INVOCATION_ARGS=(prepare-invocation "$TWIX_FILE" "$RECONSTRUCTION_ROOT" "$SEQUENCE_FILE")
if [[ "$NOISE_PREWHITENING" == true ]]; then PREPARE_INVOCATION_ARGS+=(--noise-prewhitening); else PREPARE_INVOCATION_ARGS+=(--no-noise-prewhitening); fi
python "$WORKFLOW" "${PREPARE_INVOCATION_ARGS[@]}" >/dev/null
# Use the validated canonical source paths recorded by the normal manifest.
TWIX_FILE="$(python "$WORKFLOW" context "$RECONSTRUCTION_ROOT" --field twix)"
SEQUENCE_FILE="$(python "$WORKFLOW" context "$RECONSTRUCTION_ROOT" --field sequence)"

prepare_calibration_inspection() {
    # Build the indexed ACS diagnostics and their source-bound manifest once.
    python "$WORKFLOW" inspect-prepare "$RECONSTRUCTION_ROOT" >/dev/null
    CALIBRATION="$FEASIBILITY_ROOT/inputs/physical_calibration"
    LOGS="$FEASIBILITY_ROOT/logs"
    mkdir -p "$LOGS"
    INPUT_HDR_HASH="$(sha256sum "$CALIBRATION/physical_set4_kspace.hdr" | awk '{print $1}')"
    INPUT_CFL_HASH="$(sha256sum "$CALIBRATION/physical_set4_kspace.cfl" | awk '{print $1}')"
    IMAGE_COMMAND_RECORD="$LOGS/calibration_image_commands.txt"
    EXPECTED_IMAGE_COMMAND_RECORD="input_header_sha256=$INPUT_HDR_HASH
input_payload_sha256=$INPUT_CFL_HASH
bart fft -iu 7 $CALIBRATION/physical_set4_kspace $CALIBRATION/physical_set4_coil_images
bart rss 8 $CALIBRATION/physical_set4_coil_images $CALIBRATION/physical_set4_rss"
    GENERATED_IMAGES=false
    if [[ -f "$CALIBRATION/physical_set4_coil_images.hdr" && -f "$CALIBRATION/physical_set4_coil_images.cfl" && -f "$CALIBRATION/physical_set4_rss.hdr" && -f "$CALIBRATION/physical_set4_rss.cfl" ]]; then
        [[ -f "$IMAGE_COMMAND_RECORD" && "$(<"$IMAGE_COMMAND_RECORD")" == "$EXPECTED_IMAGE_COMMAND_RECORD" ]] || {
            echo "Error: existing ACS IFFT/RSS images lack the matching source/command record." >&2
            exit 2
        }
        echo "Reusing complete ACS IFFT/RSS images."
    elif [[ -e "$CALIBRATION/physical_set4_coil_images.hdr" || -e "$CALIBRATION/physical_set4_coil_images.cfl" || -e "$CALIBRATION/physical_set4_rss.hdr" || -e "$CALIBRATION/physical_set4_rss.cfl" ]]; then
        echo "Error: incomplete ACS IFFT/RSS output; refusing implicit cleanup." >&2
        exit 2
    else
        bart fft -iu 7 "$CALIBRATION/physical_set4_kspace" "$CALIBRATION/physical_set4_coil_images"
        bart rss 8 "$CALIBRATION/physical_set4_coil_images" "$CALIBRATION/physical_set4_rss"
        printf '%s\n' "$EXPECTED_IMAGE_COMMAND_RECORD" >"$IMAGE_COMMAND_RECORD"
        GENERATED_IMAGES=true
    fi
    if [[ "$GENERATED_IMAGES" == true ]]; then
        bart version >"$LOGS/bart_version_images.txt" 2>&1
    else
        [[ -f "$LOGS/bart_version_images.txt" ]] || { echo "Error: reused ACS images lack a BART version record." >&2; exit 2; }
    fi
    python "$WORKFLOW" inspect-finish "$RECONSTRUCTION_ROOT" "$LOGS/bart_version_images.txt" >/dev/null
}

if [[ "$STAGE" == "inspect" ]]; then
    [[ "$N4_BIAS_CORRECTION" == false ]] || { echo "Error: --n4-bias-correction applies only to run." >&2; exit 2; }
    [[ $# -eq 0 ]] || { echo "Error: inspect accepts exactly TWIX.dat OUTPUT_ROOT SEQUENCE.seq." >&2; exit 2; }
    prepare_calibration_inspection
    echo "Inspect figures: $FEASIBILITY_ROOT/diagnostics/calibration_views"
    echo "ROI recommendation: $FEASIBILITY_ROOT/diagnostics/roi_recommendation/roi_recommendation.json"
    exit 0
fi

run_optional_n4() {
    [[ "$N4_BIAS_CORRECTION" == true ]] || return 0
    python "$SCRIPT_DIR/apply_mprage_n4_bias_correction.py" "$1" "$2"
}

VIRTUAL_COILS=""
ECALIB_CROP=""
USE_GPU=false
USE_RECOMMENDED=false
NULL_BOX_FILE=""
NULL_BOXES=()
while (($#)); do
    case "$1" in
        --virtual-coils) VIRTUAL_COILS="$2"; shift 2 ;;
        --ecalib-crop) ECALIB_CROP="$2"; shift 2 ;;
        --use-recommended) USE_RECOMMENDED=true; shift ;;
        --null-box) NULL_BOXES+=("$2"); shift 2 ;;
        --null-box-file) NULL_BOX_FILE="$2"; shift 2 ;;
        -g) USE_GPU=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$VIRTUAL_COILS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --virtual-coils N is required." >&2; exit 2; }
ROI_MODES=0
[[ "$USE_RECOMMENDED" == true ]] && ROI_MODES=$((ROI_MODES + 1))
[[ ${#NULL_BOXES[@]} -gt 0 ]] && ROI_MODES=$((ROI_MODES + 1))
[[ -n "$NULL_BOX_FILE" ]] && ROI_MODES=$((ROI_MODES + 1))
[[ $ROI_MODES -eq 1 ]] || { echo "Error: choose exactly one ROI input mode." >&2; exit 2; }

# Explicit manual boxes authorize direct execution. Generate any missing ACS
# diagnostics for provenance without introducing a separate review gate.
if [[ ! -f "$FEASIBILITY_ROOT/manifests/calibration_images.json" ]]; then
    if [[ "$USE_RECOMMENDED" == true ]]; then
        echo "Error: run 'inspect' and review its recommended ROI first." >&2
        exit 2
    fi
    echo "Preparing indexed ACS diagnostics for the supplied manual null ROI."
    prepare_calibration_inspection
fi
CANDIDATE_ARGS=()
if [[ ${#NULL_BOXES[@]} -gt 0 ]]; then
    for box in "${NULL_BOXES[@]}"; do CANDIDATE_ARGS+=(--null-box "$box"); done
elif [[ -n "$NULL_BOX_FILE" ]]; then
    CANDIDATE_ARGS+=(--null-box-file "$NULL_BOX_FILE")
else
    CANDIDATE_ARGS+=(--use-recommended)
fi
CANDIDATE_ID="$(python "$WORKFLOW" candidate "$RECONSTRUCTION_ROOT" "${CANDIDATE_ARGS[@]}" --id-only)"
OVERLAY="$FEASIBILITY_ROOT/masks/candidates/$CANDIDATE_ID/review_union_outline.png"
echo "Optional troubleshooting overlay: $OVERLAY"
echo "Candidate ID: $CANDIDATE_ID"
mkdir -p "$FEASIBILITY_ROOT/logs" "$FEASIBILITY_ROOT/transforms/rovir_full"
python "$WORKFLOW" approve "$RECONSTRUCTION_ROOT" "$CANDIDATE_ID" >/dev/null
POSITIVE="$FEASIBILITY_ROOT/inputs/rovir/positive_signal_images"
NEGATIVE="$FEASIBILITY_ROOT/inputs/rovir/negative_interference_images"
TRANSFORM="$FEASIBILITY_ROOT/transforms/rovir_full/transform"
ROVIR_COMMAND="bart rovir $POSITIVE $NEGATIVE $TRANSFORM"
GENERATED_TRANSFORM=false
if [[ -f "$TRANSFORM.hdr" && -f "$TRANSFORM.cfl" ]]; then
    [[ -f "$FEASIBILITY_ROOT/transforms/rovir_full/rovir_command.txt" ]] || { echo "Error: existing transform lacks command record." >&2; exit 2; }
    [[ "$(<"$FEASIBILITY_ROOT/transforms/rovir_full/rovir_command.txt")" == "$ROVIR_COMMAND" ]] || { echo "Error: existing transform used another command." >&2; exit 2; }
    echo "Reusing complete BART ROVir transform."
elif [[ -e "$TRANSFORM.hdr" || -e "$TRANSFORM.cfl" ]]; then
    echo "Error: incomplete BART ROVir transform." >&2
    exit 2
else
    bart rovir "$POSITIVE" "$NEGATIVE" "$TRANSFORM"
    printf '%s\n' "$ROVIR_COMMAND" >"$FEASIBILITY_ROOT/transforms/rovir_full/rovir_command.txt"
    GENERATED_TRANSFORM=true
fi
if [[ "$GENERATED_TRANSFORM" == true ]]; then
    bart version >"$FEASIBILITY_ROOT/logs/bart_version_rovir.txt" 2>&1
else
    [[ -f "$FEASIBILITY_ROOT/logs/bart_version_rovir.txt" ]] || { echo "Error: reused transform lacks a BART version record." >&2; exit 2; }
fi
python "$WORKFLOW" transform-prepare "$RECONSTRUCTION_ROOT" "$FEASIBILITY_ROOT/logs/bart_version_rovir.txt" "$VIRTUAL_COILS" >/dev/null

if [[ -z "$ECALIB_CROP" ]]; then
    ECALIB_CROP="$(python "$WORKFLOW" context "$RECONSTRUCTION_ROOT" --field ecalib_crop)"
fi
INPUTS="$ROVIR_ROOT/bart_inputs"
BART_OUTPUT="$ROVIR_ROOT/bart_output"
NIFTI_OUTPUT="$ROVIR_ROOT/nifti/fista_r0"
mkdir -p "$BART_OUTPUT/fista_r0" "$NIFTI_OUTPUT"
printf -v ECALIB_COMMAND '%q ' bart ecalib -m 1 -c "$ECALIB_CROP" "$INPUTS/kspace_calib" "$BART_OUTPUT/coil_sens"
ECALIB_COMMAND="${ECALIB_COMMAND% }"
if [[ -f "$BART_OUTPUT/coil_sens.hdr" && -f "$BART_OUTPUT/coil_sens.cfl" ]]; then
    [[ -f "$BART_OUTPUT/ecalib_command.txt" && "$(<"$BART_OUTPUT/ecalib_command.txt")" == "$ECALIB_COMMAND" ]] || { echo "Error: existing ROVir CSM used another ecalib command." >&2; exit 2; }
else
    [[ ! -e "$BART_OUTPUT/coil_sens.hdr" && ! -e "$BART_OUTPUT/coil_sens.cfl" ]] || { echo "Error: incomplete ROVir CSM." >&2; exit 2; }
    bart ecalib -m 1 -c "$ECALIB_CROP" "$INPUTS/kspace_calib" "$BART_OUTPUT/coil_sens"
    printf '%s\n' "$ECALIB_COMMAND" >"$BART_OUTPUT/ecalib_command.txt"
fi
if [[ "$USE_GPU" == true ]]; then
    WAVE_ARGS=(-g -w -f -r 0 -i 100 -t 1e-6)
else
    WAVE_ARGS=(-w -f -r 0 -i 100 -t 1e-6)
fi
printf -v WAVE_COMMAND '%q ' bart wave "${WAVE_ARGS[@]}" "$BART_OUTPUT/coil_sens" "$INPUTS/psf" "$INPUTS/wave_kspace" "$BART_OUTPUT/fista_r0/image_wave"
WAVE_COMMAND="${WAVE_COMMAND% }"
if [[ -f "$BART_OUTPUT/fista_r0/image_wave.hdr" && -f "$BART_OUTPUT/fista_r0/image_wave.cfl" ]]; then
    [[ -f "$BART_OUTPUT/fista_r0/wave_command.txt" && "$(<"$BART_OUTPUT/fista_r0/wave_command.txt")" == "$WAVE_COMMAND" ]] || { echo "Error: existing ROVir Wave output used another command." >&2; exit 2; }
else
    [[ ! -e "$BART_OUTPUT/fista_r0/image_wave.hdr" && ! -e "$BART_OUTPUT/fista_r0/image_wave.cfl" ]] || { echo "Error: incomplete ROVir Wave output." >&2; exit 2; }
    bart wave "${WAVE_ARGS[@]}" "$BART_OUTPUT/coil_sens" "$INPUTS/psf" "$INPUTS/wave_kspace" "$BART_OUTPUT/fista_r0/image_wave"
    printf '%s\n' "$WAVE_COMMAND" >"$BART_OUTPUT/fista_r0/wave_command.txt"
fi
mapfile -d '' -t MAGNITUDE_NIFTIS < <(
    find "$NIFTI_OUTPUT" -type f -name '*_part-mag_*.nii.gz' -print0
)
mapfile -d '' -t PHASE_NIFTIS < <(
    find "$NIFTI_OUTPUT" -type f -name '*_part-phase_*.nii.gz' -print0
)
if [[ ${#MAGNITUDE_NIFTIS[@]} -eq 1 && ${#PHASE_NIFTIS[@]} -eq 1 \
      && -f "${MAGNITUDE_NIFTIS[0]%.nii.gz}.json" \
      && -f "${PHASE_NIFTIS[0]%.nii.gz}.json" ]]; then
    echo "Reusing complete nested ROVir magnitude/phase NIfTI outputs."
elif [[ -n "$(find "$NIFTI_OUTPUT" -type f -print -quit)" ]]; then
    echo "Error: existing ROVir NIfTI output is incomplete or ambiguous." >&2
    exit 2
else
    python "$SCRIPT_DIR/convert_mprage_bart_to_nifti.py" \
        --bart-inputs "$INPUTS" --image "$BART_OUTPUT/fista_r0/image_wave" \
        --twix "$TWIX_FILE" --seq "$SEQUENCE_FILE" --output "$NIFTI_OUTPUT" \
        --suffix "BARTWaveMPRAGEROVir${VIRTUAL_COILS}FISTAR0"
fi
python "$WORKFLOW" finalize "$RECONSTRUCTION_ROOT" "$VIRTUAL_COILS" >/dev/null
run_optional_n4 "$NIFTI_OUTPUT" "$ROVIR_ROOT/n4_bias_corrected_nifti/fista_r0"
if [[ "$(python "$WORKFLOW" context "$RECONSTRUCTION_ROOT" --field sampling_class)" == "R3x1" ]]; then
    # Keep the selected R3x1 Wavelet branch visible and resumable in this launcher.
    # Lambda follows the bound source: 4e-2 when prewhitened, else the legacy 3.5e-2.
    WAVELET_LAMBDA="$(python "$WORKFLOW" wavelet-context "$RECONSTRUCTION_ROOT" --field wavelet_lambda_text)"
    echo "Normal ROVir Wavelet lambda: $WAVELET_LAMBDA"
    WAVELET_BART_OUTPUT="$BART_OUTPUT/optimal_wavelet"
    WAVELET_NIFTI_OUTPUT="$ROVIR_ROOT/nifti/optimal_wavelet"
    mkdir -p "$WAVELET_BART_OUTPUT" "$WAVELET_NIFTI_OUTPUT"
    if [[ "$USE_GPU" == true ]]; then
        WAVELET_ARGS=(-g -w -f -r "$WAVELET_LAMBDA" -i 100 -t 1e-6)
    else
        WAVELET_ARGS=(-w -f -r "$WAVELET_LAMBDA" -i 100 -t 1e-6)
    fi
    printf -v WAVELET_COMMAND '%q ' bart wave "${WAVELET_ARGS[@]}" "$BART_OUTPUT/coil_sens" "$INPUTS/psf" "$INPUTS/wave_kspace" "$WAVELET_BART_OUTPUT/image_wave"
    WAVELET_COMMAND="${WAVELET_COMMAND% }"
    if [[ -f "$WAVELET_BART_OUTPUT/image_wave.hdr" && -f "$WAVELET_BART_OUTPUT/image_wave.cfl" ]]; then
        [[ -f "$WAVELET_BART_OUTPUT/wave_command.txt" && "$(<"$WAVELET_BART_OUTPUT/wave_command.txt")" == "$WAVELET_COMMAND" ]] || {
            echo "Error: existing normal ROVir Wavelet output used another command." >&2
            exit 2
        }
    elif [[ -e "$WAVELET_BART_OUTPUT/image_wave.hdr" || -e "$WAVELET_BART_OUTPUT/image_wave.cfl" || -e "$WAVELET_BART_OUTPUT/wave_command.txt" ]]; then
        echo "Error: incomplete normal ROVir Wavelet output." >&2
        exit 2
    else
        bart wave "${WAVELET_ARGS[@]}" "$BART_OUTPUT/coil_sens" "$INPUTS/psf" "$INPUTS/wave_kspace" "$WAVELET_BART_OUTPUT/image_wave"
        printf '%s\n' "$WAVELET_COMMAND" >"$WAVELET_BART_OUTPUT/wave_command.txt"
    fi
    mapfile -d '' -t WAVELET_MAGNITUDE_NIFTIS < <(
        find "$WAVELET_NIFTI_OUTPUT" -type f -name '*_part-mag_*.nii.gz' -print0
    )
    mapfile -d '' -t WAVELET_PHASE_NIFTIS < <(
        find "$WAVELET_NIFTI_OUTPUT" -type f -name '*_part-phase_*.nii.gz' -print0
    )
    if [[ ${#WAVELET_MAGNITUDE_NIFTIS[@]} -eq 1 && ${#WAVELET_PHASE_NIFTIS[@]} -eq 1 \
          && -f "${WAVELET_MAGNITUDE_NIFTIS[0]%.nii.gz}.json" \
          && -f "${WAVELET_PHASE_NIFTIS[0]%.nii.gz}.json" ]]; then
        echo "Reusing complete normal ROVir Wavelet magnitude/phase NIfTI outputs."
    elif [[ -n "$(find "$WAVELET_NIFTI_OUTPUT" -type f -print -quit)" ]]; then
        echo "Error: existing normal ROVir Wavelet NIfTI output is incomplete or ambiguous." >&2
        exit 2
    else
        python "$SCRIPT_DIR/convert_mprage_bart_to_nifti.py" \
            --bart-inputs "$INPUTS" --image "$WAVELET_BART_OUTPUT/image_wave" \
            --twix "$TWIX_FILE" --seq "$SEQUENCE_FILE" --output "$WAVELET_NIFTI_OUTPUT" \
            --suffix "BARTWaveMPRAGENativeR3x1ROVir${VIRTUAL_COILS}OptimalWavelet"
    fi
    python "$WORKFLOW" finalize-wavelet "$RECONSTRUCTION_ROOT" >/dev/null
    run_optional_n4 \
        "$WAVELET_NIFTI_OUTPUT" \
        "$ROVIR_ROOT/n4_bias_corrected_nifti/optimal_wavelet"
else
    echo "Normal R1 ROVir remains FISTA-r0-only; no R1 Wavelet value is selected."
fi
echo "Completed canonical ROVir branch: $ROVIR_ROOT"
echo "Contract: $ROVIR_ROOT/manifest.json"
echo "QC directory: $ROVIR_ROOT/qc"
