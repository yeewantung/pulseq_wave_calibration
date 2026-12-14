#!/usr/bin/env bash
set -euo pipefail

# An explicitly bound custom CSM uses isolated outputs and never recalibrates.
for argument in "$@"; do
    if [[ "$argument" == --custom-csm || "$argument" == --custom-csm=* || "$argument" == --custom-prepare-only ]]; then
        SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
        exec python "$SCRIPT_DIR/mprage_custom_pipeline.py" --mode normal "$@"
    fi
done

# Prepare and resumably reconstruct one count-specific standard-PCA MPRAGE variant.

# Explicit metal mode has isolated outputs and guarded CPU/GPU BART execution.
for argument in "$@"; do
    if [[ "$argument" == --metal-csm-extrapolation || "$argument" == --metal-csm-config || "$argument" == --metal-prepare-only ]]; then
        SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
        if command -v ionice >/dev/null; then exec ionice -c3 python "$SCRIPT_DIR/mprage_metal_pipeline.py" --mode normal "$@"; fi
        exec python "$SCRIPT_DIR/mprage_metal_pipeline.py" --mode normal "$@"
    fi
done

usage() {
    echo "Custom CSM: append --custom-csm MANIFEST.json [--custom-prepare-only]; see docs/mprage_custom_csm.md."
    echo "Usage: $0 TWIX.dat OUTPUT_ROOT SEQUENCE.seq [--virtual-coils N] [--noise-prewhitening | --no-noise-prewhitening] [--n4-bias-correction] [--ecalib-crop VALUE] [--r3-lambda VALUE] [-g]"
    echo "       (default: --noise-prewhitening; --no-noise-prewhitening selects the legacy unwhitened contract"
    echo "        and is required to resume an OUTPUT_ROOT prepared without whitening)"
    echo "       [--reg-full | --wavelet-only | --fista-only] (default: --wavelet-only)"
    echo "       [--metal-csm-extrapolation [--metal-csm-config CASE.local.json] [--metal-prepare-only] [--cpu-threads 1..8]]"
    echo "       Metal mode: automatic raw/input preparation, optional manual ROI config, -g for BART; see docs/mprage_metal_csm.md."
    echo "       [--psf-coefficient-processing smooth|sine-line] (default: automatic sine-line)"
    echo "       [--psf-fit-kx-min INDEX --psf-fit-kx-max INDEX]"
    echo "       [--psf-fit-y-min INDEX --psf-fit-y-max INDEX] [--psf-fit-z-min INDEX --psf-fit-z-max INDEX]"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then usage; exit 0; fi
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
TWIX_FILE="$1"
OUTPUT_ROOT="${2%/}"
SEQUENCE_FILE="$3"
shift 3

VIRTUAL_COILS=24
ECALIB_CROP="0.6"
R3_LAMBDA_TRANSFERRED_VCC12="3.5e-2"
R3_LAMBDA_SELECTED_VCC24="3e-2"
# Prewhitened VCC24 native-R3x1 grid optimum of the noise-controlled synthetic
# sweep (alpha 0.6, independent reference; refined 0.0390). The unwhitened
# 3e-2 costs +0.89% brain complex NRMSE there.
R3_LAMBDA_SELECTED_PREWHITENED_VCC24="4e-2"
R3_LAMBDA="$R3_LAMBDA_TRANSFERRED_VCC12"
R3_LAMBDA_EXPLICIT=false
RECON_PROFILE="wavelet-only"
PROFILE_EXPLICIT=false
USE_GPU=false
NOISE_PREWHITENING=true
N4_BIAS_CORRECTION=false
PSF_COEFFICIENT_PROCESSING="sine-line"
PSF_FIT_KX_MIN=""
PSF_FIT_KX_MAX=""
PSF_FIT_Y_MIN=""
PSF_FIT_Y_MAX=""
PSF_FIT_Z_MIN=""
PSF_FIT_Z_MAX=""

select_profile() {
    [[ "$PROFILE_EXPLICIT" == false ]] || {
        echo "Error: --reg-full, --wavelet-only, and --fista-only are mutually exclusive." >&2
        exit 2
    }
    RECON_PROFILE="$1"
    PROFILE_EXPLICIT=true
}

while (($#)); do
    case "$1" in
        --virtual-coils) VIRTUAL_COILS="$2"; shift 2 ;;
        --noise-prewhitening) NOISE_PREWHITENING=true; shift ;;
        -no-noise-prewhitening|--no-noise-prewhitening) NOISE_PREWHITENING=false; shift ;;
        --n4-bias-correction) N4_BIAS_CORRECTION=true; shift ;;
        --ecalib-crop) ECALIB_CROP="$2"; shift 2 ;;
        --r3-lambda) R3_LAMBDA="$2"; R3_LAMBDA_EXPLICIT=true; shift 2 ;;
        --reg-full) select_profile reg-full; shift ;;
        --wavelet-only) select_profile wavelet-only; shift ;;
        --fista-only) select_profile fista-only; shift ;;
        --psf-coefficient-processing) PSF_COEFFICIENT_PROCESSING="$2"; shift 2 ;;
        --psf-fit-kx-min) PSF_FIT_KX_MIN="$2"; shift 2 ;;
        --psf-fit-kx-max) PSF_FIT_KX_MAX="$2"; shift 2 ;;
        --psf-fit-y-min) PSF_FIT_Y_MIN="$2"; shift 2 ;;
        --psf-fit-y-max) PSF_FIT_Y_MAX="$2"; shift 2 ;;
        --psf-fit-z-min) PSF_FIT_Z_MIN="$2"; shift 2 ;;
        --psf-fit-z-max) PSF_FIT_Z_MAX="$2"; shift 2 ;;
        -g) USE_GPU=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$VIRTUAL_COILS" =~ ^[1-9][0-9]*$ ]] || {
    echo "Error: --virtual-coils must be a positive integer." >&2; exit 2;
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STANDARD_ROOT="$OUTPUT_ROOT/vcc$VIRTUAL_COILS"
BART_INPUTS="$STANDARD_ROOT/normal/bart_inputs"
BART_OUTPUT_ROOT="$STANDARD_ROOT/normal/bart_output"
NIFTI_OUTPUT_ROOT="$STANDARD_ROOT/normal/nifti"
N4_OUTPUT_ROOT="$STANDARD_ROOT/normal/n4_bias_corrected_nifti"
ECALIB_RECORD="$BART_OUTPUT_ROOT/ecalib_command.txt"

command -v python >/dev/null || { echo "Error: python is not on PATH." >&2; exit 2; }
command -v bart >/dev/null || { echo "Error: bart is not on PATH; follow SETUP.md." >&2; exit 2; }

run_optional_n4() {
    [[ "$N4_BIAS_CORRECTION" == true ]] || return 0
    python "$SCRIPT_DIR/apply_mprage_n4_bias_correction.py" "$1" "$2"
}

PREP_ARGS=("$TWIX_FILE" "$OUTPUT_ROOT" "$SEQUENCE_FILE" --virtual-coils "$VIRTUAL_COILS" --psf-coefficient-processing "$PSF_COEFFICIENT_PROCESSING")
if [[ "$NOISE_PREWHITENING" == true ]]; then PREP_ARGS+=(--noise-prewhitening); else PREP_ARGS+=(--no-noise-prewhitening); fi
if [[ -n "$PSF_FIT_KX_MIN" && -n "$PSF_FIT_KX_MAX" ]]; then
    PREP_ARGS+=(--psf-fit-kx-min "$PSF_FIT_KX_MIN" --psf-fit-kx-max "$PSF_FIT_KX_MAX")
elif [[ -n "$PSF_FIT_KX_MIN" || -n "$PSF_FIT_KX_MAX" ]]; then
    echo "Error: manual PSF kx fitting requires both bounds." >&2; exit 2
fi
if [[ "$PSF_COEFFICIENT_PROCESSING" == "smooth" && -n "$PSF_FIT_KX_MIN" ]]; then
    echo "Error: PSF kx bounds require sine-line processing." >&2; exit 2
fi
if [[ -n "$PSF_FIT_Y_MIN" && -n "$PSF_FIT_Y_MAX" ]]; then
    PREP_ARGS+=(--psf-fit-y-min "$PSF_FIT_Y_MIN" --psf-fit-y-max "$PSF_FIT_Y_MAX")
elif [[ -n "$PSF_FIT_Y_MIN" || -n "$PSF_FIT_Y_MAX" ]]; then
    echo "Error: manual PSF y fitting requires both bounds." >&2; exit 2
fi
if [[ -n "$PSF_FIT_Z_MIN" && -n "$PSF_FIT_Z_MAX" ]]; then
    PREP_ARGS+=(--psf-fit-z-min "$PSF_FIT_Z_MIN" --psf-fit-z-max "$PSF_FIT_Z_MAX")
elif [[ -n "$PSF_FIT_Z_MIN" || -n "$PSF_FIT_Z_MAX" ]]; then
    echo "Error: manual PSF z fitting requires both bounds." >&2; exit 2
fi
python "$SCRIPT_DIR/prepare_mprage_normal.py" "${PREP_ARGS[@]}"
PREWHITENING_APPLIED="$(python -c 'import json,sys; print(str(bool(json.load(open(sys.argv[1], encoding="utf-8")).get("noise_prewhitening", {}).get("applied", False))).lower())' "$BART_INPUTS/manifest.json")"

SAMPLING_CLASS="$(<"$BART_INPUTS/sampling_class.txt")"
if [[ "$SAMPLING_CLASS" == "R1" && "$RECON_PROFILE" != "fista-only" ]]; then
    echo "Error: MPRAGE R1 has no approved positive Wavelet parameter; use --fista-only." >&2
    exit 2
fi
[[ "$SAMPLING_CLASS" == "R1" || "$SAMPLING_CLASS" == "R3x1" ]] || {
    echo "Error: unsupported prepared sampling class $SAMPLING_CLASS" >&2; exit 2;
}

mkdir -p "$BART_OUTPUT_ROOT"
printf -v EXPECTED_ECALIB_COMMAND '%q ' bart ecalib -m 1 -c "$ECALIB_CROP" "$BART_INPUTS/kspace_calib" "$BART_OUTPUT_ROOT/coil_sens"
EXPECTED_ECALIB_COMMAND="${EXPECTED_ECALIB_COMMAND% }"
if [[ -f "$BART_OUTPUT_ROOT/coil_sens.hdr" && -f "$BART_OUTPUT_ROOT/coil_sens.cfl" ]]; then
    [[ -f "$ECALIB_RECORD" ]] || { echo "Error: existing CSM has no command record." >&2; exit 2; }
    [[ "$(<"$ECALIB_RECORD")" == "$EXPECTED_ECALIB_COMMAND" ]] || { echo "Error: existing CSM used a different ecalib command." >&2; exit 2; }
elif [[ -e "$BART_OUTPUT_ROOT/coil_sens.hdr" || -e "$BART_OUTPUT_ROOT/coil_sens.cfl" || -e "$ECALIB_RECORD" ]]; then
    echo "Error: incomplete CSM or ecalib command record in $BART_OUTPUT_ROOT" >&2; exit 2
else
    bart ecalib -m 1 -c "$ECALIB_CROP" "$BART_INPUTS/kspace_calib" "$BART_OUTPUT_ROOT/coil_sens"
    printf '%s\n' "$EXPECTED_ECALIB_COMMAND" > "$ECALIB_RECORD"
fi

run_branch() {
    local branch="$1" method="$2" lambda_value="$3" suffix="$4"
    local branch_root="$BART_OUTPUT_ROOT/$branch"
    local nifti_root="$NIFTI_OUTPUT_ROOT/$branch"
    local image="$branch_root/image_wave"
    local command_record="$branch_root/wave_command.txt"
    local run_manifest="$branch_root/reconstruction_manifest.json"
    local expected status
    local -a command state_args
    if [[ "$USE_GPU" == true ]]; then
        command=(bart wave -g -w -f -r "$lambda_value" -i 100 -t 1e-6 "$BART_OUTPUT_ROOT/coil_sens" "$BART_INPUTS/psf" "$BART_INPUTS/wave_kspace" "$image")
    else
        command=(bart wave -w -f -r "$lambda_value" -i 100 -t 1e-6 "$BART_OUTPUT_ROOT/coil_sens" "$BART_INPUTS/psf" "$BART_INPUTS/wave_kspace" "$image")
    fi
    printf -v expected '%q ' "${command[@]}"; expected="${expected% }"
    state_args=(--run-manifest "$run_manifest" --prepared-manifest "$BART_INPUTS/manifest.json" --normal-manifest "$BART_INPUTS/manifest.json" --profile "$RECON_PROFILE" --case normal --branch "$branch" --method "$method" --regularization "$lambda_value" --maps "$BART_OUTPUT_ROOT/coil_sens" --psf "$BART_INPUTS/psf" --kspace "$BART_INPUTS/wave_kspace" --image "$image" --command-record "$command_record" --expected-command "$expected" --nifti-directory "$nifti_root")
    status="$(python "$SCRIPT_DIR/manage_standard_reconstruction.py" status "${state_args[@]}")"
    if [[ "$status" == "complete" ]]; then
        echo "Reusing completed $branch reconstruction: $run_manifest"
        run_optional_n4 "$nifti_root" "$N4_OUTPUT_ROOT/$branch"
        return
    fi
    if [[ "$status" == "run" ]]; then
        mkdir -p "$branch_root"
        "${command[@]}"
        printf '%s\n' "$expected" > "$command_record"
    fi
    if [[ "$status" == "run" || "$status" == "convert" ]]; then
        mkdir -p "$nifti_root"
        python "$SCRIPT_DIR/convert_mprage_bart_to_nifti.py" --bart-inputs "$BART_INPUTS" --image "$image" --twix "$TWIX_FILE" --seq "$SEQUENCE_FILE" --output "$nifti_root" --suffix "$suffix"
    fi
    python "$SCRIPT_DIR/manage_standard_reconstruction.py" record "${state_args[@]}" >/dev/null
    run_optional_n4 "$nifti_root" "$N4_OUTPUT_ROOT/$branch"
}

if [[ "$RECON_PROFILE" == "reg-full" || "$RECON_PROFILE" == "fista-only" ]]; then
    run_branch fista_r0 fista 0 BARTWaveMPRAGENormalFISTAR0
fi
if [[ "$RECON_PROFILE" == "reg-full" || "$RECON_PROFILE" == "wavelet-only" ]]; then
    if [[ "$R3_LAMBDA_EXPLICIT" == true ]]; then
        run_branch wavelet_candidate wavelet "$R3_LAMBDA" BARTWaveMPRAGENormalWaveletCandidate
    elif [[ "$PREWHITENING_APPLIED" == true && "$VIRTUAL_COILS" == 24 ]]; then
        run_branch wavelet_selected_prewhitened_vcc24 wavelet "$R3_LAMBDA_SELECTED_PREWHITENED_VCC24" BARTWaveMPRAGENormalWaveletSelectedPrewhitenedVCC24
    elif [[ "$PREWHITENING_APPLIED" == true ]]; then
        run_branch wavelet_prewhitening_unvalidated wavelet "$R3_LAMBDA_TRANSFERRED_VCC12" BARTWaveMPRAGENormalWaveletPrewhiteningUnvalidated
    elif [[ "$VIRTUAL_COILS" == 24 ]]; then
        run_branch wavelet_selected_vcc24 wavelet "$R3_LAMBDA_SELECTED_VCC24" BARTWaveMPRAGENormalWaveletSelectedVCC24
    else
        run_branch wavelet_transferred_vcc12 wavelet "$R3_LAMBDA_TRANSFERRED_VCC12" BARTWaveMPRAGENormalWaveletTransferredFromVCC12
    fi
fi

echo "Normal MPRAGE reconstruction complete: $STANDARD_ROOT/normal ($RECON_PROFILE)"
if [[ -f "$STANDARD_ROOT/normal/PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png" ]]; then
    echo "PSF visual-assessment plot: $STANDARD_ROOT/normal/PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png"
    echo "For unexpected reconstruction artifacts, review tools/wave_retro_lr_recon/TROUBLESHOOTING.md."
fi
