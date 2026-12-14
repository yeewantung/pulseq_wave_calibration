#!/usr/bin/env bash
# Copy to .local.sh and set the private configuration path and lock file.

set -euo pipefail

REPOSITORY_ROOT="/path/to/pulseq_wave_calibration"
CONFIG="$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/configs/mprage_noise_controlled_wavelet_sweep.local.json"

source "/path/to/conda/etc/profile.d/conda.sh"
conda activate "your-conda-environment"
source "/path/to/bart_startup.sh"
export MPLBACKEND=Agg
# Optional: serialize memory-heavy stages with other jobs on the same host.
export BART_ECALIB_LOCK="/path/to/locks/bart_ecalib.lock"

exec bash "$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/scripts/run_mprage_noise_controlled_wavelet_sweep.sh" \
    "$CONFIG" --confirm-run "$@"
