#!/usr/bin/env bash
# Copy to .local.sh and set the private configuration path.

set -euo pipefail

REPOSITORY_ROOT="/path/to/pulseq_wave_calibration"
CONFIG="$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/configs/gre_noise_controlled_wavelet_sweep.local.json"

source "/path/to/conda/etc/profile.d/conda.sh"
conda activate "your-conda-environment"
source "/path/to/bart_startup.sh"

exec bash "$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/scripts/run_gre_noise_controlled_wavelet_sweep.sh" \
    "$CONFIG" --confirm-run
