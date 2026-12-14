#!/usr/bin/env bash
# Copy to .local.sh and set the private configuration path.

set -euo pipefail

REPOSITORY_ROOT="/path/to/pulseq_wave_calibration"
CONFIG="$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/configs/gre_noise_controlled_wavelet_sweep.local.json"

source "/path/to/conda/etc/profile.d/conda.sh"
conda activate "your-conda-environment"
source "/path/to/bart_startup.sh"

# Optional on a shared host: serialize the memory-heavy case-extension
# preparation with other heavy jobs, and wait for free GPU memory before each
# BART job.
# export GRE_HEAVY_STAGE_LOCK="/path/to/heavy_stage.lock"
# export GRE_MIN_FREE_GPU_MIB=14000

exec bash "$REPOSITORY_ROOT/tools/synthetic_wave_for_reg_baseline/scripts/run_gre_noise_controlled_wavelet_sweep.sh" \
    "$CONFIG" --confirm-run
