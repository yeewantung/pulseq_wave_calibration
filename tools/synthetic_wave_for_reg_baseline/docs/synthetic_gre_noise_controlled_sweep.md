# Prewhitened noise-controlled GRE Wavelet sweep

Format-version-4 configurations of `gre_synthetic_wave_sweep.py` reassess the
GRE Wavelet lambda after receiver-noise prewhitening. They keep the fully
sampled R1 source as the baseline, but stop using the reconstruction input as
its own reference.

## Why the earlier reference is biased

Earlier sweeps retrospectively undersampled the R1 source `y = x + n` and
compared the reconstruction with the direct-FFT image of the same `y`. The
reconstruction input and the reference therefore share the noise `n`. At small
lambda, the reconstruction keeps part of `n` and is "rewarded" for it, so the
reference-based NRMSE minimum moves toward smaller lambda than the
noise-free optimum. The effect is largest where the reconstruction keeps most
of the noise (R3x1) and small at R3x3, where g-factor amplification dominates.

## Recorrupted split

For a draw `z` with the acquisition noise covariance, the sweep forms

```text
a = y + alpha z      test source (retrospectively undersampled and reconstructed)
b = y - z / alpha    independent reference
```

`Cov(n + alpha z, n - z / alpha) = Cov(n) - Cov(z) = 0`, so for Gaussian noise
the test and reference noise are independent and
`E||x_hat(lambda) - b||^2 = MSE(lambda) + const`. The lambda minimizing the
reference error is therefore unbiased. The test noise variance is
`(1 + alpha^2)` and the reference noise variance `(1 + 1 / alpha^2)` times the
R1 noise. `alpha` also sets the noise level at which lambda is selected: choose
it to match the normalized noise of the target acquisitions, and use a second
`alpha` to check how lambda scales with noise.

## Noise model

`z` must reproduce the noise that is actually in the source after prewhitening
and coil compression:

- Coil covariance: the source is prewhitened with its noise-adjust scan and
  compressed with an orthonormal PCA basis, so `z` is white across virtual
  coils.
- Readout shaping: the receiver anti-alias filter rolls off near the edges of
  the oversampled readout, so the in-FOV noise variance varies with readout
  position `x`. Outer k-space bins underestimate the in-FOV noise. The
  workflow estimates the per-position variance `P(x)` from air voxels
  (25th-percentile estimator `q25 / -ln(0.75)`), takes the minimum of the two
  echo estimates, and draws `z` as white noise in hybrid `(x, ky, kz)` space
  scaled by `sqrt(P(x))`.
- Estimation channels: air is located on the retained virtual coils, but
  `P(x)` is read from the whitened channels that PCA discards. Thermal noise
  has the same variance in every orthonormal channel, while PCA concentrates
  object signal and ghosts in air in the retained channels. On the
  2026-08-21 GRE source the retained channels overestimate `P(x)` by ~29% near
  the head; the discarded channels give Rayleigh-consistent statistics
  (median/quartile ratio 1.004).

The source manifest records the per-echo estimates, the echo-2/echo-1 ratio
(rejected outside `[0.8, 1.25]`), and the test/reference noise factors.

## Configuration

See `configs/gre_noise_controlled_wavelet_sweep.example.json`. Version 4:

- requires `noise.prewhitening = true`; `noise.independent_reference` is
  `{alpha, seed}` or `null` (prewhitened shared-noise design);
- accepts `case_ids` from `native_r3x1` and `native_r3x3`, prepared from one
  source with one split;
- derives its own metrics-only brain mask with FreeSurfer `mri_synthstrip` on
  the native echo-1 reference, which must be approved before cases are
  prepared. SynthStrip depends on the world orientation, so the stage first
  correlates the reference with the scanner echo-1 DICOM in world space. If
  the all-axes-reversed reference matches better, SynthStrip runs on that
  copy and the mask is reversed back. Both correlations are recorded in the
  mask manifest;
- allows any increasing positive Wavelet grid, one lambda shared by both
  echoes, plus the FISTA-r0 control.

## Run

```bash
scripts/run_gre_noise_controlled_wavelet_sweep.local.sh
```

Copy the `.example.sh` launcher and keep inputs and the output parent in
ignored local files. `bart ecalib -r 250:32:32` on the 250x250x72x24 grid
peaked at 243 GiB resident memory on a 250 GiB host, so `prepare-csm` must run
alone on such a host; two concurrent calls were killed by the kernel OOM
killer. The reconstructions themselves can run in parallel on one GPU
(about 10.7 GB GPU memory per job). The runner stops after the SynthStrip
candidate and prints
the QC figure and the `approve-brain-mask` command. After approval, rerun the
same command; completed stages are reused after hash validation.

## Evaluation

Each evaluation is written twice:

| Directory | Reference |
| --- | --- |
| `evaluation/coarse`, `evaluation/coarse_shared_lambda` | independent reference `b` (primary) |
| `evaluation/coarse_shared_noise_reference*` | direct FFT of the test source `a` (historical design, for comparison) |

Besides the magnitude, phase, inter-echo, and delta-B0 metrics, every record
contains the complex brain NRMSE. With the independent reference it also
contains `complex_nrmse_brain_reference_noise_removed`, which subtracts the
expected reference-noise energy `factor * P(x) / sum_c |S_c|^2` in the brain.
That subtraction changes the NRMSE values, not the lambda that minimizes the
error energy.

No candidate is selected automatically. Values from this protocol are not
interchangeable with the unwhitened entries of
[`regularization_selection_registry.md`](regularization_selection_registry.md).

## Known geometry issue

`_gre_nifti_geometry` applies the measured-Wave GRE axis convention
(`GRE_AFFINE_AXIS_FLIPS`) to images reconstructed from the product source.
On the 2026-08-21 AdjGre source the resulting canonical-RAS NIfTI is the
point inversion of the scanner DICOM: world-space NCC 0.28 as exported versus
0.89 with all three axes reversed (single-axis reversals 0.28-0.38). Metrics,
masks, and selections operate in logical array space and are unaffected; the
exported NIfTI orientation and SynthStrip input are. The global policy is
unchanged pending review.
