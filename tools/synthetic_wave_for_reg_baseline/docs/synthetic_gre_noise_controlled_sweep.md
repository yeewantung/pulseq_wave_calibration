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
  correlates the reference with the scanner echo-1 DICOM in world space. Under
  the legacy NIfTI convention, if the all-axes-reversed reference matches
  better, SynthStrip runs on that copy and the mask is reversed back. Under
  the `product_adjgre` convention the reference must match as stored; a
  reversal is refused as a geometry error (see
  [GRE NIfTI orientation](#gre-nifti-orientation)). Both correlations are
  recorded in the mask manifest;
- selects the NIfTI array-axis convention with the optional
  `nifti_array_axis_convention` field (`product_adjgre` in the example;
  absent means the legacy convention);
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

## Case extensions

A case extension adds cases to a finished run without changing any of its
files. The `r3x2_cases` extension adds `native_r3x2` and
`lin_low_resolution_r3x2`. Its configuration is the run's configuration plus
one block:

```json
"case_extension": {
  "name": "r3x2_cases",
  "case_ids": ["native_r3x2", "lin_low_resolution_r3x2"],
  "base_config": {"path": "/abs/path/base.local.json", "sha256": "<sha256 of that file>"},
  "additional_wavelet_lambdas": []
}
```

Everything outside the block must equal the bound base configuration, so the
solver, lambda grid, noise protocol, CSM, and NIfTI convention are the run's
own. Running the same `run_gre_noise_controlled_wavelet_sweep.sh` with this
configuration calls `prepare-case-extension`, then `reconstruct`,
`export-nifti`, `evaluate`, and `plot` for both reference kinds with
`--sweep coarse_r3x2_cases`. Base-run stages are refused under an extension
configuration, and extension stages are refused under a base configuration.

Inputs and their checks:

- Noise. The extension reads the run's prepared test source `a` and
  reference `b` and never draws `z` again. Each stage manifest must still
  hash to the value that the run's `prepare-cases` recorded, and every
  consumed payload must match its recorded SHA-256. On the native grid, every
  acquired `native_r3x2` Wave sample is checked bitwise against
  `native_r3x1`, since R3x2 is a subset of the R3x1 lattice.
- Operator. The PSF is recomputed from the run's stored trajectories. The
  native PSF must first reproduce the run's own PSF bitwise. The LR PSF is the
  same theoretical PSF on the 148-line grid.
- CSM. The LR maps are the run's `csm.lin_low_resolution` maps: the native
  ESPIRiT maps resampled to the LIN-cropped grid. No new `ecalib` runs.
- References and mask. LR references are direct FFTs of the LIN-cropped `a`
  and `b` with the LR maps. The LR metrics mask is the nearest-neighbour
  mapping (`_map_mask_to_lr`) of the approved native mask, as in formats 1-3.
  Because it is a deterministic function of the approved mask, it needs no
  separate approval.
- Expected reference-noise energy. The LR case crops LIN only, so the
  orthonormal FFT keeps the per-voxel noise variance `factor * P(x)`. The
  removed energy is again `factor * P(x) / sum_c |S_c|^2`, now with the LR
  maps. It does not depend on the reconstruction's acceleration, because the
  reference is fully sampled.

Outputs (all new paths below the run root):

| Path | Content |
| --- | --- |
| `preparation/r3x2_cases/` | extension manifest, per-case inputs (LR PSF, references, mask), case manifests |
| `run_manifest_r3x2_cases.json` | extension run manifest, bound to the base run and cases manifests by SHA-256 |
| `reconstructions/coarse_r3x2_cases/` | BART jobs (16 settings x 2 echoes x 2 cases) |
| `evaluation/coarse_r3x2_cases*`, `figures/coarse_r3x2_cases*` | per-echo and shared-lambda metrics and plots, both reference kinds |
| `logs/r3x2_cases_<UTC>.log` | runner log with per-stage time and peak resident memory |

Provenance. The extension manifest binds the base configuration, every base
stage manifest, the run manifest, and the consumed payloads by SHA-256. The
code that made the reused base artifacts is recorded only as history
(`base_implementation`: the recorded hashes and whether they equal git HEAD
or the working tree). That record has no path/hash pair, so later code
changes do not block the reuse. Reuse is gated by the data hashes instead.
The code that writes the extension (`implementation`) is path-bound, and it
is verified again whenever a completed extension preparation is reused.

The extension grid can be widened with `additional_wavelet_lambdas`. Values
are added to the run's grid, never repeated, and only the new jobs run. On a
shared host, `GRE_HEAVY_STAGE_LOCK` (a `flock` file around the preparation)
and `GRE_MIN_FREE_GPU_MIB` (free GPU memory required before each BART job)
can be set in the launcher.

`scripts/compare_noise_controlled_runs.py --evaluation-stem coarse
--evaluation-stem coarse_r3x2_cases` combines the run's cases and the
extension's cases in one comparison. With four cases the headline figure is a
2 x 2 grid. The minima table includes the evaluation stem and the penalties of
`--previous-lambda` and of the FISTA-r0 control, measured against the grid
minimum.

## GRE NIfTI orientation

### Legacy convention

`_gre_nifti_geometry` originally applied the measured Pulseq Wave-GRE affine
flips (`GRE_AFFINE_AXIS_FLIPS = (False, True, False)` for the readout, phase,
and partition array axes) to images reconstructed from the product AdjGre
source. On the 2026-08-21 source the resulting canonical-RAS NIfTI is the
point inversion of the scanner DICOM: world-space NCC 0.278 (echo 1) and
0.315 (echo 2) as exported, versus 0.895 and 0.890 with all three axes
reversed; single-axis reversals give 0.28-0.44. The record's claim
`opposite_all_three_physical_directions_rejected` is wrong for this source.
Metrics, masks, and selections operate in logical array space and are
unaffected; exported NIfTI orientation, QC figures, and the SynthStrip input
are.

### Product AdjGre convention

`"nifti_array_axis_convention": "product_adjgre"` complements all three flips,
`(True, False, True)`. Because the upstream affine flips each axis about the
FOV centre, the voxel grid and the canonical-RAS affine are unchanged (to
1e-14 mm) and the canonical array is exactly the legacy array reversed along
all three axes. It is not only hard-coded: before any reference NIfTI is
written, the references stage correlates every case/echo reference with the
same-echo scanner DICOM for all eight canonical-axis reversals. The stored
orientation must reach NCC >= 0.6 and beat every alternative by >= 0.1,
otherwise the stage raises. On the 2026-08-21 source the stored orientation
gives 0.895/0.890 (echo 1/2); the closest alternative is the left-right
mirror at 0.701/0.711, and every other reversal is <= 0.45. The full table is
stored as `dicom_orientation_check` in each reference record and copied into
the case manifests; `export-nifti` refuses product-convention cases without a
passing check. The SynthStrip stage finds the reference correct as stored and
does not use the reversal workaround.

The corrected image still carries a small residual translation: shifting it
by about -0.5, -1.3, and -0.9 voxels (-0.4, -1.1, -2.2 mm) along R, A, and S
raises the echo-1 NCC from 0.895 to 0.995. This sub-voxel to one-voxel origin
offset is not an orientation error and is not corrected here.

### Compatibility contract

- A configuration without the field resolves to `measured_wave_legacy`.
  Legacy geometry records are written byte-for-byte as before (no new keys),
  so existing references, NIfTIs, affines, and export signatures are
  reproduced exactly. Recomputing the legacy geometry for both 2026-08-21
  noise-controlled runs reproduces their recorded geometry records and
  stored reference NIfTI arrays exactly.
- Records without `array_axis_convention` are legacy. Product records carry
  `array_axis_convention` in every `nifti_geometry`/`nifti_orientation`, in
  the references `orientation_policy`, and therefore in brain-mask, case, and
  export-signature manifests.
- The references, SynthStrip, mask-approval, case, and export stages refuse
  a run root whose recorded convention differs from the configured one. A
  convention change always needs a new run root; existing outputs are never
  re-oriented.
- The field is accepted only by format-version 4. Formats 1-3 reuse
  artifacts written under the legacy geometry and stay on it.
- Independently of the convention, `prepare-cases` binds the SHA-256 of
  `gre_synthetic_wave.py` and `gre_synthetic_wave_sweep.py` in its manifest.
  Any later edit to those scripts makes a completed `prepare-cases` stage
  refuse reuse; the other stages resume normally.
- A legacy run is corrected afterwards, without re-reconstruction, by
  reversing all three axes of its canonical-RAS NIfTI arrays and keeping the
  affine.
