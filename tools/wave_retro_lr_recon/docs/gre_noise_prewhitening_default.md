# GRE noise-prewhitening default

Standard measured GRE reconstruction whitens receive noise by default. This
covers normal R3x1 and the retrospective native R3x2, LIN-low-resolution R3x2,
and native R3x3 cases, through `sample_gre_normal_recon.sh`,
`sample_gre_retro_lr_recon.sh`, `sample_gre_retro_r3x3_recon.sh`, the
`prepare_gre_*.py` CLIs, and the `prepare_*gre*` Python APIs
(`wave_retro_lr.gre.GRE_NOISE_PREWHITENING_DEFAULT`). Standard MPRAGE
reconstruction now whitens by default too (see
[MPRAGE noise-prewhitening default](mprage_noise_prewhitening_default.md)), and
TSE always whitens.

## What the default does

`wave_retro_lr.noise_prewhitening.prepare_noise_prewhitening` estimates the
physical-coil covariance from the TWIX noise-adjust scan and normalizes it by
the mean channel variance. Its whitening matrix therefore preserves the global
noise scale. The same matrix is applied to the integrated set-4 ACS and the
image data before standard PCA, and the PCA basis is estimated on the whitened
ACS. `normal/bart_inputs/manifest.json` records the decision in
`noise_prewhitening`. A scan without a noise-adjust acquisition is a recorded
no-op (`not_applied_no_noise_scan`), not an error.

`--no-noise-prewhitening` (Python: `noise_prewhitening=False`) selects the
legacy unwhitened contract. Its numerical path is the one used before the
default changed: the noise scan is not read, PCA acts on unwhitened ACS, and
branch names and BART commands are unchanged. The only manifest difference is
`noise_prewhitening.request.default: true`, which records the default that the
opt-out overrode.

## Existing output roots

One `OUTPUT_ROOT/vccN` tree holds one whitening state. The prepared inputs,
the CSM, and every branch, including `fista_r0`, derive from one
`normal/bart_inputs`. `prepare_normal_gre` compares the requested mode with the
recorded one before it reads the TWIX or writes a file. The retrospective
preparations call it first, so a refusal leaves the normal tree and `retro/`
unchanged.

| Existing `vccN` tree | Default (whiten) | `--no-noise-prewhitening` |
| --- | --- | --- |
| absent | prepares a prewhitened tree | prepares an unwhitened tree |
| no `noise_prewhitening` field (prepared before the field existed) | refused | reused as before |
| `not_applied_disabled` | refused | reused as before |
| request enabled (`applied`, `not_applied_no_noise_scan`, `not_applied_empirically_already_white`) | reused | refused |

The refusal message names `--no-noise-prewhitening` and recommends a new
`OUTPUT_ROOT`. To reconstruct an already processed case with the new default,
use a new, user-confirmed output root. Never edit a manifest to switch its
state.

This design adds no new layout. Isolating whitened products in a second
location inside an existing root (for example `vccN_prewhitened/`) would need
new discovery rules in the NIfTI collection, the GRE ROVir binding, and the
`vccN` validators. Branch names alone cannot separate the states either,
because `fista_r0` is shared by both. A refused root keeps every historical
product reproducible with the opt-out, and a new root gives complete isolation.

The GRE NIfTI collection already discovers every branch directory of every
`vccN` tree. It now also records the tree's whitening contract in each
variant's `source_contract.noise_prewhitening` (`status`, `applied`,
`request_enabled`). Historical trees are reported as
`legacy_unwhitened_source`, and existing collections still validate.

## Branches and Wavelet values

| Tree | Normal Wavelet branch | Shared lambda |
| --- | --- | --- |
| prewhitened, Ncc=24 | `wavelet_selected_prewhitened_vcc24` | `0.015` |
| prewhitened, other Ncc | `wavelet_prewhitening_unvalidated` | `0.015` |
| unwhitened, Ncc=24 | `wavelet_selected_vcc24` | `0.015` |
| unwhitened, other Ncc | `wavelet_transferred_vcc12` | `0.015` |

The launcher chooses the branch from `noise_prewhitening.applied`. A requested
but not applied whitening, because there is no noise scan or the noise is
already white, uses the unwhitened-contract names.

Retrospective reconstruction stays FISTA-r0 by default. An explicit
`--reg-full` or `--wavelet-only` retrospective Wavelet branch uses `0.015` and
keeps `wavelet_prewhitening_unvalidated` in a prewhitened tree. The prewhitened
native-R3x3 Ncc=24 optimum is `0.0175`, where `0.015` costs +0.25% NRMSE. The
prewhitened native-R3x2 optimum is `0.015` (refined `0.0151`), and the
LIN-low-resolution-R3x2 optimum is `0.01` (refined `0.0110`), where `0.015`
costs +0.66%. No per-case value is applied. FISTA-r0 is 8-11% (native R3x2),
5.5-8% (LIN-low-resolution R3x2) and 16-21% (native R3x3) worse per echo than
these optima.

## Evidence

The selection comes from the prewhitened noise-controlled synthetic sweep in
`tools/synthetic_wave_for_reg_baseline`, documented in
`docs/synthetic_gre_noise_controlled_sweep.md` there. The decision and its
hashes are in that tool's `docs/regularization_selection_registry.md`.

The sweep used the following setup:

- source: the 2026-08-21 product two-echo GRE R1 scan (TE 10/20 ms), whitened
  with its own noise-adjust covariance and compressed to 24 virtual coils;
- encoding: synthetic Wave;
- noise: a recorrupted split, with test `y + alpha z` and independent
  reference `y - z / alpha`;
- lambda: one Wavelet value shared by both echoes, BART GPU;
- metric: pooled complex brain NRMSE against the independent reference, with
  the expected reference-noise energy removed.

`alpha = 0.6` matches the normalized noise of the clinical target scans.

| Case | Grid optimum | Refined (complex) | Refined (magnitude) | Cost of `0.015` |
| --- | ---: | ---: | ---: | ---: |
| native R3x1, alpha 0.6 | `0.015` | `0.0151` | `0.0142` | +0.0% |
| native R3x3, alpha 0.6 | `0.0175` | `0.0173` | `0.0162` | +0.25% |
| native R3x1, alpha 1.2 | `0.02` | `0.0209` | `0.0197` | not selected |
| native R3x3, alpha 1.2 | `0.025` | `0.0231` | `0.0214` | not selected |

- Lambda scales with the normalized noise: the alpha 1.2 to alpha 0.6 ratio of
  the optima is 1.32-1.38, against a predicted 1.34.
- FISTA-r0 is 6-8% (R3x1) and 16-21% (R3x3) worse per echo than the optimum.
- The R3x1 curve is flat: it changes by at most +0.2% between `0.0125` and
  `0.0175`.

## Why the synthetic lambda applies to measured data

The synthetic sweep and this tool apply lambda to identically normalized
problems:

- Both run `bart wave -w -f -r LAMBDA -i 100 -t 1e-6`; the sweep always adds
  `-g`. BART Wave divides the k-space by its own L2 norm (`md_znorm`) before
  FISTA, so lambda is relative to the norm of the data. Any global factor
  cancels, including receiver gain, noise-scan dwell time, and whitening scale.
- Both whiten with the same function and compress with an orthonormal PCA to
  24 virtual coils, so every virtual coil carries white noise of the same
  variance.
- The operator dimensions (`1000 x LIN x PAR x 24`) and the crop are the same.
  The maps are unit-norm ESPIRiT maps (`ecalib -m 1 -c 0.6`) and the PSF has
  unit modulus, so the FISTA objective (step `0.5 / max eigenvalue`) has the
  same scale.

Remaining differences:

- **Calibration region.** The measured ESPIRiT uses the ecalib default
  calibration region inside the 32x32 ACS, while the synthetic one uses
  `250:32:32` on fully sampled data. The measured PCA basis comes from the
  ACS, the synthetic one from all k-space. These change map and basis quality,
  not the scale of lambda. Both differences already existed for the
  unwhitened transfer of `0.015`.
- **Readout-oversampling noise.** Measured k-space carries noise at all 1000
  oversampled readout positions. The synthetic Wave data carry noise only
  inside the 250-voxel FOV, because the source is embedded before encoding.
  At alpha 0.6, the in-FOV noise is 0.44% (echo 1) and 0.87% (echo 2) of
  `||y||^2`. Assuming outer-band noise at 0.6-0.9 of the in-FOV level after the
  anti-alias filter, the measured norm is 0.4-1.2% larger at the same
  normalized noise. The same lambda then acts 0.4-1.2% stronger, which is
  negligible on the flat optimum.
- **Noise level of each scan.** Lambda scales with the normalized noise, so
  the transfer holds for scans whose whitened noise matches the alpha 0.6
  level. Earlier estimates spread the normalized noise of the whitened
  clinical scans by about 1.14x, against 2.1x unwhitened.

## Validation run

The agent never runs this command. The user confirms a new output root first.

```bash
conda activate RECON_ENVIRONMENT
source BART_STARTUP_SCRIPT
cd tools/wave_retro_lr_recon
scripts/sample_gre_normal_recon.sh TWIX.dat NEW_OUTPUT_ROOT SEQUENCE.seq -g
scripts/sample_gre_retro_lr_recon.sh TWIX.dat NEW_OUTPUT_ROOT SEQUENCE.seq -g
scripts/sample_gre_nifti_collection.sh NEW_OUTPUT_ROOT --require-retro
```

Check the following before comparing images with the unwhitened root of the
same case:

- `NEW_OUTPUT_ROOT/vcc24/normal/bart_inputs/manifest.json` has
  `noise_prewhitening.status: applied` (preparation itself refuses an
  ill-conditioned covariance or an identity residual above `5e-5`);
- the normal Wavelet branch is `wavelet_selected_prewhitened_vcc24`;
- the collection's `source_contract.noise_prewhitening.applied` is `true`.
