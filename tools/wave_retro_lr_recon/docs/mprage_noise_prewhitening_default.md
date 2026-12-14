# MPRAGE noise-prewhitening default

Standard measured MPRAGE reconstruction whitens receive noise by default. This
covers normal R3x1 and the retrospective native R3x2, LR R3x2, and native R3x3
cases, through `sample_mprage_normal_recon.sh`,
`sample_mprage_retro_lr_recon.sh`, `sample_mprage_retro_r3x3_recon.sh`, and the
`prepare_mprage_*.py` CLIs (`wave_retro_lr.mprage.MPRAGE_NOISE_PREWHITENING_DEFAULT`).
GRE made the same change earlier
([GRE noise-prewhitening default](gre_noise_prewhitening_default.md)), and TSE
always whitens.

The MPRAGE Python preparation APIs (`prepare_normal_mprage`,
`prepare_retro_mprage`, `prepare_retro_mprage_r3x3`) keep
`noise_prewhitening=False` and their legacy reuse rules unless the caller
passes `standard_prewhitening_contract=True`, as the standard CLIs do. This
differs from GRE because the metal and custom-CSM pipelines share these APIs
and must keep their behavior. MPRAGE custom-CSM (`--custom-csm`) mode keeps
whitening opt-in (`--noise-prewhitening`). Metal mode
(`--metal-csm-extrapolation`) and canonical ROVir prewhiten by default; see
[MPRAGE metal CSM](mprage_metal_csm.md) and
[MPRAGE ROVir reconstruction](mprage_rovir_reconstruction.md).

## What the default does

`wave_retro_lr.noise_prewhitening.prepare_noise_prewhitening` estimates the
physical-coil covariance from the TWIX noise-adjust scan and normalizes it by
the mean channel variance. Its whitening matrix therefore preserves the global
noise scale. The same matrix is applied to the integrated set-4 ACS and the
image data before standard PCA, and the PCA basis is estimated on the whitened
ACS. `normal/bart_inputs/manifest.json` records the decision in
`noise_prewhitening`. A scan without a noise-adjust acquisition is a recorded
no-op (`not_applied_no_noise_scan`), not an error.

`--no-noise-prewhitening` selects the legacy unwhitened contract. Its numerical
path is the one used before the default changed: the noise scan is not read,
PCA acts on unwhitened ACS, and branch names and BART commands are unchanged.
For a newly prepared tree, the only manifest difference is
`noise_prewhitening.request.default: true`, which records the default that the
opt-out overrode.

## Existing output roots

One `OUTPUT_ROOT/vccN` tree holds one whitening state. The prepared inputs,
the CSM, and every branch, including `fista_r0`, derive from one
`normal/bart_inputs`. Under the standard contract, `prepare_normal_mprage`
compares the requested mode with the recorded one before it reads the TWIX or
the PSF implementation files and before it writes a file. The retrospective
preparations call it first, so a refusal leaves the normal tree and `retro/`
unchanged.

| Existing `vccN` tree | Default (whiten) | `--no-noise-prewhitening` |
| --- | --- | --- |
| absent | prepares a prewhitened tree | prepares an unwhitened tree |
| no `noise_prewhitening` field (prepared before the field existed) | refused | reused as before |
| `not_applied_disabled` | refused | reused as before |
| request enabled (`applied`, `not_applied_no_noise_scan`, `not_applied_empirically_already_white`) | reused | refused |

Most clinical MPRAGE trees were prepared unwhitened. The refusal message names
`--no-noise-prewhitening` and recommends a new `OUTPUT_ROOT`. Add
`--no-noise-prewhitening` to every normal, retrospective, and R3x3 command that
resumes or extends such a tree. To reconstruct an already processed case with
the new default, use a new, user-confirmed output root. Never edit a manifest
to switch its state.

This change edits `wave_retro_lr/mprage.py`, which is part of the MPRAGE PSF
implementation identity. Resuming a tree prepared by an earlier version
therefore takes the artifact-preserving reuse path described in
[Reuse an accepted MPRAGE PSF after a software update](../TROUBLESHOOTING.md#reuse-an-accepted-mprage-psf-after-a-software-update):
the manifest and prepared arrays stay unchanged, and
`normal/NORMAL_INPUT_REUSE_ATTESTATION.json` records the reuse.

This design adds no new layout. Isolating whitened products in a second
location inside an existing root would need new discovery rules in the NIfTI
collection, the ROVir source binding, and the metal and custom-CSM source
checks. Branch names alone cannot separate the states either, because
`fista_r0` is shared by both. A refused root keeps every historical product
reproducible with the opt-out, and a new root gives complete isolation.

The MPRAGE NIfTI collection records the tree's whitening contract in each
standard variant's `source_contract.noise_prewhitening` (`status`, `applied`,
`request_enabled`). Historical trees are reported as
`legacy_unwhitened_source`, and existing collections still validate.

### Default-off modes on a prewhitened tree

Metal, custom-CSM, and ROVir modes reuse a standard tree whose request enabled
whitening only when their own request also enables it. The custom-CSM default
request is unwhitened, so a tree prepared with the new standard default needs
an explicit `--noise-prewhitening` in that mode; without it it stops with its
existing source- or prewhitening-mismatch error. Its behavior on unwhitened
trees is unchanged.

Metal mode and canonical ROVir request whitening by default, so they bind a
prewhitened standard tree directly. On a prewhitened source the metal normal
VCC24 Wavelet (`wavelet_metal_unvalidated`) uses `0.04` and the ROVir normal
R3x1 Wavelet uses `4e-2`. A standard tree prepared with
`--no-noise-prewhitening` needs the same flag in metal mode and in the ROVir
`inspect` and `run` commands; there the metal VCC24 Wavelet stays at `0.03`
and the ROVir Wavelet at `3.5e-2`.

## Branches and Wavelet values

| Tree | Normal Wavelet branch | lambda |
| --- | --- | --- |
| prewhitened, Ncc=24 | `wavelet_selected_prewhitened_vcc24` | `4e-2` |
| prewhitened, other Ncc | `wavelet_prewhitening_unvalidated` | `3.5e-2` |
| unwhitened, Ncc=24 | `wavelet_selected_vcc24` | `3e-2` |
| unwhitened, other Ncc | `wavelet_transferred_vcc12` | `3.5e-2` |

The launcher chooses the branch from `noise_prewhitening.applied`. A requested
but not applied whitening, because there is no noise scan or the noise is
already white, uses the unwhitened-contract names. `--r3-lambda VALUE` still
writes `wavelet_candidate`, and MPRAGE R1 still requires `--fista-only`.

Before this change, an explicitly whitened VCC24 tree wrote
`wavelet_prewhitening_unvalidated` at `3e-2`. Resuming such a tree adds
`wavelet_selected_prewhitened_vcc24` at `4e-2` next to it. The collection
prefers the selected branch for the head mask.

Retrospective reconstruction stays FISTA-r0 by default. An explicit
`--reg-full` or `--wavelet-only` retrospective Wavelet branch keeps its case
value (native R3x2 `3.5e-2`, LR-Y R3x2 `2.5e-2`, native R3x3 `4.5e-2`). In a
prewhitened tree it is labeled `wavelet_prewhitening_unvalidated`, and in an
unwhitened tree `wavelet_transferred_vcc12`. The prewhitened native-R3x3
Ncc=24 optimum is `4e-2` (refined `0.0401`), where `4.5e-2` costs +0.34%
NRMSE. No prewhitened native-R3x2 or LR sweep exists, so no per-case value is
applied.

## Evidence

The selection comes from the prewhitened noise-controlled synthetic sweep in
`tools/synthetic_wave_for_reg_baseline`, documented in
`docs/synthetic_mprage_noise_controlled_sweep.md` there. The decision and its
hashes are in that tool's `docs/regularization_selection_registry.md`.

The sweep used the following setup:

- source: a fully sampled R1 product MPRAGE TWIX, whitened with its own
  noise-adjust covariance and compressed to 24 virtual coils by standard PCA;
- encoding: synthetic Wave with the theoretical operator of the Wave-MPRAGE
  sequence, on pure image-lattice native R3x1 and native R3x3 cases;
- noise: a recorrupted split, with test `y + alpha z` and independent
  reference `y - z / alpha`, at `alpha = 0.6`;
- lambda: a Wavelet grid, BART GPU;
- metric: brain complex NRMSE against the independent reference, with the
  expected reference-noise energy removed.

| Case | Grid optimum | Refined (complex) | Cost of the current value |
| --- | ---: | ---: | --- |
| native R3x1, alpha 0.6 | `0.04` | `0.0390` | `3e-2` (unwhitened normal value): +0.89% |
| native R3x3, alpha 0.6 | `0.04` | `0.0401` | `4.5e-2` (retrospective value): +0.34% |

| Record (alpha 0.6) | SHA-256 |
| --- | --- |
| Evaluation manifest | `2490f2460b6bfdc58bc3176cd7276713a7710f881b657e676b1b99c05a14f5c6` |
| Metric CSV | `3d609f1a09a32e47f0b05a03d0bf5db25bef2f50b624bace24fc99385b6f55d4` |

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
- The maps are unit-norm ESPIRiT maps (`ecalib -m 1 -c 0.6`) and the PSF has
  unit modulus, so the FISTA objective has the same scale.

Remaining differences:

- **Calibration region.** The measured ESPIRiT uses the ecalib default
  calibration region on the 32x32 integrated ACS, while the synthetic one uses
  `-r 32:32:32` on fully sampled data. The measured PCA basis comes from the
  ACS, the synthetic one from the whole volume. These change map and basis
  quality, not the scale of lambda.
- **Readout-oversampling noise.** Measured k-space carries noise at every
  oversampled readout position. The synthetic Wave data carry noise only
  inside the image FOV, because the source is embedded before encoding. The
  measured norm is therefore slightly larger at the same normalized noise, and
  the same lambda acts slightly stronger. Lowering lambda by 25% (to `3e-2`)
  costs +0.89% at R3x1, so a percent-level change of the effective lambda is
  negligible by comparison.
- **Noise level of each scan.** Lambda scales with the normalized noise, so the
  value transfers to scans whose whitened noise is close to the alpha 0.6
  level of the sweep.

## Validation run

The agent never runs this command. The user confirms a new output root first.

```bash
conda activate RECON_ENVIRONMENT
source BART_STARTUP_SCRIPT
cd tools/wave_retro_lr_recon
scripts/sample_mprage_normal_recon.sh TWIX.dat NEW_OUTPUT_ROOT SEQUENCE.seq -g
scripts/sample_mprage_retro_lr_recon.sh TWIX.dat NEW_OUTPUT_ROOT SEQUENCE.seq -g
scripts/sample_mprage_nifti_collection.sh NEW_OUTPUT_ROOT --require-retro
```

Check the following before comparing images with the unwhitened root of the
same case:

- `NEW_OUTPUT_ROOT/vcc24/normal/bart_inputs/manifest.json` has
  `noise_prewhitening.status: applied` and `request.default: true`
  (preparation itself refuses an ill-conditioned covariance or an identity
  residual above `5e-5`);
- the normal Wavelet branch is `wavelet_selected_prewhitened_vcc24`, and its
  `reconstruction_manifest.json` records lambda `0.04`;
- the collection's `source_contract.noise_prewhitening.applied` is `true`.
