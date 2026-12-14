# Wave reconstruction troubleshooting

## Metal export reports "Is a directory" for `nifti/sub-normal`

An early metal exporter assumed flat files, while the standard converter creates
`nifti/sub-CASE/` directories. This is an export-registration error, not evidence
of a BART failure. Check `metadata/reconstruction.json` for `status: complete`.
The corrected pipeline/collection handle nested pairs. For the exact affected
implementation, retry preserves original request/preparation hashes and reuses
the completed complex reconstruction, revalidating unregistered exports by a
temporary conversion before completing metadata. Do not delete the variant,
edit its hashes, or overwrite the BART image to resolve this error.
Unknown partial outputs and changed inputs/settings still reject reuse.

## Metal mode reports a missing local config or no support addition

Current MPRAGE normal/retro metal mode supports raw + sequence bootstrap with
`--metal-csm-extrapolation`; no default `metal_csm.local.json` is required.
A present default config (or explicit `--metal-csm-config`) selects the reviewed
manual-ROI path. An explicit missing config remains an error. Do not create a
placeholder JSON containing null fields to enable automatic mode.

`-g` is supported for integrated BART Wave reconstruction; CSM preparation and
ecalib remain CPU operations. The old standalone diagnostic remains CPU-only.
Automatic `no_op` means insufficient reliable support additions or a safety cap;
reconstruction continues with unchanged maps. This is not proof that all metal
signal is unrecoverable. Review the saved support archive/QC and statistics
before considering a separate reviewed manual-ROI experiment. Do not overwrite
an existing automatic variant or edit its hashes to bypass resume validation.
See [MPRAGE metal support](docs/mprage_metal_csm.md) for exact policy and layout.

If prepared files have moved between disks but their manifests still name the
old disk, do not edit the manifests or bypass source checks. Register the
explicitly confirmed move with the hash-bound relocation utility described in
[Moved source datasets](docs/mprage_metal_csm.md#moved-source-datasets).
It preserves original records and distinguishes a newly computed raw hash from
an unavailable historical raw hash.

## A standard run is using the wrong virtual-coil tree

Every new standard-PCA run belongs below `OUTPUT_ROOT/vccN`, with Ncc=24 as
the default. An explicit `--virtual-coils 12` creates `vcc12`; it never reuses
or rewrites historical root-level `normal/` and `retro/`. If Ncc, PCA-basis
hash, source, geometry, CSM command, PSF, prepared-artifact hash, or branch-run
manifest differs, reuse fails closed. Do not edit manifests or copy a CSM
between counts; rerun with the intended count so preparation and ecalib remain
matched.

## Noise prewhitening is skipped or an existing tree is rejected

Standard GRE and MPRAGE preparation whiten receive noise with the TWIX
noise-adjust scan by default; `--no-noise-prewhitening` selects the legacy
unwhitened contract. MPRAGE ROVir, metal, and custom-CSM modes keep
prewhitening off by default; pass `--noise-prewhitening` to enable it
explicitly. TSE always whitens. Inspect
`normal/bart_inputs/manifest.json` at `noise_prewhitening.status`:

- `applied` means image data and integrated ACS used the recorded transform;
- `not_applied_no_noise_scan` is the allowed missing-noise fallback;
- `not_applied_empirically_already_white` means the measured covariance met
  both recorded identity thresholds; and
- `not_applied_disabled` means an explicit disable flag or a default-off
  workflow (MPRAGE custom CSM, or a tree prepared before the default changed)
  selected no whitening. `request.default` records the default that was in
  force when the inputs were prepared. Inputs that metal mode or a ROVir-only
  source anchor prepares still record `request.default: false`, because those
  paths share the default-off MPRAGE preparation API; `request.enabled` is the
  authoritative request.

`MDH_RAWDATACORRECTION` is recorded but is not interpreted as proof of noise
whitening because pyMapVBVD does not implement that correction. A populated
noise scan with non-finite values, too few samples, a singular covariance, an
ambiguous measurement, or a coil-count mismatch fails instead of falling back.
Do not delete the matrix or edit the status. Switching between explicitly
enabled and default/explicitly disabled modes requires a separate clean source tree and a newly matched
PCA basis and CSM for newly prepared manifests. In the MPRAGE ROVir, metal,
and custom-CSM modes, historical complete manifests without this field remain
reusable as unchanged legacy unwhitened inputs; they are neither rewritten nor
claimed to be prewhitened.

Standard GRE and MPRAGE preparation are stricter because their defaults
changed. One `OUTPUT_ROOT/vccN` tree holds one whitening state, and
preparation refuses to reuse a tree prepared under the other state, before
touching any file. Trees prepared before the default changed
(`not_applied_disabled`, or no `noise_prewhitening` field) stop with
`Existing GRE inputs in ... were prepared without noise prewhitening` or
`Existing MPRAGE inputs in ... were prepared without noise prewhitening`.
Either rerun the same command with `--no-noise-prewhitening` to resume or
extend that tree exactly as before, or choose a new, confirmed `OUTPUT_ROOT`
for the prewhitened default. For MPRAGE, add the flag to the normal,
retrospective, and R3x3 commands alike. A prewhitened tree likewise refuses
`--no-noise-prewhitening`. Never edit the manifest to change its state. See
[GRE noise prewhitening default](docs/gre_noise_prewhitening_default.md) and
[MPRAGE noise prewhitening default](docs/mprage_noise_prewhitening_default.md).
A custom-CSM run on a prewhitened standard tree needs an explicit
`--noise-prewhitening`. Metal mode and canonical ROVir prewhiten by default and
instead need `--no-noise-prewhitening` on a standard tree prepared without
whitening. A metal variant written before the metal prewhitening default
cannot be resumed with the current code because metal outputs bind the exact
pipeline implementation.

The prewhitened MPRAGE Ncc=24 reassessment is complete: prewhitened VCC24
normal output is written under `wavelet_selected_prewhitened_vcc24` at `4e-2`,
the native-R3x1 grid optimum of the noise-controlled sweep (the unwhitened
`3e-2` costs +0.89% there). Other prewhitened MPRAGE counts and retrospective
Wavelet branches keep `wavelet_prewhitening_unvalidated` at their existing
values. Because `mprage.py` participates in the PSF software hash binding,
resuming an existing MPRAGE tree after this update takes the
artifact-preserving reuse path and writes the attestation described in
[Reuse an accepted MPRAGE PSF after a software update](#reuse-an-accepted-mprage-psf-after-a-software-update).
The prewhitened GRE Ncc=24 reassessment is complete: prewhitened VCC24 normal
output is written under `wavelet_selected_prewhitened_vcc24` at the shared
`1.5e-2`. Other prewhitened GRE counts and retrospective Wavelet branches keep
`wavelet_prewhitening_unvalidated`.

## Optional N4 correction is unavailable or rejected

N4 is disabled unless `--n4-bias-correction` is supplied to an MPRAGE
launcher. If requested, `N4BiasFieldCorrection --version` must succeed in the
active environment. This repository does not bundle ANTs. N4 outputs are
separate from canonical reconstruction NIfTIs:

```text
.../n4_bias_corrected_nifti/<branch>/
  images/
  metadata/n4_manifest.json
```

The manifest binds the original magnitude and untouched phase hashes, tool
binary/version, parameters, temporary estimation-mask identity, output hashes,
and the numerical `corrected = source / bias` check. A matching completed
derivative is reused without rerunning ANTs. Changed sources or parameters are
rejected; do not edit the manifest or manually copy a bias field between
geometries. The ROVir retrospective launcher performs the supported operation:
it validates the normal fitted derivative, recreates and hash-checks its
temporary mask, resamples field and mask in physical space, and records all
reference and target hashes. A missing normal R3x1 `optimal_wavelet` derivative
(or normal R1 `fista_r0` derivative) is an error; rerun the normal ROVir
launcher with `--n4-bias-correction` first.
The command records `--rescale-intensities 0` because ANTs otherwise rescales
masked corrected outputs and breaks that exact multiplicative identity.
Original magnitude/phase files remain unchanged. Collection prefers a complete,
source-bound N4 magnitude under the unchanged canonical filename and leaves
phase canonical; `manifest.json` records both sources, the N4 manifest and
bias-field hashes, and the fitting or shared-field mode. GRE launchers
intentionally expose no N4 option because separate
per-echo correction would disturb inter-echo scaling and downstream delta-B0.

If preparation stops before writing `bart_inputs/manifest.json`, the non-empty
directory is deliberately not resumed because its PCA basis and large CFL
payloads do not yet have an immutable completion record. Preserve the failed
directory under a diagnostic name, then rerun the same launcher so a clean
`bart_inputs` directory is created. Do not copy individual CFL files into the
new directory. A completed manifest is reusable only after all recorded hashes
and dimensions pass validation.

Early count-specific native-R3x3 manifests stored their exact normal-manifest
identity directly in `source_normal_manifest`; current manifests use
`source_normal_manifest_identity` while retaining the path separately. The
validator accepts the early representation only when its recorded SHA-256
equals the selected normal manifest. A genuine hash difference remains fatal
and must not be repaired by editing either manifest.

Wavelet constants inherited from the Ncc=12 studies are written under
`wavelet_transferred_vcc12`. The reviewed MPRAGE Ncc=24 native-R3x1 selection
is instead written under `wavelet_selected_vcc24` at `lambda=3e-2` when the
tree is unwhitened. A prewhitened VCC24 tree, the standard MPRAGE default,
writes `wavelet_selected_prewhitened_vcc24` at `lambda=4e-2`, the prewhitened
native-R3x1 grid optimum. Neither value is extrapolated to retrospective
cases; the prewhitened native-R3x3 optimum `4e-2` is not applied automatically
(`4.5e-2` costs +0.34% NRMSE there). The reviewed GRE Ncc=24 native-R3x1
selection is likewise written under `wavelet_selected_vcc24` at one shared
`lambda=1.5e-2` across all echoes when the tree is unwhitened. A prewhitened
VCC24 tree, the GRE default, writes `wavelet_selected_prewhitened_vcc24` at the
same value, which is the prewhitened native-R3x1 grid optimum. GRE retrospective
branches remain `wavelet_transferred_vcc12` (unwhitened) or
`wavelet_prewhitening_unvalidated` (prewhitened) when explicitly requested:
native R3x2 and LIN-low-resolution R3x2 prewhitened sweeps are pending, and
the prewhitened native-R3x3 optimum `1.75e-2` is not applied automatically
(`1.5e-2` costs +0.25% NRMSE there). Magnitude, wrapped phase, inter-echo
scaling, and delta-B0 remain required review dimensions for any future
candidate.

## A profile or ROVir invocation is rejected

Choose exactly one of `--reg-full`, `--wavelet-only`, or `--fista-only`.
Normal defaults to Wavelet-only and retro defaults to FISTA-only. MPRAGE R1
must use FISTA-only. `--rovir` uses its canonical transform independently;
combining it with an explicit standard `--virtual-coils` value or standard
profile/CSM/PSF overrides is rejected rather than reinterpreted.

The collection accepts asymmetric completed branches. A normal-only Wavelet
branch and retro-only FISTA branch are valid. For new variants, missing or
altered reconstruction manifests cannot be repaired by copying NIfTIs.

## Existing MPRAGE normal inputs are rejected after the readout-crop fix

Integrated set-4 ACS must remove readout oversampling with a centered
IFFT-crop-FFT operation before PCA compression and ESPIRiT. Historical normal
inputs prepared by direct readout k-space striding can contain aliased
outside-FOV anatomy and are intentionally not reusable, including through the
legacy PSF-metadata compatibility path. Keep the historical output unchanged
and prepare a new output root. The new manifest records
`coil_compression.readout_oversampling_removal` with method
`centered-image-domain-crop`.

## Frozen provenance identifiers

These values are needed only for auditing historical selections and should not
be copied into normal reconstruction commands:

| Record | SHA-256 |
| --- | --- |
| MPRAGE VCC24 native-R3x1 metric provenance used for manual `3e-2` selection | `f4f199eae91077b25f742249912da4800a57198b4d742ce5847e01dceb601b78` |
| MPRAGE VCC24 native-R3x1 metric CSV | `ca5ea4689cd947e0e989d808bd73ae0f4f812b73b4871a6eb69d0c783bcc80f8` |
| GRE VCC24 native-R3x1 shared-lambda evaluation manifest used for manual `1.5e-2` selection | `fecbac4b66c6ba3b6d8723e4e47cc67bb2e40ead6bf88a9cc509914c111544f6` |
| GRE VCC24 native-R3x1 shared-lambda metric CSV | `bbcd3dc2245d4a309b4550bb60b099294b7ba350525ecbef66d089c9642ab656` |
| Prewhitened GRE VCC24 noise-controlled sweep, alpha 0.6, pooled shared-lambda evaluation manifest | `adede4e8a85f0f02cc5145bdbb82b3dfb35d8ee872447bcfd28c69706a9336e1` |
| Prewhitened GRE VCC24 noise-controlled sweep, alpha 0.6, pooled shared-lambda metric CSV | `94633e1808828b58d29a8751f75d30931ddf6611826614574f86cae905755a9e` |
| Prewhitened GRE alpha 0.6 / 1.2 lambda-minima table | `57c87d00b782b3eae7ea735389f61aa934ca784e4eae8cd91ca6335ffa5beab7` |
| Prewhitened MPRAGE VCC24 noise-controlled sweep, alpha 0.6, evaluation manifest used for the `4e-2` selection | `2490f2460b6bfdc58bc3176cd7276713a7710f881b657e676b1b99c05a14f5c6` |
| Prewhitened MPRAGE VCC24 noise-controlled sweep, alpha 0.6, metric CSV | `3d609f1a09a32e47f0b05a03d0bf5db25bef2f50b624bace24fc99385b6f55d4` |
| Corrected five-case MPRAGE selection manifest | `07cd8fe9f859ee125e76a338a30fcfc5e79c4c2f46ca9c43d5f454ec32ea90f6` |
| Native-R3x3 logical mask on the reviewed `256 x 256` grid, residue `(1, 2)` | `36412ff8771b49c3f60b7b2d6ff766101a99334d73811c75d4b45571b2b536f3` |
| Native-R3x3 MPRAGE selection manifest | `07fec1879821dcef6cd177766224f23930a0c556c96a28055a339c6530b6002d` |
| Shared-echo GRE Wavelet selection manifest | `0c43a9d31672e90ad851decfca66c253c362cbd67ca5ba97c4fd8ef1f5a61afd` |
| Native-R3x3 GRE logical mask on the reviewed `250 x 72` LIN/PAR grid, residue `(2, 0)` | `e57069cd4f3cc9af4a78e70cb10f66b79ad1ceb35efac966c871df3822febefa` |

Current output manifests remain authoritative for individual artifact hashes.

## Single- and multi-echo GRE checks

GRE support is code- and unit-tested but must not be described as real-data
validated until the user visually confirms the outputs. Start with
`normal/bart_inputs/manifest.json` and verify a positive ordered echo list,
`sequence_echo_count_match=true`, `sequence_echo_times_match=true`, identical
`shared_calibration_id` values, native PSF shapes
`1000 x sequence-Ny x 72`, and shared selected lambda `0.015`. Echoes still
require distinct PSF, measured-k-space, BART-command, and NIfTI records. The
sequence-defined native LIN matrix and phase FOV must match the TWIX records.
For the LIN low-resolution case, require the manifest-resolved centered crop
nearest to `1.5 mm` with a LIN matrix divisible by four. This is matrix
`250 x 148 x 72`, PSF shape `1000 x 148 x 72`, and crop `[51:199]` for the
adult grid, or matrix `250 x 116 x 72`, PSF shape `1000 x 116 x 72`, and crop
`[40:156]` for a `Ny=196`, `172 mm` pediatric phase FOV.

For native R3x3, require acceleration `(3, 3)` with the LIN residue inherited
from measured R3x1 and the PAR residue center-aligned. The reviewed adult
`250 x 250 x 72` grid resolves to residue `(2, 0)`, 1992 acquired coordinates,
and logical mask SHA-256
`e57069cd4f3cc9af4a78e70cb10f66b79ad1ceb35efac966c871df3822febefa`.
Each target echo must be bitwise equal to its normal source on acquired
coordinates, exactly zero elsewhere, finite, and paired with its own unchanged
measured PSF. Calibration k-space must not appear in the R3x3 image mask.

`normal/PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png` must overlay raw `a/b/c`
scatter samples on the processed curves using the fixed `[-2*pi, 2*pi]` range.
The companion `normal/PSF_COEFFICIENTS_FULL_RANGE.png` must show the same data
with independently autoscaled coefficient axes. The shared coefficient archive
stores processed keys `a/b/c` and raw keys `a_raw/b_raw/c_raw`. Reusing an older
GRE preparation upgrades these fields from the retained projection caches and
rewrites both plots.

For Pulseq 3D scans, `sKSpace.lPartitions` may remain `1` even when MDH PAR
counters cover the full volume. The manifest records this raw tag but resolves
the partition matrix from sequence `Nz` plus exact measured MDH PAR support.
Do not treat the raw tag alone as evidence of a single-partition acquisition.

Every BART output echo directory must contain `wave_command.txt`, while the
native map directory contains `ecalib_command.txt`. The conversion manifest
records both commands and the exact BART restoration inputs. If magnitude
scale or phase appears wrong, check the recorded formula:

```text
amplitude = kspace_norm * sqrt(extended_RO * LIN * PAR)
phase = 1j * (-1)**(LIN//2)
```

The scientific complex arrays are under each NIfTI branch's
`quantitative_complex/` directory. Magnitude NIfTIs are display-normalized
using the echo-1 99th percentile shared across all echoes; phase NIfTIs
are wrapped radians. NIfTIs must report stored axis codes RAS, with the
conversion manifest recording logical roles `(readout, phase, slice)`, array
flips `(false, true, false)`, and no interpolation. Do not troubleshoot
measured GRE by adding the synthetic BET/brain-mask evaluation workflow. No
masking step is part of the measured GRE workflow or its NIfTI collection.

The GRE collection is intentionally unmasked. If
`sample_gre_nifti_collection.sh` rejects an input, fix or regenerate the
incomplete canonical branch rather than adding a mask or copying files by
hand. Use `--require-retro` only after the default retrospective geometries
have at least one complete requested branch. Normal and retro need not contain
the same branches. Rerunning the collector atomically appends newly discovered
outputs and refuses to drop any previously collected group.
The collection destination must be a
tool-owned `OUTPUT_ROOT/nifti_collection`; unexpected or locally modified files
there cause a hard failure instead of being overwritten.

## A legacy GRE normal manifest does not match current metadata

First inspect `coil_compression.readout_oversampling_removal`. Historical GRE
normal inputs prepared by direct RO k-space striding, or lacking this
versioned centered-image-domain crop record, are intentionally not reusable.
Their calibration can contain aliased outside-FOV anatomy. Keep that output
unchanged and use a new output root to prepare corrected normal inputs.

For inputs that already record corrected coil calibration but only predate
current PSF metadata, do not edit the historical manifest. Run the focused
`sample_gre_retro_r3x3_recon.sh` entry point with the original TWIX, sequence,
output root, and matching ecalib crop. Retrospective compatibility accepts only
source-identical regular-R3x1 normal artifacts, validates their core grids and
per-echo finite PSFs, and writes
`normal/NORMAL_INPUT_REUSE_ATTESTATION.json`. The existing PSFs, k-space,
manifest, and CSM are not rewritten or recalibrated. Missing nonessential
coefficient/trajectory diagnostics may be recorded in the attestation because
native R3x3 links the already calibrated per-echo PSFs directly.

Manual PSF fit bounds disable compatibility. Source mismatch, a non-R3x1
sampling mask, incomplete CFL pairs, non-finite PSFs, or a mismatched recorded
ecalib command remains a hard failure. Use a new output root when a new PSF or
CSM calibration is scientifically intended.

## Test whether standard PCA retained too few coils

For an MPRAGE reconstruction with unexplained noise or coherent wrap, a
higher-channel standard-PCA control separates ordinary coil-subspace
truncation from a region-targeted ROVir effect. It is a diagnostic comparison,
not a normal reconstruction stage.

Use the path-agnostic launcher with a separately approved control output root:

```bash
scripts/sample_mprage_pca_control.sh prepare \
    /path/to/measured_wave_mprage.dat \
    /path/to/matching_wave_mprage.seq \
    /path/to/accepted_normal_root \
    /path/to/physical_calibration_feasibility_root \
    /path/to/new_pca_control_root \
    --virtual-coils 24 --ecalib-crop 0.1

scripts/sample_mprage_pca_control.sh reconstruct \
    /path/to/measured_wave_mprage.dat \
    /path/to/matching_wave_mprage.seq \
    /path/to/accepted_normal_root \
    /path/to/physical_calibration_feasibility_root \
    /path/to/new_pca_control_root \
    --virtual-coils 24 --ecalib-crop 0.1 -g

scripts/sample_mprage_pca_control.sh qc \
    /path/to/measured_wave_mprage.dat \
    /path/to/matching_wave_mprage.seq \
    /path/to/accepted_normal_root \
    /path/to/physical_calibration_feasibility_root \
    /path/to/new_pca_control_root \
    --virtual-coils 24 --ecalib-crop 0.1
```

This changes only standard PCA truncation and the necessarily matched CSM.
The accepted PSF is hash-validated and copied without recalibration, while
ecalib and FISTA-r0 retain the explicitly requested matched settings. Keep
subject-specific paths only in an ignored local launcher.

## ROVir inspect cannot recommend a null ROI

`no_safe_automatic_recommendation` is a valid result, not a failed BART run.
The version-1 heuristic recognizes only sufficiently separated RO-boundary
energy and protects the center of the corrected ACS RSS. Review the indexed
RO/LIN/PAR figures and supply one or more explicit inclusive boxes with
`--null-box`, or a path-free JSON list with `--null-box-file`. BART `rovir`
does not detect anatomy or regions; it receives the positive and negative coil
images produced from the reviewed box union.

The red contour is the exact binary union used for negative estimation. It is
not a hard reconstruction mask. An explicit ROI option authorizes the run, so
there is no second candidate-ID prompt. The overlay and candidate ID remain
available for later troubleshooting. Argument order and duplicate boxes do not
change the ID when the final union is identical. Once installed, a different
ROI is rejected within that output root to keep downstream transform
provenance immutable.

## ROVir run or retro reuse is rejected

The canonical gate is `normal/rovir/manifest.json`. Do not edit it or point
retro reconstruction at an older feasibility experiment. A ROVir run fails
closed for a partial CFL pair, changed command, different candidate ID,
transform hash, selected Ncc, standard-normal manifest, PSF, ecalib record, or
source. `--ecalib-crop` is a deliberate ROVir override and is recorded. Omit it
to inherit an available standard normal crop; when no standard ecalib command
exists, ROVir uses the MPRAGE launcher default `0.6`.

ROVir first looks for the accepted source contract and PSF below legacy
`normal/bart_inputs`, then `vcc24/normal/bart_inputs`, then other complete
`vccN/normal/bart_inputs` trees. It records the compatible choice in
`normal/rovir/source_binding.json`. The ROVir output remains canonical under
root-level `normal/rovir`; no fallback reuses PCA-compressed standard k-space or
ACS. If no standard source layout exists, `inspect` prepares a minimal
`normal/rovir/source_inputs` PSF/provenance anchor and physical ACS directly
from the explicit TWIX and sequence. An incomplete normal or `vccN` layout is a
hard error and must be reviewed rather than silently bypassed.

`sample_mprage_retro_lr_recon.sh --rovir` never estimates another transform.
It does not prepare or reconstruct the standard-coil branches. Instead, it
validates the canonical normal ROVir image k-space, CSM, PSF, transform, ROI,
and corrected ACS provenance, then directly prepares the three default
pure-mask cases below `retro/<case>/rovir/`. Standard retro BART inputs are not
prerequisites.
This is intentional for legacy roots whose standard Ncc inputs predate the
corrected centered image-domain ACS readout crop.

An interrupted older normal ROVir run may contain complete BART and nested
NIfTI outputs but lack `normal/rovir/manifest.json`. The `--rovir` retro entry
point validates those existing artifacts and writes only the missing QC and
canonical wrapper contract; it does not rerun BART or change scientific
arrays. Explicit `--ecalib-crop` and PSF-fitting overrides are rejected on
this path because the completed ROVir CSM and PSF are immutable inputs.

## ROVir BART Wave stops because the GPU is out of memory

Rerun the same `run` command without `-g` to resume on CPU, or rerun it later
with `-g` after GPU memory is available. Completed physical ACS, masks, BART
ROVir transform, projected ROVir inputs, and CSM are validated and reused; only
the missing FISTA-r0 reconstruction continues.

No destructive `--force` option is needed. Transform-QC diagnostics are
idempotent. For an older interrupted run whose QC wrapper was regenerated, the
workflow accepts a provenance-only refresh only after the source, solver-input,
ROI, transform, PSF, geometry, and prepared-array hashes all still match. A
scientific mismatch remains a hard failure.

## Reuse an accepted MPRAGE PSF after a software update

Normal, retrospective LR, and native R3x3 MPRAGE preparation can reuse already
materialized normal inputs across software-hash changes when the complete
recorded PSF request matches. This includes the processing mode, automatic or
manual kx selection, all requested kx/y/z bounds (including absent bounds),
spatial-selection version, and range conventions. A repeated custom request
such as `--psf-fit-z-min 18 --psf-fit-z-max 54` can stay in the original normal
and retro commands. No per-case recovery script or new flag is needed.

This is artifact reuse, not a claim that the current software reproduces the
historical fit. The original TWIX and sequence identities, corrected
coil-calibration contract, VCC, and prewhitening request must still match.
Recorded artifact hashes, core geometry, and finite PSF/trajectory/coefficient
values are validated before reuse. A changed custom bound, an unrecorded
request field, or a different range convention is rejected. Matching an old
automatically selected range does not establish a matching manual request.

When that path is used, the historical manifest and scientific artifacts stay
unchanged. The tool writes
`normal/NORMAL_INPUT_REUSE_ATTESTATION.json`, which records the source-manifest
hash, historical request and implementation hashes, current implementation
hashes that were not applied, validated core artifact identities, and any
missing nonessential retrospective diagnostic CFLs. The original manifest,
PSF, coefficients, and measured k-space remain unchanged, preserving existing
retro and reconstruction completion bindings. Do not edit historical hashes
or invent missing diagnostic CFL files. A new calibration requires a new
user-confirmed output root.

Both retrospective MPRAGE sample scripts already default to automatic
`sine-line`, so adding `--psf-coefficient-processing sine-line` is normally
redundant. The older retrospective-only compatibility path remains available
when no manual bounds are supplied: it inherits the historical PSF settings,
including legacy modes or custom spatial bounds, without applying current
defaults. Normal preparation requires the matching complete recorded request;
it does not use this implicit inheritance path.

If `--require-retro` collection then reports missing cases, inspect the first
preparation or reconstruction error. For example, an interrupted native R3x3
preparation leaves `native_r3x3` missing even when both R3x2 branches completed.
Resume the missing work before collection and make the outer batch launcher
stop on failures. Keep the source checkout unchanged while a multi-stage run
is active: successive Python processes otherwise see different software hashes.

PSF compatibility does not cover ecalib provenance. The requested
`--ecalib-crop` must match the command stored in
`normal/bart_output/ecalib_command.txt`. For example, a normal CSM created with
crop `0.1` requires `--ecalib-crop 0.1` on the R3x3 or combined retrospective
command. Omitting it requests the default `0.6` and correctly causes a command
mismatch instead of silently reusing a differently cropped CSM.

## `prepare_mprage_normal.py` is reported as `Killed`

A bare shell `Killed` message normally means that the operating system or a
memory cgroup sent `SIGKILL`; it is not a Python exception. MPRAGE preparation
uses host RAM. The sample script's `-g` option applies to the later BART Wave
commands and does not move TWIX preparation to the GPU.

Integrated refscan arrays can be deceptively large because mapVBVD represents
the sparse projection and ACS records on a dense five-set grid. For example,
complex64 shape `(1024, 72, 72, 5, 52)` would occupy about 10.3 GiB. The local
REFSCAN reader now avoids that allocation: PSF calibration selects SETs 0/1
on their LIN projection plane and SETs 2/3 on their PAR projection plane;
coil calibration selects only its ACS SET and leading square ACS region.
Selection happens before payload reads, one PAR at a time. MPRAGE, GRE, and
ROVir physical calibration all use this path, without changing the original
SET labels, coil order, readout oversampling, or Fourier coordinates.
The local IMAGE reader now requests one PAR and one echo per read, checks
physical-coil values and sampling support before projection, and immediately
applies the PCA/ROVir basis with the source whitening transform when enabled.
Standard MPRAGE/GRE and PCA controls retain only the virtual-coil image grid;
ROVir writes projected partitions directly to its output arrays. Progress
messages identify the partitions being read and compressed. No streaming
switch is required. Do not restore full `image['']` reads or whole-volume
physical-coil copies.

Selected reference arrays, PSF calculations, and virtual-coil grids still need
RAM; bounded input reads do not guarantee that every dataset fits. This change
neither enables prewhitening nor reduces the selected virtual-coil count.
New preparation manifests record `image_reading` and `refscan_reading`, including
the local reader hashes. Because `mprage.py` participates in the existing PSF
software hash binding, this update can invalidate exact reuse of older normal
inputs even though the fitting algorithm is unchanged. The REFSCAN reader is
also included in the new MPRAGE PSF implementation identity. The existing strict
artifact-reuse rules above still apply; do not edit historical hashes or
overwrite existing variants to bypass them.

After a failure, record available host memory and check the kernel log when
permitted:

```bash
free -h
cat /sys/fs/cgroup/memory.events 2>/dev/null || true
journalctl -k --since "-10 min" 2>/dev/null | grep -Ei 'oom|out of memory|killed process'
```

On the next user-initiated preparation run, `/usr/bin/time -v` can record
`Maximum resident set size`. A CUDA out-of-memory failure instead normally
appears as an explicit CUDA/PyTorch/BART error rather than a bare shell
`Killed` message. The pypulseq file-version warning is also independent of
host-memory termination.

## Inspect the native R3x1 PSF coefficients first

Native R3x1 preparation automatically creates:

```text
OUTPUT_ROOT/normal/PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png
OUTPUT_ROOT/normal/PSF_COEFFICIENTS_FULL_RANGE.png
OUTPUT_ROOT/normal/PSF_PLANE_COMPARISON.png
```

This figure overlays the original `a`, `b`, and `c` coefficient samples as
scatter points with the processed curves actually used to construct the native
and retrospective calibrated PSFs. Its x-axis is the oversampled readout sample
index, not a physical k-space unit. The dotted vertical line marks the readout
center. For sine-line processing, the shaded region is the automatically
selected or manually supplied half-open fit interval `[min, max)`; the title
identifies which selection mode was used. The fitted model is evaluated across
the complete readout, while the scatter shows its agreement with the measured
coefficient observations.

The first coefficient figure always uses `[-2*pi, 2*pi]`, making datasets easy
to compare without an outlier controlling the display. The full-range companion
autoscales a/b/c independently and must be inspected when the fixed plot clips
samples. The plane comparison has kx-y and kx-z rows with theoretical,
directly measured, fitted/calibrated, and wrapped-residual columns. White lines
mark the single spatial interval used across all kx samples.

Spatial-region selection runs for every dataset before coefficient processing.
If the full and central fits agree in complex phase, the original full-region
fit is returned unchanged. Only sustained disagreement triggers a search for
the widest stable center-containing inner interval. The y and z choices are
independent, use original full-FOV coordinates, and are recorded in
`processing_diagnostics.spatial_region_selection`. A constant `c` branch jump
may be removed only by recorded integer multiples of `2*pi`; `a` and `b` are
never gauge-shifted, and the pointwise complex PSF is unchanged by this step.

There is one controlled retry for cases where the full-y plane initially
passes those checks but automatic kx selection subsequently detects sustained
coefficient corruption. Preparation reuses the already evaluated central 50%
y fit (`[18, 54)` for a 72-sample calibration) and reruns all kx and a/b/c
validation. This updates both `a` and the sin-projection contribution to `c`;
it is not the c-only smoothing fallback. A retry is never automatically
accepted, never changes z, and never overrides manual y bounds. Its trigger,
initial selection, exact bounds, and outcome are recorded in
`processing_diagnostics.automatic_spatial_fallback`.

If a reconstruction has unexpected ringing, displacement, structured ghosts,
or a marked failure relative to the FISTA/Wavelet comparison, inspect this
plot before changing reconstruction regularization. Look for:

- isolated spikes or abrupt discontinuities;
- non-finite or visibly unstable edge behavior;
- a sine-line curve dominated by implausible extrapolation outside its shaded
  fit interval; or
- a coefficient whose scale or trend is markedly inconsistent with the other
  scans acquired using the same sequence and calibration protocol.

The plot is a visual diagnostic, not an automatic pass/fail test. Smooth curves
do not prove that the PSF is correct, and unusual curves can reflect a genuine
calibration difference. Sampling validation, the refscan-derived sensitivity
maps, sequence/TWIX matching, and BART command records remain separate possible
causes of reconstruction failure.

Automatic sine-line processing keeps strict validation for `a` and `b`. When
only `c` fails, their fitted frequencies must agree within 2% and their mean
must agree with the sequence-trajectory frequency within 3%. The code then fits
`c` at that fixed common frequency with independent amplitude, phase, slope,
and intercept. Its relaxed safety gates require a finite well-conditioned fit,
raw RMSE no greater than 50% of the fitted data range, and endpoint-trim
full-readout relative L2 difference no greater than 2. If those gates fail,
the accepted result is the explicit hybrid `a/b=sine-line, c=9-point smooth`.
The manifest records the original rejection, common frequency, thresholds,
constrained candidate, outcome, and smooth window. For a smooth fallback, the
PNG draws the rejected constrained `c` as a dashed comparison when a finite
candidate is available and labels the accepted smooth curve; the fallback is
never silent.

If automatic range selection fails, either `a` or `b` fails, their frequencies
are inconsistent, or no finite `c` fallback can be produced, preparation stops
and retains two failure-specific files:

```text
OUTPUT_ROOT/normal/PSF_COEFFICIENTS_AUTOMATIC_FIT_REJECTED.png
OUTPUT_ROOT/normal/PSF_COEFFICIENTS_AUTOMATIC_FIT_REJECTED_FULL_RANGE.png
OUTPUT_ROOT/normal/PSF_COEFFICIENTS_AUTOMATIC_FIT_REJECTED.json
```

The PNG overlays the raw samples and, when the upstream fit reached the
validation gates, the rejected candidate curve. It also shades the automatic
half-open fitting interval. Its title explicitly states that the candidate was
not used for reconstruction. The JSON preserves the numerical validation gates
and exact selected interval. These files live outside `normal/bart_inputs`, so
after choosing reviewed manual bounds the same output root can be rerun safely;
no ready-input manifest exists from the failed attempt.

If automatic spatial selection cannot find a reliable region, preparation
instead retains `PSF_PLANE_AUTOMATIC_REGION_REJECTED.png` and its JSON record.
Review the white interval boundaries and use paired `--psf-fit-y-min/max` or
`--psf-fit-z-min/max` arguments. These bounds index the calibration image plane,
not the oversampled kx readout, and therefore do not replace the existing kx
sine-line bounds.

## Compare coefficient-processing choices safely

The default is automatic sine-plus-line processing. If its accepted
coefficient PNG looks unreliable, provide a reviewed half-open interval as a
manual override:

```bash
tools/wave_retro_lr_recon/scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/a_new_output_root \
    /path/to/matching_wave_mprage.seq \
    --psf-coefficient-processing sine-line \
    --psf-fit-kx-min START_INDEX \
    --psf-fit-kx-max END_INDEX
```

To compare the upstream nine-sample smoothing mode, use a separate output root
and select it explicitly:

```bash
tools/wave_retro_lr_recon/scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/a_new_output_root \
    /path/to/matching_wave_mprage.seq \
    --psf-coefficient-processing smooth
```

Use a new output root when changing processing mode or fit bounds after BART
inputs were successfully prepared. Existing inputs are deliberately rejected
when their manifest records different PSF settings, preventing accidental reuse
of a PSF from another comparison arm. The exception is an automatic fit that
stopped before creating a ready-input manifest: its rejected-fit PNG/JSON do not
block a manual rerun in the same output root. Automatic selection and validation
fail explicitly except for the documented c-only recovery policy. That policy
never changes `a/b` to smooth and records any accepted smooth `c` fallback.

When reporting a problem, retain the coefficient PNG, the normal-input
`manifest.json`, and the BART command text files. Do not add TWIX paths,
subject identifiers, or other private machine data to tracked documentation.

## Metal-adjacent hard-cropped sensitivity support

New LR maps preserve the normal CSM's mapped support and scalar gain. They no
longer normalize Fourier ringing outside native support into signal-bearing
voxels. This is shared by standard MPRAGE/GRE, ROVir and metal LR. An error
about legacy/unbound LR CSMs means the existing derivative predates that policy;
it is left intact, not automatically overwritten. Use a separately confirmed
fresh root for comparison, and do not delete provenance to bypass validation.
See [LR support transfer](docs/csm_calibration_cache.md#retrospective-csm-support-and-gain-transfer).

To compare crop thresholds without repeatedly calibrating, use the isolated
[uncropped CSM cache diagnostic](docs/csm_calibration_cache.md). It retains
`ecalib -c 0` maps and eigenvalues and derives hard or explicitly versioned
single-map soft weights. This also accepts canonical MPRAGE ROVir inputs, but
does not integrate alternate maps into production reconstruction or collection.
Single-map soft cropping must not be confused with multi-map Soft-SENSE.

For a reviewed MPRAGE metal case, compare the native CSM support with the dark
region before changing calibration. Darkness already inside valid support is
not repaired simply by extending that support. The
[experimental metal CSM workflow](docs/mprage_metal_csm.md) is default-off,
MPRAGE-only, and writes a separate `vccN_metal_csm` variant. The integrated
normal/retro launchers support optional GPU BART (`-g`), with CPU support
completion; the standalone manual-ROI diagnostic remains CPU-only.
It preserves native vectors, validates reuse by hashes, and never overwrites
canonical normal/retro/ROVir source products. Collection prefers complete metal
branches over same-VCC ordinary copies with explicit provenance. It is not general bias correction,
automatic metal detection, or ESPIRiT soft-SENSE.
