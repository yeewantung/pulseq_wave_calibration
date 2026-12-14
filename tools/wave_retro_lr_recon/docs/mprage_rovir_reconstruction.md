# Optional MPRAGE ROVir reconstruction

## Scope

ROVir is an optional troubleshooting and recovery feature for Wave-MPRAGE data
with coherent shoulder or extended-body signal wrapped into the head. It is not
part of the normal MPRAGE workflow and does not require the standard normal
reconstruction to have completed.

ROVir is currently supported only for MPRAGE. It is not exposed for GRE. The
GRE acquisition FOV normally avoids the extended-body shoulder-wrap failure
mode that motivated this implementation, and no GRE ROVir workflow has been
validated.

The implementation uses native BART `rovir`. BART does not detect an ROI: the
user reads native array indices from the corrected physical-coil ACS RSS and
explicitly supplies a nuisance region, or explicitly chooses the conservative
recommendation. For the scientific rationale, backend decision, mask contract,
and development history, see
[`mprage_rovir_diagnostic_plan.md`](mprage_rovir_diagnostic_plan.md).

## Prerequisites

Start from an existing reconstruction root with accepted prepared MPRAGE
inputs, including:

- `normal/bart_inputs/manifest.json` or a complete `vccN/normal/bart_inputs`
  source tree;
- the accepted case-matched PSF recorded by that manifest; and
- the original TWIX and sequence at the paths recorded by the normal manifest.

Source discovery prefers the legacy location, then `vcc24`, then other
available `vccN` variants in descending count order. It skips variants whose
source identity or required PSF artifacts do not match the explicit TWIX and
sequence. The selected source is immutably recorded in
`normal/rovir/source_binding.json`; adding another variant later does not
silently change a resumable ROVir run. Falling back to a standard tree supplies
only the source contract, sampling class, optional standard comparison, and
accepted PSF. ROVir still exports physical-coil image k-space and ACS from the
original TWIX and never consumes standard-PCA `wave_kspace`, `kspace_calib`, or
the compression basis.

If no legacy or `vccN` layout exists, the public `inspect` entry point prepares
`normal/rovir/source_inputs` directly from the supplied TWIX and sequence. This
ROVir-only anchor contains geometry, sampling, physical-coil provenance, the
calibrated PSF and its diagnostics, but no standard PCA basis or standard image
k-space. REFSCAN metadata are passed directly into physical-ACS export, which
reads only the SET-4 ACS region instead of all five dense SETs. A
partial legacy or `vccN` layout is rejected rather than bypassed by bootstrap.

A standard normal CSM, ecalib command, FISTA output, and NIfTI are optional.
When exactly one standard FISTA-r0 magnitude exists, including below a nested
`sub-normal/` directory, final QC compares it with ROVir. Otherwise ROVir writes
standalone fixed-window QC and records why the standard comparison was skipped.

Activate the tool's Python environment and host-compatible BART build before
running the commands. The public ROVir interface validates the explicit source
paths against the prepared-input manifest. It has no separate public
configuration file.

ROVir writes only below `normal/rovir/` and leaves the standard normal branch
unchanged.

ROVir prewhitens by default, like standard MPRAGE PCA preparation (see
[MPRAGE noise-prewhitening default](mprage_noise_prewhitening_default.md)),
and keeps its virtual-coil transform independent. If its bound standard source
records an applied whitening matrix, ROVir hash-validates and applies that
exact physical-coil transform to both ACS and image data before the ROVir
projection. A ROVir-only source anchor estimates and records the same contract
itself. Missing noise data are an explicit no-op fallback. Pass
`--no-noise-prewhitening` (the legacy `-no-noise-prewhitening` spelling is also
accepted) on `inspect` and `run` to bind a standard `vccN` source prepared
without whitening; a default invocation refuses such a source. A default
invocation may still reuse a complete historical unwhitened source that
predates the whitening record, but records it as legacy and never reinterprets
or relabels it as whitened.

The default was validated on one in-vivo R3x1 dataset with the same null boxes
and Ncc=24, comparing prewhitened and unwhitened ROVir. Prewhitening raised
brain SNR by 2-3%, added no aliasing, and reduced the retrospective
undersampling penalty by 6-8%. Residual neck and face signal was 23-33% higher
than unwhitened ROVir but still 3-5 times lower than the standard
reconstruction. Whitening also changes the smooth intensity shading (about
0.9 times at the centre and 1.1-1.2 times at the periphery), which
`--n4-bias-correction` removes.

N4 is independent of the ROVir transform and remains disabled by default.
Supplying `--n4-bias-correction` to `run` creates magnitude-only derivatives
for the completed normal ROVir branches. The retrospective ROVir launcher
accepts the same flag and writes case-local derivatives without fitting a new
field: R3x1 uses the hash-bound normal `optimal_wavelet` field, while R1 uses
the normal `fista_r0` field. The field is cubic-resampled and the recreated,
hash-checked estimation mask is nearest-neighbor-resampled in NIfTI physical
space. A missing or changed normal reference is rejected. Canonical magnitude
and phase NIfTIs are unchanged; the temporary N4 estimation mask is not
retained. `inspect` rejects the N4 flag because it produces no reconstructed
magnitude image. Collection keeps canonical filenames but prefers a complete
N4 magnitude and records the correction and reference hashes in its manifest.

ROVir's canonical virtual-coil count is independent of the standard-PCA
default. The combined retrospective launcher accepts `--rovir` without a
standard Ncc override, but rejects `--rovir --virtual-coils N` and standard
profile flags rather than treating them as ROVir settings. New standard-PCA
work lives below `vccN/`; canonical ROVir continues to use root-level
`normal/rovir/` and `retro/<case>/rovir/` contracts.

## Optional step: inspect the corrected ACS

Use the same positional argument order as the normal and retrospective MPRAGE
launchers. The command validates the supplied TWIX and sequence against the
prepared-input manifest before reading or writing ROVir artifacts.

```bash
scripts/sample_mprage_rovir_recon.sh inspect \
    /path/to/measured_wave_mprage.dat \
    /path/to/existing_reconstruction_root \
    /path/to/matching_wave_mprage.seq
```

Run `inspect` when the ROI location is not already known or when using
`--use-recommended`. It:

1. validates accepted prepared inputs and their source contract;
2. exports or strictly reuses corrected, alias-free physical-coil set-4 ACS;
3. runs explicit BART IFFT and RSS commands;
4. writes RO, LIN, and PAR views with native array-index ticks; and
5. writes an auditable conservative null-ROI recommendation when separation
   is sufficiently clear.

The recommendation is not an anatomical detector and is never approved
automatically. It may report `no_safe_automatic_recommendation`. Review:

```text
normal/rovir/feasibility/diagnostics/calibration_views/
normal/rovir/feasibility/diagnostics/roi_recommendation/
```

## Specify one null-region union and reconstruct

If the recommendation is appropriate:

```bash
scripts/sample_mprage_rovir_recon.sh run \
    /path/to/measured_wave_mprage.dat \
    /path/to/existing_reconstruction_root \
    /path/to/matching_wave_mprage.seq \
    --use-recommended \
    --virtual-coils 24
```

Alternatively, supply any number of inclusive native-grid boxes:

```bash
scripts/sample_mprage_rovir_recon.sh run \
    /path/to/measured_wave_mprage.dat \
    /path/to/existing_reconstruction_root \
    /path/to/matching_wave_mprage.seq \
    --null-box "ro=0:20,lin=0:25,par=all" \
    --null-box "ro=0:20,lin=48:71,par=all" \
    --virtual-coils 24
```

An explicit `--null-box` or `--null-box-file` may be run directly without a
prior `inspect` command. When the indexed ACS diagnostics are absent, `run`
creates them automatically for provenance and troubleshooting, then continues
without another review prompt. `--use-recommended` still requires a completed
`inspect`, because the generated recommendation must be reviewed before use.

The same records may be provided as a path-free JSON list with
`--null-box-file`. Inline boxes and a box file are mutually exclusive. Boxes
may overlap. Exact duplicates are removed, the final binary union determines
the candidate ID, and argument order does not change that identity.

An explicit `--null-box`, `--null-box-file`, or `--use-recommended` option is
the user's authorization to use that ROI. There is no second interactive
candidate-ID prompt. The command still writes the hash-derived candidate ID
and exact red-outline overlay for provenance and later troubleshooting. Once
installed, the ROI provenance is immutable within that output root.

The virtual-coil count is always explicit and is never selected from the QC
curve automatically. BART Wave uses CPU by default; append `-g` to use its GPU
branch. If a standard normal ecalib command exists, ROVir inherits its crop by
default. Otherwise it uses the normal MPRAGE launcher default `0.6`.
`--ecalib-crop` records a deliberate ROVir-specific override.

The command is resumable. If GPU Wave reconstruction stops for insufficient
memory, rerun the same command without `-g` to continue on CPU. Validated ACS,
ROI, transform, projected inputs, and CSM are reused rather than regenerated.

After the explicit ROI selection, the command automatically:

- prepares the positive and negative physical-coil images;
- runs BART ROVir and validates the full transform;
- applies the same selected basis to image k-space and separate ACS;
- reuses the accepted PSF without recalibration;
- estimates a CSM in the ROVir coil basis;
- reconstructs the mandatory FISTA lambda-zero control;
- for R3x1 source data, reconstructs Wavelet `lambda=4e-2` when the bound
  source is prewhitened (the prewhitened standard VCC24 native-R3x1 optimum)
  or `lambda=3.5e-2` for an unwhitened source, explicitly labeled as reused
  from the standard-coil selection rather than ROVir-optimized;
- exports magnitude and phase NIfTIs; and
- writes shared-window standard-versus-ROVir QC.

The R3x1 Wavelet block is implemented directly in the same public launcher as
FISTA-r0. Rerunning the exact `run` command validates and reuses completed ROI,
ROVir, ecalib, FISTA, Wavelet, and NIfTI stages and continues only the missing
stage. Its separate branch manifest leaves the canonical ROVir contract hash
unchanged. R1 normal ROVir remains FISTA-r0-only because no R1 Wavelet value
was selected. The Wavelet lambda is read from the bound source's whitening
record, so a completed unwhitened tree resumes at `3.5e-2`. A prewhitened tree
whose Wavelet branch was written at `3.5e-2` before the `4e-2` default is
refused on rerun with a command mismatch; keep it as is, or rerun in a new,
confirmed output root.

The completed canonical contract is:

```text
normal/rovir/manifest.json
```

The complete output layout is:

```text
normal/rovir/
  manifest.json
  feasibility/
    inputs/
    masks/
    transforms/
    diagnostics/
    manifests/
    logs/
  bart_inputs/
  bart_output/
  nifti/
  qc/
```

## Optional retrospective ROVir branches

After the canonical normal ROVir branch is complete, add canonical ROVir
retrospective siblings with:

```bash
scripts/sample_mprage_retro_lr_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/existing_reconstruction_root \
    /path/to/matching_wave_mprage.seq \
    --rovir
```

The command consumes only the completed normal ROVir branch; it never estimates
a new ROI or transform and does not run the standard-coil retro workflow.
When an older interrupted run has complete normal ROVir scientific artifacts
but lacks the final canonical manifest, the command validates those artifacts
and creates only the missing QC/wrapper contract. Standard retro outputs remain
unchanged and are not prerequisites. ROVir results are written under:

```text
retro/<case>/rovir/{bart_inputs,bart_output,nifti}/
```

The default ROVir retrospective profile is FISTA-r0 only for exactly three
cases: `native_r3x2`, `lr_y_1p5mm_r3x2`, and `native_r3x3`. This matches the
reduced standard retrospective case policy. Use `--reg-full` to add the
transferred Wavelet comparisons or `--wavelet-only` to request those
comparisons alone. The profile flags are mutually exclusive. LR-X and LR-XY
remain implementation-compatible but are prepared only with
`--include-legacy-lr`; that option does not remove or relabel existing cases.
Transferred Wavelet lambdas remain labeled as reused, not ROVir-optimized,
and are unchanged for prewhitened sources.

Each case is resolved directly from the canonical normal FOV and matrix. Its
sampling mask is a pure Cartesian image lattice with exact count and logical
hash; ACS remains separate. Native-grid PSFs are exact links to the accepted
normal ROVir PSF. LR PSFs are resolution-matched evaluations of its validated
phase-plane representation, so no PSF calibration or ecalib is rerun.

The MPRAGE NIfTI collection synchronizes available standard and ROVir outputs
idempotently. Count-specific standard products appear below
`nifti_collection/vccN/`, while canonical ROVir appears below
`nifti_collection/rovir/`. They remain additive even for the same case and
method. `--require-retro` requires at least one variant to have its complete
retrospective geometry contract; it does not reject another additive variant
that contains normal only. Thus complete ROVir retro can satisfy the gate while
a normal-only `vccN` subtree is retained. A partially populated ROVir set does
not become a global requirement.

The collection also supports a ROVir-only output root with no standard
`normal/` or `vccN/normal/` reconstruction. It reads sampling provenance from
the canonical ROVir prepared inputs, cross-checks the ROVir source-input record
when available, and records the selected path and hash in the collection
manifest.
For historical mixed standard-plus-ROVir trees without either ROVir-owned
record, the builder uses the root-level standard sampling record and marks the
legacy fallback in provenance.
The collection manifest records the per-variant assessment.

## Failure handling

The workflow fails closed for partial CFL pairs, changed commands, source or
manifest hash mismatches, altered ROI or transform provenance, incompatible
Ncc, nonfinite values, PSF mismatch, corrected-ACS mismatch, or CSM/ecalib
mismatch. It does not provide a destructive overwrite option.

For specific recovery guidance, see the ROVir sections in
[`TROUBLESHOOTING.md`](../TROUBLESHOOTING.md).
