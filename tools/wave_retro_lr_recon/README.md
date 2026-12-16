# Wave retrospective reconstruction

This tool prepares measured Wave data for explicit BART reconstruction. It
supports the validated sagittal integrated Wave-MPRAGE workflow and a
transverse single- or multi-echo Wave-GRE workflow. Both workflows use the
same three stages:

1. normal native R3x1 reconstruction;
2. retrospective R3x2, low-resolution, and native R3x3 reconstruction; and
3. a separate NIfTI collection step.

A transverse 2D Wave-TSE workflow follows the same three stages (normal MB1
or MB2 x R1, retrospective MB2 x R3/R5 or MB1 x R2/R3/R4 plus synthetic
MB2 x R2/R3/R4, NIfTI collection).
It uses the PyTorch/SigPy reconstruction of the pinned `external/wave-tse`
submodule instead of BART; see the [TSE workflow](#tse-workflow).

New MPRAGE and GRE preparations read TWIX IMAGE data one PAR partition and
one echo at a time, applying the existing coil basis immediately. Enabled
noise prewhitening is included in that same transform. Standard preparation
retains the virtual-coil grid instead of a complete physical-coil image;
MPRAGE PCA controls use the same reader, and ROVir controls write projected
partitions directly to their BART arrays. No new command-line switch is
needed. Physical samples are checked for finite values and off-mask data
before projection, and the validated measurement, compact-grid offsets,
readout oversampling, and echo order are preserved. New manifests record
the reader policy and source hash under `image_reading`.

REFSCAN also uses explicit selection before payload reads. PSF calibration
reads only SETs 0/1 on the sin projection plane and SETs 2/3 on the cos plane;
coil calibration reads only the requested ACS region (the last SET for native
MPRAGE, the sequence's ACS SET for GRE, and SET 4 for ROVir). Each read selects
one PAR, preserving singleton axes and the original Fourier-encoded LIN/PAR
coordinates. This applies the named-label selection approach used by raw-SLI
2D imports without treating Wave's 3D PAR dimension as a spatial slice index.
The complete metadata layout and selected samples remain validated. Manifests
record `refscan_reading`; no dense all-SET reference tensor is constructed.

These changes reduce TWIX read-stage memory, not all reconstruction memory:
selected ACS/projection arrays, PSF calculations, the virtual-coil grid, and
later BART work still need RAM. Existing prepared data are not rewritten to
adopt streaming. MPRAGE's
whole-file PSF implementation binding also changes with this adapter update;
strict exact resume can therefore reject older prepared inputs. See the
[reuse guidance](TROUBLESHOOTING.md#a-legacy-normal-manifest-does-not-match-the-current-psf-implementation)
before rerunning an existing output tree.

The user-facing inputs are a Wave-encoded Siemens TWIX file and its matching
Pulseq sequence. Python validates and prepares BART inputs. In the standard
workflows, sample Bash scripts show every `bart ecalib` and `bart wave` command
explicitly; the Python preparation and conversion modules never launch BART.
The explicit metal mode additionally uses a guarded Python orchestration layer
to launch and record isolated ecalib/Wave commands; it is not enabled by default.

The sections below describe the fully validated MPRAGE workflow first. The GRE
section then summarizes the corresponding three stages and highlights only the
differences. The TSE section does the same for the SMS turbo spin echo
workflow, which shares the stages and the output layout but not BART.

## Supported variants and defaults

Standard reconstruction defaults to 24 virtual coils and accepts
`--virtual-coils N`; each count is isolated below
`OUTPUT_ROOT/vccN/{normal,retro}`. Historical root-level VCC=12 trees remain
read-only legacy products. Normal reconstruction defaults to Wavelet-only,
retrospective reconstruction defaults to FISTA-only, and `--reg-full` requests
both branches.

MPRAGE additionally supports canonical ROVir reconstruction and opt-in
`--n4-bias-correction`. MPRAGE and GRE standard reconstruction prewhiten by
default; `--no-noise-prewhitening` selects the legacy unwhitened contract and
is required to resume an `OUTPUT_ROOT/vccN` tree prepared without whitening
(see [MPRAGE noise-prewhitening default](docs/mprage_noise_prewhitening_default.md)
and [GRE noise-prewhitening default](docs/gre_noise_prewhitening_default.md)).
Canonical MPRAGE ROVir and metal mode also prewhiten by default; on a
prewhitened source their normal Wavelet uses `4e-2` (metal: VCC24 only).
MPRAGE custom-CSM mode keeps prewhitening off unless `--noise-prewhitening`
is given.
GRE supports the same count-specific standard reconstruction profiles but
intentionally excludes ROVir and N4. The single `OUTPUT_ROOT/nifti_collection/` keeps complete `vccN`
and MPRAGE ROVir variants additive.

Wave-TSE uses the same 24 virtual coils, with its own ESPIRiT crop 0.8 and
lambda-0 CG-SENSE (optionally also L1-wavelet FISTA) below
`OUTPUT_ROOT/vcc24/{normal,retro}`. It has no
reconstruction profiles: every completed solution of the pinned implementation
is one collection branch named by its file tag (`lambda0_crop0p8` by default).
The Wavelet-only and FISTA-only defaults above do not apply to TSE: its normal
and retrospective reconstructions are both unregularized lambda-0 CG-SENSE by
default, the counterpart of the MPRAGE/GRE `fista_r0` control (FISTA with
lambda 0). The optional TSE L1 solve (`--l1-threshold-multiple`, below) is
L1-wavelet regularized, the counterpart of the MPRAGE/GRE Wavelet branch;
FISTA is only the algorithm that solves it.
ROVir, N4, the prewhitening switch, custom CSM and the metal mode do not apply
to TSE; noise whitening is always part of the pinned TSE calibration.

MPRAGE standard-PCA and ROVir normal/retro also accept an explicitly bound
`--custom-csm MANIFEST.json`, with isolated fingerprinted outputs and no
automatic collection replacement. This experimental path does not support GRE
or combined N4/metal flags; see [custom CSM workflow](docs/mprage_custom_csm.md).

Detailed PCA rationale, retained-energy provenance, immutable tree rules,
profile semantics, and lambda history are in the
[virtual-coil and reconstruction-profile reference](docs/virtual_coil_reconstruction_redesign_plan.md).
Operational failure and recovery guidance for PCA controls, prewhitening, N4,
and ROVir is in [TROUBLESHOOTING.md](TROUBLESHOOTING.md); the public ROVir
workflow is documented separately in
[mprage_rovir_reconstruction.md](docs/mprage_rovir_reconstruction.md).

Metal CSM support extrapolation is **MPRAGE-only**; GRE reconstruction and GRE
NIfTI collection do not support it. For reviewed metal-artifact cases only,
normal and retro MPRAGE launchers accept
the default-off `--metal-csm-extrapolation` switch. Without a manual config it
uses calibration-guided automatic support selection, reusing compatible inputs
or preparing from raw + sequence; no prior diagnostic/baseline image is required.
Results are isolated in `vccN_metal_csm/`; see
[MPRAGE CSM support extrapolation](docs/mprage_metal_csm.md).
CSM preparation remains on CPU; add `-g` to use GPU for BART Wave reconstruction
in the normal, retro LR and independent R3x3 launchers.
The unchanged collection command prefers complete, hash-validated metal results
over matching same-VCC cases, preserving existing collection names and recording
the selected source. Other VCCs and ROVir remain independent.

For calibration review, an optional [uncropped CSM cache and crop diagnostic](docs/csm_calibration_cache.md)
compares hard/soft crop variants for prepared MPRAGE, ROVir, or GRE ACS.
It does not change the normal/retro defaults or run reconstruction.

New LR CSM preparation preserves the selected native map's support and scalar
RSS gain instead of turning Fourier tails into unit-RSS background. This applies
to MPRAGE, GRE, ROVir and metal LR; see the
[support-transfer and legacy-reuse rules](docs/csm_calibration_cache.md#retrospective-csm-support-and-gain-transfer).

## MPRAGE workflow

For sagittal MPRAGE, logical `(RO, LIN, PAR)` corresponds to physical
`(Z, Y, X)`. Readout and physical-Z resolution are never cropped. TWIX MDH
coordinates must describe either duplicate-free fully sampled R1 data or a
complete regular factor-three logical-LIN lattice for every PAR partition
(`R3x1`). Ambiguous, duplicated, incomplete, or out-of-range sampling is
rejected. A valid R3x1 image lattice may omit the exact logical center when it
is present in the separate integrated ACS; the measured LIN residue is always
preserved. The sequence trajectory must contain both Wave axes.

The complete dual-branch normal, retrospective, NIfTI-conversion, and optional
shared-head-mask collection workflow passed representative real
measured-MPRAGE visual validation on 2026-09-01.

Coil calibration removes readout oversampling from integrated set-4 ACS by a
centered full-readout IFFT, central nominal-FOV image crop, and centered FFT.
Direct readout k-space striding is forbidden because it aliases extended-FOV
signal into the head. The Wave image k-space and PSF remain on the oversampled
readout grid required by the forward model. Normal manifests record this
versioned calibration contract; older stride-derived normal inputs are not
eligible for exact or compatibility reuse.

Normal, retro LR, and native R3x3 commands can reuse hash-validated materialized
normal inputs after software updates when the complete recorded PSF request
matches. Keep the same custom `--psf-fit-kx-*`, `--psf-fit-y-*`, and
`--psf-fit-z-*` arguments on reruns. The existing PSF and manifest remain
unchanged; `normal/NORMAL_INPUT_REUSE_ATTESTATION.json` records the historical
and current implementation identities without relabeling the old fit.
Different bounds or incomplete custom-fit provenance still fail closed.
See [PSF reuse troubleshooting](TROUBLESHOOTING.md#reuse-an-accepted-mprage-psf-after-a-software-update).

### 1. Normal reconstruction

Choose a new output root, then run:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq
```

The default MPRAGE normal run whitens receive noise with the TWIX noise-adjust
scan, performs one BART `ecalib` with crop `0.6`, and uses the Wavelet-only
profile for R3x1. At the default Ncc=24 it reconstructs
`wavelet_selected_prewhitened_vcc24` at `lambda=4e-2`, the native-R3x1 grid
optimum of the prewhitened noise-controlled sweep; other prewhitened counts
write `wavelet_prewhitening_unvalidated` at the transferred `3.5e-2`.
`--no-noise-prewhitening` selects the legacy unwhitened contract with the
legacy branches `wavelet_selected_vcc24` (Ncc=24, reviewed `lambda=3e-2`) and
`wavelet_transferred_vcc12`. One `OUTPUT_ROOT/vccN` tree holds one whitening
state and a mismatched request is refused before any read or write, so resume
an old unwhitened tree with `--no-noise-prewhitening` on the normal,
retrospective, and R3x3 commands alike, or use a new output root. See
[MPRAGE noise-prewhitening default](docs/mprage_noise_prewhitening_default.md).
Use `--reg-full` to
add the unregularized `fista_r0` control or `--fista-only` for that control
alone. R1 requires `--fista-only`. The crop, Ncc, and R3 Wavelet lambda can be
overridden explicitly:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq \
    --virtual-coils 24 \
    --reg-full \
    --ecalib-crop 0.55 \
    --r3-lambda 1.8e-2
```

An explicit `--r3-lambda` is stored under `wavelet_candidate` rather than the
default selected or transferred branch. Run one candidate per approved output
root; the software records it but does not rank or select a winner.

Native and retrospective PSFs are evaluated directly on the requested PE grid
from the two sequence-derived Wave trajectory displacements and the integrated
calibration phase-plane coefficients `a`, `b`, and `c`. Automatic `sine-line`
coefficient processing is the default and selects its kx interval when no
bounds are supplied. The upstream nine-sample `smooth` mode remains available
as an explicit fallback:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/a_new_output_root \
    /path/to/matching_wave_mprage.seq \
    --psf-coefficient-processing smooth
```

The sine-line model is `A*sin(w*kx+phi)+C1*kx+C2`. A reviewed manual half-open
readout interval `[min, max)` can instead be supplied with both bounds:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/a_new_output_root \
    /path/to/matching_wave_mprage.seq \
    --psf-coefficient-processing sine-line \
    --psf-fit-kx-min START_INDEX \
    --psf-fit-kx-max END_INDEX
```

Use integers satisfying `0 <= min < max <=` the oversampled readout length.
Changing coefficient-processing settings requires a new output root;
incompatible prepared inputs are rejected rather than overwritten. The
request, selected interval, diagnostics, and pinned implementation identity
are recorded in the normal-input manifest.

Automatic `a/b` validation is strict. If only the weaker `c` fit fails,
validated `a/b` frequencies must agree with one another and with the sequence
trajectory before a fixed-common-frequency `c` fit is attempted under relaxed
safety gates. If that fit also fails, the accepted hybrid uses sine-line `a/b`
and upstream nine-point smooth `c`. This fallback is explicit in the manifest
and coefficient plot. Other automatic-selection or fitting failures stop
preparation. Rejected candidates are still written as labeled PNG and JSON
diagnostics under `OUTPUT_ROOT/vccN/normal`; see
[`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

Projection-space y/z selection is independent of the kx sine-line interval.
Every preparation compares the full projection with a center-containing core.
A clean full-region fit is retained; a materially inconsistent plane searches
for the widest stable inner region. A reviewed manual override is:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/a_new_output_root \
    /path/to/matching_wave_mprage.seq \
    --psf-fit-y-min Y_START --psf-fit-y-max Y_END \
    --psf-fit-z-min Z_START --psf-fit-z-max Z_END
```

The original full-FOV normalized coordinates remain unchanged after selecting
an inner region. The constant coefficient is aligned only by integer multiples
of `2*pi`, which is invariant in complex phase. Raw coefficients, aligned
processing inputs, and integer branch turns are stored separately.

If a nominally clean full-y fit later causes automatic kx selection to reject
sustained coefficient corruption, preparation retries once with the central
50% of the y calibration plane. For the standard 72-sample calibration this is
the exact half-open interval `[18, 54)`. The cached central fit is reused. The
retry must pass the unchanged gates, explicit manual y bounds disable it, and
any accepted retry is recorded in
`processing_diagnostics.automatic_spatial_fallback`.

Each new preparation writes these diagnostics under `OUTPUT_ROOT/vccN/normal`:

- `PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png`, with fixed y limits
  `[-2*pi, 2*pi]`;
- `PSF_COEFFICIENTS_FULL_RANGE.png`, with independently autoscaled
  coefficients; and
- `PSF_PLANE_COMPARISON.png`, comparing theoretical, measured, fitted, and
  residual phase for the kx-y and kx-z calibration planes.

The plots are diagnostic and do not automatically accept or reject a PSF.
Always inspect them when reconstruction has unexpected artifacts.

BART `wave` runs on CPU by default. Add `-g` to request GPU execution from a
CUDA-enabled BART build:

```bash
scripts/sample_mprage_normal_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq \
    -g
```

The validated BART v1.0 `ecalib` command itself has no `-g` option and remains
`bart ecalib -m 1 -c ...`. Shared inputs and CSMs are stored under
`vccN/normal/bart_inputs` and `vccN/normal/bart_output`; reconstructed arrays
and NIfTIs are separated into `vccN/normal/{bart_output,nifti}/<branch>`.

### 2. Retrospective R3x2 and low-resolution reconstruction

Use the same TWIX, output root, and sequence as the normal command:

```bash
scripts/sample_mprage_retro_lr_recon.sh \
    /path/to/measured_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq
```

The script reuses compatible normal inputs and native CSMs in the selected
`vccN` tree. If absent, it prepares them and runs ecalib once. The default
FISTA-only batch contains native R3x2, LR-Y R3x2, and native R3x3. The table
also lists explicit compatibility cases and transferred VCC=12 Wavelet values
available through `--wavelet-only` or `--reg-full`:

| Case | Requested physical XYZ resolution | FISTA control | Transferred Wavelet |
| --- | --- | --- | --- |
| `native_r3x2` | source resolution | `-w -f -r 0` | `-w -f -r 3.5e-2` |
| `lr_x_1p5mm_r3x2` | `1.5 x 1.0 x source-Z` mm | `-w -f -r 0` | `-w -f -r 2.5e-2` |
| `lr_y_1p5mm_r3x2` | `1.0 x 1.5 x source-Z` mm | `-w -f -r 0` | `-w -f -r 2.5e-2` |
| `lr_xy_1p25mm_r3x2` | `1.25 x 1.25 x source-Z` mm | `-w -f -r 0` | `-w -f -r 2.2e-2` |
| `native_r3x3` | source resolution | `-w -f -r 0` | `-w -f -r 4.5e-2` |

These values come from the corrected pure-image-lattice synthetic rerun and
explicit visual/metric review. The selection remains hash-bound in its source
manifest; historical ACS-union selections are not carried forward. In
prewhitened trees, the default, the same values are written under
`wavelet_prewhitening_unvalidated`: no prewhitened native-R3x2 or LR-Y-R3x2
MPRAGE sweep exists, and the prewhitened native-R3x3 optimum `4e-2` is not
applied automatically (`4.5e-2` costs +0.34% NRMSE there).

Measured-Wave LR k-space is created by direct centered LIN/PAR cropping,
preserving the measured LIN residue and selecting factor two on PAR. It does
not interpolate, forward-simulate, or infer ACS rows. LR PSFs are evaluated
directly on the target PE grid, never cropped or interpolated. The nearest PE
matrices divisible by four are used, and manifests record the achieved
resolution.

The retrospective script accepts the same `--psf-*` settings as the normal
script. It uses CPU by default; append `-g` to run every Wave branch on GPU.
Outputs are stored beneath
`OUTPUT_ROOT/vccN/retro/<case>/{bart_output,nifti}/<branch>`.

Strict source, coefficient-processing, Ncc, basis, and artifact-hash matching
is mandatory when reusing normal inputs. Historical root-level VCC=12 inputs
are not promoted into a new `vccN` tree. Within an existing count-specific
tree, retrospective preparation reuses its hash-bound PSF and trajectory;
manual fit overrides still require an exact metadata match, and source
mismatches remain fatal.

The older crop-first operation for a no-Wave dataset remains available as
`wave_retro_lr.retrospective.synthesize_wave_from_no_wave_crop`. It is an
explicit `synthetic_wave_for_reg_baseline` utility, not a measured-data mode.

### 2a. Native R3x3 retrospective undersampling

For measured native R1 or regular single-residue R3x1 Wave-MPRAGE data, the
tracked global script below applies the reviewed native R3x3 image lattice:

```bash
scripts/sample_mprage_retro_r3x3_recon.sh \
    /path/to/measured_r1_or_r3x1_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq \
    -g
```

The standard retrospective command above now includes this case by default.
The focused script remains available when only native R3x3 is wanted. It
rejects incompatible accelerated sources. For R1 it explicitly
selects residue 1 on LIN; for R3x1 it inherits the measured LIN residue so the
R3x3 lattice is an exact subset of available samples. PAR uses the
center-aligned residue `(Npar // 2) mod 3`. Consequently, the exact mask count
and hash are geometry- and source-residue-specific and are recorded in each
case manifest. For the reviewed synthetic `256 x 256` grid with residue
`(1, 2)`, the count remains 7,225 coordinates. It reuses the native calibrated
PSF and CSM without changing geometry, keeps
calibration k-space separate, and writes only
`retro/native_r3x3/{bart_inputs,bart_output,nifti}`. The two reconstruction
branches are FISTA-r0 and the explicitly reviewed Wavelet lambda `4.5e-2`
(named `wavelet_prewhitening_unvalidated` in prewhitened trees).
CPU remains the default and `-g` selects GPU BART.

Automatic `sine-line` PSF coefficient processing is already the default, so
`--psf-coefficient-processing sine-line` does not need to be repeated. When a
legacy normal preparation is accepted through the retrospective compatibility
path, the script deliberately uses the PSF already stored in that root; the
current default does not rewrite or regenerate it. Use a new output root when
a newly calibrated sine-line PSF is required.

The ecalib crop is a separate CSM provenance constraint. If the existing
normal CSM was generated with crop `0.1`, pass the same value to the focused or
combined retrospective command:

```bash
scripts/sample_mprage_retro_r3x3_recon.sh \
    /path/to/measured_r1_or_r3x1_wave_mprage.dat \
    /path/to/output_root \
    /path/to/matching_wave_mprage.seq \
    --ecalib-crop 0.1
```

The default is `0.6`. An existing CSM must have a matching
`normal/bart_output/ecalib_command.txt`; PSF metadata compatibility never
relaxes this check.

### 3. NIfTI collection

After normal reconstruction and any desired retrospective cases, build the
separate presentation collection from the same output root:

```bash
scripts/sample_mprage_nifti_collection.sh \
    /path/to/output_root \
    --require-retro
```

Omit `--require-retro` to collect every currently available normal and
retrospective reconstruction. `--require-retro` requires at least one collected
variant to satisfy its complete retrospective contract: new `vccN` and ROVir
variants use native R3x2, LR-Y R3x2, and native R3x3; a historical root-level
variant uses its four legacy R3x2 cases. Other normal-only variants remain
additive, so a VCC normal reconstruction and complete ROVir retro reconstruction
can coexist. Within the complete variant, normal and retro branch names need
not match. A canonical ROVir-only output root is also supported when standard
`normal/` and `vccN/normal/` outputs are absent. Its prepared and source-input
sampling records are cross-checked, and the selected path and SHA-256 are
recorded in collection provenance. Historical mixed standard-plus-ROVir trees
that predate ROVir-owned sampling records fall back to the root-level standard
sampling record and explicitly record that fallback. This script never runs
k-space preparation, ecalib, or Wave reconstruction. The manifest records
every variant assessment and the variant that satisfied the gate.

The default collection stores canonical phase and prefers complete N4-corrected
magnitude below the established `original_nifti` layout without adding N4 to
the filename. When no N4 derivative exists, magnitude is copied byte-for-byte
from the canonical reconstruction. Consult `manifest.json` for the exact
per-file selection and hashes. Add `--head-mask` to explicitly request the historical
whole-head mask and `head_masked_nifti` presentation derivatives. Mask
parameter overrides apply only to that explicit mode.

The source-NIfTI archival utility still requires a byte-identical collection
copy. It therefore refuses to remove a canonical magnitude when collection
selected its N4 derivative; this preserves strict N4 source validation and
rebuildability.

Discovery is directory-backed rather than case-list-backed. Standard
`nifti/<branch>` and ROVir `rovir/nifti/<branch>` results are retained as
separate collection branches, including when they have the same case,
resolution, acceleration, and reconstruction method. Normal collection builds
never delete or modify source reconstruction trees.

Rerunning the builder validates the existing tool-owned collection and its
hashes, then atomically synchronizes it with the source tree. A newly available
ROVir result is appended without removing its standard collection entry. Any
source disappearance remains a hard error rather than silently removing an
entry. The legacy `synchronization.rovir_replacements` field remains present
but is always empty under this additive policy.

MPRAGE reconstruction and presentation masking remain separate. The collection
always copies canonical NIfTIs byte-for-byte. Whole-head-masked derivatives are
created only when `--head-mask` is supplied and never modify scientific source
files under `normal/nifti` and `retro/<case>/nifti`.

When explicitly requested, each collection variant estimates its mask from its own normal magnitude;
canonical ROVir and every `vccN` subtree remain independent. Within a variant,
Wavelet is preferred over FISTA when present, followed by the first other
normal branch. The mask is applied identically to that variant's selected
branches. The mask uses a high-confidence
head core with distance-limited low-threshold growth, optional physical
opening, physical closing, the largest 26-connected 3D component, 3D hole
filling, and optional physical dilation. BET is not used. The same normal mask
is mapped to LR grids by nearest-neighbor interpolation in NIfTI physical
space; it is never re-estimated from a noisier R3x2 image. Masked outputs are
for viewing and background suppression, not regularization evaluation.

The validated defaults are low threshold `0.02`, core threshold `0.05`,
maximum core-growth distance `12 mm`, smoothing `1 mm`, opening `0 mm`, closing
`1.5 mm`, and dilation `0 mm`. Subject-specific overrides are accepted by the
collection script and recorded in its manifest. See
`scripts/build_mprage_nifti_collection.py --help` for all options.

```text
OUTPUT_ROOT/
├── normal/nifti/<branch>/                # canonical, unmasked source
├── normal/rovir/nifti/<branch>/          # collected alongside standard output
├── retro/<case>/nifti/<branch>/          # canonical, unmasked source
├── retro/<case>/rovir/nifti/<branch>/    # collected alongside standard output
└── nifti_collection/
    ├── original_nifti/
    │   └── <branch>/
    │       ├── normal/
    │       └── retro/<case>/
    ├── head_masked_nifti/                 # only with --head-mask
    │   └── <branch>/
    │       ├── normal/
    │       └── retro/<case>/
    ├── masks/                              # only with --head-mask
    └── manifest.json
```

Here `<branch>` and `<case>` are discovered from the populated source tree;
standard examples include `fista_r0`, `wavelet_selected_prewhitened_vcc24`,
`wavelet_selected_vcc24`, `wavelet_transferred_vcc12`, the reduced default cases, and explicitly
requested legacy-compatible LR cases.

For an explicitly finalized archive, source NIfTI/JSON pairs may be removed
only after their collection copies pass exact SHA-256 verification:

```bash
python scripts/archive_collection_source_niftis.py /path/to/output_root --dry-run
python scripts/archive_collection_source_niftis.py /path/to/output_root
```

The archival command preserves collection copies, GRE conversion manifests,
and quantitative complex arrays. It writes `source_nifti_archival.json` and
updates the collection manifest with the removed paths, hashes, byte counts,
and the fact that branch-level reconstruction resumability is intentionally
disabled. It must therefore be used only after reconstruction and collection
are final.

Existing MPRAGE collections with historical mask products can be migrated in
place before archival:

```bash
python scripts/prune_mprage_collection_head_masks.py /path/to/output_root
```

Use `--validate-hashes` to reread and verify every collection payload. For a
large reviewed batch, `archive_collection_source_niftis.py` also accepts
`--trust-manifest-hashes`; that mode still requires an exact owned-file set,
matching recorded source/copy hashes, and both files to be present, but should
only be used after representative collections pass full SHA-256 verification.

## GRE workflow

GRE mirrors the same normal, retrospective, and collection stages. The main
differences are multi-echo validation, a LIN-only low-resolution case, and the
absence of head masking.

The adapter imports the reviewed upstream calibration implementation from the
pinned read-only `external/wave-gre-flow-comp` submodule. Logical
`(RO, LIN, PAR)` corresponds to `(readout, phase, slice)`. Readout and slice
remain fixed at `250 x 72`, with readout FOV `220 mm`, slice FOV `180 mm`, and
fourfold Wave readout oversampling. The sequence defines the LIN matrix and
phase FOV, which must match TWIX. Supported examples include the adult
`250 x 250 x 72`, `220 x 220 x 180 mm` grid and the pediatric
`250 x 196 x 72`, `220 x 172 x 180 mm` grid. Any positive echo count is
accepted when Eco counters are consecutive from zero, ordered TE values agree,
and every echo has the same complete residue-2 R3x1 Cartesian lattice.

One integrated-refscan `a/b/c` calibration solution is shared by every echo;
later echoes are never independently refit. Each echo retains its own
sequence-derived trajectory and receives its own calibrated PSF. Native CSMs
are estimated once and shared. Automatic `sine-line` is the default; the same
manual kx-bound override and explicit `smooth` fallback described for MPRAGE
are available.

GRE coil calibration removes readout oversampling from integrated set-4 ACS
with a centered IFFT, central nominal-FOV image crop, and centered FFT before
PCA compression or BART `ecalib`. Direct readout k-space striding is forbidden
because it aliases outside-FOV signal into the head. Wave image k-space and
echo-specific PSFs retain the extended readout required by the forward model.
Normal manifests record the versioned crop and exact readout geometry.

Normal GRE preparation writes the same two shared-coefficient diagnostics as
MPRAGE under `OUTPUT_ROOT/vccN/normal`: the fixed `[-2*pi, 2*pi]`
`PSF_COEFFICIENTS_VISUAL_ASSESSMENT.png` and the independently autoscaled
`PSF_COEFFICIENTS_FULL_RANGE.png`. Retrospective preparation reuses this normal
calibration and backfills both plots when compatible prepared inputs are
reused; it does not generate redundant per-case copies.

Retrospective entry points also support a narrow legacy-PSF-metadata
compatibility path. It requires exact TWIX and sequence identities, corrected
alias-free coil-calibration provenance, and validates the measured
R3x1 mask, native geometry, calibration grid, and every echo k-space/PSF grid,
and requires finite PSFs. It never refits coefficients or regenerates PSFs,
never rewrites a legacy normal manifest, and records the decision in
`normal/NORMAL_INPUT_REUSE_ATTESTATION.json`. Manual kx bounds remain strict.

### 1. Normal reconstruction

```bash
scripts/sample_gre_normal_recon.sh \
    /path/to/measured_wave_gre.dat \
    /path/to/output_root \
    /path/to/matching_wave_gre.seq \
    -g
```

Omit `-g` for CPU BART Wave. Preparation whitens the receive noise by default
with the TWIX noise-adjust scan. At the default Ncc=24, every echo is
reconstructed independently only in `wavelet_selected_prewhitened_vcc24` at the
shared lambda `0.015`; counts other than 24 use the same value as
`wavelet_prewhitening_unvalidated`. Use `--reg-full` to add `fista_r0`
(`-w -f -r 0`) or `--fista-only` for the control alone. There is no joint-echo
or inferred LLR reconstruction.

`--no-noise-prewhitening` selects the legacy unwhitened contract with the
legacy branch names `wavelet_selected_vcc24` (Ncc=24) and
`wavelet_transferred_vcc12` (other counts), also at `0.015`. A TWIX without a
noise-adjust acquisition records `not_applied_no_noise_scan` and uses the
unwhitened-contract names. One `OUTPUT_ROOT/vccN` tree holds one whitening
state: a tree prepared under the other contract is refused before any read or
write, so resume an old unwhitened tree with `--no-noise-prewhitening` or use a
new output root. See [GRE noise-prewhitening default](docs/gre_noise_prewhitening_default.md).

An explicit `--wavelet-lambda VALUE` override is applied identically to every
echo and written under `wavelet_candidate`; it does not replace or relabel the
reviewed branch. The prewhitened Ncc=24 value `0.015` is the grid optimum
(refined `0.0151`) of pooled complex brain NRMSE against an independent
recorrupted-split reference; its evaluation-manifest and CSV SHA-256 values are
`adede4e8a85f0f02cc5145bdbb82b3dfb35d8ee872447bcfd28c69706a9336e1`
and `94633e1808828b58d29a8751f75d30931ddf6611826614574f86cae905755a9e`.
The legacy unwhitened Ncc=24 decision used magnitude, phase, inter-echo
scaling, and delta-B0 metrics plus fixed-window magnitude review; its
shared-lambda evaluation-manifest and CSV SHA-256 values are
`fecbac4b66c6ba3b6d8723e4e47cc67bb2e40ead6bf88a9cc509914c111544f6`
and `bbcd3dc2245d4a309b4550bb60b099294b7ba350525ecbef66d089c9642ab656`.

The converter restores BART output using
`amplitude = kspace_norm * sqrt(extended_RO * LIN * PAR)` and
`phase = 1j * (-1)**(LIN//2)`. Quantitative complex arrays are stored
separately from display-normalized magnitude and wrapped-phase NIfTIs. GRE uses
the orientation-sweep-validated flips `(False, True, False)` followed only by
axis permutation/flips to store canonical RAS, without interpolation.

### 2. Retrospective R3x2, LIN-low-resolution, and native-R3x3 reconstruction

Use the same three inputs and output root:

```bash
scripts/sample_gre_retro_lr_recon.sh \
    /path/to/measured_wave_gre.dat \
    /path/to/output_root \
    /path/to/matching_wave_gre.seq \
    -g
```

This creates three retrospective cases using FISTA-r0 by default. If
`--wavelet-only` or `--reg-full` is requested, every echo uses the same shared
transferred `0.015` value. In prewhitened trees these Wavelet branches are named
`wavelet_prewhitening_unvalidated`. The prewhitened synthetic optima are
`0.015` for native R3x2, `0.01` for LIN-low-resolution R3x2 (`0.015` costs
+0.66%), and `0.0175` for native R3x3 (`0.015` costs +0.25%); FISTA-r0 is
5-21% worse per echo than these optima. The cases are:

| Case | Matrix | Construction |
| --- | --- | --- |
| `native_r3x2` | `250 x sequence-Ny x 72` | native measured data with an R3x2 Cartesian mask |
| `lin_low_resolution_r3x2` | `250 x target-Ny x 72` | centered LIN crop nearest to 1.5 mm and divisible by four, followed by the R3x2 mask |
| `native_r3x3` | `250 x sequence-Ny x 72` | native measured data with a source-derived R3x3 Cartesian mask |

All retrospective k-space comes from direct measured-Wave cropping and pure
Cartesian masking, never from no-Wave forward simulation. The LIN-low CSM is
derived from the accepted native map by centered Fourier PE resampling of coil
directions at unchanged FOV, with the native support and scalar RSS gain mapped
separately and restored afterward; readout maps are not resized.
For the adult grid, `target-Ny=148` and the crop is `[51:199]`; for the
`Ny=196`, `172 mm` pediatric grid, `target-Ny=116` and the crop is `[40:156]`.

The native-R3x3 case inherits its LIN residue from the validated measured R3x1
image stream and center-aligns the PAR residue. For the reviewed adult grid the
residue is `(2, 0)`, the exact mask contains 1992 coordinates, and its logical
SHA-256 is
`e57069cd4f3cc9af4a78e70cb10f66b79ad1ceb35efac966c871df3822febefa`.
ACS/refscan calibration remains separate. Each echo preserves its acquired
samples bitwise, is exactly zero outside the R3x3 mask, links its own existing
measured PSF without recalibration, and reuses the native CSM unchanged.

To add only R3x3 to an older completed GRE root, use the focused resumable
entry point:

```bash
scripts/sample_gre_retro_r3x3_recon.sh \
    /path/to/measured_wave_gre.dat \
    /path/to/existing_output_root \
    /path/to/matching_wave_gre.seq \
    -g
```

Completed branches with matching commands, preparation manifests, PCA basis,
CSM, PSFs, k-space, finite outputs, NIfTIs, and hashes are reused. A mismatch
or incomplete recorded result fails instead of replacing accepted data.
The standard retrospective script invokes this focused implementation after
the two established R3x2 cases.

### 3. NIfTI collection

GRE needs no head mask. Collect canonical magnitude and wrapped-phase NIfTIs
from the same output root:

```bash
scripts/sample_gre_nifti_collection.sh \
    /path/to/output_root \
    --require-retro
```

Omit `--require-retro` to collect normal outputs plus any complete
retrospective geometries already present. `--require-retro` remains compatible
with legacy roots and accepts asymmetric complete branches, including the
default VCC24 normal `wavelet_selected_prewhitened_vcc24` (or
`wavelet_selected_vcc24` in unwhitened trees) plus retrospective `fista_r0`.
Each `vccN` variant records its whitening contract in
`source_contract.noise_prewhitening`; trees prepared before the field existed
report `legacy_unwhitened_source`.
Every included branch must contain a magnitude/phase NIfTI and JSON pair for every echo.
Before copying, the script validates conversion manifests, echo
times, canonical RAS geometry, shared-Wavelet provenance, and echo-specific
BART command records.

The collection is written to `OUTPUT_ROOT/nifti_collection`. NIfTIs and JSON
sidecars are copied byte-for-byte and recorded by SHA-256, along with each
branch conversion manifest and a top-level `manifest.json`. An existing
collection is refreshed only when its builder and all owned-file hashes match.
Refreshing performs an atomic source sync: newly completed R3x3 groups are
appended to the rebuilt collection, while a previously collected group that is
no longer discoverable causes a hard failure rather than silent removal.
It creates no mask, masked derivative, synthetic evaluation output, or copy of
the quantitative complex `.npy` arrays.

```text
OUTPUT_ROOT/nifti_collection/
├── vccN/
│   ├── original_nifti/<branch>/
│   │   ├── normal/
│   │   └── retro/<case>/
│   └── manifest.json
└── manifest.json
```

GRE code and unit contracts are complete, but GRE output should not be
described as real-data validated until every echo and requested branch has
been visually reviewed.

## TSE workflow

Wave-TSE mirrors the same normal, retrospective, and collection stages. The
main differences are the reconstruction engine, the SMS slice groups, a
default retrospective batch that follows the measured multiband factor and
holds no low-resolution case (a PE-only one is optional), synthetic MB2
cases from single-band scans, and the absence of BART, reconstruction
profiles, and head masking.

The reconstruction is the PyTorch/SigPy implementation of the pinned read-only
`external/wave-tse` submodule. Its command line audits the TWIX file against
the sequence, whitens and compresses the coils, estimates ESPIRiT maps from the
appended 3D FLASH ACS block, fits the Wave PSF from the appended projection
readouts, and solves every SMS slice group by lambda-0 CG-SENSE through the
Wave operator. The normal launcher calls that command line unchanged. The
retrospective adapter reuses its calibration and its group solver; it replaces
only the step that loads the measured k-space of one slice group. The method
itself is documented in `external/wave-tse/docs/reconstruction.md`.

Supported input is a transverse 2D TSE scan of the wave-tse generators whose
calibration is appended to the TSE (`..._cal_<scanner>.seq`): MB2 with blipped
CAIPI or single band (MB1), with or without Wave. The generator's
`*_PEorder.mat` sidecar must lie beside the sequence, in its `metadata/`
folder, or one level up; otherwise pass `--tse-peorder`. The repository's
`seq_tse/` folder holds the MB2 and MB1 product-control sequences with their
sidecars. A separate mixed calibration scan is not supported by this
workflow. The reference protocol is `440 x 440 x 50` at `0.5 x 0.5 x 3 mm`
with MB2 x R1 (CAIPI shift FOV/2) or MB1 x R1; any matrix of the same
sequence family is accepted.

The launchers take the multiband factor, PE acceleration, and Wave axes from
the data and the sequence, not from an option. Before anything is written to
`OUTPUT_ROOT`, `scripts/tse_input_check.py` runs the pinned audit into a
temporary folder: the sequence name recorded in the TWIX header, the sequence
signature stored in the sidecar, the ADC count, and the LIN and slice labels
must all match. A TWIX file given with a sequence or sidecar that did not
acquire it (for example an MB1 scan with the MB2 sequence) stops there with
the pinned error message, and the output root stays untouched. A passing
check prints the detected acquisition, for example
`MB1, Ry 1, Wave y, 50 slice groups of 50 slices, 440 x 440: single-band
reconstruction (lambda-0 CG-SENSE)`. When `vccN/normal` already holds a
passed audit of the same files, that audit is reused; a normal folder made
from other files is rejected with a request for another output root. The
pinned reports record the resolved location of the calibration folder, so an
output root that was moved or copied after its normal run is rejected too:
move it back, or reconstruct into a new output root.

The normal and retrospective launchers default to 24 virtual coils
(`--virtual-coils N`, as for MPRAGE and GRE; the pinned command line itself
defaults to 20) and `--espirit-crop 0.8`. The count cannot exceed the receive
channels of the scan: the input check stops before writing anything when it
does, and an 18-channel acquisition, for example, needs `--virtual-coils 18`
or fewer. The calibration always stores uncropped unit-RSS maps;
the crop zeroes them where the largest ESPIRiT eigenvalue is not above the
value, which keeps an accelerated solve from amplifying noise outside the
object. Results carry the crop in their file tag (`lambda0_crop0p8`;
`--espirit-crop 0` gives `lambda0`), and several tags may share one folder.
Everything runs on the CPU by default; [run time](#run-time-gpu-and-cpu-threads)
lists the GPU and CPU-thread options.

```text
OUTPUT_ROOT/vcc24/
├── normal/                      # output folder of the pinned command line
│   ├── calibration/             # coil basis, 3D-ACS coil maps, Wave PSF fit
│   ├── arrays/ cache/ figures/ logs/ reports/
│   └── nifti/lambda0_crop0p8_{magnitude,phase}.nii.gz
└── retro/<case>/
    ├── calibration/             # optional low-resolution case only: maps on its PE grid
    ├── arrays/ cache/ figures/ logs/ reports/
    └── nifti/lambda0_crop0p8_{magnitude,phase}.nii.gz
```

### Run time: GPU and CPU threads

The two expensive steps are the 3D-ACS ESPIRiT coil maps and the iterative
group solves. Both launchers take the same options for them:

| Option | Step | Hardware |
| --- | --- | --- |
| `-g` | lambda-0 CG-SENSE and the optional L1 solve | PyTorch on CUDA (pinned `--device cuda`) |
| `--csm-device INDEX` | ESPIRiT coil maps | SigPy on GPU `INDEX`; needs CuPy (see [`SETUP.md`](SETUP.md)) |
| `--csm-workers N` | ESPIRiT coil maps | N single-threaded CPU processes; not with `--csm-device` |
| `--threads N` | PyTorch work on the CPU, including a CPU solve | N PyTorch CPU threads; default: PyTorch's choice, one per physical core |

These options choose hardware only. The provenance checks do not compare
them, so a stopped run may resume on another device, and the normal and
retrospective runs of one output root may use different settings. On a GPU
machine, add the GPU options to both launchers, for example:

```bash
scripts/sample_tse_normal_recon.sh \
    /path/to/measured_wave_tse.dat \
    /path/to/output_root \
    /path/to/matching_wave_tse_cal.seq \
    -g --csm-device 0 --threads 12
```

Measured on one workstation (60-core CPU, one GPU) for the `440 x 440 x 50`
reference protocol with 24 virtual coils:

- With these options, the complete MB2 normal reconstruction (input check,
  calibration, and 25 slice groups) took about 4 min.
- ESPIRiT for a 440-sample readout took 100 to 200 s with `--csm-device 0`
  and 240 to 380 s with `--csm-workers 16`. Serial CPU ESPIRiT, the default,
  needs several seconds for each of the 440 readout positions. The
  retrospective launcher reuses the maps of the normal calibration, so
  `--csm-device` matters there only when no normal calibration exists yet or
  for a low-resolution case, which estimates maps on its own PE grid.
- One application of the MB2 normal operator, the work of one CG iteration,
  took 0.009 s on the GPU. On the CPU it took 1.35 s with 1 thread, 0.25 s
  with 8, 0.22 s with 12, and 0.15 s with 48 or 60 threads: more than about
  12 threads gains little, and `--threads 8` to `12` leaves cores of a shared
  server for others. With `-g`, `--threads` affects only the CPU steps around
  the GPU solve.
- CG needed 5 to 6 iterations per MB2 R1 group, 13 to 17 per retrospective
  R3 group, and 44 to 58 per R5 group, so a CPU solve of the R5 case takes
  minutes where the GPU solve takes seconds.

### 1. Normal reconstruction

```bash
scripts/sample_tse_normal_recon.sh \
    /path/to/measured_wave_tse.dat \
    /path/to/output_root \
    /path/to/matching_wave_tse_cal.seq \
    -g
```

Omit `-g` for the CPU. The same command reconstructs an MB2 or an MB1 scan:
after the input check, the scan is reconstructed at its measured resolution
and prospective acceleration, for the reference protocol MB2 x R1 or
MB1 x R1 at `0.5 x 0.5 x 3 mm`, into `OUTPUT_ROOT/vcc24/normal`. MB2 groups
are solved by CG-SENSE over both bands; an MB1 scan is solved slice by slice
after the pinned single-band slice-mapping check (CG-SENSE with Wave, an
exact least-squares coil combination for a complete no-Wave grid). The
folder is the pinned output format: magnitude and phase NIfTI in scanner
geometry, the complex volume, per-group checkpoints and reports, and an
all-slice montage.

A rerun with the same inputs and settings resumes from the saved checkpoints.
The pinned provenance check rejects other inputs or other folder-wide
settings (`--max-iterations`, `--tolerance`, `--psf-fit-range`,
`--psf-low-amplitude-c-fallback`) in an existing folder instead of mixing
results. Options after `--` are passed unchanged to the pinned command line,
for example `-- --l1-threshold-multiple 0.5` for the additional L1-wavelet
solution or `-- --fat-psf-region head` for the water/fat two-PSF solution;
each adds its own tagged result to the same folder. Options that the launcher
sets itself cannot follow `--`. A normal folder created with
`--allow-missing-final-adcs` cannot serve retrospective cases.

### 2. Retrospective reconstruction

Use the same three inputs and output root, and repeat any non-default
`--virtual-coils`, `--espirit-crop`, PSF-fit, or solver option of the normal
reconstruction:

```bash
scripts/sample_tse_retro_lr_recon.sh \
    /path/to/measured_wave_tse.dat \
    /path/to/output_root \
    /path/to/matching_wave_tse_cal.seq \
    -g
```

The measured scan must be fully sampled along PE (Ry 1, no missing ADCs). The
launcher first runs the input check, which also selects the cases for the
measured multiband factor and checks every one of them against the measured
encoding; one unsupported case stops the batch before anything is written.
It then runs the pinned audit and calibration stage into `vccN/normal`,
reusing completed products, so it works before or after the normal
reconstruction, and reconstructs one case per process. For the reference
protocols the default cases are:

| Source | Case | Matrix | Construction | CAIPI shift |
| --- | --- | --- | --- | --- |
| MB2 x R1 | `native_mb2xr3` | `440 x 440 x 50` | every third measured PE line | FOV/6 |
| MB2 x R1 | `native_mb2xr5` | `440 x 440 x 50` | every fifth measured PE line | FOV/10 |
| MB1 x R1 | `native_mb1xr2`, `native_mb1xr3`, `native_mb1xr4` | `440 x 440 x 50` | every second, third, or fourth measured PE line | none (single band) |
| MB1 x R1 | `synthetic_mb2xr2`, `synthetic_mb2xr3`, `synthetic_mb2xr4` | `440 x 440 x 50` | slices `p` and `p + 25` added on every second, third, or fourth line | FOV/4, FOV/6, FOV/8 |

`--case GRID:R` (repeatable; `native:R`, `synthetic-mb2:R`, or
`lin-low-resolution:R`) replaces the default batch. An MB2 source accepts
only R 3 and 5 (see CAIPI below); an MB1 source accepts any R of at least 2
on the native or low-resolution grid and synthetic MB2 cases;
`synthetic-mb2` needs an MB1 source with an even slice count.

A PE-low-resolution case is in neither default batch. It runs on request:
`--case lin-low-resolution:3` of an MB2 source gives `lr_pe_1mm_mb2xr3`
(`440 x 220 x 50`: the centered 220 PE lines, then every third line), and
`--lr-pe-resolution-mm VALUE` sets the requested PE voxel size (default
1 mm). The low-resolution PE matrix is the size nearest to `FOV / VALUE` that
is divisible by four, the FOV is unchanged, and the case name states the
requested value.

All retrospective k-space consists of measured lines: lines are dropped,
never interpolated or forward simulated, and the ACS data are not added to
the image data. Every lattice keeps the ky = 0 line, as the prospective
generators do. Noise whitening, coil basis, slice mapping, and the calibrated
Wave PSF coefficients are those of the normal calibration; the PSF is
evaluated directly on the PE grid of the case. Native-grid and synthetic MB2
cases use the normal coil maps. The maps of an optional low-resolution case are estimated
by the pinned 3D-ACS ESPIRiT on the low-resolution PE grid from the same ACS
data. The lambda-0 solver and its settings are those of the normal
reconstruction; an L1-wavelet solve is optional (below). A low-resolution NIfTI is registered
to the normal one: both describe the same voxel positions, with a larger PE
voxel.

A synthetic MB2 case of an MB1 scan pairs physical slice `p` with
`p + N/2`, as the prospective MB2 generators do. For each pair it multiplies
the retained measured lines of both slices by the blipped-CAIPI phase of a
prospective MB2 x R scan, a shift of FOV/(2R) between the bands (band 0
`exp(+i phi/2)`, band 1 `exp(-i phi/2)` with `phi = 2 pi q / (2R)` and `q` the
line offset from ky = 0 wrapped into `(-R, R]`, the convention of the
prospective encoding tables), and adds them. The encoding phase of each band
is that CAIPI phase times the measured slice phase, and the pair is solved
by the same two-band CG-SENSE as a measured MB2 group.

`reports/retro_case.json` of every case records the case definition, the
retained LIN indices and mask hash, the hashes of the normal calibration it
used, the export geometry, and the slice-phase pattern of its retained lines;
a synthetic MB2 case adds its slice pairs, band separation, CAIPI shift and
convention, Wave axes, and noise note under `synthetic_mb2`.
A rerun resumes from saved checkpoints; other inputs or settings are rejected.

#### Optional L1-wavelet solve

`--l1-threshold-multiple C` also solves every case with the L1-wavelet FISTA
of the pinned implementation, after its lambda-0 solve:

```bash
scripts/sample_tse_retro_lr_recon.sh \
    /path/to/measured_wave_tse.dat \
    /path/to/output_root \
    /path/to/matching_wave_tse_cal.seq \
    -g --l1-threshold-multiple 0.5
```

The pinned L1 solve runs unchanged with the data loader of the case, so its
noise model is measured on the retained lines of each case: the coil
covariance on the far readout margins, the readout noise profile from the
outer 30% of the PE lines of the central group, and the band weights
`lambda_b = C * sigma_b * mean diag(A^H A)_b` from a noise-only lambda-0
solve of each group. For a synthetic MB2 case the margins carry the noise of
both summed readouts, so the weights follow its doubled noise variance.
FISTA starts from the lambda-0 solution of the case and, with an ESPIRiT
crop, keeps the image zero where the cropped coil maps are zero; the method
and its gates are documented in `external/wave-tse/docs/reconstruction.md`.

The solve is tagged `l1c<C>` plus the crop suffix (`l1c0p5_crop0p8`) and
adds its noise profile, noise-only reports, group checkpoints, volume,
NIfTIs, and `reports/<tag>_{settings,completed}.json` to the case folder;
`--l1-wavelet-levels`, `--l1-max-iterations`, and `--l1-tolerance`
(defaults 3, 300, and 1e-4) extend the tag when they differ from the
defaults. A completed lambda-0 case is reused, so the option can be added to
an existing retrospective tree, and several values of C share one folder.
The input check rejects the whole batch before anything is written when a
case lies on the low-resolution grid, whose outer PE lines lie inside the
measured k-space rather than at its edge, or when the matrix is not
divisible by `2**levels`. On one GPU, the L1 solve of a `440 x 440 x 50`
case took 43 to 74 s after its lambda-0 solve. C = 0.5 was chosen on one
7 T MB2 x Ry 4 scan (see the wave-tse documentation) and has not been
reviewed for retrospective cases.

Three properties of a retrospective TSE case differ from a prospective scan of
the same acceleration and must be considered when the images are interpreted:

- **CAIPI.** The retained lines of an MB2 scan keep their measured slice
  phases. An MB2 x R1 scan alternates the inter-band phase by pi from line to
  line (a shift of FOV/2). A per-line step `theta` leaves the step
  `R * theta` modulo `2 pi` between retained lines: every third or fifth line
  keeps the pi step, which is the FOV/6 or FOV/10 shift of a prospective
  MB2 x R3 or R5 scan, whereas every second or fourth line would leave no
  in-plane shift at all. MB2 sources are therefore limited to R 3 and 5, and
  every MB2 case is checked to keep a regular half-aliased-FOV shift before
  it runs. The pattern of each case is stored under `inter_band_phase`.
- **Synthetic MB2.** A synthetic line adds two measured readouts, so its
  noise variance is twice that of one prospective MB2 readout. The Wave
  gradients are those of the single-band scan: the MB1 sequences use y-only
  Wave, so a synthetic MB2 case has no z-Wave, unlike a prospective
  `wYZ` MB2 scan. The two slices were also excited separately, so the
  cross-talk and slice profile of a simultaneous two-band excitation are
  absent.
- **Echo train.** The retained lines keep the echo assignment and timing of
  the measured Ry 1 echo trains; scan time, T2 filtering, and motion
  sensitivity are those of the measured scan.

### 3. NIfTI collection

TSE needs no head mask. Collect magnitude and wrapped-phase NIfTIs from the
same output root:

```bash
scripts/sample_tse_nifti_collection.sh \
    /path/to/output_root \
    --require-retro
```

Omit `--require-retro` to collect the normal outputs plus any complete
retrospective cases already present. With it, the default batch of the
measured multiband factor (MB2: native R3 and R5; MB1: native and synthetic
MB2 R2, R3, and R4) must be complete in every `vccN` tree, and every started
retrospective case (including an optional low-resolution one) must hold a
completed reconstruction. The normal reconstruction is always required.

Every completed solution of a case folder (`reports/<tag>_completed.json`) is
one branch. Before copying, the builder checks that the completion record,
the NIfTI geometry report, and both NIfTIs agree in shape, voxel size, and
affine, that the saved complex volume still has its recorded hash when it is
kept, that every retrospective case was made from the inputs and the coil
basis of the normal folder beside it, that its multiband factor fits its
kind (a synthetic MB2 case needs an MB1 scan beside it), and that every
retrospective export is registered to the normal one.

The collection is written to `OUTPUT_ROOT/nifti_collection`. NIfTIs are
copied byte-for-byte as
`sub-<case>_acq-<wave|cartesian>_part-<mag|phase>_WaveTSE<Tag>.nii.gz`,
for example
`sub-native_mb2xr3_acq-wave_part-mag_WaveTSELambda0Crop0p8.nii.gz`, or
`..._WaveTSEL1c0p5Crop0p8.nii.gz` for the branch of an L1 solve. The pinned
export writes no sidecars, so the builder writes one JSON sidecar per NIfTI
with the case, branch, geometry, acceleration, timing, and source hashes.
`multiband` is that of the image (2 for a synthetic MB2 case),
`measured_multiband` that of the scan, and `synthetic_multiband` marks the
synthetic cases, whose sidecars also carry the `synthetic_mb2` description. All
files are recorded by SHA-256 in a per-tree and a top-level `manifest.json`.
An existing collection is refreshed only when its builder and all owned-file
hashes match. Refreshing is an atomic source sync: newly completed cases and
branches are added, while a previously collected group that is no longer
discoverable causes a hard failure rather than silent removal. It creates no
mask, masked derivative, or copy of the quantitative complex `.npy` arrays.

```text
OUTPUT_ROOT/nifti_collection/
├── vccN/
│   ├── original_nifti/<branch>/
│   │   ├── normal/
│   │   └── retro/<case>/
│   └── manifest.json
└── manifest.json
```

TSE code and unit contracts are complete. The normal launcher reproduces the
pinned command line exactly. The full workflow (input check, normal,
retrospective default batch, collection) has been run, with 20 virtual coils,
on in-vivo MB2 x R1 and MB1 x R1 Wave scans of the `seq_tse/` sequences, and the input check
rejected both swapped TWIX/sequence pairs before writing anything; earlier
versions were also run on single-band no-Wave and MB2 Wave phantom Ry 1
scans. The optional retrospective L1 solve (C = 0.5, 24 virtual coils) has
been run on the MB2 R3 and R5 cases and on the MB1 native and synthetic MB2
R3 cases of those scans: FISTA converged in every group, the images stay zero
outside the coil-map support, an existing lambda-0 tree was reused, and the
collection added the L1 branch. Retrospective and synthetic MB2 output should not be described as
real-data validated until all of its slices have been visually reviewed.

## Environment

Follow [`SETUP.md`](SETUP.md) for the recommended standard-venv installation,
continued-work reactivation, optional uv usage, CPU-only or CUDA-enabled BART
compilation, and runtime validation. The sample scripts resolve `python` and
`bart` from `PATH`; complete that setup before running the commands above.
The TSE scripts need only the Python layer and the initialized
`external/wave-tse` submodule; they never call BART.

On `macha`, activate `cuda133py312-macha` and select the compatible BART build:

```bash
source ~/cluster/miniforge3/etc/profile.d/conda.sh
conda activate cuda133py312-macha
source ~/cluster/bart/bart_startup.sh
```

## Implementation map

- `wave_retro_lr/mprage.py`: measured MPRAGE preparation and orchestration;
- `wave_retro_lr/sampling.py`: MDH sampling classification and the canonical
  pure Cartesian image-lattice mask/validation contract;
- `wave_retro_lr/psf.py`: direct calibrated PSF evaluation;
- `wave_retro_lr/retrospective.py`: measured-Wave crop, CSM resampling, and the
  explicitly named synthetic no-Wave utility;
- `wave_retro_lr/gre.py`: measured multi-echo GRE geometry, sampling, shared
  calibration, legacy compatibility, native-R3x3 preparation, direct
  retrospective crop, CSM, command, and normalization contracts;
- `wave_retro_lr/bart_io.py`: bounded BART CFL I/O, logical hashing, and
  split-complex output recombination;
- `wave_retro_lr/nifti_collection.py`: canonical-phase/N4-preferred-magnitude
  collection with exact provenance, optional normal-derived whole-head mask,
  and physical-grid mask mapping;
- `wave_retro_lr/gre_nifti_collection.py`: strict byte-identical GRE magnitude
  and phase collection with no masking or quantitative-complex duplication;
- `wave_retro_lr/tse.py`: measured Wave-TSE input check and retrospective
  cases around the pinned wave-tse group solver: per-source case planning,
  CAIPI checks, retained-line and synthetic MB2 loading, low-resolution
  calibration grid, registered export, and case provenance;
- `wave_retro_lr/tse_nifti_collection.py`: byte-identical Wave-TSE magnitude
  and phase collection with generated sidecars and no masking;
- `wave_retro_lr/collection_archive.py`: explicit mask-product pruning and
  hash-bound source-NIfTI archival after collection finalization;
- `wave_retro_lr/core.py`: geometry, grids, FFT, masks, and compatibility
  primitives.

`wave_retro_lr/pipeline.py` and `scripts/run_retro_lr.py` temporarily preserve
the old config-driven no-Wave interface used by the synthetic tool. They are
not measured-data MPRAGE entry points and remain only until the synthetic
cleanup migrates its consumers.

The small `pyproject.toml` is retained as a dependency and Python-version
contract for this tool; it does not make the directory an independent nested
repository.

## Tests

From the parent repository:

```bash
python -m unittest discover \
    -s tools/wave_retro_lr_recon/tests \
    -p 'test_*.py'
```
