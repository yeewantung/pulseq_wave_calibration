# Synthetic Wave regularization baseline

This directory contains the R3 presentation-optimization, R1 parameter-
refinement, and cross-dataset transfer workflow for synthetic Wave-MPRAGE
reconstruction.

All explicit final regularization choices, including project-specific and
historical selections that must not be conflated, are indexed in
[`regularization_selection_registry.md`](docs/regularization_selection_registry.md).

## One-command Ncc=24 Wavelet reassessment

Two one-command launchers run native-R3x1 preparation, GPU reconstruction,
resumable positive-lambda Wavelet candidates, and a FISTA-r0 control without
LLR:

```bash
scripts/run_mprage_vcc24_wavelet_sweep.local.sh
scripts/run_gre_vcc24_wavelet_sweep.local.sh
```

Copy the matching `.example.sh` launchers and keep inputs/output roots in the
ignored local files. MPRAGE spans `0.01` through `0.05`; GRE spans `0.005`
through `0.03` with one lambda shared across both echoes. GRE exports
magnitude/phase and evaluates inter-echo scaling and delta-B0. Neither launcher
records or selects a winner.

The MPRAGE launcher additionally requires a previously approved same-subject
metrics-only brain-mask manifest. It recomputes the direct-FFT RSS reference
from the current VCC24 fully sampled source; it does not reuse VCC12 reference
intensities. Curves, the metric CSV, common-window figures, and exact provenance
are written below `evaluation/native_r3x1_wavelet_sweep/`. After reconstruction
has already completed, pass `--evaluate-only` to the tracked launcher to create
only this evaluation package. Per-metric leaders are descriptive and never
constitute an automatic lambda selection.

User review selected MPRAGE VCC24 `lambda=3e-2`. It led brain NRMSE and was
effectively tied across the `2.5e-2` to `3.5e-2` quantitative/visual plateau.
This manual decision is consumed only by the measured MPRAGE VCC24 native-R3x1
normal launcher; it is not extrapolated to retrospective cases or GRE.
Since 2026-12-14 this unwhitened value applies only to measured trees
prepared with `--no-noise-prewhitening`; prewhitened measured MPRAGE uses
`4e-2` (see the noise-controlled MPRAGE sweep below).

User review independently retained the shared GRE VCC24 native-R3x1
`lambda=1.5e-2` across both echoes. It is the balanced central-plateau choice
for magnitude, phase, inter-echo scaling, and delta-B0 behavior. The measured
GRE VCC24 normal launcher consumes this decision as
`wavelet_selected_vcc24`; it is not extrapolated to retrospective geometries.
Since 2026-12-14 this unwhitened value applies only to measured trees
prepared with `--no-noise-prewhitening`.

## Prewhitened noise-controlled GRE reassessment

`scripts/run_gre_noise_controlled_wavelet_sweep.sh` reruns the GRE Wavelet
sweep on the prewhitened R1 source. A recorrupted split gives the
reconstruction input and the reference independent noise, and native R3x1 and
R3x3 come from one source. The run pauses once for approval of the SynthStrip
brain mask. The design, noise model, and outputs are described in
[`synthetic_gre_noise_controlled_sweep.md`](docs/synthetic_gre_noise_controlled_sweep.md).

`scripts/compare_noise_controlled_runs.py` compares finished runs made at
different alpha. It reads only their evaluation tables and writes, under each
`--output-root`, `figures/alpha_comparison/` (a headline figure with the
unbiased complex metric and an all-panels figure) and
`evaluation/alpha_comparison/` (grid and log-parabola refined minima plus a
manifest with input hashes). Existing output is never overwritten, and no
parameter is selected.

At alpha 0.6, which matches the clinical normalized noise, the pooled complex
brain NRMSE with reference noise removed has its grid optimum at Wavelet
`1.5e-2` for native R3x1 (refined `0.0151`) and `1.75e-2` for native R3x3
(refined `0.0173`). The alpha-1.2 check scales both by 1.32-1.38, as predicted
by lambda proportional to noise. Measured GRE now prewhitens by default and
uses `1.5e-2` as `wavelet_selected_prewhitened_vcc24`; the retrospective
Wavelet value stays `1.5e-2` (+0.25% at R3x3). The prewhitened R3x2 cases
give `1.5e-2` for native R3x2 (refined `0.0151`, the R3x1 optimum) and `1e-2`
for LIN-low-resolution R3x2 (refined `0.0110`; `1.5e-2` costs +0.66%). The
rows and hashes are in the [registry](docs/regularization_selection_registry.md).

A configuration with a `case_extension` block (see the noise-controlled sweep
doc) adds `native_r3x2` and `lin_low_resolution_r3x2` to a finished run. It
reuses the run's noise split, operator, maps, references, and approved mask
read-only after hash verification, and writes only new `*_r3x2_cases` paths.
`compare_noise_controlled_runs.py --evaluation-stem coarse --evaluation-stem
coarse_r3x2_cases --name alpha_comparison_all_cases` compares all four cases
in one figure.

`scripts/mprage_noise_controlled_sweep.py` runs the same recorrupted-split
design on the prewhitened VCC24 MPRAGE source (native R3x1 and R3x3, one
volume per case); see
[`synthetic_mprage_noise_controlled_sweep.md`](docs/synthetic_mprage_noise_controlled_sweep.md).
At alpha 0.6 the brain complex NRMSE with reference noise removed has its grid
optimum at `4e-2` for both native R3x1 (refined `0.0390`) and native R3x3
(refined `0.0401`); the unwhitened `3e-2` costs +0.89% and +1.76%. The
alpha-1.2 check scales both by 1.45. Measured MPRAGE now prewhitens by default
and uses `4e-2` as `wavelet_selected_prewhitened_vcc24`. The comparison script
reads these single-volume runs directly: without `*_shared_lambda` tables it
takes the per-volume table, which must then hold one volume per case.

**GRE NIfTI orientation.** Format-version-4 GRE sweep configurations accept
`"nifti_array_axis_convention": "product_adjgre"`, which the example config
sets. It exports canonical-RAS NIfTIs whose orientation is checked against the
same-echo scanner DICOM (all eight axis reversals, world-space NCC) before any
reference is written. Configurations without the field keep the legacy
measured-Wave convention, which is a point inversion for the product AdjGre
source, so existing run roots reproduce their outputs exactly. A run root never
mixes conventions; switching needs a new run root. To correct a legacy GRE
NIfTI after the fact, reverse all three array axes and keep the affine. See
[GRE NIfTI orientation](docs/synthetic_gre_noise_controlled_sweep.md#gre-nifti-orientation).

## Two-echo synthetic-Wave GRE regularization sweep

`gre_synthetic_wave_sweep.py` is the stage-oriented experiment entry point for
a fully sampled two-echo GRE source. It does not reconstruct measured-Wave
samples. The measured-Wave TWIX is restricted to geometry, metadata,
orientation, and qualitative validation; the Wave operator is evaluated from
the theoretical trajectory in the configured Pulseq file.

The manifest-bound native-grid R3x3 extension, exact mask identity, reuse-only
preparation, lambda grids, and tmux stage order are documented in
[`synthetic_gre_regularization_pipeline.md`](docs/synthetic_gre_regularization_pipeline.md).

The immutable logical geometry is:

- source R1 GRE: `256 x 256 x 72` in `(RO, LIN, PAR)` order;
- synthetic-Wave native grid: `250 x 250 x 72`, created by the centered
  k-space crop `[3:253, 3:253, 0:72]`;
- native FOV: `220 x 220 x 180 mm` and voxel size
  `0.88 x 0.88 x 2.5 mm`;
- LIN-low-resolution grid: `250 x 148 x 72`, created by the additional native
  LIN crop `[51:199]`, with achieved LIN spacing `220 / 148 mm`;
- theoretical Wave PSF readout: 1000 samples;
- echoes: 10 ms and 20 ms, retained as separate preparation,
  reconstruction, and evaluation groups.

GRE orientation is handled by a GRE-specific policy: logical arrays remain in
`(readout, phase, slice)` order, the DICOM-validated affine direction flags are
`(false, true, false)`, and user-facing NIfTIs/figures are losslessly permuted
and reversed into canonical RAS storage. Approved RAS BET masks are transformed
back to logical GRE order for reconstruction metrics. This policy does not
modify the separately validated MPRAGE axis roles or flip conventions.

Only pure Cartesian image-lattice masks are accepted. Calibration data remain
separate from reconstruction k-space. Native R3x1, native R3x2, and LIN-LR
R3x2 use LIN/PAR residue `(2, 0)`. Exact mask counts and hashes are validated
before synthetic k-space is exported.

The coarse sweep contains one explicit GPU FISTA lambda-zero control, five
Wavelet lambdas, and five LLR lambdas at each explicit block size 4, 8, and 16
for every case and echo. This gives 21 jobs per group and 126 coarse jobs. No
metric produces an automatic winner. Fine settings and final Wavelet/LLR
selections are accepted only from explicit user review files.

The independent `export-nifti` operation restores BART's input L2
normalization, the unnormalized extended-grid FFT scale, and its deterministic
`fftmod` global phase. It then applies the established MPRAGE display
convention, mapping the positive-voxel magnitude p99 to one, and records the
reversible scale in every candidate manifest. Quantitative metrics consume the
restored complex CFL instead of the display-normalized image. Canonical-RAS
float32 magnitude and wrapped-phase NIfTIs are written beside each CFL output.
Candidate-level manifests make the export resumable without modifying
reconstruction manifests. The local runner exposes this as `coarse-nifti` and
`fine-nifti`; it requires only the completed corresponding sweep and can run
independently of metric evaluation.

GRE fine-sweep review files use `format_version: 2` and contain explicit,
strictly increasing positive lambda lists. They do not infer trisection points
or require adjacent coarse endpoints. An empty group means no fine jobs for
that case/echo. The current local review runs Wavelet only at 0.005, 0.0075,
0.01, 0.015, 0.02, 0.03, 0.04, and 0.05 for all six case/echo groups.

After ordinary fine evaluation, `evaluate-shared-lambda` treats each geometry
as one two-echo case and evaluates only echo-matched Wavelet candidates with an
identical lambda. Magnitude and gradient NRMSE pool squared errors and reference
energies across both echoes before division; NCC, circular phase error, and
acquired-data residual are pooled using their corresponding sufficient
statistics. Echo SSIM is reported as an equal mean, and the existing
same-lambda cross-echo delta-B0 and magnitude-ratio metrics are retained.
`plot-shared-lambda` writes one non-ranking curve panel per geometry. The local
runner exposes these operations as `shared-lambda-evaluate` and
`shared-lambda-plot`; neither operation changes the recorded final selection.

Ordinary GRE BET candidates were rejected because increasing the threshold cut
into the right brain while retaining left scalp. FSL's `-B` path was also
rejected: its recursive robust-center pass crashed and FAST estimated an
essentially unity bias field. The current GRE brain-mask stage therefore maps a
previously approved same-subject MPRAGE mask into the GRE scanner geometry with
nearest-neighbor interpolation. It validates the source approval and SHA-256,
requires canonical RAS geometry, and rejects a physical-volume change above
5%. The original GRE reference and metric inputs remain unchanged. A new
canonical-RAS 3x3 QC figure must still be reviewed on the GRE reference.
The stage provides the unchanged resampled mask and a
`prior_approved_mprage_f0p59_d1_anterior-d1` variant expanded only one GRE
voxel (0.88 mm) toward anterior. Approval requires one explicit candidate ID;
no mask is selected automatically.

Copy the tracked configuration examples to ignored `.local.json` files and
set all private input/output paths there. Run the generated local launcher one
operation at a time in an existing tmux session. It prompts before each
operation and never creates a tmux session.

```bash
python tools/synthetic_wave_for_reg_baseline/scripts/gre_synthetic_wave_sweep.py \
  --config tools/synthetic_wave_for_reg_baseline/configs/gre_synthetic_wave_sweep.local.json \
  validate-config
```

Production-writing operations additionally require the exact approved run
root through `--confirm-run-root`. The normal order is metadata, source,
operator, full-sampling operator validation, CSM, references, BET candidate,
explicit mask approval, case preparation, coarse
validation/run/NIfTI export/evaluation/plotting, reviewed fine sweep, and explicit final
selection. BART reconstruction is always invoked with `-g`; BART's internal
input-norm scaling is recorded and restored before quantitative evaluation.

Completed preparation operations are reused only after their configuration and
embedded artifact hashes still match. An interrupted preparation operation is
restarted at that named operation; it never causes a later operation to accept
partial output. Reconstruction resume is finer grained: each candidate is
reused independently only when its exact command, BART executable/hash,
prepared-input manifest, configuration, and output payload hash match.

Start with:

- [`docs/synthetic_mprage_regularization_pipeline.md`](docs/synthetic_mprage_regularization_pipeline.md)
  for the complete synthetic-MPRAGE coarse-to-fine selection and measured-
  reconstruction transfer pipeline;
- [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) for the active scientific plan;
- [`HANDOVER.md`](HANDOVER.md) for exact cross-session state;
- [`docs/r1_dataset_processing_todo.md`](docs/r1_dataset_processing_todo.md)
  for the measured 2026-08-21 R1 execution checklist; and
- [`docs/archive/R3x1_no_wave_to_wave_BART_regularization_HISTORICAL.md`](docs/archive/R3x1_no_wave_to_wave_BART_regularization_HISTORICAL.md)
  only when historical R3x1 development detail is needed.

## Layout

```text
configs/       Portable dataset-contract examples
scripts/       Reconstruction programs and reusable algorithm/I/O modules
requirements/  Incremental Python dependency sets grouped by task
docs/          Maintenance indexes, including the old-to-new filename map
tests/         Unit and reference-oracle tests
```

Machine-local dataset notes and generated reconstruction artifacts are ignored
by git. Large artifacts should live in dataset output trees rather than at this
directory's root; paths and scan filenames remain configuration/CLI inputs.
Tracked launchers contain no machine-specific absolute paths. For transfer
runs, copy the tracked `.example.sh` launcher to the ignored `.local.sh` name
and put private paths only in that local copy.

## Corrected pure-mask rerun

The corrected rerun is isolated from the frozen R1/R3 output trees. Copy
`configs/pure_mask_regularization_rerun.example.json` to the ignored
`configs/pure_mask_regularization_rerun.local.json` name and replace every
placeholder path, hash, and explicit provenance assertion. The route has
separate review-gated entry points:

```bash
python tools/synthetic_wave_for_reg_baseline/scripts/prepare_pure_mask_rerun.py --help
python tools/synthetic_wave_for_reg_baseline/scripts/run_pure_mask_sweeps.py --help
python tools/synthetic_wave_for_reg_baseline/scripts/evaluate_pure_mask_sweeps.py --help
python tools/synthetic_wave_for_reg_baseline/scripts/render_pure_mask_shortlist.py --help
python tools/synthetic_wave_for_reg_baseline/scripts/record_pure_mask_selections.py --help
```

For server execution, put the confirmed paths in the ignored
`scripts/run_pure_mask_rerun.local.sh`. From one user-created tmux session,
invoke exactly one review-gated operation at a time:

```bash
RUNNER=tools/synthetic_wave_for_reg_baseline/scripts/run_pure_mask_rerun.local.sh
$RUNNER validate-sources
$RUNNER materialize-sources
$RUNNER validate-inputs
```

The runner does not create or manage tmux sessions and never chains
preparation, reconstruction, evaluation, or review actions.

The accepted full no-Wave and full synthetic-Wave NPY files were intentionally
deleted as rebuildable intermediates during the frozen-output cleanup. The
`validate-sources` action validates the retained raw-data, coil-basis,
theoretical-PSF, source-report, and cleanup-inventory bindings without writing.
After review, `materialize-sources` reproduces both arrays inside the new run
tree and requires their file hashes to exactly match the archived accepted
hashes before preparation can continue.

Run `--validate-only` first. It checks the accepted full no-Wave/full-Wave
sources, approved BET mask, case-matched CSMs and theoretical PSFs, exact FOV
and dimensions, finite values, CSM RSS normalization, PSF unit magnitude,
artifact hashes, and named provenance assertions without writing outputs.
Preparation and every later stage additionally require
`--confirm-output-root` to exactly equal the reviewed local-config root.

The five cases are native R3x1, native R3x2, LR-X R3x2, LR-Y R3x2, and LR-XY
R3x2. Every mask is `pure_cartesian_image_lattice`; calibration is absent from
the Wave reconstruction input. The 2026-08-21 synthetic route reuses the
accepted theoretical sequence PSF because its Wave data are synthesized from
no-Wave data. Refscan calibration applies to measured-Wave acquisitions and is
never unioned with image k-space in either route.
Preparation creates resolution-matched
direct-FFT references, reuses the accepted case CSM/PSF pairs without ecalib
or PSF calibration, and verifies bitwise acquired-sample equality plus exact
zeros outside the mask. The coarse runner creates one FISTA lambda-zero
control per case, the approved Wavelet grid, and corrected split-complex LLR
grids for blocks 4, 8, and 16. Fine settings must be explicitly listed after
coarse evaluation. Evaluation reads only sweep manifests, reports separate
metric leaders, and never selects a composite or winner automatically.
Orthogonal review figures apply the same per-candidate, BET-restricted LSQ
intensity alignment used by the metrics and then use one direct-FFT-derived
display window. Each Wavelet and LLR-block family also receives separate
metric-versus-lambda curves. LR curves show native-grid and matched-1-mm
results as distinct series; native cases show only the native grid. FISTA
lambda zero is a horizontal control rather than a point on the logarithmic
lambda axis.

If an evaluation from the earlier display derivation already exists, refresh
only its manifest-owned CSV, masks, and figures with the explicit dispatcher
action:

```bash
$RUNNER refresh-coarse-evaluation
```

The refresh first verifies the existing sweep binding, recorded hashes, and
absence of unowned files. It does not run BART or alter any reconstruction.
After final manual selection, `build_pure_mask_presentation.py` can export a
manifested package containing the five FISTA controls and five approved
Wavelet magnitudes as canonical-RAS NIfTIs, three center-slice TIFFs per
reconstruction, and the corresponding native/matched metric rows. The NIfTIs
retain raw reconstruction intensity; TIFF comparisons reuse evaluation LSQ
scales and one resolution-matched direct-FFT window per case.
After reviewing those metrics, edit only the local `fine_sweep` and
`manual_shortlist` sections. Those decision-only fields are deliberately
excluded from the immutable preparation-contract hash. The shortlist renderer
accepts only manifest-listed candidates, and the final recorder requires an
explicit visual-review acknowledgement plus one manual selection per case.

The corrected rerun is complete. Explicit manual visual/metric review selected
Wavelet `3.5e-2` for native R3x1 and native R3x2, `2.5e-2` for LR-X and LR-Y
R3x2, and `2.2e-2` for LR-XY R3x2. Its selection manifest SHA-256 is
`07cd8fe9f859ee125e76a338a30fcfc5e79c4c2f46ca9c43d5f454ec32ea90f6`.
The measured-data MPRAGE tool uses these as the positive-Wavelet ablation arm
while retaining one FISTA-r0 control per case; it does not transfer them to
R1 normal reconstruction or GRE.

### Native R3x3 follow-up

The format-version 2 pure-mask configuration supports a manifest-defined case
set while retaining read compatibility with the completed five-case
format-version 1 run. The native R3x3 follow-up declares only `native_r3x3`:
the logical and physical matrix remain `256 x 256 x 256`, acceleration is
LIN/PAR `(3, 3)`, and the native residue is `(1, 2)`. The resulting pure
Cartesian mask has 7,225 acquired LIN/PAR coordinates, effective acceleration
9.0707266, and logical SHA-256
`36412ff8771b49c3f60b7b2d6ff766101a99334d73811c75d4b45571b2b536f3`.
Calibration is not part of this mask or its Wave k-space.

Copy `configs/native_r3x3_pure_mask_sweep.example.json` to the ignored
`configs/native_r3x3_pure_mask_sweep.local.json` name. Populate its private
paths and exact hashes only after the production output root has been reviewed.
The configuration reuses the accepted native no-Wave source, full synthetic
Wave source, direct-FFT reference, CSM, theoretical PSF, BET mask, and
orientation through strict manifest assertions. Preparation creates only the
new mask and masked Wave BART input; it does not rerun source synthesis,
ecalib, PSF calibration, direct FFT, or BET.

For a single-action tmux interface, copy
`scripts/run_native_r3x3_pure_mask_sweep.example.sh` to the ignored `.local.sh`
name and set its four required environment paths in that private copy. The
launcher calls the shared dispatcher once and never starts tmux or advances to
another action automatically. The coarse run contains 23 jobs: one FISTA
lambda-zero control, seven Wavelet lambdas, and five lambdas for each corrected
LLR block size 4, 8, and 16. Fine settings and manual selections remain absent
until the preceding figures and metric curves have been reviewed.

When a reviewed coarse Wavelet optimum remains at the `5e-2` upper boundary,
the fine-sweep allowlist supports close sampling around that boundary plus
higher exploratory values. These values are opt-in settings in the ignored
local configuration; they do not expand any run automatically or imply a
selected winner.

Explicit metric and fixed-window visual review selected native R3x3 Wavelet
lambda `4.5e-2`. The hash-bound selection manifest SHA-256 is
`07fec1879821dcef6cd177766224f23930a0c556c96a28055a339c6530b6002d`.
The selected value is available to the independent measured-R3x1-to-R3x3
retrospective undersampling entry point in `wave_retro_lr_recon`; it does not
change the earlier R3x1, R3x2, or LR selections.

## Current experiment

The current execution target is the fully sampled 2026-08-21 MID00198 R1
dataset and its retrospective synthetic R3x2 Wave reconstruction. It uses
image-derived 64-to-12 coil compression and direct source assembly, with no
GRAPPA or SENSE interpolation. DICOM ranking is disabled because Prescan
Normalize was enabled. The `ecalib -I` pilot remains a negative result.

Wave NIfTI export now stores magnitude and phase directly in canonical RAS
using the product-DICOM-validated affine-axis convention. Downstream manual
signed-axis correction is no longer required for newly exported results.

Retrospective low-resolution code support is integrated under
`tools/wave_retro_lr_recon/`. It changes phase encoding only, rounds each PE
matrix to the nearest multiple of four, reconstructs with GPU `bart wave -g`,
and exports through the same canonical-RAS path. For the historical product
study, copy
`requirements/retrospective_low_resolution_product.example.json` to the
ignored `.local.json` name, fill in private paths, and run the tmux-friendly
`scripts/run_retrospective_low_resolution.sh` launcher. No large retrospective
outputs are created by validation alone.

For the final R1 study, use
`requirements/retrospective_low_resolution_r1.example.json` and
`scripts/run_r1_retrospective_low_resolution.example.sh` to create their
ignored local copies. The R1 runner validates the frozen Wavelet
`lambda=1.5e-2` selection before delegating to the same reconstruction tool.
After a non-writing `--validate-only` preflight, run in tmux with:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_r1_retrospective_low_resolution.local.sh \
    --resume
```

For the follow-up retrospective-resolution Wavelet sweep, copy
`requirements/retrospective_low_resolution_wavelet_sweep.example.json` and
`scripts/run_r1_retrospective_wavelet_sweep.example.sh` to their ignored
`.local.*` names. That reconstruction launcher calls the existing
retrospective pipeline for each new lambda and reuses declared completed
lambda-zero and `1.5e-2` controls.

Evaluate the completed sweep separately with the original retrospective
matched-grid calculation:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_r1_retrospective_wavelet_sweep_matched_grid_evaluation.local.sh
```

This evaluation-only launcher linearly resamples every candidate to the
original 1 mm RAS grid and reuses the exact hash-bound full-resolution
FISTA-lambda-zero/direct-FFT references and fixed BET brain/edge masks from the
accepted retrospective analysis. It does not call reconstruction or create a
native-grid reference. The evaluator reports separate per-metric leaders for
each resolution and does not collapse them into one automatic selection.

The retrospective corrected-LLR follow-up has separate reconstruction and
evaluation launchers. The default configurable grid tests block 4 at
`2e-3, 5e-3, 6e-3, 1e-2` and blocks 8/16 at
`2e-3, 5e-3, 1e-2, 2e-2`, for 36 reconstructions across three geometries.
Every reconstruction calls the same retrospective pipeline with BART
`wave -l -v -b <block> -f -r <lambda> -g` and saves magnitude and phase.

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_r1_retrospective_llr_sweep.local.sh
```

After that sweep completes, run the independent matched-grid evaluator:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_r1_retrospective_llr_sweep_matched_grid_evaluation.local.sh
```

The evaluator never calls reconstruction. It uses the same original 1 mm
references and fixed BET brain/edge masks as the Wavelet evaluation, includes
the completed retrospective FISTA-lambda-zero cases as controls, and produces
one metric CSV plus separate block-4, block-8, and block-16 plots.

MID00198 has passed manifest-backed qualification, source preparation,
synthetic-Wave reconstruction, refinement, and fixed-reference evaluation.
Wavelet `lambda=1.5e-2` is frozen and its qualitative R3 transfer is approved.
The older 2021 R1 scans remain partial-readout fallbacks only.

New acquisitions use one portable dataset manifest for input/output paths,
logical geometry, acquired and synthetic-Wave sampling, reconstruction
settings, and evaluation-reference policy. See
[`docs/dataset_manifest.md`](docs/dataset_manifest.md) and copy
`configs/incoming_r1_dataset.example.json`. The contract enforces GPU BART and
metrics-only mask use. Its inspector integration records a hashed, fully
resolved contract snapshot and checks declared acquisition expectations against
TWIX/DICOM metadata, including raw/post-OS readout sizes and MDH center column.
Coil compression, direct fully sampled R1 source assembly, the existing R3x1
GRAPPA source path, full Wave synthesis, and target BART input export now
consume that passed contract. Coil compression can
explicitly use either the image or refscan stream, so R1 does not depend on a
PAT refscan being present. The source sampling gates are mutually exclusive,
preventing either interpolation of R1 or direct copying of accelerated R3 data.
The target mask is applied only after full Wave encoding and written to a
separate output tree with sample-by-sample validation. The remaining
consumer-by-consumer work is tracked in
[`docs/dataset_portability_audit.md`](docs/dataset_portability_audit.md).

For the current dataset, use the two-mode tmux wrapper. Preparation stops at
the full-Wave visual gate; reconstruction requires explicit approval:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_synthetic_wave_dataset.sh prepare

tools/synthetic_wave_for_reg_baseline/scripts/run_synthetic_wave_dataset.sh \
    reconstruct \
    "$R1_SYNTHETIC_WAVE_ROOT/dataset_manifest.json" \
    --confirm-full-wave-reviewed
```

To create a second synthetic-Wave R3x1 target from that accepted full-Wave
encoding, use the four matching `.example.sh`/ignored `.local.sh` launchers.
The operations are deliberately separated so the lambda-zero image and maps
are visually assessed before spending GPU time on the sweep:

```bash
scripts/prepare_synthetic_wave_r3x1_target.local.sh
scripts/run_synthetic_wave_r3x1_lambda0.local.sh
# Review the central-slice image and ESPIRiT-map montages here.
scripts/run_synthetic_wave_r3x1_regularization_sweep.local.sh
scripts/evaluate_synthetic_wave_r3x1_regularization.local.sh
```

Preparation branches only the post-Wave mask (`R3x1`, residue `[1,0]`, the
same full-PE2 24-line ACS); it does not rerun full-Wave synthesis. Lambda zero
uses the existing BART CG acceptance runner. The sweep uses the existing GPU
BART Wavelet/corrected-LLR case runner and first gates split-complex LLR lambda
zero. Evaluation is a separate exact-grid calculation against the approved
direct-FFT RSS and fixed metrics-only BET mask, with no registration,
interpolation, or automatic parameter choice.

The completed R3x1 coarse evaluation places the Wavelet NRMSE/SSIM optimum at
`2e-2`, with the next upper sample only at `5e-2`. Refine that interval without
rerunning the existing controls using:

```bash
scripts/run_synthetic_wave_r3x1_wavelet_refinement.local.sh
scripts/evaluate_synthetic_wave_r3x1_wavelet_refinement.local.sh
```

The first launcher adds only `1.6e-2, 1.8e-2, 2.2e-2, 2.5e-2, 3e-2, 4e-2`.
The second combines those cases with the original sweep and remains pinned to
the same approved direct-FFT/BET package.

The refinement is complete. The explicit user choice is Wavelet
`lambda=2.2e-2`, which has the lowest refined brain NRMSE while remaining
effectively tied for the best 3D SSIM. `record_regularization_selection.py`
binds that decision to the metric table, selected reconstruction, and
solver-matched FISTA lambda-zero control; it records the decision as explicit,
not automatic.

After approving the crop-`0.6` ESPIRiT maps and lambda zero, the resumable
GPU-FISTA Wavelet sweep is:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_wavelet_sweep.sh \
    --confirm-crop-0p6-reviewed
```

It runs solver-matched lambda zero and the five frozen positive lambdas, then
writes a DICOM-free, common-window review under the sweep's `review` directory.

For the compact block-8 LLR presentation sweep, use:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_llr_sweep.sh \
    --confirm-crop-0p6-reviewed
```

It first gates split-complex LLR lambda zero against native-complex FISTA
lambda zero, then runs `2e-5`, `1e-4`, and `5e-4`. All reconstructions use
GPU BART and the same approved crop-`0.6` maps. The output includes a
DICOM-free common-window review and a manifest for each case.

`scripts/prepare_r1_reference_comparison.py` audits and converts an exact
matched unfiltered enhanced-DICOM pair, exports direct FFT RSS from fully
sampled no-Wave multicoil k-space, and creates a qualitative side-by-side
review. The review deliberately uses independent positive-voxel p99 display
scaling and performs no registration, BET masking, intensity matching, or
ranking. An unfiltered ACC, Normalize-on series can be added explicitly with
`--acc-normalize-on-dicom`. Pass `--resume` to hash-validate and update or
reuse an already complete output.

After R1 refinement, apply the selected parameter back to R3 without retuning
as a cross-dataset transfer check. Because R3 is used for the preliminary
optimization, it is not an untouched independent validation dataset.

The transfer is qualitative only. Prepare the private launcher with:

```bash
cp tools/synthetic_wave_for_reg_baseline/scripts/run_r3_wavelet_transfer.example.sh \
   tools/synthetic_wave_for_reg_baseline/scripts/run_r3_wavelet_transfer.local.sh
```

Edit only the ignored `.local.sh` copy, then run it in tmux. The tracked generic
runner validates the frozen selection, recalibrates dataset-specific crop-`0.6`
maps, reconstructs solver-matched FISTA lambda zero and Wavelet `1.5e-2` with
GPU `-g`, and creates a common-window qualitative review. It performs no R3
metrics, ranking, or lambda selection.

## Which programs matter

The current production path is:

1. `inspect_product_dataset.py` audits a new product TWIX/DICOM dataset,
   preferably through one `--dataset-manifest` contract.
2. `estimate_coil_compression.py` estimates the Ncc=12 compression basis and
   can derive its dataset state from the passed manifest.
3. The source-sampling branch is explicit:
   `assemble_fully_sampled_no_wave_kspace.py` directly assembles and compresses
   a complete R1 source with no interpolation, while
   `reconstruct_no_wave_grappa_3d.py` uses the accepted joint-coil 5×5×5
   GRAPPA kernel only for a compatible measured R3x1 source. Both derive matrix
   allocation from the manifest and produce the same downstream array layout.
4. `synthesize_wave_kspace.py` applies the theoretical sequence PSF.
5. `validate_full_sampling_wave_operator.py` gates the real source with a
   `PSF=1` no-Wave identity and an all-coil full-sampling Wave inverse check.
6. `export_bart_wave_inputs.py` and `export_bart_wave_target_branch.py` are
   historical ACS-union exporters retained for frozen provenance. They must
   not prepare the corrected pure-mask rerun.
7. `export_bart_calibration_acs.py` exports measured no-wave ACS for one
   reusable BART ESPIRiT calibration. Its manifest route explicitly selects
   direct fully sampled image data or a measured refscan.
8. `run_bart_wave_lambda0.py` runs the unregularized acceptance reconstruction.
9. `run_bart_regularization.py` calls the pinned upstream wrapper for one
   hashed, resumable wavelet or LLR case.
10. `prepare_regularization_evaluation.py` consolidates complete NIfTI pairs,
   selects one exact DICOM series by UID and unfiltered `ND` metadata, and
   records hashes and conversion provenance.
11. `review_regularization_orientation.py` canonicalizes both inputs to RAS,
    audits all signed axis mappings, and produces explicitly labeled L/R QC
    figures without accepting a correction or running registration.
12. `evaluate_regularization_volume.py` requires that recorded approval,
    estimates one proper rigid transform from lambda zero, applies it unchanged
    to every magnitude volume, and writes whole-volume metrics and plots.

The manifest-backed preparation wrapper runs the operator validator immediately
after full Wave synthesis. It verifies all virtual coils, uses no BART
reconstruction or presentation processing, and writes
`evaluation/full_sampling_wave_operator_validation/operator_validation_manifest.json`
below the dataset output root. It must pass before the visual-review and target
mask gates.

The retrospective-resolution implementation is maintained separately in
`tools/wave_retro_lr_recon/`; its CLI consumes an explicit source/config
contract instead of duplicating reconstruction algorithms in this baseline
tool. For the current product dataset, run its wrapper from the repository
root:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_retrospective_low_resolution.sh \
    --resume
```

Use `--validate-only` for a non-writing structural check or `--prepare-only`
to create target BART inputs without starting reconstruction.

After reconstruction, generate the physical-coordinate visual review with:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_retrospective_low_resolution_review.sh
```

`review_retrospective_low_resolution.py` reads the completed batch/case
manifests and creates a native-grid comparison plus an explicitly labeled
matched-1-mm comparison. It enforces common RAS center/FOV geometry and the
corrected Wave canonical-export sidecar contract. The native figure selects
the nearest slice to one shared RAS location and uses physical-mm extents; the
matched figure linearly resamples only for alignment. Per-volume positive
p99.5 scaling is display-only. Neither DICOM nor BET is used, and no
quantitative ranking is performed.

After visual review, generate the descriptive resolution-tradeoff analysis:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_retrospective_low_resolution_analysis.sh
```

`analyze_retrospective_low_resolution.py` maps the approved fixed BET mask into
the untouched reconstruction grids using the frozen shared transform. It
reports native physical-mm sharpness, a fixed smooth-brain
signal/local-residual proxy, and matched-grid NRMSE/SSIM/NCC against both the
same-regularizer full-resolution result and temporary GRAPPA reference.
Background values are separate QC because BART air support is nearly zero.
The manifest explicitly excludes DICOM intensities, true-SNR/CNR claims,
candidate-specific registration, composite ranking, and automatic resolution
selection.

For the current R3 presentation optimization, `run_r3_presentation_optimization.sh` provides a
resumable tmux-friendly orchestration entry point. Its default
`all-before-review` stage runs the focused GPU reconstructions and prepares the
normalized-DICOM, BET-mask, and orientation QC package. It stops before the
visual gate. After reviewing the printed BET and L/R figures, the separate
`all-after-review --confirm-reviewed-mask-and-lr` stage records that explicit
decision, evaluates the fixed-mask sweep, and creates the compact comparison
package. `validate_bart_split_complex.py` records the required lambda-zero
equivalence of native and recombined `wave -l -v` representations.

For the full-head normalized DICOM mask/presentation source, the runner invokes
`prepare_reference_brain_mask.py` with BET robust center estimation and a fixed
fractional threshold of `0.55`. The manifest records both settings.
The same utility accepts `--mask-dilation-voxels` when a metric mask needs a
small, controlled outward margin. It preserves native BET outputs, writes the
expanded mask under the canonical mask filename, overlays both boundaries in
the QC figure, and always leaves visual approval unset.
For MID00198 R1 evaluation, the approved direct FFT RSS reference and approved
`f=0.59` metrics-only mask are bound by hashes in
`evaluation/direct_fft_reference/metrics_reference_manifest.json` under the
dataset output root. Evaluation code should consume that record rather than
selecting among BET candidate directories.

Before metrics, `validate_metrics_geometry.py` hash-validates that reference,
its approved mask, and an explicitly required set of regularization cases. It
requires exact RAS shape, voxel size, and affine equality, verifies GPU BART
provenance, and writes a gate report without registration or interpolation.
`evaluate_direct_fft_regularization.py` then evaluates those exact cases using
the approved fixed mask. It undoes documented NIfTI export scaling, fits one
mask-restricted LSQ scalar, writes CSV/JSON metrics, and creates method-specific
common-window figures. It reports per-metric leaders but deliberately performs
no composite ranking or parameter selection.

The resumable higher-lambda and multi-block launcher is:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_regularization_refinement.sh \
    --confirm-approved-reference-and-mask
```

The launcher is resumable. The 28 missing cases have completed: it adds
Wavelet `2e-3`, `5e-3`, `2e-2`, and `5e-2`;
LLR blocks `4` and `16` use a 1-2-5 grid from `2e-5` through `1e-2`, while
block `8` runs only values absent from its retained coarse sweep. Every case
uses the approved crop-`0.6` maps and GPU BART `-g`.

The retained coarse and new refinement manifests now pass one exact-grid gate
as a 38-case set. The report is
`evaluation/direct_fft_reference/geometry_validation/refined_grid_geometry_validation.json`
under the dataset output root. The canonical combined evaluation is
`evaluation/direct_fft_reference/regularization_refinement_metrics`; it writes
`regularization_metrics.csv`, hash-bound JSON provenance, per-metric leaders,
LLR block-size-by-lambda plots, and a shared direct-FFT display window for each
method/block. It performs no composite ranking or parameter selection.

The small follow-up sweep can be run or resumed in tmux with:

```bash
tools/synthetic_wave_for_reg_baseline/scripts/run_regularization_targeted_sweep.sh \
    --confirm-approved-reference-and-mask
```

This resumable launcher writes to the separate
`regularization_targeted_ecalib_crop-0p6` reconstruction directory. It adds
Wavelet `1.5e-2`, four block-4 LLR values around `5e-3`, and LLR block-8 and
block-16 boundary extensions at `1.5e-2`, `2e-2`, and `3e-2`. It runs 11 cases
through the same manifest-backed GPU BART path and never replaces accepted
reconstructions.

All 11 follow-up cases are complete. Combined with the retained cases, the
49-case exact-grid report is
`evaluation/direct_fft_reference/geometry_validation/targeted_grid_geometry_validation.json`,
and the current metric package is
`evaluation/direct_fft_reference/regularization_targeted_metrics`. The LLR
heatmap labels deliberately unrun cells in the scientifically ragged grid.
Wavelet `1.5e-2` has the lowest NRMSE, while block-4 LLR peaks near `6e-3` and
blocks 8/16 turn after `1e-2`.

Wavelet `lambda=1.5e-2` is now the frozen MPRAGE choice. Its hash-bound decision
record is
`evaluation/direct_fft_reference/regularization_selection/selection_manifest.json`
under the R1 dataset root. It binds the selected NIfTI and reconstruction
manifest to the approved reference, exact-grid report, and metric package. The
next experiment applies that configuration unchanged to R3; R3 is a transfer
check and must not be used for retuning.

`run_ecalib_intensity_pilot.sh` is the isolated tmux entry point for testing
BART `ecalib -I`. It runs one GPU Wave lambda-zero reconstruction and creates a
brain-median-scaled intensity-profile comparison. It does not run or select
regularization, and it treats no-wave GRAPPA/SENSE only as comparison
references.

The measured ACS calibration is shared from the parent full-Wave BART inputs;
the R3x2 directory supplies the retrospectively masked k-space and linked PSF.

For acceleration comparisons,
`export_bart_wave_inputs_retrospective.py` reuses the validated full synthetic
Wave volume and theoretical PSF, builds an explicit Cartesian PE1×PE2 lattice
plus fully sampled ACS, and exports a separate historical BART input tree. It
does not repeat GRAPPA completion or Wave encoding, but its union mask is not a
valid input for the corrected pure-mask rerun.

`reconstruct_no_wave_grappa_2d.py`, `prepare_no_wave_sense.py`, and
`run_no_wave_sense.py` are retained diagnostic alternatives, not the selected
production path. `export_multicoil_nifti.py` and `export_grappa_rss.py` are
visualization helpers. The old-to-new filename dictionary and the reason each
program was retained are in [`docs/script_name_map.md`](docs/script_name_map.md).

## Setup and tests

From the repository root:

```bash
git submodule update --init external/wave-mprage
python -m pip install -r tools/synthetic_wave_for_reg_baseline/requirements/bart_reconstruction.txt
python -m unittest discover \
    -s tools/synthetic_wave_for_reg_baseline/tests \
    -p 'test_*.py'
```

The DICOM-referenced evaluation tools additionally use:

```bash
python -m pip install -r tools/synthetic_wave_for_reg_baseline/requirements/evaluation.txt
```

The optional SENSE diagnostic additionally uses:

```bash
python -m pip install -r tools/synthetic_wave_for_reg_baseline/requirements/sense_diagnostics.txt
```

## Presentation magnitude collection

`build_presentation_nifti_collection.py` materializes a private, manifested
folder of magnitude NIfTIs from accepted outputs. It copies available sources
byte-for-byte, validates finite canonical-RAS storage, preserves native
retrospective-resolution grids, and uses explicit JSON records rather than
fake NIfTIs for pending reconstructions. Display order lives in the manifest;
filenames remain descriptive and stable.

The presentation-only no-Wave R3x1 comparison is prepared with
`run_no_wave_r3x1_pics_sweep.py`. It masks the fully sampled no-Wave source on
the product R3x1 PE1 lattice plus 24-line ACS, runs a GPU `bart pics -g -S`
CG-SENSE control, and runs a compact Wavelet/FISTA sweep with random cycle
spinning disabled. Its lambda values are not assumed to be numerically
interchangeable with the custom `bart wave` operator. Every completed case is
evaluated on the unchanged approved direct-FFT R1 grid and mask; the standard
metric set is saved under `direct_fft_metrics.metrics` in its case manifest.
Fresh cases export both canonical-RAS magnitude and phase NIfTIs. On an older
completed case, `--resume` backfills a missing phase from the hash-validated
complex BART image without rerunning PICS or replacing the accepted magnitude.

`run_no_wave_r3x1_grappa.py` prepares the matching retrospective GRAPPA
comparison from that same fully sampled no-Wave source and R3x1-plus-ACS mask.
It reuses the accepted local joint-coil 5x5x5, Ncc=12 implementation and frozen
regularization `0.01`; it does not define a new GRAPPA algorithm. Calibration
and reconstruction are chunked and resumable, acquired samples are checked
bit-for-bit, and the conventional coil-RSS magnitude is paired with a
sensitivity-aligned phase. The accepted maps provide only the phase reference,
not missing-sample reconstruction or magnitude weighting. The case manifest
saves exact-grid direct-FFT metrics and both canonical-RAS NIfTI components.
Use the matching ignored `.local.sh` launcher for the tmux run; unlike the PICS
runner this NumPy/SciPy GRAPPA path does not invoke BART.

`run_previous_non_bart_wave_cg_sense.py` is a presentation comparison adapter,
not a new reconstruction algorithm. It calls the existing Torch PCG-SENSE
operator in `external/wave-mprage`, reuses the accepted maps and R3x2 inputs,
and exports canonical-RAS magnitude and phase NIfTIs. On an older completed
case, `--resume` similarly backfills phase from the saved complex image without
rerunning CG-SENSE. Copy the matching `.example.sh`
launchers to ignored `.local.sh` files and run the long jobs in tmux. Both
launchers require the approved metrics-reference manifest, accept
`--validate-only`, and safely reuse only cases carrying metrics from the same
hash-bound reference. Install both the BART reconstruction and evaluation
requirements for these presentation jobs.
See [`docs/presentation_nifti_collection.md`](docs/presentation_nifti_collection.md).

`build_presentation_metrics_csv.py` writes a presentation-ordered metric table
and provenance manifest beside the collection. It keeps exact-grid metrics and
matched-grid retrospective-resolution metrics explicitly labelled and leaves
DICOM rows qualitative-only. Repeat `--regularization-metrics` to combine
hash-bound tables from multiple reconstruction experiments without dropping
existing presentation metrics. `export_presentation_orientation_tiffs.py`
exports sagittal, coronal, and axial 16-bit TIFFs using per-volume display
scaling. Standard 256-cubed cases use index 128. Retrospective-resolution cases
use the center index of each physical RAS orientation independently, so reduced
axes do not inherit an off-center index. Copy its `.example.sh` launcher to the
ignored `.local.sh` form so private collection paths remain local.

`evaluate_no_wave_r3x1_sweep.py` validates the hash-bound case metrics and
plots Wavelet metric curves against the fully sampled direct-FFT RSS reference,
with CG-SENSE and GRAPPA controls. It reports per-metric leaders without making
an automatic lambda selection. The current evaluation shows `1e-3` leading
brain NRMSE, 3D SSIM, and edge-ratio closeness among tested values, while
`1e-4` leads edge-gradient NCC; `1.5e-2` is worse on all four plotted metrics.

Wave-MPRAGE is pinned as a submodule because the current scripts import its
BART CFL and TWIX-to-NIfTI utilities at runtime. Wave-GRE remains an optional
reference and is not a submodule because no current code depends on it.

The NIfTI orientation/export helpers and the in-memory BART CFL writer are
called directly from that submodule. Coil-compression covariance accumulation
remains a local streaming adapter because the product refscan is read in PE2
chunks rather than materialized as the four-dimensional array expected by the
reference utility. The theoretical-trajectory adapter likewise adds strict
integrated-tail/sequence-definition checks and lightweight provenance without
importing the upstream all-in-one reconstruction program and its unrelated
GPU/SENSE dependencies. Regularized production runs should call the pinned
`external/wave-mprage/recon/bart/run_wave_recon.sh` wrapper directly; the local
lambda-zero runner is retained for its timing, map montage, and acceptance
manifest checks. `run_bart_regularization.py` provides the publishable CLI,
provenance, validation, and safe completed-run reuse around that direct call.

Evaluation intentionally has a hard orientation gate. Run the preparation and
orientation-review programs, inspect `orientation_signed_axis_choice.png`, and
record the user's L/R decision before registering volumes or calculating
metrics. The signed-axis search is diagnostic only; its top-scoring mapping is
not silently applied.

Run a script with `--help` for its dataset-independent CLI, for example:

```bash
python tools/synthetic_wave_for_reg_baseline/scripts/reconstruct_no_wave_grappa_3d.py --help
```
