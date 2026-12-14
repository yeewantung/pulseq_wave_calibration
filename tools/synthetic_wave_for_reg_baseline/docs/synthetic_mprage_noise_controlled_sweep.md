# Noise-controlled synthetic-Wave MPRAGE Wavelet sweep

`scripts/mprage_noise_controlled_sweep.py` ports the prewhitened,
noise-controlled GRE Wavelet sweep (`docs/synthetic_gre_noise_controlled_sweep.md`,
GRE configuration `format_version` 4) to the single-echo product MPRAGE.
It selects nothing automatically: it prepares the inputs, runs the GPU BART
Wave sweep, and writes metrics and figures for a user decision.

## Source and cases

- Fully sampled R1 product MPRAGE TWIX: sagittal, 256 x 256 x 256 at 1 mm,
  64 receive channels, a noise-adjust scan in the same file, readout
  oversampling removed by mapVBVD.
- Theoretical Wave operator from the Wave-MPRAGE sequence file: 1024-sample
  extended readout, SAG mapping, PE phase signs -1, calibration tail
  `Ncalib1 = 72`, `Nacs = 32`, 21760 imaging lines
  (`wave_synthesis.generate_theoretical_wave_trajectory` and
  `build_theoretical_psf`). No measured Wave samples enter the sweep.
- Pure image-lattice cases on the native grid. Their logical mask hashes are
  the hashes of the earlier MPRAGE pure-mask sweeps:

| Case | Acceleration LIN x PAR | Residue | Acquired PE positions |
| --- | --- | --- | --- |
| `native_r3x1` | 3 x 1 | (1, 0) | 21760 |
| `native_r3x3` | 3 x 3 | (1, 2) | 7225 |

## Noise protocol (shared with GRE)

The protocol, its validator (`gre_synthetic_wave.validate_noise_protocol`),
and every estimator are the GRE ones:

1. `wave_retro_lr.noise_prewhitening.prepare_noise_prewhitening` whitens the
   64 channels with the noise-adjust covariance.
2. Standard PCA on the whitened fully sampled volume keeps 24 channels
   (`estimate_coil_compression.accumulate_coil_covariance` and
   `coil_basis_from_covariance`).
3. Air voxels are located on the 24 retained channels; the per-readout-position
   noise variance `P(x)` is read from the 40 discarded channels
   (`independent_noise_reference.readout_noise_profile_from_air`).
4. With `noise.independent_reference = {alpha, seed}` the test source
   `a = y + alpha z` feeds every reconstruction and the reference source
   `b = y - z / alpha` gives the primary reference. `z` is drawn by
   `readout_shaped_noise` with seed `[seed, 0]`, so runs with the same seed
   and different `alpha` share one draw.

Metrics, the reference-noise-removed complex NRMSE, the shared-noise
(historical) evaluation, and the evaluation directory names are the GRE ones.

## Differences from the GRE workflow

- **Single volume.** No echo dimension, no shared-lambda pooling stage. The
  evaluation tables still carry `echo_id = echo-01` so that GRE comparison
  tools can read them.
- **Workflow identity.** `workflow = synthetic_wave_mprage_noise_controlled_sweep`,
  `format_version = 1`. The noise and SynthStrip blocks are validated by the
  GRE format-4 validators, whose messages mention format version 4.
- **CSM calibration region.** ecalib runs on the fully sampled test source
  with `-m 1 -c 0.6 -r 32:32:32`. The GRE value `250:32:32` (full readout) is
  not usable here: a full-readout `256:32:32` region exceeded 240 GiB resident
  memory even on a 64-partition crop of the MPRAGE source. With a 32^3 region
  the full 256^3 x 24 ecalib peaks at about 34 GB and takes about 4 minutes.
- **BART Wave restoration phase.** BART `wave` returns the image multiplied
  by `(-i)^((EXT - RO) / 2) * (-1)^((LIN + PAR) / 2)` relative to the
  synthesis convention (`bart_wave_fftmod_phase`, validated with GPU BART on
  thirteen toy grids). On the GRE grid this is `-i`, identical to the GRE
  formula `i * (-1)^(LIN / 2)`; on the MPRAGE grid it is `+1`, where the GRE
  formula would give `+i`. The amplitude still comes from
  `gre_synthetic_wave.bart_wave_restoration_factor`. The evaluation also
  checks the FISTA-r0 control: its least-squares complex scale against the
  reference must have a phase within 0.2 rad and a magnitude in (0.8, 1.25).
- **Orientation.** The MPRAGE convention of `export_grappa_rss.py` and
  `run_no_wave_sense.py` (TWIX roles `phase, readout, slice`, affine flips
  `(True, False, True)`, physical reversal of array axis 0, canonical RAS) is
  used with the axis-0 reversal folded into the logical affine. The
  references stage correlates the canonical reference with the scanner DICOM
  in world space for all eight axis reversals and refuses to write a
  mis-oriented reference (`_dicom_orientation_check`, NCC >= 0.6 and margin
  >= 0.1).
- **One reference for both cases.** Both cases use the native grid and the
  fully sampled sources, so one primary and one shared-noise reference serve
  both.

## Stages and layout

```text
<run root>/
  run_manifest.json
  metadata/manifest.json
  preparation/source/            coil basis, whitening, P(x), a and b (NPY)
  preparation/theoretical_operator/   trajectory.npz, native/psf.{cfl,hdr}
  preparation/operator_validation/
  preparation/csm/               native/coil_sens.{cfl,hdr}, ecalib.log
  preparation/references/native/ complex NPY, magnitude/phase RAS NIfTI
  preparation/brain_mask/        candidates/, qc/, approved/
  preparation/cases/<case>/      sampling_mask.npy, wave_kspace.{cfl,hdr}
  reconstructions/coarse/<case>/<candidate>/   BART image, RAS NIfTI
  evaluation/coarse[_shared_noise_reference]/  metrics.json, metrics.csv
  figures/coarse[_shared_noise_reference]/     metric_curves/, fixed_window/
  logs/                          runner logs, stage_resources.tsv
```

`scripts/run_mprage_noise_controlled_wavelet_sweep.sh CONFIG --confirm-run
[--new-run]` runs `inspect-metadata`, `prepare-source`, `prepare-operator`,
`validate-operator`, `prepare-csm`, `prepare-references`, and
`prepare-brain-mask`, then stops until the user approves the SynthStrip mask
(`approve-brain-mask --decision approve --brain-mask-candidate synthstrip
--reviewer NAME`). Rerunning the same command then runs `prepare-cases`,
`reconstruct --resume`, `export-nifti`, and `evaluate`/`plot` for the
primary and shared-noise references. When `BART_ECALIB_LOCK` names a lock
file, `prepare-source` and `prepare-csm` run under `flock` on it. Every stage
appends its wall time and peak RSS to `logs/stage_resources.tsv`.

## Resources (RTX PRO 6000 Blackwell GPU, 250 GiB RAM)

| Item | Measured or estimated |
| --- | --- |
| Source read, whitening, PCA, `P(x)` | about 7.5 minutes for the 17.5 GB TWIX |
| ecalib `-r 32:32:32`, 256^3 x 24 | 4.1 minutes, 33.8 GB peak RSS |
| BART Wave GPU job | 35.4 GB GPU peak; about 0.35 s per FISTA iteration plus about 30 s setup |
| Disk per run | about 45 GB (sources 6.4 GB, maps 3.2 GB, two Wave k-space inputs 25.8 GB, 32 reconstructions 4.3 GB, NIfTI and references about 4 GB) |

Two runs (for example two `alpha` values) can share the GPU; their
memory-heavy CPU stages serialize through the lock.

## Results (2026-12-14)

Both runs used seed 20261212 and the same 16-value Wavelet grid (`0.01` to
`0.15`) plus the FISTA lambda-zero control. The minima below are for brain
complex NRMSE against the independent reference with the expected reference
noise removed. "Refined" is a parabola in log(lambda) through the grid minimum
and its neighbours. No minimum lies at a grid edge.

| Case | alpha | Grid optimum | Refined | Cost of `3e-2` | Cost of `4.5e-2` | FISTA-r0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native R3x1 | 0.6 | `0.04` | `0.0390` | +0.89% | +0.33% | +16% |
| native R3x3 | 0.6 | `0.04` | `0.0401` | +1.76% | +0.34% | +27% |
| native R3x1 | 1.2 | `0.06` | `0.0570` | +5.3% | +1.05% | +23% |
| native R3x3 | 1.2 | `0.06` | `0.0580` | +8.9% | +1.9% | +37% |

- The magnitude-metric optima are lower: `0.0307` (R3x1) and `0.0330` (R3x3)
  at alpha 0.6.
- The alpha-1.2 optima are 1.45 times the alpha-0.6 optima. The ratio of the
  normalized noise predicts 1.34.
- The shared-noise reference puts the alpha-0.6 R3x1 optimum at `0.0234`,
  40% below the unbiased value.
- `scripts/compare_noise_controlled_runs.py` writes the two-alpha comparison
  (`figures/alpha_comparison/`, `evaluation/alpha_comparison/`) into both run
  roots. The registry holds the selection and its hashes.
