# Reviewed regularization selection registry

Updated: 2026-12-14, America/New_York

## Purpose and interpretation

This is the durable, path-independent index of every explicit regularization
choice currently described by this tool's experiment records. It is intended
to survive archival or deletion of large local sweep trees. Generated
manifests, metric tables, figures, and reconstruction payloads remain the
primary provenance and must be retained in the verified external backup.

The values below are reviewed selections, not automatically inferred optima.
They apply only to the stated acquisition, operator, coil-processing, geometry,
and evaluation contract. Identical numerical values in different rows do not
imply parameter transferability.

## Current reviewed selections

| Study contract | Case | Method | Selected lambda | Status and authority |
| --- | --- | --- | ---: | --- |
| Standard-PCA MPRAGE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | native R3x1 | Wavelet | `4e-2` | Recorded 2026-12-14 at the user's request from the grid optimum of brain complex NRMSE with reference noise removed (refined `0.0390`; magnitude metric `0.0307`); current measured MPRAGE VCC24 normal default, branch `wavelet_selected_prewhitened_vcc24`; the unwhitened `3e-2` costs +0.89% here |
| Standard-PCA MPRAGE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | native R3x3 | Wavelet | `4e-2` | Recorded 2026-12-14 at the user's request from the same metric's grid optimum (refined `0.0401`; magnitude metric `0.0330`); measured retrospective R3x3 Wavelet keeps `4.5e-2`, which costs +0.34% here; FISTA-r0 costs +27% |
| Standard-PCA MPRAGE, Ncc=24, no noise prewhitening (legacy unwhitened contract) | native R3x1 | Wavelet | `3e-2` | User-reviewed reassessment on the 2026-08-21 dataset with a shared-noise reference; measured MPRAGE VCC24 normal value for unwhitened trees (`--no-noise-prewhitening`, branch `wavelet_selected_vcc24`) |
| Standard-PCA two-echo GRE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | native R3x1, one shared value across echoes | Wavelet | `1.5e-2` | Recorded 2026-12-14 at the user's request from the grid optimum of pooled complex brain NRMSE with reference noise removed (refined `0.0151`; magnitude metric `0.0142`); current measured GRE VCC24 normal default, branch `wavelet_selected_prewhitened_vcc24` |
| Standard-PCA two-echo GRE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | native R3x3, one shared value across echoes | Wavelet | `1.75e-2` | Recorded 2026-12-14 at the user's request from the same metric's grid optimum (refined `0.0173`; magnitude metric `0.0162`); measured retrospective Wavelet keeps the shared `1.5e-2`, which costs +0.25% pooled NRMSE here, and the retrospective default remains FISTA-r0 |
| Standard-PCA two-echo GRE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | native R3x2, one shared value across echoes | Wavelet | `1.5e-2` | Measured 2026-12-14 in the user-requested R3x2 case extension (same noise split, operator, maps, references, and mask as R3x1/R3x3); grid optimum of the same metric (refined `0.0151`; magnitude metric `0.0142`), equal to the native-R3x1 value; the retrospective default remains FISTA-r0, which costs +11.2%/+7.9% (echo 1/2) over the per-echo optimum |
| Standard-PCA two-echo GRE, Ncc=24, noise-prewhitened; noise-controlled recorrupted split, alpha 0.6 | LIN-low-resolution R3x2 (148 of 250 LIN lines), one shared value across echoes | Wavelet | `1e-2` | Measured 2026-12-14 in the same case extension; grid optimum of the same metric (refined `0.0110`; magnitude metric `0.0099`); the shared `1.5e-2` costs +0.66% pooled NRMSE; the retrospective default remains FISTA-r0, which costs +7.9%/+5.5% (echo 1/2) |
| Standard-PCA two-echo GRE, Ncc=24, no noise prewhitening (legacy unwhitened contract) | native R3x1, one shared value across echoes | Wavelet | `1.5e-2` | User-reviewed reassessment on the 2026-08-21 dataset with a shared-noise reference; measured GRE VCC24 normal value for unwhitened trees (`--no-noise-prewhitening`, branch `wavelet_selected_vcc24`) |
| Corrected pure-image-lattice MPRAGE | native R3x1 | Wavelet | `3.5e-2` | Explicit five-case selection |
| Corrected pure-image-lattice MPRAGE | native R3x2 | Wavelet | `3.5e-2` | Explicit five-case selection |
| Corrected pure-image-lattice MPRAGE | LR-X R3x2 | Wavelet | `2.5e-2` | Explicit five-case selection |
| Corrected pure-image-lattice MPRAGE | LR-Y R3x2 | Wavelet | `2.5e-2` | Explicit five-case selection |
| Corrected pure-image-lattice MPRAGE | LR-XY R3x2 | Wavelet | `2.2e-2` | Explicit five-case selection |
| Corrected native-grid MPRAGE | native R3x3 | Wavelet | `4.5e-2` | Independent explicit native-R3x3 selection |
| Native-grid two-echo synthetic-Wave GRE, no noise prewhitening (legacy unwhitened contract) | native R3x3, one shared value across echoes | Wavelet | `1.5e-2` | Explicit shared-lambda selection after magnitude, phase, scaling, and delta-B0 review |
| Fully sampled-source synthetic-Wave MPRAGE, historical Ncc=12 contract | full-resolution R3x2 | Wavelet | `1.5e-2` | Frozen historical study value, superseded for cleaned measured-tool defaults; later low-resolution use was initially a transfer, not a new optimum |
| Synthetic-Wave MPRAGE presentation study | native R3x1 | Wavelet | `2.2e-2` | Explicit user selection; `automatic_selection_performed=false` |
| Retrospective-resolution MPRAGE presentation | lower-X, approximately 1.49 x 1 x 1 mm | Wavelet | `1e-2` | Explicit per-grid presentation choice |
| Retrospective-resolution MPRAGE presentation | lower-Y, approximately 1 x 1.49 x 1 mm | Wavelet | `5e-3` | Explicit per-grid presentation choice |
| Retrospective-resolution MPRAGE presentation | balanced, approximately 1.25 x 1.25 x 1 mm | FISTA | `0` | Explicit unregularized presentation choice |
| No-Wave R3x1 PICS presentation study | native R3x1 | Wavelet | `1e-3` | Explicit user selection for this PICS operator only |

## Hash-bound authorities

- The prewhitened MPRAGE Ncc=24 alpha-0.6 selection has evaluation-manifest
  SHA-256
  `2490f2460b6bfdc58bc3176cd7276713a7710f881b657e676b1b99c05a14f5c6`
  and metric-CSV SHA-256
  `3d609f1a09a32e47f0b05a03d0bf5db25bef2f50b624bace24fc99385b6f55d4`.
  The alpha-1.2 higher-noise check, which is not a selection, has
  evaluation-manifest SHA-256
  `96a0145b1c58ccedf7473ffd6afad969cd30f6560c194d20dddb21812d15c8d7`
  and metric-CSV SHA-256
  `b417f34dc8c0817ed1b9937d4dc30906011814fc705a28eb9a34ab8f86514c8b`.
  Their alpha comparison has lambda-minima CSV SHA-256
  `cea95a22ebf3f02938dd2f65e07acd2dc125eeec5ca4263917554066e3428616`
  and comparison-manifest SHA-256
  `fdb814ffaa3ee12441792cd3bfc4e10c446c7c8a6adfa78655249851e6951ee9`.
- The unwhitened MPRAGE Ncc=24 reassessment has metrics-provenance SHA-256
  `f4f199eae91077b25f742249912da4800a57198b4d742ce5847e01dceb601b78`
  and metric-CSV SHA-256
  `ca5ea4689cd947e0e989d808bd73ae0f4f812b73b4871a6eb69d0c783bcc80f8`.
- The unwhitened GRE Ncc=24 shared-lambda reassessment has evaluation-manifest
  SHA-256
  `fecbac4b66c6ba3b6d8723e4e47cc67bb2e40ead6bf88a9cc509914c111544f6`
  and metric-CSV SHA-256
  `bbcd3dc2245d4a309b4550bb60b099294b7ba350525ecbef66d089c9642ab656`.
- The prewhitened GRE Ncc=24 alpha-0.6 shared-lambda selection has
  evaluation-manifest SHA-256
  `adede4e8a85f0f02cc5145bdbb82b3dfb35d8ee872447bcfd28c69706a9336e1`
  and metric-CSV SHA-256
  `94633e1808828b58d29a8751f75d30931ddf6611826614574f86cae905755a9e`.
  Its alpha comparison has lambda-minima CSV SHA-256
  `57c87d00b782b3eae7ea735389f61aa934ca784e4eae8cd91ca6335ffa5beab7`
  and comparison-manifest SHA-256
  `0f0ab3fc8d015bcef7f3d15bbadc45772887472e4c5b7ec4d040099e26071198`.
  The R3x2 case extension (native R3x2 and LIN-low-resolution R3x2) has
  evaluation-manifest SHA-256
  `ceb73bb2a9d026043e45155a9bdad2639b8f0b6b9f15587767a36b39df3d88e9`
  and metric-CSV SHA-256
  `52aff3d1c15516304af73b191196d567d974c3fb4782e96b386c000b36043852`;
  the four-case alpha comparison has lambda-minima CSV SHA-256
  `4880d641453b6617e59b81c4520485f737691985a0f2c4f2fc0023d2bc79b325`
  and comparison-manifest SHA-256
  `273c4fd58884129f15a9454dcfe0be5eb32d13fd12a8dc4cf7406f5c7faadab6`.
  The alpha-1.2 R3x2 extension has evaluation-manifest SHA-256
  `31d60e32e6405cade69d5cdb8d7e5dc31e7cfe7bb685782c6b5a235780fc49a1`
  and metric-CSV SHA-256
  `161faf6e20172482b42aacecde535ecec790a46e6f5f5853459bcd94acd79687`.
  The alpha-1.2 higher-noise check, which is not a selection, has
  evaluation-manifest SHA-256
  `341e5a1b43ee82aff850491c725f1d165c7d70928b4d1af2b1b9e34141bf7caf`
  and metric-CSV SHA-256
  `861ab825d68956bf222adbfbe52a570afad68cd313de255ac671b1dbbda83dcd`.
- The corrected five-case MPRAGE selection-manifest SHA-256 is
  `07cd8fe9f859ee125e76a338a30fcfc5e79c4c2f46ca9c43d5f454ec32ea90f6`.
- The independent native-R3x3 MPRAGE selection-manifest SHA-256 is
  `07fec1879821dcef6cd177766224f23930a0c556c96a28055a339c6530b6002d`.
- The synthetic-Wave R3x1 and retrospective-resolution choices remain bound
  by their private selection manifests, indexed in `HANDOVER.md` and the
  private output-root indexes. Their machine paths are intentionally absent
  from tracked source.

## Sweeps without a selected winner

The following completed or planned evaluations must not be converted into a
default merely because one metric has a numerical leader:

- full-resolution and retrospective corrected-LLR comparisons: no LLR
  block/lambda was selected;
- retrospective resolution tradeoff: no preferred resolution was selected;
- historical R3 presentation pilots and the ecalib intensity diagnostic: no
  new production regularization default was selected;
- MPRAGE and GRE retrospective VCC24 Wavelet values remain transferred unless
  a geometry-specific review says otherwise; their normal defaults do not
  establish retrospective optima; and
- the alpha-1.2 prewhitened MPRAGE run is a higher-noise check, not a
  selection. Its complex optima (`0.0570` R3x1, `0.0580` R3x3) are 1.45 times
  the alpha-0.6 optima, against a predicted 1.34. Its shared-noise reference
  biased the alpha-0.6 R3x1 optimum low by 40% (`0.0234`). No unwhitened value
  may be relabeled as the prewhitened optimum;
- the retrospective prewhitened GRE Wavelet branches still use the shared
  `1.5e-2`, and the retrospective default is still FISTA-r0. The measured
  R3x2 and R3x3 optima above show that FISTA-r0 costs 5-21% per echo; any
  change of the retrospective default needs the user's decision;
- the alpha-1.2 prewhitened GRE run is a higher-noise check, not a selection.
  Its pooled complex optima (`0.0209` R3x1, `0.0210` native R3x2, `0.0147`
  LIN-low-resolution R3x2, `0.0231` R3x3) are 1.32-1.39 times the alpha-0.6
  optima, against a predicted 1.34, which supports lambda scaling with
  normalized noise; and
- the earlier shared-noise reference biased the GRE optimum low by 24-30% at
  R3x1 and 7-10% at R3x3, because the test and reference shared one noise
  realization. The legacy unwhitened GRE row was selected with that design and
  is kept only as the record of its contract.

## Deletion and archive gate

Before deleting any local sweep tree, verify its external backup by hash and
retain at least its configuration snapshot, preparation and reconstruction
manifests, selection/evaluation manifests, metric CSVs, review figures, logs,
and the selected candidate's manifest and image products. Record the backup
identity and verification result in the private output index. This tracked
registry records decisions but is not a substitute for generated provenance.
