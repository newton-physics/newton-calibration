<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Bundled evidence of the 3D cable case

[Case README](../README.md) · [Specification and decision record](../TUNING-SPEC.md)

Processed motion-capture observations of one network cable (1.405 m, Ø 5.40 mm, 41.82 g) in a
horizontal clamp. Raw captures (TRC files, 120 Hz, unlabeled markers) and the processing scripts are
not bundled; the files below are their processed output, restricted to what the case uses.

| File | Content | Used by |
|---|---|---|
| `static_shapes.json` | Settled pre-lift shape of every EXP-01 take: ordered tape-band points (mm, motion-capture frame, Y up, clamp side first) and capture metadata | S2 (0.30/0.50 m, `split: development`); S2 validation (0.40 m, `split: s2_validation`); S3 initial shapes |
| `release.npz` | Per 0.30/0.50 m take: capture time (`|t`), band positions per slot (`|bands`, mm), slots of the pre-lift bands (`|pre_slots`), the band held by the hand (`|spring_slot`) and its measured path (`|path_t`, `|path`) | S3 |
| `release.json` | Per 0.30/0.50 m take: detected lift, release and fall times, lift height, and whether the take is usable for S3 (with the reason when not) | S3 |

## Processing (not bundled)

- The bands are recovered as a chain from the clamp side in every frame; points that do not belong to
  the chain (ghost and scene points) are rejected. Occluded bands keep their slot, so a slot index
  always means the same band in a take.
- The pre-lift shape is the mean over a quiet window before the lift (`pre.t0`, drift and maximum
  deviation recorded per take).
- Lift and release are detected from the band chain; the release is searched after the pre-lift
  static window.
- Arc length is measured from the clamp side; the clamp distance of the first tracked band is a
  fitted mapping parameter per free length in S2.

## Data that are not included

- **0.40 m release segments** of EXP-01 and the **six cantilever-load records at 0.40 m**: they have
  not been used by any stage and stay sealed as blind evidence for a later validation of S3 (and of
  a model with tip mass).
- `EXP-01/0.40m_roll0/take1/Take_099.trc` is byte-identical to `EXP-01/0.50m_roll270/take3/Take_099.trc`
  (same SHA-256): one recording filed under two conditions. Its release frequency (1.59 Hz; the other
  0.50 m takes 1.64–1.67 Hz), tip side and band chain match 0.50 m roll 270, so it is used as that take
  and the 0.40 m copy is left out; 0.40 m roll 0 has two takes. The recording's original folder was not
  rechecked.
- Other cards of the same session (rest shape on a table, short cantilevers, tip loads) are not used
  by this case.

The 0.40 m static shapes are included because S2 has already been validated on them (see the case
README); they are no longer blind.

## Identity

The archived runs recorded their input file names: `dataset.json` (now `static_shapes.json`, which
keeps every field the case reads from its development records and adds the 0.40 m static shapes) and the S2 run
directory `20261122T033903Z-f33ddaf1` (now `../archive/s2`). `verify.py` rebuilds both stages from
these files and requires the template and evidence identities the runs recorded, so any change to
the bundled observations is detected.

SHA-256 of the bundled files:

| File | SHA-256 |
|---|---|
| `static_shapes.json` | `6737bd216a8d7fef99f23725754092dd64f0b901a78344d6c0ce38a6b0319c1f` |
| `release.npz` | `06a6c4334bc4d2f2f7b3a0d137a64b4182de91a4e7f8f533c402ea84b9799240` |
| `release.json` | `eda9e1f18ff21eb0d188529351522f232252e617b9bae02b1650cd42809a93b0` |

`release.npz` and `release.json` are byte-identical to the processing output. `static_shapes.json`
is derived from the processing outputs `dataset.json` (SHA-256
`fd50f25d8cb492f0dce32b1cbaee536d18973776ff257f2d92a9784e74188ff1`) and the sealed set
(`f6b4771c2b870308fba61ee13f30abad43e95ff7662ffaf5562a34b2f943d398`): EXP-01 records only, with the
fields the case reads; the release and post-release summaries of the 0.40 m takes are removed.
