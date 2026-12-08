<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Bundled evidence of the static 3D cable case

[Case README](../README.md)

`static_shapes.json` holds the processed static shapes of one network cable (1.405 m, Ø 5.4 mm,
41.82 g) held in a horizontal clamp. Raw captures (TRC files, 120 Hz, unlabeled markers) and the
processing scripts are not bundled; each record names its delivery file and that file's SHA-256.

The EXP-01 captures were processed before for a separate static calibration of this cable, which is
not part of this repository. Compared with that processing, this file adds the twist bars, the marker
slots counted from the tip and the EXP-03B short cantilevers. Over the 35 takes in both, the marker
positions agree to 0.05 mm (median) and
0.46 mm (95th percentile); Take_095 and Take_122 have one marker more here.

| Card | Free lengths | Rolls | Repeats | Use |
|---|---|---|---|---|
| EXP-01 | 0.30, 0.40, 0.50 m | 0°, 90°, 180°, 270° | 3, re-clamped between repeats | 0.30/0.50 m training; 0.40 m validation |
| EXP-03B | 0.10, 0.15 m | 0°, 90°, 180°, 270° | 3 | training |

60 records: 48 training (12 each at 0.10, 0.15, 0.30 and 0.50 m) and 12 validation (0.40 m).

## Schema

Units mm and s; motion-capture frame with Y up (gravity −Y), the clamp at +X and the free span toward
−X. Per record:

| Field | Content |
|---|---|
| `take`, `file`, `sha256` | Capture name, path in the delivery, SHA-256 of that TRC file |
| `card`, `free_length_m`, `roll_deg`, `repeat`, `split` | Experimental condition and its use (`training` or `validation`) |
| `window_s`, `frames` | Static window (start, end) and its frame count |
| `scatter_mm` | Median over the markers of the median distance of a marker from its window position |
| `markers.slot`, `markers.position_mm` | Tracked centreline markers, clamp side first, and their slot: 0 is the marker nearest the free tip, counting toward the clamp |
| `bars[].slot`, `bars[].ends_mm` | Paper twist bar at a centreline slot and its two end markers, ordered (see below) |

## Processing (not bundled)

- **Static window.** EXP-01: from the start of the capture to 0.1 s before the first time the median,
  over the markers, of the motion range in a 0.5 s sliding window exceeds 1 mm (the hand lift).
  EXP-03B: the whole capture (no lift). Samples that are not finite or lie within 1 mm of the origin
  are missing; a marker is kept when it is present in at least 90 % of the window, at the median of
  its positions.
- **Centreline.** The tape markers sit about 30 mm apart. The chain starts at a marker within 25 mm of
  the clamp side and steps 20–40 mm per marker, or 50–68 mm across one missing marker, turning at most
  35° per step; of all such chains the one reaching furthest, with the fewest gaps and the smallest
  turns, is kept.
- **Twist bars.** Two markers off the chain, 75–110 mm apart, whose midpoint lies within 15 mm along
  and 12 mm across the bar from a chain marker, and whose direction is nearly normal to the local
  tangent (|cos| ≤ 0.35).
- **Slots.** Bars sit only at slots 1, 4, 7, 10, 13 and 16 from the tip; together with the measured
  spacing this fixes how many markers are missing at the tip (five records miss one or two; twelve miss one
  marker inside the chain).
- **Bar end order.** A paper bar has no sign. Its ends are ordered so that its angle minus the nominal
  roll agrees, within ±90°, with the mean of that slot over the takes.
- **Check.** Against five manually annotated takes the centreline matched in all five and the bars
  in four (in the fifth a manually chosen pair is 124 mm long and not normal to the tangent).

The mass of the tape markers and paper bars is neglected; the line density is the cable mass over its
length.

## Not included

- `EXP-01/0.40m_roll0/take1/Take_099.trc` is byte-identical to `EXP-01/0.50m_roll270/take3/Take_099.trc`,
  so one label is wrong. Its settled shape matches the other 0.50 m, 270° takes; as in the 3D cable
  case, the 0.50 m copy is kept and the 0.40 m copy left out.
- The release motion after the lift, the table-top rest shapes (EXP-03A) and the tip-load records.

## Identity

| File | SHA-256 |
|---|---|
| `static_shapes.json` | `2aff1ff137621572d61d9aad221791925a7dfdbc9b14abeaf3ce036d5515e5c5` |

`verify.py` checks this hash against the archived run and rebuilds the run's evidence identity from
the file.
