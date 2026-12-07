<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Static cable

This recipe calibrates the bending and twisting rigidity and the 3D rest curvature of a
cable from its settled shapes in a fixed clamp, and then computes the shape the cable
takes without gravity. The cable does not move during a measurement, and no robot is
needed.

The recipe needs:

- Settled shapes of the cable in a horizontal clamp, at several free lengths and at four
  clamp rolls, measured with motion capture
- Markers fixed on the cable along its centerline, and twist bars across it
- The cable length and mass

The [static cable example](../../../examples/cable_3d_static/README.md) implements the
recipe. Use the recipe to calibrate your own cable, or to understand how the example
data was made.

<!--
Photo slot: the setup. The cable in the clamp on its stand, with the tape markers and the
paper twist bars visible and the motion-capture cameras in view. Save it as
images/static-cable-setup.jpg and insert:
![Setup: a network cable held horizontally in a clamp on a stand, with tape markers along it and paper bars across it. Motion-capture cameras surround it.](images/static-cable-setup.jpg){align="center"}
-->

## What this recipe calibrates

The example fits a static rod model to the settled shapes of one network cable. A clamp
holds the cable horizontally. The free end hangs under its own weight. The model is a
discrete Kirchhoff rod: an inextensible chain of straight segments with bending and
twisting stiffness, solved for equilibrium with NumPy in float64. Newton does not run
during the fit; a separate check runs the result on Newton `SolverVBD` rods (see
[Use the result](#use-the-result)).

One settled shape cannot separate the rest shape from the stiffness. A soft, straight
cable and a stiff, curved one can hang the same way. Turning the cable in the clamp
separates them: the rest curvature turns with the cable, and gravity does not.

The fit searches these 31 parameters:

| Parameter | Count | Unit | Bounds in the example |
|---|---:|---|---|
| Bending rigidity B | 1 | N m² | 2.5e-3 to 8e-3, log scale |
| Twist ratio C/B | 1 | – | 0.2 to 2, log scale |
| Rest curvature `k1_*`, `k2_*`: two components at 9 knots, every 60 mm from the tip | 18 | 1/m | Baseline ± 2 |
| Mounting angle of each twist-bar slot `bar_*_deg` | 6 | degree | Baseline ± 20 |
| Clamp point `clamp_x`, `clamp_y`, `clamp_z`, common to all takes | 3 | m | Baseline ± 0.015 |
| Clamp axis `clamp_yaw_deg`, `clamp_pitch_deg`, common to all takes | 2 | degree | Baseline ± 6 |

The cable is re-clamped for every take, so every take also has its own boundary: a roll
correction beyond the nominal roll, the gap from the clamp to the first tracked marker,
and two exit tilts. These four values are not search parameters. Each episode fits them
for its take, with Gaussian priors (roll correction 0 ± 20°, gap nominal ± 5 mm, tilts
0 ± 3°). For a validation take, only the roll correction is fitted, to the twist bars.
The gap is nominal and the tilts are zero, so the marker positions are predicted.

The example makes these assumptions. Use the recipe only if your setup agrees with them.

- The cable is at rest in every take. The fitted B and C are its relaxed, settled
  response. Fast motion needs dynamic data and its own model.
- Bending is isotropic and the cable does not stretch. Flat or ribbon cables do not
  meet this.
- The rod has no rest twist. With isotropic bending, a rest twist cannot be told apart
  from the mounting angles of the twist bars and from the roll corrections, which carry
  it instead.
- The clamp holds the cable at one point. The per-take exit tilt and gap stand in for
  everything the clamp does; the model has no clamp compliance or slip.
- The cable touches nothing but the clamp.
- The mass of the markers and bars is negligible against the mass of the cable.
- The fitted values are an equivalent static model for this cable in this clamp. They
  are not material constants.

## What you need

| Item | Use |
|---|---|
| The cable | The calibration object |
| A clamp on a rigid stand | Holds the cable horizontally. The cable slides through it to set the free length and turns in it to set the roll. |
| An optical motion-capture system | Measures the markers. The example used unlabeled markers at 120 Hz. |
| Tape markers | Fixed on the cable along its centerline, about 30 mm apart in the example. Each marker is the same material point in every take. |
| Paper twist bars | About 90 mm long, across the cable at every third marker, with a marker at each end. They show how the cross-section turns. |
| A scale, a ruler and calipers | Cable mass, length and diameter, and the free length |
| A computer with a multi-core CPU | The fit runs on the CPU with NumPy. A CUDA GPU is needed only for the optional Newton check. |

## Measure the cable directly

Do not fit quantities that you can measure. The settled shapes depend on the stiffness
only through B/(ρg), with ρ the mass per length, so a 5 % error in the mass is a 5 % error
in B.

| Quantity | Example value | Where it goes |
|---|---|---|
| Total cable length | 1.405 m | `cable.length_mm` in the data |
| Cable mass | 41.82 g | `cable.mass_g` in the data. Divide by the length: `linear_density` 0.02977 kg/m in `FIXED` of [run.py](../../../examples/cable_3d_static/run.py) |
| Diameter | 5.4 mm | `cable.diameter_mm` in the data. The static model does not use it. |
| Free length of each take | 0.10 to 0.50 m | `free_length_m` of each record. It sets the nominal gap. |
| Cable beyond the last marker at the tip | 2 mm | `tip_extension` in `FIXED` |

The example does not fit these values. They are settings, not measurements:

| Setting | Value | Reason |
|---|---|---|
| Gravity | 9.81 m/s² along −Y of the motion-capture frame | The frame was set up with Y up |
| Segments | 2 per marker interval, about 15 mm | Refining to 4 per interval moves no marker by more than 0.27 mm at the analysis anchors |
| Rest twist | 0 | See the assumptions above |

## Record the data

Hold the cable horizontally in the clamp with the same end free in every take. Set the
free length from the clamp face to the tip, and set the roll. Let the cable settle, then
record its shape.

The example has 60 takes from two sets of conditions:

| Set | Free lengths | Rolls | Repeats | Take | Use |
|---|---|---|---|---|---|
| EXP-01 | 0.30, 0.40, 0.50 m | 0°, 90°, 180°, 270° | 3, re-clamped between repeats | Settled shape before a hand lift. The lift and release are not used by this recipe. | 0.30 and 0.50 m: training. 0.40 m: validation. |
| EXP-03B | 0.10, 0.15 m | 0°, 90°, 180°, 270° | 3, re-clamped between repeats | Settled shape only | Training |

That gives 48 training takes and 12 validation takes. One more capture file was left out:
it is byte-identical to a file of another condition, so one of its two labels is wrong
(see [the data README](../../../examples/cable_3d_static/data/README.md#not-included)).

![The measured 0.30 m takes at the four rolls, side view and end view from the tip. The shape changes strongly with the roll: at 0° and 270° the cable hangs down, at 90° and 180° it stays near the clamp height.](images/static-cable-roll-scan.png)

```{important}
The training set needs the roll scan. At one roll, a change of the rest curvature can
reproduce the effect of a change of the stiffness, so the shapes do not identify both.
Turning the cable flips the rest-curvature part of the shape and keeps the gravity part.
With the roll scan, the twist bars and both short and long free lengths, all 31
parameters of the example are identifiable.
```

Tips:

- **Choose the free lengths from the bending length** L_g = (B/(ρg))^(1/3). Gravity bends
  a cable noticeably only when its free length is about L_g or longer. In the example,
  L_g is 0.23 m. Gravity moves the tip by 1 mm at 0.10 m and by 69 to 96 mm at 0.30 m.
  Long free lengths show the stiffness. Short ones show the rest curvature and the clamp
  almost without gravity.
- **Re-clamp between repeats**, so that the variation of the clamping is in the data.
- **Let the cable settle.** The cable is viscoelastic, and it keeps deforming for a while
  after it is handled. Record only when the shape no longer drifts.
- **Keep the markers and bars visible at every roll.** In the example, at 0.30 m and roll
  270°, only the bar next to the clamp was detected.
- **Mark the roll on the cable.** The fitted roll corrections of the example carry a
  constant for each free length (on average 0.7°, 12.0°, −4.4°, −14.0° and −8.4° at
  0.10 to 0.50 m). A mark on the cable at the clamp shows the actual roll of each take.
- **Measure the clamp if you can.** In the example the clamp was not measured. Its exit
  tilt was fitted for every training take and reached 4.9°. At the clamp, 3° of tilt
  moves the tip of a 0.40 m cable by about 20 mm, and the validation takes have no tilt.
  This boundary, more than the material, limits the validation error.
- **Decide the validation condition before recording.** Choose a free length, or another
  condition, that the training set does not contain. The example keeps 0.40 m apart.

<!--
Photo slot: a close-up of the clamp. It should show how the free length is set, the roll
mark or scale at the clamp face, and one twist bar with its two end markers. Save it as
images/static-cable-clamp.jpg and insert it here.
-->

## Process the recordings

The processing scripts are not part of the repository. For the example they did these
steps on each capture file:

1. **Static window.** For an EXP-01 take, from the start of the capture to 0.1 s before
   the hand lift. The lift starts when the median motion range of the markers in a 0.5 s
   sliding window exceeds 1 mm. For an EXP-03B take, the whole capture. A marker is
   kept when it is present in at least 90 % of the window, at the median of its
   positions.
2. **Centerline.** Order the tape markers into a chain from the clamp side. The chain
   starts within 25 mm of the clamp side and steps 20 to 40 mm per marker, or 50 to
   68 mm across one missing marker, turning at most 35° per step. Of all such chains,
   keep the one that reaches furthest, with the fewest gaps and the smallest turns.
3. **Twist bars.** Find pairs of markers off the chain, 75 to 110 mm apart, whose
   midpoint is near a chain marker and whose direction is nearly normal to the local
   tangent.
4. **Slots.** Number the markers from the tip, so that a slot is the same material point
   in every take. In the example, the bars sit only at slots 1, 4, 7, 10, 13 and 16;
   together with the marker spacing, this fixes how many markers are missing at the tip.
5. **Bar end order.** A bar has no sign. Order its ends so that its angle minus the
   nominal roll agrees, within ±90°, with the mean of its slot over the takes.
6. **Check.** Compare with a few manually annotated takes. In the example, the
   centerline matched in all five and the bars in four of them.

Keep the SHA-256 of every capture file. Two files with the same hash are the same
recording, which is how the mislabeled file of the example was found.

## Arrange the data for the example

The example reads one JSON file, by default
[data/static_shapes.json](../../../examples/cable_3d_static/data/static_shapes.json)
(`"schema": "cable-static-shapes/1"`). Lengths are in millimeters and times in seconds,
in the motion-capture frame: Y up, the clamp at +X and the free span toward −X.

| Field | Content |
|---|---|
| `cable.length_mm`, `cable.mass_g`, `cable.diameter_mm`, `cable.line_density_kg_m` | The direct measurements |
| `excluded[]` | Capture files that were left out, with the reason |
| `records[]` | One record per take, with the fields below |
| `take`, `file`, `sha256` | Capture name, path in the delivery, SHA-256 of that file |
| `card`, `free_length_m`, `roll_deg`, `repeat` | The condition of the take |
| `split` | `training` or `validation` |
| `window_s`, `frames` | The static window and its frame count |
| `scatter_mm` | Median distance of the markers from their window position |
| `markers.slot`, `markers.position_mm` | The tracked centerline markers, clamp side first, and their slots |
| `bars[].slot`, `bars[].ends_mm` | A twist bar at a marker slot, and its two ordered end points |

[evidence.py](../../../examples/cable_3d_static/evidence.py) reads the file and turns
every take into one experiment. Each take is its own acquisition group, because the
cable was re-clamped between takes.

## Run the example

The example needs only the core package and NumPy. Install the package and check the
archived run first:

```bash
pip install -e .
python -m examples.cable_3d_static.verify    # about 10 s; CI runs it
```

`verify` rebuilds the calibration from the bundled files, requires the identities of the
archived run, and re-simulates every take at the archived candidate.

Then run the calibration:

```bash
# build only, no simulation
python -m examples.cable_3d_static.run --workers 8 --workspace RUNS
# calibrate
python -m examples.cable_3d_static.run --workers 8 --workspace RUNS --run
```

`--dataset`, `--baseline` and `--thresholds` select other input files. The defaults are
the bundled data and the files in
[configs/](../../../examples/cable_3d_static/configs/). Use `--workers` up to the number
of CPU cores: one episode takes 0.05 to 1 s of single-threaded NumPy.

| Requirement | Value used in the example |
|---|---|
| Operating system | Linux x86_64 |
| Python | 3.12 (3.11 or later) |
| NumPy | 2.5 |
| CPU | x86_64, 8 workers |
| Optimizer | `LevenbergMarquardt` |
| Run time | 246 s, 18 780 episodes |

To fit your own cable, change these values:

| Where | Change it when |
|---|---|
| `--dataset` | Always: your takes, in the format above |
| `FIXED` in [run.py](../../../examples/cable_3d_static/run.py) | Always: `linear_density` from your measurements, and `tip_extension` |
| [configs/baseline.json](../../../examples/cable_3d_static/configs/baseline.json) | Always: the starting point of the search, see below |
| `parameter_space` in run.py | Your cable is much stiffer or softer, or more curved |
| `DEFAULT_CONFIG` in [asset.py](../../../examples/cable_3d_static/asset.py) | Your marker layout differs: `curvature_knots_mm`, `bar_slots`. Your clamp needs other priors: `boundary_prior` |
| `DISCRETIZATION` in run.py | Your marker spacing differs |
| [configs/thresholds.json](../../../examples/cable_3d_static/configs/thresholds.json) | You need a stricter or looser acceptance |

`LevenbergMarquardt` is a local method, so the baseline must be close to the solution.
The baseline of the example is the result of an earlier development run of the same case,
which started from an exploratory fit made outside this repository;
`configs/baseline.json` records its source. The example has no tool that makes a first
baseline for a new cable.

## Interpret the results

A run prints its result and writes a run directory. The
[quick start](../../quickstart.md#understand-the-result) explains the result fields and
the files.

Every take contributes three kinds of residuals: the tracked marker positions (scale
1.5 mm), the bar directions (scale 5°) and the four boundary priors. The objective is the
sum of the squared scaled residuals over all takes, divided by the number of residuals.

Read the result in this order:

1. **Acceptance.** `accepted` means that the fit passed the numerical, identifiability,
   training and validation checks. The example ends with `candidate_space_exhausted`:
   no Levenberg–Marquardt step lowered the objective further.
2. **Numerical qualification.** The run solves three candidates again with 4 segments
   per marker interval and with tighter tolerances. No marker coordinate may move by
   more than 0.5 mm. In the example the largest change was 0.27 mm.
3. **Identifiability.** All 31 parameters must be identifiable. In the example the rank
   is 31 of 31, and the smallest singular value is 0.058 against a threshold of 0.0059.
4. **Training retest.** Each training take must have a point RMS of at most 6 mm and no
   point error above 15 mm. In the example the median take has 2.2 mm, the worst 4.0 mm,
   and the worst point 8.6 mm.
5. **Validation.** Each 0.40 m take is predicted with the roll from its twist bars only,
   and must have a point RMS of at most 30 mm and no point error above 50 mm. In the
   example the takes have 3.5 to 25.2 mm (median 10.2 mm), and the worst point is
   45.8 mm.

```{note}
The thresholds of the example are provisional. They were set after an exploratory
analysis of the same takes, including the 0.40 m takes, so the validation is a
consistency check and not a blind test. Review them before you rely on the acceptance.
```

The result of the example:

| Quantity | Value |
|---|---|
| Bending rigidity B | 3.56e-3 N m² |
| Twisting rigidity C | 1.69e-3 N m² (C/B = 0.47) |
| Rest curvature at the knots | 2 to 6 1/m |
| Clamp axis | yaw −1.06°, pitch −1.44° |
| Training, point RMS per take | 2.2 mm median, 4.0 mm worst |
| Validation at 0.40 m, point RMS per take | 0°: 8.5 to 13.7 mm. 90°: 5.6 to 13.1 mm. 180°: 12.8 to 25.2 mm. 270°: 3.5 to 4.5 mm |

![For the first 0.50 m take at each roll: the measured markers, the fitted shape under gravity and the gravity-free shape at the same clamp, side view](images/static-cable-fit-050.png)

![The 0.40 m validation takes: measured markers and the shape predicted with the roll from the twist bars, side view and end view from the tip. The prediction is closest at 270° and furthest at 180°.](images/static-cable-validation.png)

Look at the shapes, not only at the numbers. These patterns point to a cause:

| Pattern | Where to look |
|---|---|
| The model leaves the clamp in another direction than the markers, in every take | The clamp axis, or the marker nearest the clamp |
| The fitted gaps of one free length all differ from the nominal gap by the same amount | The free length. In the example, the fitted 0.30 m gaps are about 10 mm longer than nominal at every roll; the free length may have been about 0.31 m. |
| The roll corrections of one free length share a constant | The roll mark, or a rest twist that the model does not have |
| A validation take is right near the clamp and wrong toward the tip | The exit tilt, which the validation does not fit |
| A take looks like the takes of another condition | The label of the capture file |

Problems seen while the example was made:

| Symptom | Cause | Fix |
|---|---|---|
| A rest-twist field ran to its bound at the tip and alternated by about ±3 rad/m between bars | The rest twist cannot be told apart from the mounting of the bars | Fit the bar mounting angles instead of a rest twist |
| Boundary fits did not converge, and refinements moved anchor shapes beyond the numerical gate | Rest-curvature bounds of ± 3 1/m put the analysis anchors far from the data | Bounds of ± 2 1/m |
| A development run ended with a curvature knot on its bound | The bounds were not centered on the solution | Re-center the bounds on the candidate and run again |
| Two capture files of different conditions have the same SHA-256 | One recording filed under two labels | Keep the copy whose shape matches its condition, and record the other in `excluded` |

## Use the result

An accepted run writes `candidate_asset.json`. The fitted values are valid for this
cable in this clamp, for settled shapes, and for the rest-curvature knots and the
discretization of the example.

Compute the shape the cable takes without gravity, which is its rest shape, for any
exported candidate:

```bash
python -m examples.cable_3d_static.gravity_free --candidate RUNS/<run>/candidate_asset.json --output SHAPES.json
```

![The gravity-free shape of the calibrated cable for free lengths of 0.10 to 0.50 m, side and top views in the clamp frame](images/static-cable-gravity-free.png)

Each free length clamps a different material point, so the shapes differ beyond their
length. Without gravity the tip of a 0.50 m free length sits 365 mm off the clamp axis.

To run the result in Newton, use the deployment check. It builds Newton `SolverVBD`
rods with the same segments, rest shape, stiffness and weight, and compares them with
the reference rod. `--shapes` is the output of `gravity_free`; without `--candidate`
and `--shapes` the check runs the archived candidate. It needs the `newton` and `cable`
extras and a CUDA device:

```bash
pip install -e ".[newton,cable]"
python -m examples.cable_3d_static.newton_check --candidate RUNS/<run>/candidate_asset.json \
    --shapes SHAPES.json --device cuda:0 --output CHECK.json
```

| Requirement | Value used in the example |
|---|---|
| Newton | Commit `d37f4d3` |
| Warp | 1.17.0, float32 |
| GPU | One CUDA GPU, about 7 minutes for both time steps |
| Result | The gravity-free shapes agree to 2e-8 m. Under gravity, Newton stays within 5.4 mm point RMS of the reference rod, and the difference depends on the time step. |

The check is recorded, not a gate. It does not change the fit.

The result does not cover motion. The cable is viscoelastic, so its stiffness in fast
motion is higher than the settled B and C. A dynamic calibration needs recordings of
the cable in motion and a model with viscoelasticity.

## Reference data

The 60 processed takes of the example are bundled in
[data/static_shapes.json](../../../examples/cable_3d_static/data/static_shapes.json).
The raw capture files are not bundled; every record names its source file and the
SHA-256 of that file. The archived run, its candidate and the gravity-free shapes are in
[archive/](../../../examples/cable_3d_static/archive/).
