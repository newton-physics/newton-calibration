<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Static 3D cable: the gravity-free shape from roll-scan statics

[Repository](../../README.md) · [Bundled evidence](data/README.md)

A cable hanging from a clamp shows its rest shape bent by its own weight. One settled shape cannot
tell the two apart: a soft, straight cable and a stiff, curved one can hang the same way. Turning the
clamp about its axis separates them, because the rest curvature turns with the cable while gravity
stays vertical. This example fits a rod model to the settled shapes of one network cable at five free
lengths and four clamp rolls with the common `Tuning` lifecycle, and then computes the shape the
cable takes without gravity: its rest shape.

The EXP-01 statics of this cable were fitted before in a separate static calibration, called S2
below, which is not part of this repository. This case adds the paper twist bars and the short
cantilevers (EXP-03B), fits the clamp of every take, and reports the gravity-free shape (section 7
compares the two).

**Result.** The run is `accepted` against provisional gates (section 6): bending rigidity
3.56e-3 N m², twisting rigidity 1.69e-3 N m², and a rest curvature of 2–6 1/m along the tracked
0.48 m. Without gravity the tip of a 0.50 m free length would sit 365 mm off the clamp axis; gravity
moves it by 150–530 mm depending on the roll. The fitted model is an equivalent static model for this
cable and this clamp, not a material constant. On Newton `SolverVBD` rods the candidate reproduces the
gravity-free shapes exactly and the shapes under gravity within 5.4 mm RMS (section 7).

![Gravity-free shape of the calibrated cable for free lengths of 0.10 to 0.50 m, side and top views in the clamp frame](figures/natural_shapes.png)

## 1. Experiment

| Item | Value |
|---|---|
| Cable | 1.405 m, Ø 5.4 mm, 41.82 g (0.02977 kg/m); tape markers about 30 mm apart along the centreline; paper twist bars (about 90 mm) across it at every third marker. The diameter does not enter the static model |
| Clamp | Horizontal stand; free span toward −X of the motion-capture frame; Y up (gravity −Y) |
| EXP-01 | Free lengths 0.30, 0.40, 0.50 m × rolls 0°, 90°, 180°, 270° × 3 repeats, re-clamped for each repeat; the settled shape before a hand lift |
| EXP-03B | Free lengths 0.10, 0.15 m × the same rolls × 3 repeats; settled shapes only |
| Capture | Unlabeled markers at 120 Hz; static windows, centreline chains and bars processed outside this repository ([data/README.md](data/README.md)) |
| Split | Training: 0.10, 0.15, 0.30 and 0.50 m (48 takes). Validation: 0.40 m (12 takes), as in S2 |

The mass of the markers and paper bars is neglected. Raw captures are not bundled; every record names
its source file and that file's SHA-256.

## 2. Model

| File | Role |
|---|---|
| `rod.py` | Static discrete Kirchhoff rod: inextensible chain of straight segments; Darboux vector per node over its Voronoi length; K (ω − ω0) = m with K = diag(B, B, C) and m the moment of the weight beyond the node; Newton's method with a load ramp from the rest shape (NumPy, float64) |
| `model.py` | One take: segments between the tracked markers (measured chords), the clamp frame and per-take boundary, observations, the boundary fit and the gravity-free shapes |
| `evidence.py` | Experiments and settings from `data/static_shapes.json` |
| `asset.py` | `Asset` and `Environment`; episodes run in spawned worker processes |
| `validation.py` | Per-take gates on the marker positions |
| `run.py` | Tuning factory and CLI; the optimizer is the package's bounded `LevenbergMarquardt` |
| `newton_check.py` | Deployment check: the candidate on Newton `SolverVBD` rods (`ModelBuilder.add_rod`, float32, CUDA) against the reference rod; recorded, not a gate |
| `gravity_free.py`, `archive.py`, `verify.py`, `figures.py` | Gravity-free shapes of a candidate, archive of a run, archive check, README figures |

Material coordinate: σ is the arc length from the tracked marker nearest the free tip (slot 0) toward
the clamp. The markers are fixed on the cable, so σ names the same material point at every free
length, and one rest curvature field serves all takes.

**Rest shape.** The rest Darboux vector is (k1(σ), k2(σ), 0), piecewise linear between knots every
60 mm from σ = 0 to 480 mm and constant beyond. There is no rest twist: with isotropic bending a rest
twist only relates the material frame to the bars, so it cannot be told apart from the bar mounting
angles and, between clamp points of different free lengths, from the roll corrections. The mounting
angle of each bar slot is fitted instead.

**Clamp.** A clamp point and a clamp axis (−X turned by a yaw and a pitch) common to all takes. Each
take has its own boundary b = (roll correction, gap, tilt1, tilt2): the roll about the axis beyond the
nominal roll, the arc from the effective clamp point to the first tracked marker, and two exit tilts.
The cable was re-clamped for every take, so b belongs to the take.

**Boundary in the episodes.** b is not a search parameter. In each episode the environment fits b of
its take:

- training takes (`profile`): b minimizes the take's normalized squared residuals plus Gaussian priors
  (roll 0 ± 20°, gap nominal ± 5 mm, tilts 0 ± 3°). The prior terms are observation channels with
  reference 0, so the objective of the search is the joint objective over the material parameters and
  all b, with b profiled out;
- validation takes (`bars`): only the roll correction is fitted, to the bar directions; the gap is
  nominal and the tilts are zero. The marker positions are then predicted.

The first equilibrium of a fit is reached by ramping gravity from the rest shape, the loading path of
the experiment; later solves continue from the current equilibrium, so a fit follows one equilibrium
branch. For rest shapes far from the measured ones the 0.50 m cable has several branches; at the
candidate every fitted equilibrium is the one reached from the rest shape (checked by `verify`).

**Observation**, per take at time 0: the tracked marker positions (scale 1.5 mm), the bar directions as
unit vectors normal to the measured tangent (scale 5°) and the four normalized prior terms. Each
experiment is weighted by its channel count.

## 3. Parameters

31 search parameters (`run.py`), bounds around the baseline (`configs/baseline.json`):

| Parameter | Count | Bounds |
|---|---|---|
| `bending_rigidity` (log) | 1 | 2.5e-3 … 8e-3 N m² |
| `twist_ratio` = C/B (log) | 1 | 0.2 … 2 |
| `k1_000` … `k1_480`, `k2_000` … `k2_480` | 18 | baseline ± 2 1/m |
| `bar_01_deg` … `bar_16_deg` (mounting angles) | 6 | baseline ± 20° |
| `clamp_x`, `clamp_y`, `clamp_z` | 3 | baseline ± 15 mm |
| `clamp_yaw_deg`, `clamp_pitch_deg` | 2 | baseline ± 6° |

Fixed: line density 0.04182/1.405 kg/m, gravity 9.81 m/s², and 2 mm of cable beyond the tip marker.
The nominal gap of a take is its free length minus the arc of its first tracked marker minus that
2 mm, at least 1 mm.

The bounds also set the analysis anchors (a quarter and three quarters of every range at once). With
± 3 1/m on the curvature knots (tried with an earlier rest-twist variant of the model) the 0.50 m
shapes at the anchors were so far from the measurements that twelve boundary fits did not converge and
the refinements moved anchor shapes by 1.3 mm, beyond the numerical gate.

**Baseline.** The rest curvature, stiffnesses and clamp of an exploratory fit of the same takes made
outside this repository (30 mm curvature knots with a smoothness prior and a rest-twist field),
projected onto these knots, and the mean measured bar angles. A development run of this case from
that baseline (on 59 takes, before the 0.50 m copy of Take_099 was added) lowered the objective from
0.965 to 0.776 in six iterations and ended with `k1_480` on a bound and `bar_07_deg` near one; the
bounds were re-centred on its candidate, which is the baseline of the archived run.

## 4. Bundled files

| Path | Content |
|---|---|
| [`data/`](data/README.md) | `static_shapes.json`: processed settled shapes of the 60 takes, with the twist bars; provenance, hashes and the relation to the earlier processing in its README |
| `configs/baseline.json` | Baseline parameters and their source |
| `configs/thresholds.json` | Per-take gates for the training retest and the validation |
| `archive/candidate_asset.json` | The exported candidate of the archived run |
| `archive/summary.json` | Outcome, identities, numerical qualification, identifiability, per-take retest and validation errors |
| `archive/gravity_free.json` | Gravity-free shapes of the candidate: per free length in the clamp frame, and per take (measured, under gravity, gravity-free) in the motion-capture frame |
| `archive/newton_check.json` | The Newton deployment check of the candidate: readback, versions, device, numerics and per-take differences |
| `figures/` | Regenerated by `python -m examples.cable_3d_static.figures` (needs matplotlib) |

## 5. Running

From the repository root, with NumPy (Python 3.11 or later):

```bash
python -m examples.cable_3d_static.verify   # manual archive check, about 10 s on one core
python -m unittest examples.cable_3d_static.tests  # manual tests; Newton test needs newton/cable extras
```

This example is still under development. Its archive verification and tests are run manually,
outside CI, until the model and evidence are ready to freeze.

`verify` checks that the bundled data have the hash of the archived run, rebuilds the Tuning and
requires the run's template, evidence, evaluation and baseline-asset identities, re-simulates every
take at the candidate and compares the shapes under gravity and without it and the per-take errors of
the training retest and the validation with the archive (1e-6 m), and checks that every fitted
equilibrium is the one reached from the rest shape.

Calibration (`--run` starts the lifecycle; without it the Tuning is only constructed):

```bash
python -m examples.cable_3d_static.run --workers 30 --workspace RUNS --run
```

Gravity-free shapes of any exported candidate, and the archive of a run:

```bash
python -m examples.cable_3d_static.gravity_free --candidate RUNS/<run>/candidate_asset.json --output SHAPES.json
python -m examples.cable_3d_static.archive --run-dir RUNS/<run> --output-dir ARCHIVE
```

Each run writes a new directory with `resolved.json`, `run_state.json`, one JSON per batch and, for a
selected candidate, `candidate_asset.json` and `result.json`. Use `--workers` up to the number of
cores: an episode is 0.05–1 s of single-threaded NumPy, and the workers set one BLAS thread each.

Newton deployment check (needs the `newton` and `cable` extras and a CUDA device; about 7 minutes for
both time steps on one GPU; refuses to overwrite a report):

```bash
python -m examples.cable_3d_static.newton_check --device cuda:0 --output CHECK.json
```

## 6. Numerics and acceptance

| Item | Setting |
|---|---|
| Discretization | 2 segments per marker interval (about 15 mm) |
| Equilibrium | largest nodal residual 1e-10 1/m |
| Boundary fit | converged when no value moves by 1e-7 of its scale (20°, 5 mm, 3°) |
| Refinements | 4 segments per interval; tolerances 1e-12 and 1e-9 |
| Numerical gate | 0.5 mm per marker coordinate |
| Training gate, per take | point RMS ≤ 6 mm, largest point error ≤ 15 mm |
| Validation gate, per take | point RMS ≤ 30 mm, largest point error ≤ 50 mm |

The gates in `configs/thresholds.json` are provisional. They were set after the exploratory analysis
of the same takes, including the 0.40 m takes, so the validation is a consistency check, not a blind
test. Review them before relying on the acceptance.

## 7. Results

The archived run (`archive/summary.json`) took 246 s with 8 workers on an x86_64 CPU (Python 3.12,
NumPy 2.5); 18 780 episodes.

| Quantity | Value |
|---|---|
| Outcome | `accepted` (search stopped when no step lowered the objective) |
| Numerical qualification | largest change 0.27 mm (4 segments per interval) and 1e-4 mm (tolerances) at the three anchors; gate 0.5 mm |
| Identifiability | rank 31 of 31; smallest singular value 0.058 against the threshold 0.0059 (local, three anchors) |
| Bending rigidity B | 3.56e-3 N m² |
| Twisting rigidity C | 1.69e-3 N m² (C/B = 0.47) |
| Clamp axis | yaw −1.06°, pitch −1.44° |
| Bar mounting angles | −98°, −101°, −98°, −96°, −87°, −88° at slots 1, 4, 7, 10, 13, 16 |
| Rest curvature \|k\| at the knots | 4.5, 2.6, 2.0, 4.6, 3.0, 5.6, 5.6, 3.6, 4.5 1/m at σ = 0, 60, …, 480 mm |
| Training retest, point RMS per take | median 2.2 mm, worst 4.0 mm; worst point 8.6 mm (all 48 pass) |
| Validation at 0.40 m, point RMS per take | 3.5–25.2 mm, median 10.2 mm; worst point 45.8 mm (all 12 pass) |
| Numerical retest at the candidate | 0.15 mm (4 segments per interval) |

Validation per roll (three takes each, point RMS): 0° 8.5–13.7 mm, 90° 5.6–13.1 mm, 180° 12.8–25.2 mm,
270° 3.5–4.5 mm. The profiled exit tilts of the training takes reach 4.9°; 3° at the clamp alone moves
a 0.40 m tip by about 20 mm, and the validation has no tilt.

**Compared with S2.** S2 fits B = 3.10e-3 N m² and C/B = 0.64 to the 0.30 and
0.50 m EXP-01 band positions relative to the first band, with a roll correction per take as a search
parameter, one clamp tilt common to all takes, the clamp distance from a rule, curvature knots every
0.1 m and no bars; its worst 0.40 m validation take has 12.6 mm point RMS after refitting the roll of
each condition. Here the bars, the short cantilevers and a full clamp boundary per take enter, and the
0.40 m positions are predicted with the roll taken from the bars only. The two are different
equivalent models of the same cable; their bending rigidities differ by 15 %.

**Gravity-free shape** (`archive/gravity_free.json`, figure above). Tip marker in the clamp frame (clamp
at the origin, axis −X, d1 = +Y at the clamp):

| Free length | x | y | z | Off the axis |
|---|---|---|---|---|
| 0.10 m | −97 mm | −9 mm | −6 mm | 11 mm |
| 0.15 m | −145 mm | −20 mm | −16 mm | 26 mm |
| 0.30 m | −252 mm | −72 mm | −119 mm | 139 mm |
| 0.40 m | −247 mm | −135 mm | −233 mm | 270 mm |
| 0.50 m | −220 mm | −170 mm | −323 mm | 365 mm |

The shapes differ beyond their length because each free length clamps a different material point.
With the clamp at a nominal roll of 0 the takes sat on average this far from d1 = +Y (mean fitted roll
correction): 0.7°, 12.0°, −4.4°, −14.0° and −8.4° at 0.10 to 0.50 m. Rotate a shape about the clamp
axis by that angle to compare it with those takes.

Under gravity at the same clamp, the tip marker moves by 1 mm at 0.10 m, 4–5 mm at 0.15 m, 69–96 mm at
0.30 m, 133–277 mm at 0.40 m and 149–529 mm at 0.50 m:

![For the first 0.50 m take at each roll: measured markers, the fitted shape under gravity and the gravity-free shape at the same clamp, side view](figures/takes_050.png)

**Newton deployment check** (`archive/newton_check.json`). Every take at the candidate and its fitted
boundary, on a Newton rod with the same segments (3 per marker interval, about 10 mm), rest shape,
stiffness and weight as the reference rod, relaxed from the reference equilibrium with dt 0.25 ms,
80 iterations and 9 s of settling with velocity resets every 0.25 s, and again with half the time
step. Newton 1.6.0.dev0 (`d37f4d3`), Warp 1.17.0, float32, one NVIDIA RTX 5880 Ada (48 GB virtual
GPU).

| | Newton − reference, point RMS (worst point) | Newton − measured | Reference − measured |
|---|---|---|---|
| 0.10 m | 0.01 mm (0.02) | 1.7–2.6 mm | 1.7–2.6 mm |
| 0.15 m | 0.02–0.04 mm (0.06) | 1.3–4.0 mm | 1.3–4.0 mm |
| 0.30 m | 0.4–1.6 mm (2.9) | 1.8–3.1 mm | 1.7–3.1 mm |
| 0.40 m (boundary profiled, not predicted) | 1.2–3.3 mm (6.1) | 2.3–4.6 mm | 2.0–3.8 mm |
| 0.50 m | 2.4–5.4 mm (9.3) | 2.7–5.6 mm | 1.5–3.5 mm |

The readback matches the requested rods to 3e-7 (stiffness, line density, the cached rest curvature
and the clamp frames), and without gravity the Newton rods hold the gravity-free shapes to 2e-8 m:
SolverVBD caches its rest shape from the construction pose, which is the gravity-free shape. All 60
takes settle (drift below 0.5 mm per block). With half the time step 59 settle: one 0.40 m take at
roll 180° still drifts 0.65 mm in its last block, and the worst 0.40 m gap grows from 3.3 to 4.3 mm.
With half the step the 0.50 m gaps become 1.2–4.4 mm: at roll 90° they shrink (worst 5.4 to 3.3 mm),
at roll 180° they stay at 4.1–4.4 mm. The check does not separate Newton's convergence from the difference
between the two discretizations (DER bending and twist measures in SolverVBD, rotation vectors in the
reference rod); it does not change the fit. The cables are built with their clamp point at the world origin; built at their motion-capture positions
(clamp about 0.54 m from the origin), the same rods settled up to 70 mm from the reference at 0.30 m.

**Model decisions during development.**

- A rest-twist field (knots every 90 mm) in place of the mounting angles: its knot at the tip was the
  least identifiable direction and ran to its bound, and the field alternated by about ±3 rad/m between
  bars, the pattern of bar mounting differences. It was replaced by the mounting angles (section 2).
- Rest-curvature bounds of ± 3 1/m: boundary fits failed and numerical qualification would fail at the
  anchors (section 3).

## 8. Limitations

- **Equivalent static model.** Linear elastic, isotropic, inextensible; B and C are the settled
  (relaxed) response of this cable in this clamp. The cable is viscoelastic, so release dynamics need
  their own model and stiffness.
- **Clamp boundary.** The training takes fit four boundary values each, with priors. A prediction for a
  new clamping inherits the unknown exit tilt and gap: 3.5–25 mm point RMS at 0.40 m.
- **Rest curvature resolution.** Knots every 60 mm; shorter features are not resolved. Beyond the
  tracked arc (σ > 477 mm, the last 2 cm before the clamp at 0.50 m) the field is constant
  extrapolation.
- **Gap.** Some 0.15 m takes put the effective clamp point on the lower gap bound (0.2 mm from the first
  tracked marker). At 0.30 m the fitted gaps are about 10 mm longer than nominal at every roll: the
  free length may have been about 0.31 m.
- **Roll.** The fitted roll corrections carry a constant per free length (above), as S2 also finds. A
  rest twist or an imperfect roll mark produces this; a deployment at another length needs the roll
  measured, for example from a bar.
- **Gates.** Provisional and not blind (section 6).
- **Forward model.** The calibration and the gravity-free shapes use the NumPy reference rod in this
  directory, not the JAX reference rod of S2 (no JAX needed); for a straight 0.5 m cantilever the two
  agree to 0.01 mm. Newton runs only in the recorded deployment check: under gravity its statics stay
  within 5.4 mm RMS of the reference but depend on the time step. CI does not run this example.
  The manual Newton test runs one 0.10 m take on the CPU with 0.5 s of settling.
