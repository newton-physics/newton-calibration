<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# 3D cable calibration: statics (S2) and release dynamics (S3)

[Repository](../../README.md) · [Specification and decision record](TUNING-SPEC.md)

This example calibrates a clamped 3D cable model against motion-capture measurements of one network
cable. Stage S2 fits the static shapes of a roll scan; stage S3 fits the motion after the cable is
lifted by hand and released. Both stages run the common `Tuning` lifecycle (baseline, numerical
qualification, sensitivity, identifiability, search, training retest, numerical retest) with
case-specific members. Every decision, failed run and its cause is recorded in
[TUNING-SPEC.md](TUNING-SPEC.md); this page describes the case, how to run it and what it shows.

**The S2 result is an equivalent model for this cable and this clamp, not a transferable material
constant.** Its forward model is an independent float64 reference rod: Newton `SolverVBD` did not
reach qualified statics for this cable at practical cost, and it has no multi-branch viscoelastic rod
for S3. Newton is run at the fitted parameters as a recorded deployment check, not as a gate.

## 1. Experiment

| Item | Value |
|---|---|
| Cable | 1.405 m, Ø 5.40 mm, 41.82 g (0.02977 kg/m); tape bands about 29.5 mm apart |
| Clamp | Horizontal stand; free span toward −X of the motion-capture frame; Y up (gravity −Y) |
| Card EXP-01 | Free lengths 0.30, 0.40 and 0.50 m × rolls 0°, 90°, 180°, 270° × 3 repeats; each repeat re-clamped |
| One take | Settled pre-lift shape, a hand lift and hold of a few seconds, release, free motion and creep |
| Capture | Unlabeled markers at 120 Hz; the bands are recovered as a chain from the clamp side |
| Split | 0.30 and 0.50 m are development data. The 0.40 m static shapes validated S2 and are bundled; the 0.40 m release segments stay sealed for S3 |

Raw captures and the processing scripts (marker chain extraction, ghost-point rejection, quiet
windows, lift and release detection) are not bundled. The processed files are, in
[`data/`](data/README.md); the factories read them by default (section 4).

**Status.** S2 passed its external validation on the 0.40 m static shapes. S3 passed its training
and numerical retests but is unvalidated, and it misses the 0.30 m damping (section 8). Both runs are
recorded as `unvalidated`, because validation is external to the Tuning.

## 2. Models

| File | Role |
|---|---|
| `geometry.py` | Rest-curvature field (k1, k2 linear between knots 0.1…0.5 m from the tip), clamp frame with roll and tilt, chain construction |
| `refrod.py` | Static reference rod: inextensible chain of rigid segments, strain log(q_parent⁻¹ q_child), energy (u − u0)ᵀ diag(EI, EI, GJ) (u − u0)/(2l), gravity; Newton's method on the exact Hessian (JAX, float64, CPU) with gravity continuation |
| `refrod_asset.py` | S2 `Asset`/`Environment` on the static reference rod |
| `refrod_dyn.py` | Dynamic reference rod: segment inertia and generalized Maxwell bending and twisting, a discrete variational integrator (potential at the midpoint; no numerical damping), and a quasi-static driver for the hand |
| `release.py` | One lift–hold–release: relaxed start, a stiff spring moves one band along its measured path, release from rest |
| `rod.py` | The same rest shape on Newton `SolverVBD` (float32, CUDA), for the deployment check |
| `lm.py` | Bounded Levenberg–Marquardt `Optimizer` with an active set: parameters on a bound that a step would push outward are held on that bound |

Material law of S3, per joint and strain component (bend, bend, twist):
M = C∞ e + Σ_b C_b (e − ε_b), dε_b/dt = (e − ε_b)/τ_b, with e = u − u0. C∞ is the S2 relaxed stiffness;
S3 fits a fast and a slow branch. Twisting uses the same relative spectrum scaled by the S2 twist
ratio.

## 3. Parameters

**S2** (`run.py`, 37 parameters):
- relaxed bending rigidity EI and twist ratio GJ/EI (log);
- rest curvature k1, k2 at five knots, each within ±4 1/m of its baseline;
- clamp tilt common to all takes: yaw about the vertical and pitch about the horizontal normal, ±5°;
- one clamp roll correction per take, ±25° (one take fixed at 0: a common roll shift equals a
  rotation of the curvature field).

Fixed: linear density, radius, gravity, the roll reference of the curvature field, and the distance
from the clamp face to the first tracked band, which follows the tip-band rule (free length minus the
longest tracked band arc at that length; as a free parameter it was not identifiable).

**S3** (`s3.py`, 4 parameters, log transform, everything from S2 frozen):

| Parameter | Bounds |
|---|---|
| fast branch stiffness | 5e-4 … 2e-2 N m² |
| fast branch relaxation time | 0.02 … 1 s |
| slow branch stiffness | 1e-4 … 1e-2 N m² |
| slow branch relaxation time | 1 … 30 s |

The relaxation-time ranges do not overlap, so the two branches cannot exchange roles.

## 4. Bundled files

| Path | Content |
|---|---|
| [`data/`](data/README.md) | Processed observations: the settled pre-lift shapes of every EXP-01 take at 0.30, 0.40 and 0.50 m (`static_shapes.json`), and the 0.30/0.50 m release trajectories with the detected lift and release (`release.npz`, `release.json`). Provenance, hashes and what is left out: [data/README.md](data/README.md) |
| `configs/` | Baselines (`source` and starting `parameters`) and approved thresholds (`approved_by_user: true`; there are no defaults) of S2 and S3 |
| `archive/s2`, `archive/s3` | The final runs: `candidate_asset.json`, `resolved.json` (configuration and identities; the experiment settings as a hash), `summary.json` (outcome, qualification, identifiability, retests); for S2 also `holdout.json`, the 0.40 m validation report |
| `archive/predictions.npz` | Predictions of both final candidates for every training take, as scored by the runs |
| `figures/release.png` | Regenerated by `python -m examples.cable_3d.figures` (needs matplotlib) |

Thresholds keys. S2: `take_point_rms_m`, `take_max_point_error_m`, `condition_point_rms_m` (0.40 m
mean shape). S3: `take_point_rms_m_030`, `take_point_rms_m_050` (per free length) and
`numerical_gate_m`.

Band slots: each chain step is one band pitch or, across an occluded band, two, so a band keeps its
index when a neighbour is hidden. The release is taken from the whole band chain (the outer bands
are often hidden by the hand during the hold), and the hand is represented by the farthest band
that stays visible through the hold.

## 5. Running

Install the extras and run from the repository root (the reference rods need JAX, Python 3.12 or
later):

```bash
uv sync --extra cma --extra cable --extra rod --extra dev
```

Check the archived results (CI runs both):

```bash
python -m examples.cable_3d.verify   # seconds, no simulation
python -m examples.cable_3d.replay   # a few minutes on CPU
```

`verify` rebuilds both stages from the bundled files and requires the template and evidence
identities recorded by the runs, re-scores the archived predictions (objective to 1e-12 relative,
per-take point errors to 1 nm), and checks the recorded qualification, identifiability, retests and
the S2 validation report. `replay` re-simulates the 12 static 0.40 m shapes at the recorded roll
corrections (metrics within 1 µm) and one 0.30 m release (trajectory within 10 µm of the archive).

S2 calibration on the reference rod (CPU, about 16 threads; `--run` starts the lifecycle, without it
the Tuning is only constructed; the inputs default to the bundled files):

```bash
python -m examples.cable_3d.run --solver reference --optimizer lm --threads 16 --workspace RUNS --run
```

External validation on the 0.40 m static shapes (material and shape frozen; only each take's roll is
refitted on a grid):

```bash
python -m examples.cable_3d.validate_holdout --run-dir RUNS/<S2 run> \
    --holdout examples/cable_3d/data/static_shapes.json \
    --thresholds examples/cable_3d/configs/s2-thresholds.json --length 0.40 --output HOLDOUT_REPORT.json
```

Newton deployment check (CUDA; a recorded diagnostic that never changes the result):

```bash
python -m examples.cable_3d.newton_check --run-dir RUNS/<S2 run> \
    --dataset examples/cable_3d/data/static_shapes.json --device cuda:0 \
    --holdout examples/cable_3d/data/static_shapes.json --holdout-report HOLDOUT_REPORT.json \
    --length 0.40 --output CHECK.json
```

S3 calibration (CPU; each simulation runs in a spawned worker pinned to one core; `--s2-run`
defaults to `archive/s2`):

```bash
python -m examples.cable_3d.s3 --workspace RUNS_S3 --workers 16 --run
```

Each run writes a new directory under the workspace with `resolved.json` (frozen configuration and
code identity), `run_state.json` (analysis reports, optimizer state, retests), one JSON per batch and,
when a candidate is selected, `candidate_asset.json` and `result.json`. Directories are never reused,
and the validation and check scripts refuse to overwrite an existing report.

Run time. S2 on 16 threads: about 40 minutes when the start is near the optimum, several hours from
far away. S3 at 5 mm segments: a 0.50 m release takes several minutes per core; a batch of five
candidates over 19 takes takes tens of minutes on 16 workers, and qualification with 2.5 mm
refinements several hours.

Thread use. JAX on CPU starts one thread per core in every process. Simulation workers must be
spawned (not forked) and pinned to one core each, as `s3.worker_pool` does; forked or unpinned
workers multiply threads by the core count.

## 6. Numerics and acceptance

| | S2 | S3 |
|---|---|---|
| Forward model | Static reference rod, 10 mm segments, relative torque tolerance 1e-9 | Dynamic reference rod, 5 mm segments, dt 0.5 ms, tolerance 1e-9, quasi-static step 0.05 s |
| Refinements | segment/2, tolerance/10 | dt/2, segment/2, quasi-static step/2 |
| Numerical gate | 0.5 mm per coordinate | from the thresholds file (1.0 mm in the recorded runs) |
| Observation | band positions relative to the first band, pre-lift shape | the same, 0–2 s after release at 60 Hz after a 20 Hz low-pass of both measurement and model; unseen bands masked |
| Training gate | per take point RMS and maximum point error | per take point RMS, limit per free length |
| Validation | external, `validate_holdout.py` | none yet (the 0.40 m release segments are not bundled and stay sealed) |

The Tuning receives no holdout data and therefore ends as `unvalidated` when every training-side
check passes; `run.training_side_passed` distinguishes that from a failed numerical retest.

## 7. Results

S2 (details and every run in [TUNING-SPEC.md](TUNING-SPEC.md)):

![Rotating views of measured and predicted settled shapes at 0.30, 0.40 and 0.50 m for four clamp rolls](figures/static-rolls.gif)

Each roll shows take 2 at all three lengths. The 0.40 m panel replays the final static consistency
check at the recorded roll correction for that take.

| Quantity | Value |
|---|---|
| Relaxed EI | 3.10e-3 N m² |
| GJ / EI | 0.64 |
| Clamp tilt | yaw −2.61°, pitch +0.59° |
| Training | 24 of 24 takes pass; worst 8.1 mm point RMS, 14.3 mm maximum |
| 0.40 m holdout, before the clamp tilt was added (blind) | passed; worst 15.7 mm RMS, 27.6 mm maximum |
| 0.40 m holdout, with the clamp tilt (seen before that change; consistency only) | passed; worst 12.6 mm RMS, 15.1 mm maximum |
| Newton SolverVBD, 10 mm, at the fitted parameters | within 4.4 mm RMS of the reference rod |

S3 (details in TUNING-SPEC.md):

![Synchronized 0.30 and 0.50 m releases with measured and predicted band positions above the corresponding distal-band height traces](figures/release-bands.gif)

Each panel shows the lower-median training take by 3D point RMS at its free length. The 0.30 m
model continues to oscillate after the measured swing has mostly decayed. Playback runs at half
speed, with missing measurements left blank. [Static height traces](figures/release.png).

| Quantity | Value |
|---|---|
| Fast branch | 7.16e-3 N m², τ 0.116 s |
| Slow branch | 2.16e-3 N m², τ 5.6 s |
| Training | 19 of 19 takes pass; 0.30 m 5.6–16.9 mm (limit 17), 0.50 m 10.3–26.4 mm (limit 34) point RMS, 0–2 s |
| Numerics at the final point | dt/2 0.44, segment/2 0.06, quasi-static step/2 0.77 mm (gate 1.0 mm) |
| Swing frequency, model / measured (median) | 4.07 / 3.75 Hz at 0.30 m, 1.76 / 1.65 Hz at 0.50 m |
| Damping ratio, model / measured (median) | 0.069 / 0.173 at 0.30 m, 0.46 / 0.34 at 0.50 m |

Before any fit, the static stiffness plus the creep-derived slow branch and a fast branch of about
4.3e-3 N m² reproduced the 0.30 m releases to 5–13 mm RMS and the 0.50 m releases to 21–42 mm.

Added release experiments (second session, 2026-12-03; not used in the fit and not bundled): lift
amplitude series at 0.30 and 0.50 m, thread-cut releases and clamp-motion takes, 30 of 36 takes usable.
At 0.30 m the measured damping ratio is 0.14–0.17 at every lift from 20 to 200 mm and after thread cuts
as after hand releases, and the cable next to the clamp shows no motion at the swing frequency that
matters. The 0.30 m swings of that session are 8–10 % faster than the EXP-01 ones, at or above the
model. Details, deviations from the plan and excluded takes:
[TUNING-SPEC.md](TUNING-SPEC.md#added-release-experiments-recorded-2026-12-03-checked-2026-12-07).

## 8. Limitations

- **Per-length roll constant.** The fitted roll corrections carry a constant per free length (about
  −1°, −13° and −7° at 0.30, 0.40 and 0.50 m). With isotropic bending a rest twist or an imperfect roll
  mark produces exactly this; the model cannot predict it for a new free length, so a deployment at
  another length needs that roll measured or refitted.
- **Unexplained 0.50 m term.** A roll correction varying as sin(roll), about −10° at 0.50 m, remains.
  Rest twist, a length-dependent twist ratio, clamp yielding and memory between takes were tested and
  do not explain it.
- **Memory between takes.** Part of the deformation a lift leaves is still present at the next take,
  also after re-clamping; it is longer than the seconds-scale creep branch. The first take of each
  condition differs most.
- **Damping.** The fitted S3 model under-damps the 0.30 m swings (damping ratio 0.07 against 0.17
  measured; still 0.07 against 0.15 after correcting the release timing); the training gate is on
  position error and passes regardless. Added experiments rule out the lift amplitude, the hand
  release and clamp motion as causes: the gap belongs to the material model. A friction (Jenkins)
  branch, air drag and a third Maxwell branch were tested and do not fix it.
- **Frequency and free length.** At 0.30 m the model swings about 8 % faster than the EXP-01 takes
  (12 % after the release-timing correction), while a second clamping swings 8–10 % faster than those
  takes, at or above the model. The effective free length or the clamp stiffness differs between
  clampings, and the free length was not measured in either session.
- **Release timing.** For the large-lift 0.30 m takes the model fits best when released 30–40 ms
  later than the detected release; the hand does not let go instantly.
- **Newton.** SolverVBD statics depend on iterations and step size for this cable, and the pinned
  Newton has no multi-branch Maxwell rod; Newton results are diagnostics only.
- **Clamp azimuth.** The fitted yaw is about twice what the near-clamp bands show; it may absorb more
  than the clamp orientation. A direct measurement of the clamp azimuth would settle it; it has not
  been recorded yet.
