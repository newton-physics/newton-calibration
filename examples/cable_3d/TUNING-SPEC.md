<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# 3D cable, stage S2: static shapes — specification and decision record

Reading notes. This is a dated record: later sections supersede earlier ones. The scope below is the
initial plan; the forward model was later replaced by a float64 reference rod (Newton became a
deployment check), and stage S3 (release dynamics) was added. Commit hashes identify the code of
each run in the case's development history before it was rebased for submission; the archived runs
in `archive/` are identified by their template and evidence identities, which `verify.py` checks.
The processing report cited in a few places is not bundled; the numbers used are quoted here.

## Scope

Fit equivalent parameters of a clamped 3D Newton `SolverVBD` rod (10 mm segments, float32) to
static cantilever shapes of one network cable: relaxed bending rigidity, twist ratio, a
rest-curvature field and per-condition clamp roll corrections. The result is model-specific; it is
not a transferable material constant. Viscoelastic stages (release dynamics, creep) are outside this
case: the pinned Newton has no multi-branch Maxwell rod.

## Facts and assumptions

| Item | Value and source | Consequence |
|---|---|---|
| Cable | 1.405 m, Ø 5.40 mm, 41.82 g (measured) | Linear density 0.02977 kg/m, radius 2.7 mm, fixed |
| Clamp | Horizontal, fixed stand; free span toward −X of the motion-capture frame (experiment card; roll averages of short cantilevers within 0.5° of horizontal) | Clamp pitch and azimuth fixed |
| Roll | Card convention: positive roll is clockwise looking from the tip toward the clamp; the clamp may not hold roll exactly, and each repeat is re-clamped | One roll correction per take; one fixed to 0 because a common shift equals a change of curvature direction |
| Free end | Always the same tip; arc measured from the tip (card) | Rest curvature is a function of distance from the tip |
| First tracked band | Its distance from the clamp face is unknown | Fitted per length, bounded by free length minus tracked arc |
| Gravity | −Y of the motion-capture frame, 9.81 m/s² | Mocap vertical not independently checked |
| History | Pre-lift windows are not fully settled after previous takes; creep tails last seconds | Shapes carry a history spread of up to ~10 mm at 0.50 m |

## Evidence

- Development: card EXP-01 pre-lift shapes at 0.30 m and 0.50 m, four rolls, three repeats each
  (24 takes). One experiment and acquisition group per take (re-clamped between repeats).
- Observation: tape-band positions relative to the first tracked band, metres, 3 channels per band.
- Scale: 1 mm per coordinate, the measured marker-to-centreline scatter (0.4–1.2 mm). Repeat
  spread underestimates it because the scatter repeats between takes.
- Holdout: card EXP-01 at 0.40 m, sealed by the card for final validation. The Tuning does not
  receive it. The 0.40 m roll 0 take 1 slot is a naming conflict (bytes identical to a 0.50 m
  take) and is excluded; that recording is not in the delivery.
- Processing (chain extraction, ghost-marker rejection, quiet windows) happens outside this
  repository; the factory takes the processed JSON path.

## Model

- Rest strain of joint i: rotation vector k(σᵢ)·lᵢ in the parent frame, k = (k1, k2, 0) linear between
  knots at σ = 0.1, 0.2, …, 0.5 m from the tip and constant over the last 0.1 m; lᵢ = h/2 for the clamp
  joint, h otherwise; zero rest twist.
  σᵢ is the distance from the tip to the centre of joint i's dual cell (h/4 and i·h from the clamp face).
  An earlier version sampled at the child-segment midpoint; that shifted the field by h/2 and made
  the rest shape converge only at first order (fixed with a regression test).
- Forward model for the formal fit: float64 reference rod (`refrod.py`). Inextensible rigid-segment
  Kirchhoff rod; strain u = log(q_parent⁻¹ q_child); energy (u − u0)ᵀ diag(EI, EI, GJ) (u − u0) / (2l);
  gravity on segment centres. Static equilibrium by Newton's method on the exact Hessian (JAX),
  gravity continuation and line search. No settling, damping or drift gate.
- Branch selection: every solve starts from the unloaded rest shape and ramps gravity in 12 stages.
  Some parameter points have two stable equilibria (0.50 m roll 90 at EI 1.8e-3, GJ/EI 0.23: tips
  0.2 m apart). An earlier version warm-started from other candidates' solutions, which made the
  branch depend on solve order; the second reference run failed qualification on that (182 mm at one
  probe point) and the warm start was removed. The measured shapes do not choose the branch.
- Newton SolverVBD model (`rod.py`, `--solver newton`): same rest-shape definition; joint stiffness
  EI/h and GJ/h (doubled at the clamp), stretch/shear 1e5 N/m; the adapter checks the solver's cached
  rest invariants against the requested shape. Statics relax from a measured-shape guess with
  numerical bend/twist damping and kinetic damping, then a drift gate.

## Parameters

Baseline: exploratory fit of the same reference rod to the same development data (dual-cell
sampling): EI 3.00e-3 N m², GJ/EI 0.64, RMS 5.34 mm; four starts agree.

| Name | Unit | Bounds | Transform |
|---|---|---|---|
| bending_rigidity | N m² | 1e-3 … 1e-2 | log |
| twist_ratio (GJ/EI) | 1 | 0.1 … 3 | log |
| k1_100 … k1_500, k2_100 … k2_500 (knot at 0.1 … 0.5 m) | 1/m | baseline ± 4 | linear |
| roll_<length>_<roll>_<take> for every take except 030_0_take1 (23) | deg | ± 25 | linear |

Fixed: linear density, radius, gravity, stretch stiffness, roll_reference_deg = −41.7 (curvature
direction convention from the short cantilevers), roll_030_0 = 0, and the clamp-to-first-band
distances d0_030 and d0_050 by the tip-band rule (free length − longest tracked arc of that length).

Parameter-space decision (user, 2026-11-18): the 23-parameter space was rank 21 of 23 at the
identifiability check (run 20261118T122402Z-f6c193cd, `inconclusive_parameters`). The three weakest
directions were d0_030 (column norm 0.25 % of the largest), the tip knots k1/k2 at 0 m (0.64 %,
0.65 %) and d0_050 (3.7 %); every exploratory fit had put d0 at its upper limit. Both d0 are now set
by the tip-band rule (the holdout already used it), and the tip knot is tied to the 0.1 m knot.

Roll decision (user, 2026-11-19): run 20261119T030146Z-b6616e92 (one roll per condition, LM)
converged to objective 26.31 (baseline 32.09) and ended `rejected_training`: 0.50 m roll 90 take 1 had
17.2 mm point RMS against the 17 mm limit; the other 23 takes passed. A scan of that condition's roll
showed its repeats preferring different angles (take 1 near −30°, takes 2 and 3 near −22.5°). Rolls are
now fitted per take with the same ±25° bound (kept, user decision); the holdout protocol fits one roll
per 0.40 m take accordingly. This was decided before any holdout result was computed. The large and
length-dependent roll offset at roll 90 (about −10° at 0.30 m, −22° to −30° at 0.50 m) may indicate
missing physics, for example rest twist; if the gate still fails at the bound, that is the next test.

## Numerics and qualification

Decision (user, 2026-11-18): fit with the reference rod; Newton at 10 mm is a recorded deployment
check at the fitted parameters, not a gate.

Reference rod: 10 mm segments, solver tolerance 1e-9. Refinements: segment/2 and tolerance/10;
gate 0.5 mm per coordinate. A first reference run used tolerance/100 (1e-11): the h/2 refinement
passed (≤ 0.20 mm), but one solve stalled at the float64 round-off floor (|grad| 3.2e-12 vs 3.0e-12)
and the run ended `rejected_numerics`. At 1e-10 every qualification solve converges and moves
≤ 2e-6 mm from 1e-9. Measured at the S2 optimum (0.50 m roll 90): successive differences
0.52 / 0.13 / 0.03 mm for 20 → 10 → 5 → 2.5 mm segments (second order).

Newton SolverVBD findings that led to the decision (float32, CUDA, one RTX 5880 Ada; corrected
sampling, three qualification points × eight conditions):
- 10 mm, iterations 160 → 320: 0.01–1.2 mm; 320 → 640: within 0.5 mm except 0.50 m roll 90
  (up to 4.3 mm at the optimum).
- 10 mm, dt 0.25 → 0.125 ms at 320 iterations (same 250 ms reset interval): 0.07–4.5 mm.
- 5 mm segments: not converged at 320 iterations (16–51 mm from the reference at 0.50 m).
- 20 mm segments: iterations 80 → 160 still 0.7–3.6 mm.
- Large steps (≥ 10 ms) lose bending stiffness. Settling 9 s → 18 s changes ≤ 0.45 mm.
- Cost at 320 iterations: one 8 × 16 generation ~9–10 min.
The first formal run (Newton, 80 iterations, gate 0.5 mm) ended `rejected_numerics` before search.

## Evaluation and acceptance

- Loss: squared error of normalized band coordinates, equal weight per take.
- Thresholds (approved before any holdout result; never loosened): per take point RMS ≤ 17 mm and
  maximum point error ≤ 32 mm; per condition mean-shape point RMS ≤ 11 mm. Basis: the worst
  development values of the reference-rod fit, rounded up.
- Training gate in the lifecycle uses the per-take limits.
- External holdout validation (`validate_holdout.py`): material and rest-shape parameters frozen;
  clamp distance by the tip-band rule; only the four per-condition roll corrections fitted; then the
  thresholds above.
- With no holdout in the Tuning, the lifecycle reports `unvalidated`; the CLI additionally requires
  the training retest and every numerical retest to pass.

## Budget

Optimizer: bounded Levenberg-Marquardt (`lm.py`), an ask/tell member driven by the unchanged
`Tuning.run()`. Each iteration is a Jacobian batch (current point plus one finite difference of 1e-3
per search coordinate, shortened or reversed at the bounds) and a step batch (Marquardt steps for 36
damping values from 1e-6 to 1e3). A physical parameter on a bound that the step would push outward is
placed exactly on that bound and held there, and the step is re-solved on the remaining subspace; it
is then kept inside the search box and the physical bounds by bisection, at least 1e-13 inside them. The best step is accepted if it lowers
the objective, otherwise the optimizer reports `exhausted` and the Decision stops. 36 candidates per
batch (35 parameters + 1); up to 60 batches (30 iterations) or 12 h.

Optimizer defects found in S2 runs, each fixed with a regression test that failed before the fix:
run 20261119T111953Z-b4c27fdf stopped before its first step because probes of length 1e-3 left the
bounds in both directions at a corner (0b57c83: shortened probes, pinned coordinates blocked); run
20261119T173003Z-a86bd4cc stopped after one step of length 1e-4 because roll_050_90_take1 sat on its
-25 deg bound and every step pushed it outward, so bisection cut every candidate to zero length with
the other directions unconverged (8fc5799: active bounds held in the step); run
20261119T175706Z-e668933b was stopped at iteration 2 (objective 26.31 → 21.97) because the held roll
sat 9.9e-13 beyond its bound, inside the check_bounds round-off, and the Tuning's batch decode rejected
3 of 36 step candidates, so a rejected Jacobian probe could have aborted the run (4420612: held
parameters exactly on the bound, candidates 1e-13 inside). None of these was a converged outcome.

Budget decision (user, 2026-11-19): run 20261119T054513Z-2016bdaf (per-take rolls) passed numerical
qualification but exhausted its 5 h budget in the second of three sensitivity batches (1456 of 1680
probes timed out) and ended `run_failed` before any search. 0.50 m solves at the 25 %/75 % anchors
take 40–140 s each. The budget is now 12 h; analysis, search and the retests share it. CMA-ES remains available with `--optimizer cmaes`.

Optimizer decision (user, 2026-11-19): CMA-ES did not improve on the baseline. Run
20261118T171718Z-7a441c51 (sigma 0.02, all proposals valid) exhausted its 5 h budget after 10
generations with generation bests 57.7 → 36.4 against the baseline's 32.09. From that run's
sensitivity Jacobian, one sigma along the stiffest search axis changes the features by about 56
against a baseline feature norm of 5.7. Earlier record:

Sigma decision (user, 2026-11-19): after identifiability the lifecycle searches in the orthogonalized
Jacobian basis, whose box is 1.9–3.6× wider than the physical bounds. With sigma 0.1, run
20261118T150905Z-6fdc9474 had about 8 % of proposals inside the bounds (336–360 of 384 episodes
invalid_parameters per generation); the valid ones scored 745–1168 against the baseline's 32.1, and
after 13 generations the best was still the baseline. That run was stopped. At sigma 0.02 about 95 %
of proposals around the baseline fall inside the bounds.
With the reference rod one generation is 8 conditions × 16 candidates solved on CPU threads.

## Outcome

Run 20261119T183659Z-c13ea6b3 (commit 4420612; reference rod, float64, CPU) ended `unvalidated`
with every training-side check passed:
- numerical qualification and the retest at the final point: h/2 changes features by ≤ 0.0065 and
  ≤ 0.0047, tolerance/10 by ≤ 1e-7, against the 0.0147 gate;
- identifiability 35 of 35, conclusive (singular values 325 to 6.8);
- Levenberg-Marquardt, 15 iterations, objective 26.31 → 21.93, stopped when no step improved;
  roll_050_90_take1 held at its −25° bound from iteration 2;
- training retest: 24 of 24 takes pass; worst point RMS 15.59 mm (0.50 m roll 180 take 3), worst
  maximum error 25.33 mm; 0.50 m roll 90 take 1, which failed earlier runs, at 13.44 mm.

Fitted values: EI 3.01e-3 N m², GJ/EI 0.70; development roll corrections −10° to +8° except the
0.50 m roll-90 takes (−25°, −18.9°, −17.7°).

External validation (commit 320de18, `validate_holdout.py`, approved thresholds) on the 12 static
0.40 m takes (13 sealed; Take_099 excluded: byte-identical to 0.50 m roll 270 take 3, which it matches): PASSED. Worst take point RMS
15.7 mm and maximum error 27.6 mm (roll 180 take 3); condition mean-shape RMS 6.4–9.9 mm. The
protocol text in the thresholds file still describes one roll per condition; the per-take refit
used here was decided on 2026-11-19, before any holdout result.

Newton deployment check (`newton_check.py`, recorded, not a gate): at the fitted parameters and the
same rolls and clamp distances, SolverVBD (float32, CUDA, one RTX 5880 Ada; 10 mm segments, the
case's Newton numerics: dt 0.25 ms, 80 iterations, 9 s settling) against the reference rod (float64,
CPU): 0.4–0.9 mm point RMS at 0.30 m, 1.2–4.4 mm at 0.50 m (worst 0.50 m roll 90 and roll 180,
maximum 7.8 mm), 0.9–2.3 mm on the 0.40 m holdout. Newton against measurement: worst 16.8 mm RMS
(0.50 m roll 90 take 1, reference 13.4 mm) and 25.0 mm maximum on the development takes; 13.6 mm and
24.1 mm on the holdout. The largest Newton–reference gaps are where the Newton convergence study
already showed iteration dependence (0.50 m roll 90), so they are Newton's unconverged statics, not
a change of the fit. Where Newton lies closer to the measurement than the reference does, that is
not evidence that Newton is more accurate.

Caveat: the refitted 0.40 m roll corrections are large, −20.5° to −23.5° at roll 180 and −10.5° to
−12.5° at roll 0, where the development rolls at those conditions were −10° to +2° and −6° to +4°.
The ±25° per-take roll absorbs part of the shape mismatch; a clamp that slips by 20° between repeats
is not expected. Together with the −25° bound at 0.50 m roll 90, this points to physics the model
lacks rather than to clamp variation alone.

Rest-twist check (2026-11-20, development takes only; the 0.40 m holdout has been seen and is not
used to design model changes). With equal bending stiffness about both cross-section axes, a material
rest twist τ0(σ) is equivalent to rotating the rest-curvature field by −∫τ0 dσ and shifting each
free length's clamp roll by a constant: the energy is invariant under re-gauging the material frame
about the tangent. Numerically, a 0.50 m take with τ0 = 0.5 rad/m and the re-gauged zero-twist model
differ by 0.004 mm (10 mm segments) and 0.001 mm (5 mm). With a free knot field and free per-take
rolls, rest twist therefore adds no fitting freedom; it can only relabel a per-length roll offset.
The fitted development rolls are mostly a sin(roll) term, −6.6° at 0.30 m and −13.1° at 0.50 m
(cos term < 0.4°, repeat scatter 1.7–2.9° RMS); the per-length constant differs by −6.4°, and
removing it leaves 7.7° of the 8.4° RMS. Rest twist is not the explanation. A clamp that yields to
the gravity torque about its axis does not explain it either: one compliance fits the corrections
with R² 0.29 (0.41 with a per-length offset), and the sign matches yielding in 15 of 24 takes.

Clamp-orientation check (2026-11-20/21, development takes only, diagnostic fits outside the
lifecycle, same model and objective). The clamp frame was rotated by a yaw about the vertical and a
pitch about the horizontal normal. Added to the S2 parameters (37 in all), the fit reached objective
10.63 from 21.93, worst take 8.1 mm RMS, yaw −2.6°, pitch +0.6°; the 0.30 m roll corrections shrank
to a 1.8° sin(roll) term, but at 0.50 m a 9.6° sin(roll) term and −23.5° on 0.50 m roll 90 take 1
remained. Replacing all per-take rolls by yaw, pitch and one 0.50 m roll offset (15 parameters) gave
23.60, with two takes over the 32 mm maximum-error limit. An independent estimate from the measured
near-clamp bands (mean direction of the first chords over the four rolls, minus the same for the S2
model) gives yaw −0.7 ± 0.7° and +0.1 ± 1.2° at 0.30 m and −1.0 ± 0.8° and −1.4 ± 1.2° at 0.50 m
(line fit over three bands and first chord); the per-roll values scatter by ±4–6°. It has the sign of
the fitted yaw but about half its size, and does not rule out zero.

## Outcome with clamp tilt

Decision (user, 2026-11-22): add a clamp tilt common to all takes (yaw about the vertical, pitch
about the horizontal normal, ±5°), after diagnostic fits on three development subsets found yaw
−2.61°, −2.64° and −2.59°. Two further diagnostics, both on development takes only: fitting take 1
and takes 2–3 separately showed that material memory between takes (residual deformation after a
lift carried into the next take, also across re-clamping) affects take 1 most but does not remove
the 0.50 m sin(roll) pattern; a separate twist ratio for 0.50 m left the objective at 10.62 and that
pattern unchanged.

Run 20261122T033903Z-f33ddaf1 (commit 315a034; reference rod, float64, CPU; 37 parameters, baseline
the previous S2 candidate with zero tilt, objective 21.93) ended `unvalidated` with every
training-side check passed: qualification h/2 0.0064 and tolerance/10 9e-8, retest 0.0052 and
6e-8 (gate 0.0147); identifiability 37 of 37, conclusive (singular values 664 to 2.45); LM 3
iterations to 10.63; training retest 24 of 24, worst point RMS 8.14 mm (0.50 m roll 90 take 1),
worst maximum 14.27 mm. Fitted: yaw −2.61°, pitch +0.59°, EI 3.10e-3 N m², GJ/EI 0.64. Roll
corrections: 0.30 m −6.6° to +3.0° (10 of 11 within ±3.1°); 0.50 m a constant −7.0° plus a
−9.6° sin(roll) term, −23.6° to +4.0°. A run before the solver fix ended `rejected_numerics` in
qualification (20261122T010614Z-9f8dfd36): a Newton step's energy decrease fell below the energy
round-off; fixed in 315a034.

Holdout (0.40 m, same protocol; a consistency check only, since these shapes were seen before this
model change): PASSED, worst take point RMS 12.6 mm, maximum 15.1 mm, condition mean-shape RMS
3.5–10.0 mm. Refitted rolls −5° to −19.5°, mostly a common −12.6° at that length. The per-length
roll constant (0.30 m −0.8°, 0.40 m −12.6°, 0.50 m −7.0°) is a gauge freedom: a rest twist of the
cable or an imperfect roll mark produces exactly this, and the model cannot predict it for a new
free length; a deployment at another length needs that roll measured or refitted.

Newton deployment check at this candidate (CUDA float32, 10 mm): Newton within 4.4 mm RMS of the
reference (0.50 m roll 90), Newton against measurement worst 11.4 mm RMS on development takes and
11.8 mm on the holdout.

Unexplained: the 0.50 m sin(roll) term of about −9.6° (−7° in takes 2–3). It is not twist
stiffness and not the memory between takes.

## Stage S3: release dynamics

Scope: the motion of the development takes after the hand releases them, with every S2 parameter
frozen (run 20261122T033903Z-f33ddaf1). Forward model: the dynamic reference rod (`refrod_dyn.py`,
`release.py`): segment inertia, generalized Maxwell bending and twisting, a discrete variational
integrator with the potential at the midpoint (a trapezoidal potential is explicit and diverged:
one segment bends and twists at kHz). The model was checked against linear modes (2.1646 / 2.2321 Hz
against 2.1646 / 2.2322 Hz), energy (0.02 % drift in 2 s) and time-step convergence before use.

Evidence (decision, 2026-11-23): the 19 development takes with a usable release, band slots relative
to the first band, 0–2 s after release at 60 Hz, both measurement and model low-passed at 20 Hz
(the purely elastic model rings at segment level, about 1.5 mm RMS above 20 Hz), unseen bands
masked. Release times come from the whole band chain: the tip-track detection of the processing step
had placed the release of 9 of the 0.50 m takes 4–10 s too early, inside the lift, because the hand
hides the outer bands. Five takes are unusable (lift under 20 mm, release unseen, or no band visible
through the hold in the outer half).

Free parameters (decision, 2026-11-23): stiffness and relaxation time of a fast branch (5e-4–2e-2
N m², 0.02–1 s) and a slow branch (1e-4–1e-2 N m², 1–30 s), log transform; twisting scaled by the
S2 twist ratio. Baseline: the section 10.4 working spectrum of the processing report, fast 4.3e-3 N m²
/ 0.2 s, slow 1.5e-3 N m² / 4 s.

Gates (approved 2026-11-23): per-take point RMS ≤ 17 mm at 0.30 m and ≤ 34 mm at 0.50 m (twice the
worst repeat spread of the release trajectories, 8.4 and 16.7 mm, rounded up); no maximum-error gate;
numerical gate 1.0 mm per coordinate (about three times the largest refinement difference at the
baseline: dt/2 0.35, segment/2 0.28, quasi-static step/2 0.36 mm, then at 10 mm segments).

Prediction before fitting (19 takes, median 0–2 s point RMS): S2 statics alone 88 mm (0.30 m) and
141 mm (0.50 m); plus the slow branch 71 / 115 mm; plus a fast branch at τ 0.1 s 10.7 / 38 mm, at
0.3 s 21 / 32 mm, at 1 s 40 / 67 mm. The simulated second swing was 0.6–0.8 of the first, the measured
0.06–0.25: the model damps far less than the cable.

Runs:
- 20261123T142004Z-f1cac9f2 (7b43898): run_failed in the baseline batch; frozen Template settings
  could not be pickled to the worker processes. Fixed in 7e8b0ae with a regression test.
- 20261123T142738Z-6fece0f8 (7e8b0ae, 10 mm segments): rejected_numerics. At the 75 % anchor, 0.50 m
  roll 0 take 1 changed by 1.67 mm under segment/2; the difference is in the held shape of a cable
  lifted 418 mm. Convergence there is second order (10 → 5 mm 1.67 mm, 5 → 2.5 mm 0.43 mm).
- Decision (2026-11-24): 5 mm segments, gate unchanged (797e4d1). Run 20261123T181216Z-6e206e25:
  numerical qualification passed (dt/2 0.50, segment/2 0.34, quasi-static step/2 0.60 mm), baseline
  objective 187.8, identifiability 4 of 4 conclusive (singular values 171 to 21).

Outcome: run 20261123T181216Z-6e206e25 (commit 797e4d1; dynamic reference rod, float64, CPU, 5 mm
segments) ended `unvalidated` after 29 h with every training-side check passed:
- numerical qualification as above; retest at the final point dt/2 0.44, segment/2 0.06,
  quasi-static step/2 0.77 mm (gate 1.0 mm);
- Levenberg-Marquardt, 7 iterations, objective 187.8 → 69.1 (mean point RMS 23.8 → 14.4 mm), stopped
  when no step improved;
- training retest 19 of 19: 0.30 m 5.6–16.9 mm (limit 17; the tightest 0.30 m roll 270 take 1 at
  16.87 mm), 0.50 m 10.3–26.4 mm (limit 34).

Fitted spectrum: relaxed EI 3.10e-3 (S2), fast branch 7.16e-3 N m² with τ 0.116 s, slow branch
2.16e-3 N m² with τ 5.6 s (both scaled to twisting by GJ/EI 0.64). The slow branch lies near the
creep estimate (1.5e-3 N m², 4 s); the fast branch is stiffer than the frequency estimate (4.3e-3).

Dynamics check (damped sinusoid with a linear trend fitted to the vertical motion of the farthest
well-seen band, 0.1–2 s, model and measurement after the same low-pass): frequency agrees within
about 8 % (median 4.07 vs 3.75 Hz at 0.30 m, 1.76 vs 1.65 Hz at 0.50 m), but the damping does not:
median damping ratio 0.069 in the model against 0.173 measured at 0.30 m; 0.46 against 0.34 at 0.50 m
(the 0.50 m roll 270 takes are overdamped in the model, 0.44–0.62 against 0.25–0.31; the other
0.50 m takes agree). A linear Maxwell spectrum fitted to both lengths therefore under-damps the
faster, smaller 0.30 m swings (about 4 Hz) and the training gate passes on position error, not on
the decay. Candidates, untested: dissipation that does not fall with frequency (structural or
friction-like damping between the cable's inner conductors and jacket), a third, faster branch,
or air drag (estimated at a few percent of critical at 0.30 m).

Damping diagnostics (2026-11-25, development takes only, bounded least squares outside the lifecycle,
same evidence and objective as S3 but 10 mm segments; scripts and outputs outside this repository).
Each variant started at the S3 optimum (control objective 69.27 at 10 mm):

| Variant | Objective | 0.30 m frequency, model / measured | 0.30 m damping ratio, model / measured |
|---|---|---|---|
| control (2 Maxwell branches) | 69.27 | 4.07 / 3.75 Hz | 0.069 / 0.173 |
| + friction branch (Jenkins) | 68.78 | 4.06 / 3.75 Hz | 0.073 / 0.173 |
| + air drag | 69.15 | 4.05 / 3.75 Hz | 0.068 / 0.173 |
| + third Maxwell branch (τ 11 ms) | 56.90 | 1.26 / 3.75 Hz | 0.75 / 0.173 |

Friction (fitted yield curvature 0.08 1/m) and drag (coefficient 0.003, about the physical value)
leave the 0.30 m damping unchanged. The third branch lowers the objective by overdamping the 0.30 m
swing, i.e. by suppressing it. A per-take time shift of the control model then fitted best 30–40 ms
later for the large-lift 0.30 m takes (rolls 0 and 270; 13.5 → 9.0 mm median RMS) and about 0 for the
small-lift 0.30 m takes and for 0.50 m: the detected release is early by the time the hand takes to
let go, or the hand imparts motion the model does not have. With that offset profiled out per take
(−50 … +100 ms), the refits give:

| Variant | Objective | 0.30 m frequency | 0.30 m damping ratio | 0.50 m damping ratio |
|---|---|---|---|---|
| control | 55.81 | 4.03 / 3.60 Hz | 0.072 / 0.150 | 0.36 / 0.32 |
| + friction branch | 59.04 (12 evaluations, not converged) | 3.87 / 3.60 Hz | 0.096 / 0.150 | 0.34 / 0.31 |
| + third Maxwell branch | 49.31 (12 evaluations, not converged) | 1.46 / 3.62 Hz | 0.73 / 0.148 | 0.31 / 0.31 |

The release timing explains about a fifth of the S3 objective, but not the dynamics: after the shift
the 0.30 m swing is still too fast by about 12 % and damped at half the measured rate, while 0.50 m
agrees. None of the tested mechanisms fixes both. With the S2 statics frozen, the 0.30 m swing
(about 4 Hz, 170–225 mm lift) asks for a lower dynamic stiffness and more dissipation than the 0.50 m
swing (about 1.7 Hz, 300–470 mm lift) allows. Candidates not tested: amplitude- or curvature-dependent
stiffness and dissipation (the 0.30 m cable bends more sharply near the clamp), dissipation in the
clamp itself (the clamp is rigid in the model), and the release itself (a hand that lets go over tens
of milliseconds and imparts velocity).

Simulation workers are spawned and pinned to one core each: forked workers inherited the parent's
thread pools, and JAX starts a thread per core, which ran 16 workers at about 250 threads each.

Free-length check (2026-12-01, development takes, outside the lifecycle). An independent static fit
of the same captures, with a clamp boundary profiled per take, placed the effective clamp of every
0.30 m take about 10 mm beyond nominal. At the S3 candidate, with nothing refitted, moving the 0.30 m
clamp out by 5 and 10 mm lowers the model frequency from 4.07 to 3.96 and 3.85 Hz (measured 3.75)
and leaves the damping ratio at 0.069–0.073; the static shapes get worse (median point RMS 4.6, 7.0
and 12.1 mm), since S2 fitted the rest curvature and rolls at the nominal length. The clamp distance
is not identifiable from the statics (it was replaced by the tip-band rule), so only a measured free
length can settle it. A longer free length could explain most of the frequency gap, not the damping.

## Added release experiments (recorded 2026-12-03, checked 2026-12-07)

Recorded to separate the candidates above. They are not used by S2 or S3 and not bundled; the check
below used scripts outside this repository and no model. One session, one clamping per free length
(the first band outside the clamp sits at the same position, within 0.3 mm, in every take of a
length); in this session the free span points toward −Z of the motion-capture frame.

| Series | Free length, roll | Release | Lift targets | Takes |
|---|---|---|---|---:|
| Amplitude | 0.30 m, 180° | hand | 20, 60, 120, 200 mm × 3 | 12 |
| Amplitude | 0.50 m, 180° | hand | 60, 150, 300 mm × 3 | 9 |
| Clamp motion | 0.30 m and 0.50 m, 0° | hand | 200 and 400 mm × 3 | 6 |
| Defined release | 0.30 m 0°, 0.30 m 180°, 0.50 m 0° | thread cut | 200, 50, 400 mm × 3 | 9 |

Deviations from the plan: every recording starts with the cable already held, 1.2–11 s before the
release, so there is no pre-lift shape and no lift path; the free length was not measured; no
markers were placed on the clamp or the stand; the knot mass was not recorded; the lift targets were
recorded in ascending order. Six takes are excluded: two where the hand lowered the cable gradually,
three irregular thread cuts (0.30 m, 180°) and one with the distal bands lost after the release.

Swing after the release, from the measurements alone (the estimator of the dynamics check above):

| Series | Frequency, Hz: median per group (range) | Damping ratio: median per group (range) |
|---|---|---|
| 0.30 m 180°, hand, lifts 20 / 60 / 120 / 200 mm | 3.95 / 3.95 / 4.27 / 4.00 (3.91–4.27) | 0.154 / 0.155 / 0.160 / 0.142 (0.140–0.174) |
| 0.50 m 180°, hand, lifts 60 / 150 / 300 mm | 1.58 / 1.59 / 1.56 (1.56–1.62) | 0.109 / 0.132 / 0.141 (0.100–0.166) |
| 0.30 m 0°, hand / thread | 4.30 / 3.71 (3.67–4.40) | 0.144 / 0.144 (0.140–0.199) |
| 0.50 m 0°, hand / thread | 1.60 / 1.61 (1.57–1.66) | 0.428 / 0.348 (0.342–0.455) |

Peak-to-peak periods at 0.30 m 0° give 4.1–4.3 Hz (hand) and 3.9–4.1 Hz (thread), so the hand/thread
frequency difference lies within the spread of the estimators. The 0.50 m 0° takes start from a
nearly horizontal hold 320–410 mm high; their damped-sinusoid summary is rough (residual 7–10 mm).

Clamp, indirectly (no clamp markers): at the swing frequency, during 0.1–2 s after the release, the
first band outside the clamp moves at most 0.1 mm at 0.30 m and 0.3–0.7 mm at 0.50 m, and the bands
behind the clamp at most 0.2 mm (the excluded take with lost distal bands is not evaluated). During
hand holds at 0.50 m with lifts of 300 mm or more, the cable behind the clamp sits 3–8 mm from its
settled position and returns after the release; thread holds displace it by 0.4–1.8 mm.

Reading:
- Amplitude: at 0.30 m the damping ratio is 0.14–0.17 at every lift from 20 to 200 mm and the
  frequency has no trend, so amplitude-dependent stiffness or dissipation does not explain the gap.
  At 0.50 m the damping ratio rises mildly with the lift (0.11 to 0.14).
- Release: thread cuts at 0.30 m damp like hand releases; the hand is not the source of the measured
  damping.
- Clamp: the cable on both sides of the clamp shows no motion at the swing frequency large enough to
  matter at 0.30 m.
- Frequency: at 0.30 m this session swings 8–10 % faster than the EXP-01 takes at the same roll
  (0°: 4.30 against 3.92 Hz; 180°: about 4.0 against 3.68 Hz), at or above the S3 model (medians 4.08 and
  3.81 Hz). The free length or the clamp stiffness differs between the clampings, and without a
  measured free length the two cannot be separated; the S3 frequency gap at 0.30 m is likely a
  property of the EXP-01 clamping, not of the cable.
- Damping: the 0.30 m gap (model 0.07, measured about 0.15) persists with another clamping, at every
  amplitude and without the hand, so it belongs to the material model. The measured damping ratio
  is about the same at 1.6 Hz (0.10–0.17 at 0.50 m, 180°) and at 4 Hz (0.14–0.17 at 0.30 m), which the
  two-branch Maxwell spectrum fitted to creep and release does not produce at 4 Hz.

S3 is unchanged. A fit to these takes needs their initial state (no pre-lift shape; the hold time
before the recording is unknown), the clamp frame of this session and the free length of each
clamping. The free length and the clamp markers are to be recorded.

## Open items

- The lifecycle's sensitivity anchors put all parameters at 25 % / 75 % of their bounds; a probe whose
  static solve does not converge stops the run.
- Newton SolverVBD does not reproduce the converged statics of this cable to 0.5 mm at practical cost.
- Clamp azimuth and mocap vertical are assumed, not measured; the added session placed no clamp
  markers.
- The free length of a clamping was not measured in either session; 10 mm more free length lowers
  the 0.30 m model frequency by about 5 %.
- The S3 damping gap at 0.30 m belongs to the material model (added experiments above).
- Static EI here is the relaxed (long-time) stiffness of a viscoelastic cable; it does not predict
  release frequency or creep.
