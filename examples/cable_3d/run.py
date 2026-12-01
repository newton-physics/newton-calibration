# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage S2: static 3D cable calibration from roll-scan cantilever shapes (factory and CLI).

Construction only, unless --run is given:

    python -m examples.cable_3d.run [--dataset DEV.json] [--baseline BASELINE.json] \
        [--thresholds THRESHOLDS.json] [--solver reference|newton] [--run]

The default forward model is the float64 reference rod (``refrod``, CPU): Newton SolverVBD did not
reach a qualified static equilibrium for this case (see TUNING-SPEC.md). ``--solver newton`` builds
the same Tuning on SolverVBD; ``newton_check.py`` compares the two at a fitted candidate.

DEV is a processed dataset JSON with the development takes (0.30/0.50 m). BASELINE holds initial
parameter values and their source. THRESHOLDS holds the approved limits. The files default to the
bundled ``data/static_shapes.json`` and ``configs/s2-*.json``. Validation is external (``validate_holdout.py``): the Tuning receives no
holdout data and finishes as ``unvalidated`` when its training-side checks pass.
"""

import argparse
import json
import math
from pathlib import Path

from newton_calibration import (
    CMAES,
    Decision,
    Evaluator,
    Evidence,
    Parameter,
    Parameters,
    Play,
    Rollout,
    Template,
    Tuning,
)

from .evidence import SCALE_M, experiments, load_records
from .geometry import CLAMP_TILT_KEYS, KNOTS, knot_names
from .lm import LevenbergMarquardt
from .validation import ShapeValidator

DEV_LENGTHS = (0.30, 0.50)
ROLLS = (0, 90, 180, 270)

FIXED = {
    "linear_density": 0.04182 / 1.405,  # kg/m, measured 41.82 g over 1.405 m
    "radius": 0.0027,  # m, measured diameter 5.40 mm
    "gravity": 9.81,  # m/s^2
    "stretch_stiffness": 1.0e5,  # N/m per joint; axial strain under self-weight ~1e-6
    "roll_reference_deg": -41.7,  # deg, near-tip curvature direction from EXP-03B (fixed convention)
}

BASE_NUMERIC = {
    "device": "cuda:0",
    "dtype": "float32",
    "dt": 0.00025,
    "iterations": 80,
    "block_steps": 1000,  # 250 ms; kinetic-damping interval and drift window
    "graph_steps": 50,  # steps per captured CUDA graph
    "settle_time_s": 9.0,
    "drift_tolerance_m": 5.0e-4,  # per block; 6 s vs 12 s settling differed by <= 0.69 mm
    "velocity_reset": True,
    "relaxation_damping": 2.0e-4,  # N m^2 s/rad (per joint: / h); numerical, statics only
    "avbd_gamma": 0.999,
    "attachment_linear_ke": 1.0e7,
    "attachment_angular_ke": 1.0e5,
}
DISCRETIZATION = {"segment_length_m": 0.010}

REFERENCE_NUMERIC = {
    "solver": "reference_rod_float64",
    "solver_tolerance": 1.0e-9,  # relative generalized-torque norm
}
REFERENCE_REFINEMENTS = (
    {"discretization": {"segment_length_m": DISCRETIZATION["segment_length_m"] / 2}},
    # tolerance/100 (1e-11) is below float64 round-off for the generalized torques (|grad| stalls near 3e-12)
    {"numeric_settings": {"solver_tolerance": REFERENCE_NUMERIC["solver_tolerance"] / 10}},
)
NEWTON_REFINEMENTS = (
    {"numeric_settings": {"dt": BASE_NUMERIC["dt"] / 2}},
    {"numeric_settings": {"iterations": 2 * BASE_NUMERIC["iterations"]}},
    {"discretization": {"segment_length_m": DISCRETIZATION["segment_length_m"] / 2}},
)


def clamp_distances(settings):
    """Clamp face to first tracked band per free length: the tip-band rule.

    The distance is the free length minus the longest tracked band arc of that length, so the last
    tracked band of the longest chain sits at the free tip. Fits placed every clamp distance at this
    limit, and as a free parameter it was not identifiable. The same rule sets the holdout distance.
    """
    d0 = {}
    for s in settings.values():
        key = s["length_key"]
        d0[key] = min(d0.get(key, math.inf), s["free_length_m"] - s["band_arcs_m"][-1])
    for key, value in d0.items():
        if value <= 0:
            raise ValueError(f"free length {key} is shorter than its tracked band arc; check the dataset")
    return {f"d0_{key}": value for key, value in sorted(d0.items())}


def reference_roll_key(settings):
    """The roll correction fixed at zero: a common roll shift equals a change of curvature direction."""
    return min(s["roll_key"] for s in settings.values())


def parameter_space(baseline, settings):
    """Free parameters around the baseline (values from the baseline file, bounds fixed here).

    Every take has its own clamp roll correction (re-clamped between repeats), except the reference.
    The clamp tilt (yaw and pitch of the clamp axis in the mocap frame) is common to all takes.
    """
    b = baseline["parameters"]
    defs = [
        Parameter("bending_rigidity", (1.0e-3, 1.0e-2), b["bending_rigidity"], "N m^2", "log"),
        Parameter("twist_ratio", (0.1, 3.0), b["twist_ratio"], "1", "log"),
    ]
    for prefix in ("k1", "k2"):
        for name in knot_names(prefix):
            defs.append(Parameter(name, (b[name] - 4.0, b[name] + 4.0), b[name], "1/m"))
    for name in CLAMP_TILT_KEYS:
        defs.append(Parameter(name, (-5.0, 5.0), b[name], "deg"))
    reference = reference_roll_key(settings)
    for roll_key in sorted({s["roll_key"] for s in settings.values()} - {reference}):
        key = f"roll_{roll_key}"
        defs.append(Parameter(key, (-25.0, 25.0), min(25.0, max(-25.0, b[key])), "deg"))
    return Parameters(defs)


def build_tuning(
    *,
    dataset,
    baseline,
    thresholds,
    workspace="workspace/cable-3d",
    solver="reference",
    device="cuda:0",
    threads=16,
    optimizer="lm",
    batch_size=16,
    sigma=0.02,  # CMA-ES only: in the orthogonalized search box, 1.9-3.6x wider than the bounds
    max_generations=60,
    max_seconds=12 * 3600.0,  # covers sensitivity analysis (~6-8 h with per-take rolls) and search
):
    base = json.loads(Path(baseline).read_text())
    limits = json.loads(Path(thresholds).read_text())
    if limits.get("approved_by_user") is not True:
        raise ValueError("thresholds file must record approved_by_user: true")
    _, dev = load_records(dataset, card="EXP-01", lengths=DEV_LENGTHS)
    train, settings = experiments(dev, split="development")
    parameters = parameter_space(base, settings)
    fixed = dict(FIXED, **{f"roll_{reference_roll_key(settings)}": 0.0}, **clamp_distances(settings))
    evidence = Evidence(
        train, (), sources={"dataset": Path(dataset).name, "baseline_source": base.get("source", "unspecified")}
    )
    if solver == "reference":
        from .refrod_asset import ReferenceCableAsset  # noqa: PLC0415  (JAX only for this solver)

        numeric, refinements = dict(REFERENCE_NUMERIC), REFERENCE_REFINEMENTS
        asset_type, rollout = ReferenceCableAsset, Rollout(capacity=threads, parameter_rtol=1e-12, parameter_atol=1e-15)
    elif solver == "newton":
        from .rod import StaticCableAsset  # noqa: PLC0415  (Newton and Warp only for this solver)

        numeric, refinements = dict(BASE_NUMERIC, device=device), NEWTON_REFINEMENTS
        asset_type = StaticCableAsset
        rollout = Rollout(capacity=1, worlds=batch_size, parameter_rtol=2e-5, parameter_atol=1e-9)
    else:
        raise ValueError(f"unknown solver {solver!r}; expected 'reference' or 'newton'")
    if optimizer == "lm":
        # two batches per iteration (Jacobian, then Marquardt steps), each of dimension + 1 candidates
        search, trials_per_batch = LevenbergMarquardt(), parameters.dimension + 1
    elif optimizer == "cmaes":
        search, trials_per_batch = CMAES(batch_size=batch_size, sigma=sigma, seed=42), batch_size
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}; expected 'lm' or 'cmaes'")
    template = Template(
        numeric_settings=numeric,
        discretization=DISCRETIZATION,
        fixed_parameters=fixed,
        experiment_settings=settings,
        refinements=refinements,
        # 0.5 mm per coordinate, mapped into feature units of the smallest-weight channel
        precision_tolerance=0.5e-3 / SCALE_M * math.sqrt(1.0 / len(train) / max(e.reference.size for e in train)),
    )
    tuning = Tuning(
        evidence=evidence,
        asset=asset_type(parameters.as_dict(parameters.baseline), config={"knots_m": list(KNOTS)}),
        evaluator=Evaluator(loss="squared_error"),
        parameters=parameters,
        rollout=rollout,
        optimizer=search,
        decision=Decision(
            max_trials=trials_per_batch * max_generations,
            max_rollouts=10**7,
            max_generations=max_generations,
            max_seconds=max_seconds,
            target=1e-6,
        ),
        validator=ShapeValidator(limits),
        template=template,
        play=Play(),
        workspace=workspace,
    )
    return tuning


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    case = Path(__file__).resolve().parent
    ap.add_argument("--dataset", default=str(case / "data" / "static_shapes.json"))
    ap.add_argument("--baseline", default=str(case / "configs" / "s2-baseline.json"))
    ap.add_argument("--thresholds", default=str(case / "configs" / "s2-thresholds.json"))
    ap.add_argument("--workspace", default="workspace/cable-3d")
    ap.add_argument("--solver", choices=("reference", "newton"), default="reference")
    ap.add_argument("--optimizer", choices=("lm", "cmaes"), default="lm")
    ap.add_argument("--device", default="cuda:0", help="Newton solver only")
    ap.add_argument("--threads", type=int, default=16, help="reference solver only: parallel cables")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    tuning = build_tuning(
        dataset=args.dataset,
        baseline=args.baseline,
        thresholds=args.thresholds,
        workspace=args.workspace,
        solver=args.solver,
        optimizer=args.optimizer,
        device=args.device,
        threads=args.threads,
    )
    print(
        "constructed:",
        len(tuning.evidence.train_data),
        "training experiments,",
        tuning.parameters.dimension,
        "free parameters; validation is external",
    )
    if not args.run:
        return 0
    result = tuning.run()
    print(result.acceptance, result.termination_reason, result.run_directory)
    return 0 if training_side_passed(result) else 1


def training_side_passed(result):
    """True only if the deferred-validation run passed every training-side check.

    With no validation data the core lifecycle reports ``unvalidated`` before it looks at the
    numerical retest, so a failed retest would otherwise be indistinguishable from a pass."""
    if result.acceptance != "unvalidated":
        return False
    state = json.loads((Path(result.run_directory) / "run_state.json").read_text())
    report = state.get("validation_report") or {}
    checks = report.get("numerical_retest") or []
    retest = (state.get("analysis_reports") or {}).get("training_retest") or {}
    ok = bool(checks) and all(c["passed"] for c in checks) and retest.get("passed") is True
    if not ok:
        print("training-side checks failed: numerical retest", checks, "training retest passed:", retest.get("passed"))
    return ok


if __name__ == "__main__":
    raise SystemExit(main())
