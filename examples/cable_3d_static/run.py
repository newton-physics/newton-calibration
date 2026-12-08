# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Calibrate the static cable model on the roll-scan shapes (factory and CLI).

Construction only, unless --run is given:

    python -m examples.cable_3d_static.run [--dataset DATA.json] [--baseline BASELINE.json] \
        [--thresholds THRESHOLDS.json] [--workers N] [--workspace DIR] [--run]

Training: the 0.10/0.15 m (EXP-03B) and 0.30/0.50 m (EXP-01) takes, each with its boundary profiled.
Validation: the 0.40 m takes, with the roll correction fitted to the twist bars only and the marker
positions predicted. The files default to the bundled ``data/static_shapes.json`` and
``configs/*.json``. Afterwards ``gravity_free.py`` computes the gravity-free shapes of the candidate.
"""

import argparse
import json
import math
from pathlib import Path

from newton_calibration import (
    Decision,
    Evaluator,
    Evidence,
    LevenbergMarquardt,
    Parameter,
    Parameters,
    Play,
    Rollout,
    Template,
    Tuning,
)

from .asset import DEFAULT_CONFIG, StaticCableAsset
from .evidence import DEFAULT_DATASET, POSITION_SCALE_M, experiments, load, sha256
from .model import field_names, mount_name
from .validation import ShapeValidator

CASE = Path(__file__).resolve().parent
FIXED = {
    "linear_density": 0.04182 / 1.405,  # kg/m: 41.82 g over 1.405 m; markers and paper bars neglected
    "gravity": 9.81,  # m/s^2, along -Y of the motion-capture frame
    "tip_extension": 0.002,  # m of cable beyond the tip marker
}
NUMERIC = {
    "equilibrium_tolerance": 1.0e-10,  # 1/m, largest equilibrium residual of a node
    "boundary_tolerance": 1.0e-7,  # largest boundary step in units of its numerical scale (model.py)
    "boundary_max_iterations": 40,
}
DISCRETIZATION = {"subdivisions": 2}  # segments per marker interval: about 15 mm
REFINEMENTS = (
    {"discretization": {"subdivisions": 4}},
    {"numeric_settings": {"equilibrium_tolerance": 1.0e-12, "boundary_tolerance": 1.0e-9}},
)
NUMERICAL_GATE_M = 0.5e-3  # largest change of one marker coordinate under a refinement
REST_FIELD_RANGE = 2.0  # 1/m on either side of the baseline value of each curvature knot
MOUNT_RANGE_DEG = 20.0  # on either side of the baseline mounting angle of each bar


def parameter_space(baseline, config=DEFAULT_CONFIG):
    """Search parameters with bounds around the baseline file's values.

    The bounds also place the analysis anchors (a quarter and three quarters of every range at
    once). With rest-curvature ranges of +-3 1/m instead of +-2, the 0.50 m shapes at those anchors were
    so far from the measurements that some boundary fits did not converge and the refinements moved the
    others by more than the numerical gate.
    """
    b = baseline["parameters"]
    defs = [
        Parameter("bending_rigidity", (2.5e-3, 8.0e-3), b["bending_rigidity"], "N m^2", "log"),
        Parameter("twist_ratio", (0.2, 2.0), b["twist_ratio"], "1", "log"),
    ]
    k1, k2 = field_names(config)
    for name in [*k1, *k2]:
        defs.append(Parameter(name, (b[name] - REST_FIELD_RANGE, b[name] + REST_FIELD_RANGE), b[name], "1/m"))
    for name in map(mount_name, config["bar_slots"]):
        defs.append(Parameter(name, (b[name] - MOUNT_RANGE_DEG, b[name] + MOUNT_RANGE_DEG), b[name], "deg"))
    for name in ("clamp_x", "clamp_y", "clamp_z"):
        defs.append(Parameter(name, (b[name] - 0.015, b[name] + 0.015), b[name], "m"))
    for name in ("clamp_yaw_deg", "clamp_pitch_deg"):
        defs.append(Parameter(name, (b[name] - 6.0, b[name] + 6.0), b[name], "deg"))
    return Parameters(defs)


def build_tuning(
    *,
    dataset=DEFAULT_DATASET,
    baseline=CASE / "configs" / "baseline.json",
    thresholds=CASE / "configs" / "thresholds.json",
    workspace="workspace/cable-3d-static",
    workers=1,
    max_iterations=40,
    max_seconds=8 * 3600.0,
):
    base = json.loads(Path(baseline).read_text())
    limits = json.loads(Path(thresholds).read_text())
    data = load(dataset)
    train, validation, settings = experiments(data, tip_extension=FIXED["tip_extension"])
    parameters = parameter_space(base)
    evidence = Evidence(
        train,
        validation,
        sources={
            "dataset": Path(dataset).name,
            "dataset_sha256": sha256(dataset),
            "baseline_source": base.get("source", "unspecified"),
        },
    )
    channels = sum(e.reference.size for e in train)
    template = Template(
        numeric_settings=NUMERIC,
        discretization=DISCRETIZATION,
        fixed_parameters=FIXED,
        experiment_settings=settings,
        refinements=REFINEMENTS,
        # every feature is (normalized residual) / sqrt(total training channels)
        precision_tolerance=NUMERICAL_GATE_M / POSITION_SCALE_M / math.sqrt(channels),
    )
    return Tuning(
        evidence=evidence,
        asset=StaticCableAsset(parameters.as_dict(parameters.baseline), workers=workers),
        evaluator=Evaluator(loss="squared_error"),
        parameters=parameters,
        rollout=Rollout(capacity=workers, parameter_rtol=0.0, parameter_atol=0.0),
        optimizer=LevenbergMarquardt(),
        decision=Decision(
            max_trials=2 * (parameters.dimension + 1) * max_iterations,
            max_rollouts=10**7,
            max_generations=2 * max_iterations,
            max_seconds=max_seconds,
            target=0.0,
        ),
        validator=ShapeValidator(limits, settings),
        template=template,
        play=Play(),
        workspace=workspace,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--baseline", default=str(CASE / "configs" / "baseline.json"))
    ap.add_argument("--thresholds", default=str(CASE / "configs" / "thresholds.json"))
    ap.add_argument("--workspace", default="workspace/cable-3d-static")
    ap.add_argument("--workers", type=int, default=1, help="worker processes for the episodes")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    tuning = build_tuning(
        dataset=args.dataset,
        baseline=args.baseline,
        thresholds=args.thresholds,
        workspace=args.workspace,
        workers=args.workers,
    )
    print(
        "constructed:",
        len(tuning.evidence.train_data),
        "training and",
        len(tuning.evidence.validation_data),
        "validation experiments,",
        tuning.parameters.dimension,
        "search parameters",
    )
    if not args.run:
        return 0
    result = tuning.run()
    print(result.acceptance, result.termination_reason, result.run_directory)
    return 0 if result.acceptance == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
