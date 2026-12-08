# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit two synthetic revolute-joint drive gains and compare optimizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from newton_calibration import (
    CMAES,
    Decision,
    Evaluator,
    Evidence,
    Experiment,
    LevenbergMarquardt,
    Optimizer,
    Parameter,
    Parameters,
    Play,
    Rollout,
    Template,
    Tuning,
    Validator,
)

from .model import DT, GAINS, HOLDOUT, INERTIA, SCALE, TRAIN, HingeAsset, WarpHingeLM

DATA = Path(__file__).with_name("observations.npz")
SEEDS = (11, 23, 42, 73, 101)


def build_tuning(workspace: Path, optimizer: Optimizer) -> Tuning:
    with np.load(DATA) as data:
        release, holdout = (
            Experiment(key, key, data[key][:, None], data["times"], scale=SCALE) for key in ("release", "target_step")
        )
    parameters = Parameters(
        [
            Parameter(GAINS[0], (0.5, 10.0), 1.8, unit="N m/rad"),
            Parameter(GAINS[1], (0.06, 1.2), 0.65, unit="N m s/rad"),
        ]
    )
    template = Template(
        numeric_settings={"solver": "SolverFeatherstone", "dt": DT, "device": str(wp.get_device())},
        discretization={"revolute_joints": 1},
        fixed_parameters={"inertia": INERTIA},
        experiment_settings={"release": TRAIN, "target_step": HOLDOUT},
        refinements=[{"numeric_settings": {"dt": DT / 2}}],
        precision_tolerance=0.02 / (SCALE * np.sqrt(len(release.times))),
    )
    return Tuning(
        workspace=workspace,
        asset=HingeAsset(parameters.as_dict(parameters.baseline)),
        parameters=parameters,
        template=template,
        evidence=Evidence([release], [holdout], sources={"sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()}),
        rollout=Rollout(capacity=4, worlds=4, parameter_rtol=2.0e-6),
        evaluator=Evaluator(),
        optimizer=optimizer,
        decision=Decision(max_trials=800, max_generations=200, max_rollouts=900, max_seconds=600, target=1.0e-8),
        validator=Validator(max_objective=1.0e-6, max_error=0.003),
        play=Play(),
        orthogonalize=False,
    )


def run(workspace: Path, optimizer: Optimizer) -> dict[str, Any]:
    tuning = build_tuning(workspace, optimizer)
    wp.synchronize_device()
    start = time.perf_counter()
    result = tuning.run()
    wp.synchronize_device()
    elapsed = time.perf_counter() - start
    if tuning.state.errors:
        raise RuntimeError(f"{result.run_directory}: {tuning.state.errors}")
    batches = [b for b in tuning.state.batch_history if b["purpose"] == "train"]
    held = next((b for b in tuning.state.batch_history if b["purpose"] == "validation"), None)
    best = tuning.state.best_candidate
    return {
        "acceptance": result.acceptance,
        "termination_reason": result.termination_reason,
        "optimizer": type(optimizer).__name__,
        "seed": optimizer.seed if isinstance(optimizer, CMAES) else None,
        "batches": len(batches),
        "candidates": sum(len(b["trial_ids"]) for b in batches),
        "train_rmse_rad": SCALE * np.sqrt(best["objective"]) if best else None,
        "holdout_rmse_rad": SCALE * np.sqrt(held["objectives"][0]) if held and held["valid_mask"][0] else None,
        "parameters": result.parameters,
        "seconds": elapsed,
        "run": str(result.run_directory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("workspace/featherstone-hinge"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--optimizer", choices=("cma_es", "lm"))
    parser.add_argument("--jacobian", choices=("fd", "warp"), help="LM only (default: fd)")
    parser.add_argument("--damping-candidates", type=int, help="LM step candidates per batch (default: 4)")
    parser.add_argument("--compare", action="store_true", help="run both LM methods and five CMA-ES seeds")
    args = parser.parse_args()
    if args.compare and (args.optimizer or args.jacobian or args.damping_candidates is not None):
        parser.error("--compare uses fixed settings for all methods")
    if args.jacobian and args.optimizer != "lm":
        parser.error("--jacobian requires --optimizer lm")
    if args.damping_candidates is not None and (args.optimizer != "lm" or args.damping_candidates < 1):
        parser.error("--damping-candidates requires --optimizer lm and a positive count")

    def make_lm(cls: type[LevenbergMarquardt]) -> LevenbergMarquardt:
        return cls(lambda_range=(1.0e-5, 1.0e2), num_damping_candidates=args.damping_candidates or 4)

    methods: list[Optimizer]
    with wp.ScopedDevice(args.device):
        if args.compare:
            # Warm up the primal and adjoint kernels before timing any method.
            run(args.workspace / "warmup", make_lm(WarpHingeLM))
            methods = [make_lm(LevenbergMarquardt), make_lm(WarpHingeLM), *(CMAES(seed=s) for s in SEEDS)]
        elif args.optimizer == "lm":
            methods = [make_lm(WarpHingeLM if args.jacobian == "warp" else LevenbergMarquardt)]
        else:
            methods = [CMAES()]
        for optimizer in methods:
            row = run(args.workspace, optimizer)
            print(json.dumps(row, allow_nan=False), flush=True)
            if row["acceptance"] != "accepted" or (args.compare and row["termination_reason"] != "target_reached"):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
