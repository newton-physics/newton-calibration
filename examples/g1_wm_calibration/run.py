# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the selected G1 world-model calibration recipe in an explicit runtime."""

import json
import os
import time
from pathlib import Path

from examples.wm_calibration.config import runtime_options
from examples.wm_calibration.subprocess_runner import execute_commands

from .arguments import create_parser, validate_args
from .artifacts import write_json

PACKAGE = "examples.g1_wm_calibration"
REPOSITORY = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def layout(args) -> dict:
    """Resolve the recipe's input and generated-output paths."""
    workspace = args.workspace.expanduser().resolve()
    assets = (args.assets or workspace / "assets/g1_tracking").expanduser().resolve()
    return {
        "workspace": workspace,
        "ideal": workspace / "inputs/ideal.json",
        "probe": workspace / "inputs/probe.json",
        "configs": workspace / "configs/configs.npz",
        "assets": assets,
        "usd": assets / "g1_usd/g1_29dof/g1_29dof.usda",
        "mjcf": assets / "g1_description/g1_29dof.xml",
        "motions": assets / "lafan1_g1",
        "policy": (args.policy or workspace / "inputs/policy.pt").expanduser().resolve(),
        "model": (args.model or workspace / "weights/world_model.pt").expanduser().resolve(),
    }


def _internal_options(args) -> list[str]:
    return runtime_options(args)


def stage_commands(args, stage: str) -> list[list[str]]:
    """Build argv lists; dry runs use the same commands as execution."""
    paths = layout(args)
    workspace = paths["workspace"]
    prefix = [str(args.runtime_python.expanduser().absolute()), "-m"]
    runtime = [
        "--checkpoint",
        str(paths["policy"]),
        "--usd",
        str(paths["usd"]),
        "--mjcf",
        str(paths["mjcf"]),
        "--motions",
        str(paths["motions"]),
        "--device",
        args.device,
        "--headless",
        "--seed",
        str(args.seed),
        "--physics-dt",
        str(args.physics_dt),
        "--control-dt",
        str(args.control_dt),
    ]
    if stage == "probe":
        return [[*prefix, PACKAGE + ".simulation.probe", "--out", str(paths["probe"]), *runtime]]
    if stage == "configs":
        return [
            [
                *prefix,
                PACKAGE + ".simulation.make_ideal",
                "--probe",
                str(paths["probe"]),
                "--usd",
                str(paths["usd"]),
                "--out",
                str(paths["ideal"]),
            ],
            [
                *prefix,
                PACKAGE + ".simulation.make_configs",
                "--ideal",
                str(paths["ideal"]),
                "--out",
                str(workspace / "configs"),
                "--count",
                "5",
            ],
        ]
    if stage == "collect-target":
        return [
            [
                *prefix,
                PACKAGE + ".simulation.collect",
                "--configs",
                str(workspace / f"configs/r{robot}/configs.npz"),
                "--ideal",
                str(paths["ideal"]),
                "--out",
                str(workspace / f"data/targets/r{robot}"),
                "--splits",
                "real",
                *runtime,
            ]
            for robot in args.targets
        ]
    if stage == "collect-wm":
        return [
            [
                *prefix,
                PACKAGE + ".simulation.collect",
                "--configs",
                str(paths["configs"]),
                "--ideal",
                str(paths["ideal"]),
                "--out",
                str(workspace / "data/wm"),
                "--splits",
                "train",
                "test",
                "--offsets",
                "0",
                "1",
                "2",
                "3",
                *runtime,
            ]
        ]
    if stage == "evaluate":
        commands = []
        for robot in args.targets:
            for mode, rotations in (("open", (0,)), ("closed", range(args.rotations))):
                for rotation in rotations:
                    commands.append(
                        [
                            *prefix,
                            PACKAGE + ".simulation.evaluate",
                            "--data",
                            str(workspace / f"data/targets/r{robot}"),
                            "--configs",
                            str(workspace / f"configs/r{robot}/configs.npz"),
                            "--ideal",
                            str(paths["ideal"]),
                            "--probe",
                            str(paths["probe"]),
                            "--theta",
                            str(workspace / f"fits/r{robot}/theta_last.npy"),
                            "--out",
                            str(workspace / f"evaluations/r{robot}/rotation{rotation}"),
                            "--mode",
                            mode,
                            "--rotation",
                            str(rotation),
                            "--include-truth",
                            "--window-control-steps",
                            str(args.window_control_steps),
                            "--score-control-steps",
                            str(args.score_control_steps),
                            *runtime,
                        ]
                    )
        return commands
    return [[*prefix, PACKAGE + ".stages", stage, *_internal_options(args)]]


def runtime_environment() -> dict[str, str]:
    """Activate the bundled task overlay only for this recipe's subprocess."""
    environment = dict(os.environ)
    entries = [str(HERE / "runtime"), str(REPOSITORY)]
    if environment.get("PYTHONPATH"):
        entries.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    environment["G1_WM_RUNTIME_OVERLAY"] = "1"
    return environment


def execute_stage(args, stage: str) -> None:
    """Execute a stage and retain its exact commands, durations, and exit status."""
    paths = layout(args)
    execute_commands(
        stage,
        stage_commands(args, stage),
        workspace=paths["workspace"],
        cwd=args.runtime_root.expanduser().resolve() if args.runtime_root else REPOSITORY,
        env=runtime_environment(),
        dry_run=args.dry_run,
        profile=getattr(args, "profile", None),
    )


def main(argv: list[str] | None = None) -> int:
    """Run an individual stage or the frozen-model identification/evaluation flow."""
    parser = create_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    if args.config is not None:
        from examples.wm_calibration.run import main as run_profile  # noqa: PLC0415 -- Avoid launcher import cycle.

        return run_profile(argv)
    if args.stage == "run":
        stages = ["check"]
        if args.source_workspace:
            stages.append("import-data")
        stages.extend(("prepare", "identify", "evaluate", "report"))
    else:
        stages = [args.stage]
    if not args.dry_run:
        destination = layout(args)["workspace"] / "invocations"
        values = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
        write_json(destination / f"{time.time_ns()}.json", values)
    for stage in stages:
        execute_stage(args, stage)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "stages": stages}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
