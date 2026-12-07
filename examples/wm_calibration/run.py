# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a world-model calibration workflow selected by a versioned JSON profile."""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

from .arguments import create_parser as _create_parser
from .arguments import validate_args
from .artifacts import write_json
from .config import load_adapter, profile_identity


def create_parser():
    """Build the lightweight shared parser requiring an explicit robot profile."""
    parser = _create_parser()
    parser.description = __doc__
    return parser


def parse_args(argv: list[str] | None = None) -> tuple:
    """Return validated shared arguments and their selected effective profile."""
    parser = create_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args, args.robot_profile


def stage_plan(args) -> list[str]:
    """Expand the retained-model flow; fresh collection and training stay explicit."""
    if args.stage != "run":
        return [args.stage]
    stages = ["check"]
    if args.source_workspace:
        stages.append("import-data")
    return [*stages, "prepare", "identify", "evaluate", "report"]


def stage_commands(args, stage: str, profile: dict | None = None) -> list[list[str]]:
    """Build the selected adapter's exact subprocess arguments without side effects."""
    profile = args.robot_profile if profile is None else profile
    return load_adapter(profile["adapter"]).commands(stage, args, profile)


def execute_stage(args, stage: str, profile: dict | None = None) -> None:
    """Run one selected adapter stage in the explicitly chosen scientific runtime."""
    profile = args.robot_profile if profile is None else profile
    if args.dry_run:
        for command in stage_commands(args, stage, profile):
            print(shlex.join(command), flush=True)
        return
    load_adapter(profile["adapter"]).execute(stage, args, profile)


def invocation_record(args) -> dict:
    """Return JSON-compatible arguments and source/effective configuration hashes."""
    values = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if not name.startswith("_")
    }
    values["effective_profile"] = values.pop("robot_profile")
    values["robot_profile"] = profile_identity(args.robot_profile)
    return values


def main(argv: list[str] | None = None) -> int:
    """Run one stage or the retained frozen-model identification/evaluation flow."""
    args, profile = parse_args(argv)
    stages = stage_plan(args)
    summary = {
        "robot_profile": profile_identity(profile),
        "adapter": profile["adapter"],
        "robot": profile["robot"],
        "timing": profile["timing"],
        "stages": stages,
    }
    if not args.dry_run:
        destination = args.workspace.expanduser().resolve() / "invocations"
        write_json(destination.parent / "effective_profile.json", profile)
        write_json(destination / f"{time.time_ns()}.json", {**summary, **invocation_record(args)})
    for stage in stages:
        execute_stage(args, stage, profile)
    if args.dry_run:
        print(json.dumps({"dry_run": True, **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
