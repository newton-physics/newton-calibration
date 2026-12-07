# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep the original G1 CLI defaults over the shared profile-aware parser."""

import math
from pathlib import Path

from examples.wm_calibration import arguments as _shared

CONTROL_DT = _shared.CONTROL_DT
EVALUATION = _shared.EVALUATION
IDENTIFICATION = _shared.IDENTIFICATION
PHYSICS_DT = _shared.PHYSICS_DT
WM_BASELINE = _shared.WM_BASELINE
WM_CONTINUATION = _shared.WM_CONTINUATION
identification_settings = _shared.identification_settings
world_model_settings = _shared.world_model_settings

REFERENCE_MODEL_SHA256 = "5ce4b36ec7206cd07d274109b6b766129bd0622fc4e6736fcd0f8f811cae2ba3"
HELDOUT_CLIPS = ("walk1_subject1", "run1_subject2", "dance2_subject1", "jumps1_subject1")


def create_parser():
    """Build the backward-compatible lightweight G1 entry point."""
    parser = _shared.create_parser(require_config=False)
    parser.set_defaults(workspace=Path("workspace/g1-wm"))
    return parser


def validate_args(args, parser) -> None:
    """Validate shared options and the unconfigured legacy G1 timing contract."""
    _shared.validate_args(args, parser)
    if getattr(args, "robot_profile", None) is not None:
        return
    for name, expected in (("physics_dt", PHYSICS_DT), ("control_dt", CONTROL_DT)):
        if not math.isclose(getattr(args, name), expected, rel_tol=0, abs_tol=1e-12):
            parser.error(f"--{name.replace('_', '-')} must be {expected} for the G1 native model recipe")
    if not set(args.robots) <= set(range(5)):
        parser.error("--robots must select G1 configurations 0 through 4")
    if args.rotations != 3:
        parser.error("--rotations must be 3 for the G1 recipe")
