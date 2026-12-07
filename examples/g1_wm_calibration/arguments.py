# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Central defaults and command-line arguments for the selected G1 recipe."""

import argparse
import math
import sys
from pathlib import Path

PHYSICS_DT = 0.002
CONTROL_DT = 0.02
REFERENCE_MODEL_SHA256 = "5ce4b36ec7206cd07d274109b6b766129bd0622fc4e6736fcd0f8f811cae2ba3"
HELDOUT_CLIPS = ("walk1_subject1", "run1_subject2", "dance2_subject1", "jumps1_subject1")

IDENTIFICATION = {
    "steps": 800,
    "batch_size": 512,
    "window": 32,
    "learning_rate": 0.01,
    "adam_betas": [0.9, 0.999],
    "adam_epsilon": 1e-8,
    "seed": 0,
    "eval_every": 25,
}
WM_BASELINE = {
    "window": 32,
    "batch": 2048,
    "lr": 2e-4,
    "max_updates": 39000,
    "eval_every": 1000,
    "patience": 5,
    "min_improvement": 0.01,
    "seed": 0,
    "prefetch_workers": 4,
}
WM_CONTINUATION = {
    "window": 32,
    "batch": 2048,
    "lr": 3e-5,
    "max_updates": 3200,
    "warmup_updates": 100,
    "min_lr_ratio": 0.1,
    "eval_every": 400,
    "patience": 9,
    "min_improvement": 0.01,
    "seed": 0,
    "prefetch_workers": 1,
}
EVALUATION = {"window_control_steps": 256, "score_control_steps": 100, "rotations": 3}


def create_parser() -> argparse.ArgumentParser:
    """Build the lightweight entry point without loading a simulator or Torch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "check",
            "import-data",
            "probe",
            "configs",
            "collect-target",
            "collect-wm",
            "train-wm",
            "prepare",
            "identify",
            "evaluate",
            "report",
            "run",
        ),
    )
    parser.add_argument("--workspace", type=Path, default=Path("workspace/g1-wm"))
    parser.add_argument("--runtime-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--runtime-root", type=Path, help="Isaac Lab working directory.")
    parser.add_argument("--assets", type=Path, help="G1 tracking data: USD, MJCF, and LAFAN motions.")
    parser.add_argument("--policy", type=Path, help="Pretrained proprioceptive NeRD controller.")
    parser.add_argument(
        "--model", type=Path, help="Frozen 2 ms world model; default: workspace/weights/world_model.pt."
    )
    parser.add_argument(
        "--source-workspace", type=Path, help="Existing workspace containing output/ and optional assets."
    )
    parser.add_argument("--source-model", type=Path, help="World-model checkpoint to import without retraining.")
    parser.add_argument("--source-manifests", type=Path, help="Directory containing rN/development.json and fit.json.")
    parser.add_argument("--robots", type=int, nargs="+", default=list(range(5)), choices=range(5))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics-dt", type=float, default=PHYSICS_DT, help="Physics and observation period [s].")
    parser.add_argument("--control-dt", type=float, default=CONTROL_DT, help="Controller period [s].")
    parser.add_argument("--steps", type=int, default=IDENTIFICATION["steps"])
    parser.add_argument("--batch-size", type=int, default=IDENTIFICATION["batch_size"])
    parser.add_argument("--window", type=int, default=IDENTIFICATION["window"], help="SysID horizon in physics steps.")
    parser.add_argument("--learning-rate", type=float, default=IDENTIFICATION["learning_rate"])
    parser.add_argument("--adam-betas", type=float, nargs=2, default=IDENTIFICATION["adam_betas"])
    parser.add_argument("--adam-epsilon", type=float, default=IDENTIFICATION["adam_epsilon"])
    parser.add_argument("--seed", type=int, default=IDENTIFICATION["seed"])
    parser.add_argument("--eval-every", type=int, default=IDENTIFICATION["eval_every"])
    parser.add_argument("--wm-batch-size", type=int, default=WM_BASELINE["batch"])
    parser.add_argument("--wm-window", type=int, default=WM_BASELINE["window"])
    parser.add_argument("--wm-baseline-updates", type=int, default=WM_BASELINE["max_updates"])
    parser.add_argument("--wm-baseline-lr", type=float, default=WM_BASELINE["lr"])
    parser.add_argument("--wm-continuation-updates", type=int, default=WM_CONTINUATION["max_updates"])
    parser.add_argument("--wm-continuation-lr", type=float, default=WM_CONTINUATION["lr"])
    parser.add_argument("--window-control-steps", type=int, default=EVALUATION["window_control_steps"])
    parser.add_argument("--score-control-steps", type=int, default=EVALUATION["score_control_steps"])
    parser.add_argument("--rotations", type=int, default=EVALUATION["rotations"], choices=(3,))
    parser.add_argument("--dry-run", action="store_true", help="Print the stage commands without creating outputs.")
    return parser


def validate_args(args, parser: argparse.ArgumentParser) -> None:
    """Reject invalid values and data/model rates outside this recipe."""
    for name, expected in (("physics_dt", PHYSICS_DT), ("control_dt", CONTROL_DT)):
        if not math.isclose(getattr(args, name), expected, rel_tol=0, abs_tol=1e-12):
            parser.error(f"--{name.replace('_', '-')} must be {expected} for this 2 ms model recipe")
    for name in (
        "steps",
        "batch_size",
        "window",
        "eval_every",
        "wm_batch_size",
        "wm_window",
        "wm_baseline_updates",
        "wm_continuation_updates",
        "window_control_steps",
        "score_control_steps",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("learning_rate", "adam_epsilon", "wm_baseline_lr", "wm_continuation_lr"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if any(not math.isfinite(value) or not 0 <= value < 1 for value in args.adam_betas):
        parser.error("--adam-betas must be finite and in [0, 1)")
    if args.score_control_steps > args.window_control_steps:
        parser.error("--score-control-steps cannot exceed --window-control-steps")
    if len(args.robots) != len(set(args.robots)):
        parser.error("--robots must not contain duplicates")


def identification_settings(args) -> dict:
    """Return the effective differentiable identification arguments."""
    return {name: getattr(args, name) for name in IDENTIFICATION}


def world_model_settings(args, stage: str) -> dict:
    """Return the selected baseline or continuation training arguments."""
    result = dict(WM_BASELINE if stage == "baseline" else WM_CONTINUATION)
    result.update(batch=args.wm_batch_size, window=args.wm_window, seed=args.seed)
    result["max_updates"] = getattr(args, f"wm_{stage}_updates")
    result["lr"] = getattr(args, f"wm_{stage}_lr")
    return result
