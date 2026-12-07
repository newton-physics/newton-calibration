# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared defaults and command-line arguments for profile-selected world-model workflows."""

import argparse
import math
import sys
from pathlib import Path

from .config import attach_profile, load_profile, profile_defaults

PHYSICS_DT = 0.002
CONTROL_DT = 0.02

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
    "max_updates": 27000,
    "fixed_steps": True,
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
    "max_updates": 3000,
    "fixed_steps": True,
    "warmup_updates": 100,
    "min_lr_ratio": 0.1,
    "eval_every": 400,
    "patience": 9,
    "min_improvement": 0.01,
    "seed": 0,
    "prefetch_workers": 1,
}
EVALUATION = {"window_control_steps": 256, "score_control_steps": 100, "rotations": 3}


class _ProfileParser(argparse.ArgumentParser):
    """Apply a JSON profile before parsing explicit CLI options."""

    def parse_args(self, args=None, namespace=None):
        values = sys.argv[1:] if args is None else list(args)
        if "--help" in values or "-h" in values:
            return super().parse_args(values, namespace)
        selector = argparse.ArgumentParser(add_help=False)
        selector.add_argument("--config", type=Path)
        selected, _ = selector.parse_known_args(values)
        selected.config = selected.config or getattr(self, "default_config", None)
        if selected.config is None:
            return super().parse_args(values, namespace)
        try:
            profile = load_profile(selected.config)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.error(str(error))
        previous = [(action, action.default) for action in self._actions]
        previous_defaults = dict(self._defaults)
        try:
            self.set_defaults(**profile_defaults(profile))
            result = super().parse_args(values, namespace)
        finally:
            self._defaults = previous_defaults
            for action, default in previous:
                action.default = default
        result.config = Path(profile["config_path"])
        result._profile_cli_options = set()
        for value in values:
            if not value.startswith("--"):
                continue
            option = value.split("=", 1)[0]
            matches = [action for flag, action in self._option_string_actions.items() if flag == option]
            if not matches:
                matches = [action for flag, action in self._option_string_actions.items() if flag.startswith(option)]
            if matches:
                result._profile_cli_options.add(matches[0].dest)
        try:
            attach_profile(result, profile)
        except (ValueError, TypeError, KeyError) as error:
            self.error(str(error))
        return result


def create_parser(*, default_config: Path | None = None, require_config: bool = True) -> argparse.ArgumentParser:
    """Build the lightweight entry point without loading a simulator or Torch."""
    parser = _ProfileParser(description=__doc__)
    parser.default_config = default_config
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
    parser.add_argument(
        "--config",
        type=Path,
        required=require_config and default_config is None,
        help="Versioned JSON robot profile selecting a workflow adapter.",
    )
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--runtime-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--runtime-root", type=Path, help="Scientific runtime working directory.")
    parser.add_argument("--assets", type=Path, help="Robot assets used by the selected adapter.")
    parser.add_argument("--policy", type=Path, help="Frozen robot controller checkpoint.")
    parser.add_argument("--model", type=Path, help="Frozen world model; default: workspace/weights/world_model.pt.")
    parser.add_argument(
        "--source-workspace", type=Path, help="Existing workspace containing output/ and optional assets."
    )
    parser.add_argument("--source-model", type=Path, help="World-model checkpoint to import without retraining.")
    parser.add_argument("--source-manifests", type=Path, help="Directory containing rN/development.json and fit.json.")
    parser.add_argument("--robots", type=int, nargs="+", default=list(range(5)))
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
    parser.add_argument("--rotations", type=int, default=EVALUATION["rotations"])
    parser.add_argument("--dry-run", action="store_true", help="Print the stage commands without creating outputs.")
    return parser


def validate_args(args, parser: argparse.ArgumentParser) -> None:
    """Reject invalid values and data/model rates outside this recipe."""
    profile = getattr(args, "robot_profile", None)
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
    if profile and not set(args.robots) <= set(profile["dataset"]["robots"]):
        parser.error("--robots must select configurations defined by the robot profile")
    if args.seed < 0 or args.rotations <= 0:
        parser.error("--seed must be nonnegative and --rotations must be positive")


def identification_settings(args) -> dict:
    """Return the effective differentiable identification arguments."""
    return {name: getattr(args, name) for name in IDENTIFICATION}


def world_model_settings(args, stage: str) -> dict:
    """Return the selected baseline or continuation training arguments."""
    profile = getattr(args, "robot_profile", None)
    if profile:
        return dict(profile["world_model"][stage])
    result = dict(WM_BASELINE if stage == "baseline" else WM_CONTINUATION)
    result.update(batch=args.wm_batch_size, window=args.wm_window, seed=args.seed)
    result["max_updates"] = getattr(args, f"wm_{stage}_updates")
    result["lr"] = getattr(args, f"wm_{stage}_lr")
    return result
