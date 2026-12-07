# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Load versioned robot profiles and their explicitly selected workflow adapters."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import re
from pathlib import Path

_PATHS = {
    "workspace",
    "runtime_python",
    "runtime_root",
    "assets",
    "policy",
    "model",
    "source_workspace",
    "source_model",
    "source_manifests",
}
_IDENTITY = {"config_path", "config_sha256", "profile_sha256"}
_IDENTIFICATION = {"steps", "batch_size", "window", "learning_rate", "adam_betas", "adam_epsilon", "seed", "eval_every"}
_WM = {
    "window",
    "batch",
    "lr",
    "max_updates",
    "fixed_steps",
    "eval_every",
    "patience",
    "min_improvement",
    "seed",
    "prefetch_workers",
}
_SCHEMA = {
    "schema_version": None,
    "adapter": None,
    "adapter_options": None,
    "robot": {"name", "joint_count", "state_dim", "parameter_dim", "sensor_channels", "loss_denominator"},
    "timing": {"physics_dt", "control_dt"},
    "identification": _IDENTIFICATION,
    "world_model": {"baseline", "continuation", "floor_scale"},
    "dataset": {"count", "robots", "train_offsets", "development_windows", "heldout_clips"},
    "evaluation": {"window_control_steps", "score_control_steps", "rotations"},
    "paths": _PATHS,
    "runtime": {"device"},
}
_DEFAULTS = {
    "schema_version": 1,
    "adapter_options": {},
    "timing": {"physics_dt": 0.002, "control_dt": 0.02},
    "identification": {
        "steps": 800,
        "batch_size": 512,
        "window": 32,
        "learning_rate": 0.01,
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": 1e-8,
        "seed": 0,
        "eval_every": 25,
    },
    "world_model": {
        "baseline": {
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
        },
        "continuation": {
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
        },
        "floor_scale": 0.1,
    },
    "dataset": {"count": 5, "robots": [0, 1, 2, 3, 4], "train_offsets": [0, 1, 2, 3], "development_windows": 288},
    "evaluation": {"window_control_steps": 256, "score_control_steps": 100, "rotations": 3},
    "paths": {},
    "runtime": {"device": "cuda:0"},
}


def _read(path: Path) -> dict:
    with path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("Robot configuration must contain a JSON object")
    return value


def _merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _keys(value: dict, allowed: set, label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")


def _positive(value, label: str, *, integer: bool = False, zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if (integer and not isinstance(value, int)) or value < 0 or (not zero and value == 0):
        raise ValueError(
            f"{label} must be {'a nonnegative' if zero else 'a positive'} {'integer' if integer else 'number'}"
        )


def load_adapter(name: str):
    """Load an explicitly named module implementing the workflow adapter protocol."""
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name) is None:
        raise ValueError("adapter must be a Python module path")
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        raise ValueError(f"Cannot import workflow adapter {name}: {error}") from error
    for method in ("validate_profile", "commands", "execute"):
        if not callable(getattr(module, method, None)):
            raise ValueError(f"Workflow adapter {name} must implement {method}()")
    return module


def validate_profile(profile: dict) -> None:
    """Validate the shared schema, then ask the adapter to check its robot contract."""
    _keys(profile, set(_SCHEMA) | _IDENTITY, "configuration")
    if type(profile.get("schema_version")) is not int or profile["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    for key, allowed in _SCHEMA.items():
        if allowed is not None:
            _keys(profile.get(key), allowed, key)
    adapter = load_adapter(profile.get("adapter"))
    if not isinstance(profile.get("adapter_options", {}), dict):
        raise ValueError("adapter_options must be an object")
    robot = profile["robot"]
    if not isinstance(robot.get("name"), str) or not robot["name"]:
        raise ValueError("robot.name must be a nonempty string")
    for key in ("joint_count", "state_dim", "parameter_dim", "loss_denominator"):
        _positive(robot.get(key), f"robot.{key}", integer=True)
    channels = robot.get("sensor_channels")
    if not isinstance(channels, list) or len(channels) != 2:
        raise ValueError("robot.sensor_channels must contain sensor and full-state loss counts")
    for value in channels:
        _positive(value, "robot.sensor_channels", integer=True)
    if channels[0] > channels[1] or channels[1] != robot["loss_denominator"]:
        raise ValueError("Sensor channels must fit the full-state loss denominator")
    timing = profile["timing"]
    for key in ("physics_dt", "control_dt"):
        _positive(timing.get(key), f"timing.{key}")
    ratio = timing["control_dt"] / timing["physics_dt"]
    if not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9) or ratio < 1:
        raise ValueError("control_dt must be a positive integer multiple of physics_dt")
    identification = profile["identification"]
    for key in _IDENTIFICATION - {"adam_betas"}:
        _positive(
            identification[key],
            f"identification.{key}",
            integer=key in {"steps", "batch_size", "window", "seed", "eval_every"},
            zero=key == "seed",
        )
    betas = identification["adam_betas"]
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x < 1
            for x in betas
        )
    ):
        raise ValueError("identification.adam_betas must contain two finite values in [0, 1)")
    for stage in ("baseline", "continuation"):
        values = profile["world_model"][stage]
        allowed = _WM | ({"warmup_updates", "min_lr_ratio"} if stage == "continuation" else set())
        _keys(values, allowed, f"world_model.{stage}")
        for key, value in values.items():
            if key == "fixed_steps":
                if not isinstance(value, bool):
                    raise ValueError(f"world_model.{stage}.fixed_steps must be a boolean")
                continue
            _positive(
                value,
                f"world_model.{stage}.{key}",
                integer=key not in {"lr", "min_improvement", "min_lr_ratio"},
                zero=key in {"seed", "warmup_updates", "min_improvement", "min_lr_ratio"},
            )
        if values["min_improvement"] >= 1:
            raise ValueError(f"world_model.{stage}.min_improvement must be less than 1")
        if "min_lr_ratio" in values and values["min_lr_ratio"] > 1:
            raise ValueError("world_model.continuation.min_lr_ratio cannot exceed 1")
        if "warmup_updates" in values and values["warmup_updates"] >= values["max_updates"]:
            raise ValueError("world_model.continuation.warmup_updates must be less than max_updates")
    _positive(profile["world_model"]["floor_scale"], "world_model.floor_scale")
    dataset = profile["dataset"]
    _positive(dataset["count"], "dataset.count", integer=True)
    for key in ("robots", "train_offsets"):
        values = dataset[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"dataset.{key} must be a nonempty list")
        for value in values:
            _positive(value, f"dataset.{key}", integer=True, zero=True)
        if len(values) != len(set(values)):
            raise ValueError(f"dataset.{key} must not contain duplicates")
    if len(dataset["robots"]) != dataset["count"]:
        raise ValueError("dataset.count must match the number of target robot configurations")
    _positive(dataset["development_windows"], "dataset.development_windows", integer=True)
    if "heldout_clips" in dataset and (
        not isinstance(dataset["heldout_clips"], list)
        or any(not isinstance(name, str) or not name for name in dataset["heldout_clips"])
    ):
        raise ValueError("dataset.heldout_clips must contain nonempty clip names")
    evaluation = profile["evaluation"]
    for key, value in evaluation.items():
        _positive(value, f"evaluation.{key}", integer=True)
    if evaluation["score_control_steps"] > evaluation["window_control_steps"]:
        raise ValueError("The evaluation score horizon must fit its window")
    for key, value in profile["paths"].items():
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"paths.{key} must be a nonempty path string or null")
    if not isinstance(profile["runtime"]["device"], str) or not profile["runtime"]["device"]:
        raise ValueError("runtime.device must be a nonempty string")
    json.dumps(profile, allow_nan=False)
    adapter.validate_profile(profile)


def _digest(profile: dict) -> str:
    payload = {key: value for key, value in profile.items() if key not in _IDENTITY}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load_profile(path: str | Path) -> dict:
    """Merge common and adapter defaults with JSON, resolving paths at the source."""
    source = Path(path).expanduser().resolve()
    overrides = _read(source)
    _keys(overrides, set(_SCHEMA), "configuration")
    adapter = load_adapter(overrides.get("adapter"))
    default_factory = getattr(adapter, "default_profile", None)
    defaults = default_factory() if callable(default_factory) else {}
    if not isinstance(defaults, dict):
        raise ValueError("adapter.default_profile() must return a dictionary")
    profile = _merge(_merge(_DEFAULTS, defaults), overrides)
    validate_profile(profile)
    for key, value in profile["paths"].items():
        if value is not None:
            target = Path(value).expanduser()
            if not target.is_absolute():
                target = source.parent / target
            profile["paths"][key] = str(target.absolute() if key == "runtime_python" else target.resolve())
    profile.update(config_path=str(source), config_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    profile["profile_sha256"] = _digest(profile)
    return profile


def profile_defaults(profile: dict) -> dict:
    """Translate a profile into the shared command-line defaults."""
    result = dict(profile["identification"])
    result.update(profile["timing"], **profile["evaluation"], **profile["runtime"])
    result.update({key: Path(value) if value is not None else None for key, value in profile["paths"].items()})
    result["robots"] = list(profile["dataset"]["robots"])
    baseline, continuation = (profile["world_model"][name] for name in ("baseline", "continuation"))
    result.update(
        wm_batch_size=baseline["batch"],
        wm_window=baseline["window"],
        wm_baseline_updates=baseline["max_updates"],
        wm_baseline_lr=baseline["lr"],
        wm_continuation_updates=continuation["max_updates"],
        wm_continuation_lr=continuation["lr"],
    )
    return result


def effective_profile(args, profile: dict) -> dict:
    """Record effective settings after explicit command-line overrides."""
    result = copy.deepcopy(profile)
    for section in ("identification", "timing", "evaluation", "runtime"):
        for key in result[section]:
            if hasattr(args, key):
                result[section][key] = getattr(args, key)
    for key in _PATHS:
        value = getattr(args, key, None)
        if value is not None:
            target = Path(value).expanduser()
            result["paths"][key] = str(target.absolute() if key == "runtime_python" else target.resolve())
    for stage in ("baseline", "continuation"):
        settings = result["world_model"][stage]
        settings.update(max_updates=getattr(args, f"wm_{stage}_updates"), lr=getattr(args, f"wm_{stage}_lr"))
        for option, key in (("wm_batch_size", "batch"), ("wm_window", "window"), ("seed", "seed")):
            if option in getattr(args, "_profile_cli_options", ()):
                settings[key] = getattr(args, option)
    validate_profile(result)
    result["profile_sha256"] = _digest(result)
    return result


def profile_identity(profile: dict | None) -> dict:
    """Return source and effective-settings identifiers for artifact receipts."""
    if profile is None:
        return {}
    return {
        "robot": profile["robot"]["name"],
        "adapter": profile["adapter"],
        **{key: profile[key] for key in sorted(_IDENTITY)},
    }


def attach_profile(args, profile: dict) -> dict:
    """Bind validated effective settings to an argument namespace."""
    args.robot_profile = effective_profile(args, profile)
    return args.robot_profile


def runtime_options(args) -> list[str]:
    """Rebase child CLI paths while preserving the selected virtualenv interpreter."""
    result = []
    explicit = getattr(args, "_profile_cli_options", ())
    for name, value in vars(args).items():
        if name in {"stage", "dry_run", "robot_profile"} or name.startswith("_") or value is None:
            continue
        if getattr(args, "robot_profile", None) and not isinstance(value, Path) and name not in explicit:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(flag)
        elif isinstance(value, (list, tuple)):
            result.extend((flag, *(str(item) for item in value)))
        elif isinstance(value, Path):
            target = value.expanduser().absolute() if name == "runtime_python" else value.expanduser().resolve()
            result.extend((flag, str(target)))
        else:
            result.extend((flag, str(value)))
    return result
