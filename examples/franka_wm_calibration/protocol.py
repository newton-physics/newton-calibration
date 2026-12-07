# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep the simulator runtime optional.

"""Freeze deterministic joint excitation, corpus splits and private target plants."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import numpy as np

from .data import CONTROL_DT, PHYSICS_DT, atomic_json, canonical_sha256, sha256_file, timing_metadata
from .params import DIM, Ideal, sample_valid

DEFAULTS = {
    "wm_train_configs": 1024,
    "wm_dev_configs": 64,
    "wm_episodes_per_config": 4,
    "target_configs": 5,
    "target_fit_episodes": 36,
    "target_heldout_episodes": 4,
    "duration_s": 10.0,
    "seed": 1701,
}
SMOKE_DEFAULTS = {
    "wm_train_configs": 4,
    "wm_dev_configs": 2,
    "wm_episodes_per_config": 2,
    "target_configs": 2,
    "target_fit_episodes": 6,
    "target_heldout_episodes": 2,
    "duration_s": 1.0,
}


def _command(controls, seed):
    from .sim import HOME, JOINT_LOWER, JOINT_UPPER

    rng = np.random.default_rng(seed)
    time = np.arange(controls, dtype=np.float64) * CONTROL_DT
    phases = rng.uniform(-np.pi, np.pi, (7, 3))
    frequencies = rng.uniform(0.08, 0.45, (7, 3))
    wave = np.sin(2 * np.pi * time[:, None, None] * frequencies + phases)
    wave = (wave - wave[:1]).mean(axis=-1)
    envelope = 1 - np.exp(-time[:, None] / 0.6)
    margin = np.minimum(HOME - JOINT_LOWER, JOINT_UPPER - HOME)
    amplitude = np.minimum(0.32, 0.25 * margin) * rng.uniform(0.65, 1.0, 7)
    commands = HOME + amplitude * envelope * wave
    if np.any(commands <= JOINT_LOWER + 0.02) or np.any(commands >= JOINT_UPPER - 0.02):
        raise ValueError("Generated joint target exceeds the frozen joint safety margin")
    return commands.astype(np.float32)


def prepare(ideal, out, *, profile=None, smoke=False, options=None):
    """Prepare all inputs before collection, keeping target theta in ``private/``.

    Args:
        ideal: Nominal parameter readback, or its JSON path.
        out: New prepared-input directory.
        profile: Optional settings dictionary, or ``full``/``smoke`` profile name.
        smoke: Use a bounded, explicitly non-formal corpus.
        options: Explicit corpus counts, duration [s] and public WM/controller seed.
    """
    if profile not in (None, "full", "default", "smoke") and not isinstance(profile, dict):
        raise ValueError("Protocol profile must be full, smoke or a settings dictionary")
    smoke = bool(smoke or profile == "smoke")
    settings = {**DEFAULTS, **(SMOKE_DEFAULTS if smoke else {})}
    overrides = {**(profile if isinstance(profile, dict) else {}), **(options or {})}
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown protocol settings: {sorted(unknown)}")
    settings.update(overrides)
    for name in set(DEFAULTS) - {"duration_s", "seed"}:
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(settings["seed"], (int, np.integer)) or settings["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    duration = float(settings["duration_s"])
    controls = round(duration / CONTROL_DT)
    if not np.isfinite(duration) or controls < 1 or not np.isclose(controls * CONTROL_DT, duration):
        raise ValueError("Duration must be a positive integer multiple of the control period")
    settings["duration_s"] = duration
    out = Path(out)
    if (out / "protocol.json").exists():
        raise FileExistsError("Prepared protocol already exists; frozen inputs cannot be overwritten")
    out.mkdir(parents=True, exist_ok=True)
    private = out / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    (out / "commands").mkdir(exist_ok=True)
    ideal = Ideal.load(ideal) if isinstance(ideal, (str, Path)) else ideal
    ideal.save(out / "ideal.json")
    train_count, dev_count = settings["wm_train_configs"], settings["wm_dev_configs"]
    wm_count = train_count + dev_count
    wm_theta = sample_valid(ideal, wm_count, seed=int(settings["seed"]))
    wm_ids = np.arange(wm_count, dtype=np.int64)
    wm_split = np.asarray(["train"] * train_count + ["dev"] * dev_count)
    np.savez(out / "wm_configs.npz", theta=wm_theta, config_ids=wm_ids, split=wm_split)
    secret_seed = secrets.randbits(63)
    np.savez(
        private / "target_configs.npz",
        theta=sample_valid(ideal, settings["target_configs"], seed=secret_seed),
        config_ids=np.arange(settings["target_configs"], dtype=np.int64),
        seed=np.asarray(secret_seed, dtype=np.int64),
    )
    (private / "target_configs.npz").chmod(0o600)
    commands, plans = {}, {"wm": [], "target": []}
    for kind, count in (
        ("wm", settings["wm_episodes_per_config"]),
        ("target", settings["target_fit_episodes"] + settings["target_heldout_episodes"]),
    ):
        for episode in range(count):
            command_id = f"{kind}_{episode:03d}"
            relative = f"commands/{command_id}.npy"
            np.save(out / relative, _command(controls, int(settings["seed"]) + 10000 * (kind == "target") + episode))
            commands[command_id] = {"path": relative, "sha256": sha256_file(out / relative), "controls": controls}
        for config in range(wm_count if kind == "wm" else settings["target_configs"]):
            for episode in range(count):
                split = (
                    str(wm_split[config])
                    if kind == "wm"
                    else ("fit" if episode < settings["target_fit_episodes"] else "heldout")
                )
                plans[kind].append(
                    {
                        "episode_id": f"{kind}_c{config:04d}_e{episode:03d}",
                        "config_id": config,
                        "robot_id": config,
                        "episode_index": episode,
                        "split": split,
                        "command_id": f"{kind}_{episode:03d}",
                        "seed": int(settings["seed"]) + 100000 * (kind == "target") + config * count + episode,
                    }
                )
    formal = not smoke and all(settings[key] == value for key, value in DEFAULTS.items() if key != "seed")
    protocol = {
        "version": 1,
        "morphology": "franka",
        "formal": formal,
        "settings": settings,
        "state_layout": "encoder_q7_dq7",
        "action_layout": "absolute_encoder_position_target7",
        "theta_dim": DIM,
        **timing_metadata(),
        "duration_s": duration,
        "control_steps": controls,
        "physics_steps": controls * round(CONTROL_DT / PHYSICS_DT),
        "controller": {
            "type": "deterministic_joint_multisine",
            "action_units": "rad",
            "initial_state": "home_encoder_q_zero_dq",
            "command_ids_disjoint_between_wm_and_target": True,
            "frozen_before_collection": True,
        },
        "ideal": {"path": "ideal.json", "sha256": sha256_file(out / "ideal.json")},
        "wm_configs": {"path": "wm_configs.npz", "sha256": sha256_file(out / "wm_configs.npz")},
        "target_configs": {
            "path": "private/target_configs.npz",
            "sha256": sha256_file(private / "target_configs.npz"),
            "access": "collector_and_final_evaluation_only",
        },
        "commands": commands,
        "wm": {
            "config_count": wm_count,
            "episodes_per_config": settings["wm_episodes_per_config"],
            "episodes": plans["wm"],
        },
        "target": {
            "config_count": settings["target_configs"],
            "episodes_per_config": settings["target_fit_episodes"] + settings["target_heldout_episodes"],
            "episodes": plans["target"],
        },
    }
    atomic_json(out / "protocol.json", protocol)
    receipt = {
        "status": "complete",
        "protocol": "protocol.json",
        "protocol_sha256": canonical_sha256(protocol),
        "formal": formal,
        "expected_wm_episodes": len(plans["wm"]),
        "expected_target_episodes": len(plans["target"]),
        "settings": settings,
    }
    atomic_json(out / "prepare_receipt.json", receipt)
    return receipt


def load_protocol(protocol):
    """Load and validate public frozen inputs without reading target theta."""
    if isinstance(protocol, dict):
        root = Path(protocol["root"])
        path = root / "protocol.json"
    else:
        path = Path(protocol)
        path = path / "protocol.json" if path.is_dir() else path
        root = path.parent
    record = json.loads(path.read_text())
    if record.get("version") != 1 or record.get("morphology") != "franka":
        raise ValueError("A versioned Franka experiment protocol is required")
    receipt = json.loads((root / "prepare_receipt.json").read_text())
    if canonical_sha256(record) != receipt["protocol_sha256"]:
        raise ValueError("Frozen experiment protocol SHA mismatch")
    for info in (record["ideal"], record["wm_configs"], *record["commands"].values()):
        path = (root / info["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != info["sha256"]:
            raise ValueError("Frozen prepared input SHA mismatch")
    return root, record
