# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Held-out action replay and frozen-policy comparison for Go2.

This module has no simulator imports.  A batch plant implements reset(states),
step(raw_actions), close(); a policy implements act(state, command, step,
previous_action).  Both operate on NumPy arrays.  All initial states, command
streams and seeds are shared by the three plants; only plant theta changes.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .metrics import (
    ACTION_DIM,
    METRIC_UNITS,
    STATE_DIM,
    balanced_aggregate,
    plant_parameter_status,
    squared_errors,
    statistics,
)

__all__ = ["run_evaluation"]

GROUPS = ("ideal", "wm", "truth")


def sampling_timing_matches(metadata: Mapping, spec: Mapping, *, nested=()) -> bool:
    """Require explicit matching physics and control periods in seconds."""
    locations = [metadata] + [metadata[name] for name in nested if isinstance(metadata.get(name), Mapping)]
    for canonical, alias in (("physics_dt_s", "physics_dt"), ("control_dt_s", "control_dt")):
        values = [location[key] for location in locations for key in (canonical, alias) if key in location]
        if not values:
            return False
        try:
            if any(
                not np.isfinite(float(v)) or not np.isclose(float(v), float(spec[canonical]), rtol=1e-10, atol=1e-12)
                for v in values
            ):
                return False
        except (TypeError, ValueError):
            return False
    return True


def model_sampling_metadata(path: Path | str, protocol: Mapping) -> dict:
    """Read checkpoint timing without constructing or executing the world model."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("morphology") != "go2" or not isinstance(checkpoint.get("model_config"), Mapping):
        raise ValueError("P7 requires a versioned Go2 world-model checkpoint")
    config, spec = checkpoint["model_config"], evaluation_spec(protocol)
    if not sampling_timing_matches(config, spec) or not sampling_timing_matches(
        checkpoint, spec, nested=("model_config",)
    ):
        raise ValueError("World-model sampling rates differ from frozen P7 protocol")
    return {
        "physics_dt_s": float(spec["physics_dt_s"]),
        "control_dt_s": float(spec["control_dt_s"]),
        "physics_substeps_per_control": int(round(float(spec["control_dt_s"]) / float(spec["physics_dt_s"]))),
        "checkpoint_timing": "explicit",
    }


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path: Path | str, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass
class Episode:
    robot_id: str
    rotation_id: str
    trajectory_id: str
    states: np.ndarray
    actions: np.ndarray
    commands: np.ndarray
    seed: int
    split: str = "heldout"
    metadata: dict = field(default_factory=dict)

    @property
    def key(self):
        return str(self.robot_id), str(self.rotation_id), str(self.trajectory_id)

    def validate(self):
        t = len(self.actions)
        if (
            self.states.shape != (t + 1, STATE_DIM)
            or self.actions.shape != (t, ACTION_DIM)
            or self.commands.shape != (t, 3)
        ):
            raise ValueError(f"Invalid control-level episode shapes for {self.key}")
        if not all(np.isfinite(x).all() for x in (self.states, self.actions, self.commands)):
            raise ValueError(f"Nonfinite reference episode {self.key}")
        if np.any(np.linalg.norm(self.states[:, 3:7], axis=-1) < 1e-12):
            raise ValueError(f"Invalid reference quaternion {self.key}")


def evaluation_spec(protocol: Mapping) -> dict:
    """The root protocol may contain additional training and resource sections."""
    spec = dict(protocol.get("evaluation", protocol))
    for name in ("robot_ids", "rotations", "heldout_trajectory_ids", "physics_dt_s", "control_dt_s"):
        if name not in spec and name in protocol:
            spec[name] = protocol[name]
        elif (
            name in ("physics_dt_s", "control_dt_s")
            and name in protocol
            and not np.isclose(float(spec[name]), float(protocol[name]), rtol=1e-10, atol=1e-12)
        ):
            raise ValueError(f"Evaluation {name} differs from root protocol")
    required = (
        "robot_ids",
        "rotations",
        "heldout_trajectory_ids",
        "trajectory_controls",
        "physics_dt_s",
        "control_dt_s",
        "open_window_controls",
        "open_window_stride_controls",
        "open_primary_controls",
        "horizon_controls",
        "failure_rule",
    )
    missing = [name for name in required if name not in spec]
    if missing:
        raise ValueError(f"Evaluation protocol missing fields: {missing}")
    for name in ("robot_ids", "rotations", "heldout_trajectory_ids"):
        spec[name] = [str(v) for v in spec[name]]
        if len(spec[name]) != len(set(spec[name])) or not spec[name]:
            raise ValueError(f"Protocol {name} must contain unique, nonempty identifiers")
    spec["formal"] = bool(protocol.get("formal", spec.get("formal", not protocol.get("pilot", False))))
    if spec["formal"] and (len(spec["robot_ids"]) != 5 or len(spec["rotations"]) != 3):
        raise ValueError("Formal P7 requires exactly five target robots and three slot rotations")
    if not spec["formal"] and (not 1 <= len(spec["robot_ids"]) <= 5 or not 1 <= len(spec["rotations"]) <= 3):
        raise ValueError("A nonformal pilot requires one to five robots and one to three rotations")
    spec["open_rotations"] = [str(v) for v in spec.get("open_rotations", spec["rotations"][:1])]
    if len(spec["open_rotations"]) != 1 or not set(spec["open_rotations"]).issubset(spec["rotations"]):
        raise ValueError("P7 open loop uses exactly one fixed slot rotation")
    physics_dt, control_dt = float(spec["physics_dt_s"]), float(spec["control_dt_s"])
    if (
        not np.isfinite(physics_dt)
        or physics_dt <= 0
        or not np.isfinite(control_dt)
        or not np.isclose(physics_dt, 0.002, rtol=1e-10, atol=1e-12)
        or not np.isclose(control_dt, 0.02, rtol=1e-10, atol=1e-12)
        or not np.isclose(control_dt / physics_dt, round(control_dt / physics_dt), rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Go2 evaluation requires 2 ms physics/recording and 20 ms control")
    w, stride, primary = (
        int(spec[k]) for k in ("open_window_controls", "open_window_stride_controls", "open_primary_controls")
    )
    if w <= 0 or stride <= 0 or primary != 100 or primary > w:
        raise ValueError("P7 primary horizon is the first 100 control steps (2 s)")
    if w != 256:
        raise ValueError("P7 long replay horizon is 256 control steps (5.12 s)")
    horizons = [int(h) for h in spec["horizon_controls"]]
    if (
        sorted(set(horizons)) != horizons
        or not {primary, w}.issubset(horizons)
        or any(h < 1 or h > w for h in horizons)
    ):
        raise ValueError("Horizon curve must be sorted, unique and include primary/long horizons")
    if set(map(str, spec["trajectory_controls"])) != set(spec["heldout_trajectory_ids"]):
        raise ValueError("trajectory_controls must specify every held-out trajectory")
    if any(int(spec["trajectory_controls"][name]) < w for name in spec["heldout_trajectory_ids"]):
        raise ValueError("Every held-out trajectory must supply a full open-loop window")
    rule = dict(spec["failure_rule"])
    if "min_root_height_m" not in rule and "min_base_height_m" in rule:
        rule["min_root_height_m"] = rule["min_base_height_m"]
    if "max_root_height_m" not in rule and "max_base_height_m" in rule:
        rule["max_root_height_m"] = rule["max_base_height_m"]
    if "max_tilt_deg" not in rule and "min_up_dot_world_z" in rule:
        rule["max_tilt_deg"] = float(np.rad2deg(np.arccos(float(rule["min_up_dot_world_z"]))))
    spec["failure_rule"] = rule
    for name in ("min_root_height_m", "max_tilt_deg", "sustain_s"):
        if name not in rule or float(rule[name]) <= 0:
            raise ValueError(f"A positive Go2 failure threshold is required: {name}")
    return spec


def expected_counts(protocol: Mapping) -> dict:
    spec = evaluation_spec(protocol)
    cells = len(spec["robot_ids"]) * len(spec["rotations"])
    open_cells = len(spec["robot_ids"]) * len(spec["open_rotations"])
    w, stride = int(spec["open_window_controls"]), int(spec["open_window_stride_controls"])
    windows = {
        name: 1 + (int(spec["trajectory_controls"][name]) - w) // stride for name in spec["heldout_trajectory_ids"]
    }
    n = open_cells * sum(windows.values())
    return {
        "groups": list(GROUPS),
        "robots": len(spec["robot_ids"]),
        "rotations_per_robot": len(spec["rotations"]),
        "open_rotations": spec["open_rotations"],
        "heldout_trajectories_per_rotation": len(windows),
        "open_windows_per_trajectory": windows,
        "per_group": {
            "reference_episodes": len(spec["robot_ids"]) * len(windows),
            "closed_rollouts": cells * len(windows),
            "open_windows": n,
            "open_primary_control_steps": n * int(spec["open_primary_controls"]),
            "open_long_control_steps": n * w,
            "closed_control_steps": cells * sum(int(v) for v in spec["trajectory_controls"].values()),
        },
        "joint_coordinates_per_control_step": ACTION_DIM,
        "physics_substeps_per_control": int(round(float(spec["control_dt_s"]) / float(spec["physics_dt_s"]))),
    }


def load_episodes(corpus: Path | str, protocol: Mapping, *, verify_hashes=True) -> tuple[list[Episode], dict]:
    """Load only held-out data; convert fine physics samples to control samples."""
    root = Path(corpus)
    manifest_path = root if root.is_file() else root / "manifest.json"
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("morphology") != "go2"
        or manifest.get("version") != 1
        or manifest.get("kind") != "target"
        or manifest.get("complete") is not True
        or "parameter_supervision" in manifest
    ):
        raise ValueError("Evaluation requires a completed observable Go2 target corpus")
    if manifest.get("protocol_sha256") != canonical_sha256(manifest.get("protocol", {})):
        raise ValueError("Corpus collection protocol checksum mismatch")
    spec = evaluation_spec(protocol)
    if not sampling_timing_matches(manifest, spec):
        raise ValueError("Corpus sampling rates differ from frozen protocol")
    records = manifest.get("episodes", [])
    if isinstance(records, dict):
        records = list(records.values())
    episodes, sources = [], []
    for row in records:
        robot = str(row.get("robot_id", row.get("config_id", "")))
        rotation_value = row.get("rotation_id", row.get("rotation"))
        if rotation_value is not None and str(rotation_value) not in spec["rotations"]:
            continue
        trajectory = str(row.get("trajectory_id", row.get("command_id", row.get("command_name", ""))))
        if (
            row.get("split") not in ("heldout", "test", "validation")
            or robot not in spec["robot_ids"]
            or trajectory not in spec["heldout_trajectory_ids"]
        ):
            continue
        paths = {name: (root / row[name]).resolve() for name in ("states", "actions", "commands")}
        if any(not path.is_relative_to(root.resolve()) for path in paths.values()):
            raise ValueError("Held-out array paths must remain inside the corpus directory")
        hashes = {name: sha256(path) for name, path in paths.items()}
        recorded = row.get("sha256", {})
        if verify_hashes and (
            set(recorded) < set(paths) or any(recorded.get(name) != digest for name, digest in hashes.items())
        ):
            raise ValueError(f"Unbound or modified held-out episode {row.get('episode_id', trajectory)}")
        states, actions, commands = (
            np.load(paths[name], mmap_mode="r", allow_pickle=False) for name in ("states", "actions", "commands")
        )
        timing = {
            key: row.get(key, manifest.get(key))
            for key in ("physics_dt_s", "physics_dt", "control_dt_s", "control_dt")
            if key in row or key in manifest
        }
        if not sampling_timing_matches(timing, spec):
            raise ValueError("Episode sampling rates differ from frozen protocol")
        physics_dt, control_dt = float(spec["physics_dt_s"]), float(spec["control_dt_s"])
        stride = int(round(control_dt / physics_dt))
        if len(states) != len(actions) + 1 or len(actions) % stride:
            raise ValueError("Fine corpus capacity must contain complete controls and terminal states")
        valid_fine_steps = int(row.get("steps", len(actions)))
        if valid_fine_steps < 0 or valid_fine_steps > len(actions):
            raise ValueError("Invalid recorded fine-step prefix")
        valid_controls = valid_fine_steps // stride
        states, actions = states[: valid_controls * stride + 1], actions[: valid_controls * stride]
        reshaped = actions.reshape(-1, stride, ACTION_DIM)
        if not np.array_equal(reshaped, np.repeat(reshaped[:, :1], stride, axis=1)):
            raise ValueError("Recorded raw action changes within a frozen control step")
        command_stride = int(row.get("command_stride", manifest.get("command_stride", stride)))
        if command_stride == 1:
            commands = commands[: valid_controls * stride : stride]
        elif command_stride == stride:
            commands = commands[:valid_controls]
        else:
            raise ValueError("Commands must be recorded at physics or control rate")
        rotation_ids = spec["rotations"] if rotation_value is None else [str(rotation_value)]
        for rotation in rotation_ids:
            episode = Episode(
                robot,
                rotation,
                trajectory,
                np.asarray(states[::stride]),
                np.asarray(actions[::stride]),
                np.asarray(commands),
                int(row["seed"]),
                "heldout",
                dict(row),
            )
            episode.validate()
            episodes.append(episode)
        sources.append(
            {
                "key": [robot, str(rotation_value) if rotation_value is not None else "shared", trajectory],
                "expanded_rotations": rotation_ids,
                "files": {k: str(v.resolve()) for k, v in paths.items()},
                "sha256": hashes,
            }
        )
    return episodes, {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "collection_policy_sha256": manifest.get("protocol", {}).get("policy_sha256"),
        "experiment_protocol_sha256": manifest.get("protocol", {}).get("experiment_protocol_sha256"),
        "episodes": sources,
    }


def validate_episodes(episodes: list[Episode], protocol: Mapping) -> dict:
    spec = evaluation_spec(protocol)
    keys = [e.key for e in episodes]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate held-out robot/rotation/trajectory episode")
    planned = {(r, s, t) for r in spec["robot_ids"] for s in spec["rotations"] for t in spec["heldout_trajectory_ids"]}
    actual = set(keys)
    unexpected = actual - planned
    if unexpected:
        raise ValueError(f"Unexpected held-out episode keys: {sorted(unexpected)}")
    lengths = {}
    for episode in episodes:
        episode.validate()
        if episode.split not in ("heldout", "test", "validation"):
            raise ValueError("Evaluation received a training episode")
        expected = int(spec["trajectory_controls"][episode.trajectory_id])
        if len(episode.actions) > expected:
            raise ValueError("Reference exceeds its frozen planned trajectory length")
        lengths["/".join(episode.key)] = {"expected": expected, "observed": len(episode.actions)}
    return {
        "complete": actual == planned
        and all(v["expected"] == v["observed"] for v in lengths.values())
        and not any(e.metadata.get("failed", False) for e in episodes),
        "expected_episodes": len(planned),
        "observed_episodes": len(actual),
        "reference_source_episodes": len({e.metadata.get("episode_id", "/".join(e.key)) for e in episodes}),
        "missing_episodes": [list(k) for k in sorted(planned - actual)],
        "lengths": lengths,
    }


class FailureTracker:
    """Nonfinite states fail immediately; height/tilt must persist as frozen."""

    def __init__(self, num_envs: int, spec: Mapping):
        self.rule, self.dt = spec["failure_rule"], float(spec["control_dt_s"])
        self.bad = np.zeros(num_envs, dtype=np.int64)
        self.first = np.zeros(num_envs, dtype=np.int64)
        self.reason = [None] * num_envs

    def update(self, states: np.ndarray, step: int, solver_overflow=None):
        finite = np.isfinite(states).all(axis=1)
        norms = np.linalg.norm(states[:, 3:7], axis=1)
        valid = finite & (norms > 1e-12)
        q = np.divide(states[:, 3:7], norms[:, None], out=np.zeros_like(states[:, 3:7]), where=norms[:, None] > 1e-12)
        tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1, 1)))
        fallen = (states[:, 2] < float(self.rule["min_root_height_m"])) | (tilt > float(self.rule["max_tilt_deg"]))
        too_high = (
            states[:, 2] > float(self.rule["max_root_height_m"])
            if "max_root_height_m" in self.rule
            else np.zeros(len(states), dtype=bool)
        )
        self.bad = np.where(fallen & valid, self.bad + 1, 0)
        sustained = self.bad * self.dt >= float(self.rule["sustain_s"]) - 1e-12
        overflow = np.zeros(len(states), dtype=bool) if solver_overflow is None else np.asarray(solver_overflow) != 0
        for i in np.flatnonzero((~valid | sustained | overflow | too_high) & (self.first == 0)):
            self.first[i] = step
            self.reason[i] = (
                "nonfinite_state_or_invalid_quaternion"
                if not valid[i]
                else "solver_overflow"
                if overflow[i]
                else "maximum_root_height_exceeded"
                if too_high[i]
                else "sustained_height_or_tilt_violation"
            )
        return valid


def _summary(pred: np.ndarray, truth: np.ndarray, expected: int, failure_step: int, *, at_step=False) -> dict:
    limit = min(len(pred), len(truth), expected)
    finite = np.isfinite(pred[:limit]).all(axis=1) & np.isfinite(truth[:limit]).all(axis=1)
    if limit:
        finite &= np.linalg.norm(pred[:limit, 3:7], axis=1) > 1e-12
    # Only the contiguous observed prefix is ever a diagnostic, never a survivor mean.
    n = int(np.flatnonzero(~finite)[0]) if np.any(~finite) else limit
    complete = n == expected and (failure_step == 0 or failure_step > expected)
    if at_step:
        selected_pred, selected_truth = pred[expected - 1 : expected], truth[expected - 1 : expected]
        observed = int(n >= expected)
        stats = statistics(squared_errors(selected_pred, selected_truth)) if observed else None
        expected_count = 1
    else:
        stats = statistics(squared_errors(pred[:n], truth[:n])) if n else None
        observed, expected_count = n, expected
    return {
        "complete": bool(complete),
        "expected_control_steps": expected_count,
        "compared_control_steps": observed,
        "statistics": stats,
    }


def _plans(episodes: list[Episode], spec: Mapping, mode: str):
    lookup = {e.key: e for e in episodes}
    plans = []
    for robot in spec["robot_ids"]:
        for rotation in spec["open_rotations"] if mode == "open" else spec["rotations"]:
            for trajectory in spec["heldout_trajectory_ids"]:
                total = int(spec["trajectory_controls"][trajectory])
                starts = (
                    range(0, total - int(spec["open_window_controls"]) + 1, int(spec["open_window_stride_controls"]))
                    if mode == "open"
                    else (0,)
                )
                for start in starts:
                    plans.append(
                        {
                            "robot_id": robot,
                            "rotation_id": rotation,
                            "trajectory_id": trajectory,
                            "start_control": start,
                            "expected_controls": int(spec["open_window_controls"]) if mode == "open" else total,
                            "episode": lookup.get((robot, rotation, trajectory)),
                        }
                    )
    return plans


def _batch_plans(plans: list[dict], spec: Mapping, mode: str, batch_size: int):
    """Freeze actual simulator slot placement, including three cyclic rotations."""
    batches = []
    rotations = spec["open_rotations"] if mode == "open" else spec["rotations"]
    for rotation_index, rotation in enumerate(rotations):
        group_order = list(GROUPS[rotation_index:] + GROUPS[:rotation_index]) if mode == "closed" else list(GROUPS)
        selected = [plan for plan in plans if plan["rotation_id"] == rotation]
        expanded = [(group, plan) for group in group_order for plan in selected]
        for start in range(0, len(expanded), batch_size):
            batches.append(
                {
                    "rotation_id": rotation,
                    "group_order": group_order,
                    "rotation_slot_start": start,
                    "cases": expanded[start : start + batch_size],
                }
            )
    return batches


def evaluate(
    protocol: Mapping,
    episodes: list[Episode],
    theta_groups: Mapping[str, Mapping[str, np.ndarray]],
    plant_factory: Callable,
    policy_factory: Callable,
    *,
    output_dir: Path | str,
    provenance: Mapping,
    modes=("open", "closed"),
    batch_size=512,
) -> dict:
    """Execute P7 with reproducible raw rollouts and null incomplete primary means.

    ``plant_factory(theta[N,D], seeds[N])`` creates a batch plant.  In closed
    loop each batch obtains a new instance of the same frozen nominal policy.
    """
    started = time.perf_counter()
    started_at = datetime.now(UTC).isoformat()
    spec = evaluation_spec(protocol)
    if set(theta_groups) != set(GROUPS):
        raise ValueError(f"P7 requires exactly {GROUPS}")
    if batch_size < 1 or not modes or len(modes) != len(set(modes)) or not set(modes).issubset({"open", "closed"}):
        raise ValueError("Invalid batch size or evaluation modes")
    closed_slots = len(GROUPS) * len(spec["robot_ids"]) * len(spec["heldout_trajectory_ids"])
    if "closed" in modes and batch_size < closed_slots:
        raise ValueError(
            f"Closed loop requires batch_size >= {closed_slots} so cyclic group rotations change physical simulator slots"
        )
    for group, thetas in theta_groups.items():
        if set(map(str, thetas)) != set(spec["robot_ids"]):
            raise ValueError(f"{group} theta does not cover the five frozen robots")
        if any(not np.isfinite(t).all() for t in thetas.values()):
            raise ValueError("Cannot simulate a nonfinite parameter vector")
    from .params import Ideal

    ideal = Ideal.load(provenance["ideal"]["path"])
    parameter_status = {
        group: {robot: plant_parameter_status(ideal, theta) for robot, theta in thetas.items()}
        for group, thetas in theta_groups.items()
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "evaluation.json"
    if report_path.exists() or (out / "raw").exists():
        raise FileExistsError("Evaluation output already exists; use a fresh directory")
    report = {
        "schema_version": 1,
        "stage": "P7",
        "formal": spec["formal"],
        "protocol_sha256": canonical_sha256(protocol),
        "evaluation_spec": spec,
        "started_at_utc": started_at,
        "expected_counts": expected_counts(protocol),
        "reference_coverage": validate_episodes(episodes, protocol),
        "metric_units": METRIC_UNITS,
        "provenance": dict(provenance),
        "modes": {},
        "timings_s": {},
        "state_layout": "root_link_p3_quat_xyzw4_world_link_v3_world_w3_encoder_q12_dq12",
        "joint_position_metric_coordinates": "encoder q = physical q - plant offset; observable coordinates",
        "parameter_admissibility": parameter_status,
        "execution": {
            "batch_size": int(batch_size),
            "closed_slot_order": "separate batches per rotation; cyclic group shift by rotation index; robots then trajectories in protocol order",
        },
        "primary_definition": "open-loop cumulative first 100 controls (2 s); same reference initial state and recorded raw actions",
        "selection": "frozen prior to P7; performance relative to ideal is descriptive and is not a pass condition",
    }
    for mode in modes:
        mode_start = time.perf_counter()
        plans = _plans(episodes, spec, mode)
        records = {group: [] for group in GROUPS}
        batches = _batch_plans(plans, spec, mode, batch_size)
        total_rollouts = sum(len(batch["cases"]) for batch in batches)
        processed = 0
        raw_manifest = []
        for batch_index, batch in enumerate(batches):
            chunk = batch["cases"]
            n, max_t = len(chunk), max(plan["expected_controls"] for _, plan in chunk)
            pred = np.full((n, max_t + 1, STATE_DIM), np.nan, dtype=np.float32)
            truth = np.full_like(pred, np.nan)
            acts = np.full((n, max_t, ACTION_DIM), np.nan, dtype=np.float32)
            ref_acts = np.full_like(acts, np.nan)
            commands = np.full((n, max_t, 3), np.nan, dtype=np.float32)
            overflow = np.zeros((n, max_t), dtype=np.int32)
            available = np.zeros(n, dtype=np.int64)
            seeds = np.zeros(n, dtype=np.int64)
            history = np.zeros((n, ACTION_DIM), dtype=np.float32)
            history_present = np.zeros(n, dtype=bool)
            theta_all = np.stack([theta_groups[group][plan["robot_id"]] for group, plan in chunk])
            parameter_valid = np.asarray([parameter_status[group][plan["robot_id"]]["valid"] for group, plan in chunk])
            for i, (_, plan) in enumerate(chunk):
                episode, start, t = plan["episode"], plan["start_control"], plan["expected_controls"]
                if episode is None or start >= len(episode.actions):
                    continue
                available[i] = min(t, len(episode.actions) - start)
                k = int(available[i])
                truth[i, : k + 1] = episode.states[start : start + k + 1]
                ref_acts[i, :k] = episode.actions[start : start + k]
                commands[i, :k] = episode.commands[start : start + k]
                seeds[i] = episode.seed
                if start:
                    history[i], history_present[i] = episode.actions[start - 1], True
                elif "initial_previous_action" in episode.metadata:
                    value = np.asarray(episode.metadata["initial_previous_action"], dtype=np.float32)
                    if value.shape != (ACTION_DIM,) or not np.isfinite(value).all():
                        raise ValueError("Invalid initial_previous_action policy history")
                    history[i], history_present[i] = value, True
            dummy = ~parameter_valid | (available == 0)
            # Keep every planned environment slot. Invalid candidates receive an
            # explicitly recorded nominal padding plant; its states are never
            # stored or scored as predictions of the rejected candidate theta.
            plant_theta = np.where(dummy[:, None], ideal.theta()[None], theta_all)
            active_indices = np.arange(n) if np.any(~dummy) else np.empty(0, dtype=np.int64)
            tracker = FailureTracker(n, spec)
            simulated = np.zeros(n, dtype=np.int64)
            execution_error = None
            sim_started = time.perf_counter()
            if len(active_indices):
                plant = None
                try:
                    plant = plant_factory(plant_theta[active_indices], seeds[active_indices])
                    initial = truth[active_indices, 0].copy()
                    initial[dummy[active_indices]] = truth[np.flatnonzero(~dummy)[0], 0]
                    plant.reset(initial)
                    pred[np.flatnonzero(~dummy), 0] = initial[~dummy]
                    policy = policy_factory() if mode == "closed" else None
                    previous = history[active_indices].copy()
                    if mode == "closed" and not history_present[~dummy].all():
                        raise ValueError("Closed-loop reference must bind initial_previous_action policy history")
                    alive = ~dummy[active_indices]
                    for step in range(max_t):
                        can_step = alive & (step < available[active_indices])
                        if not np.any(can_step):
                            break
                        if mode == "open":
                            action = np.nan_to_num(ref_acts[active_indices, step], nan=0.0)
                        else:
                            # Inactive rows retain their last finite state solely to keep batch shapes fixed.
                            state = np.where(
                                np.isfinite(pred[active_indices, step]), pred[active_indices, step], initial
                            )
                            command = np.nan_to_num(commands[active_indices, step], nan=0.0)
                            action = np.asarray(policy.act(state, command, step, previous), dtype=np.float32)
                        if action.shape != (len(active_indices), ACTION_DIM) or not np.isfinite(action[can_step]).all():
                            raise ValueError("Frozen policy produced invalid raw actions")
                        action = np.where(can_step[:, None], action, 0.0)
                        state_next = np.asarray(plant.step(action), dtype=np.float32)
                        if state_next.shape != (len(active_indices), STATE_DIM):
                            raise ValueError("Plant must return a flat37 state for every batch member")
                        ids = active_indices[can_step]
                        pred[ids, step + 1] = state_next[can_step]
                        acts[ids, step] = action[can_step]
                        simulated[ids] += 1
                        overflow_next = (
                            np.asarray(plant.solver_overflow(), dtype=np.int32).reshape(-1)
                            if hasattr(plant, "solver_overflow")
                            else np.zeros(len(active_indices), dtype=np.int32)
                        )
                        if overflow_next.shape != (len(active_indices),):
                            raise ValueError("Plant overflow flags must match batch size")
                        overflow[ids, step] = overflow_next[can_step]
                        check = np.empty((n, STATE_DIM), dtype=np.float32)
                        check[:] = np.nan
                        check[ids] = state_next[can_step]
                        old_first, old_reason = tracker.first.copy(), list(tracker.reason)
                        valid = tracker.update(check, step + 1, overflow[:, step])
                        inactive = np.ones(n, dtype=bool)
                        inactive[ids] = False
                        tracker.first[inactive] = old_first[inactive]
                        for j in np.flatnonzero(inactive):
                            tracker.reason[j] = old_reason[j]
                        # Finite open-loop falls continue replaying the recorded actions.
                        alive &= valid[active_indices] & (overflow_next == 0)
                        if mode == "closed":
                            alive &= tracker.first[active_indices] == 0
                        previous = action
                except Exception as exc:
                    execution_error = f"{type(exc).__name__}: {exc}"
                finally:
                    if plant is not None:
                        plant.close()
            raw_path = out / "raw" / f"{mode}_{batch_index:04d}.npz"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                raw_path,
                prediction=pred,
                reference=truth,
                actions=acts,
                reference_actions=ref_acts,
                commands=commands,
                available_controls=available,
                simulated_controls=simulated,
                failure_step=tracker.first,
                seeds=seeds,
                initial_previous_action=history,
                initial_previous_action_present=history_present,
                theta=theta_all,
                plant_theta=plant_theta,
                parameter_valid=parameter_valid,
                bookkeeping_dummy=dummy,
                solver_overflow=overflow,
            )
            raw_hash = sha256(raw_path)
            raw_manifest.append(
                {
                    "path": str(raw_path.resolve()),
                    "sha256": raw_hash,
                    "records": n,
                    "rotation_id": batch["rotation_id"],
                    "group_order": batch["group_order"],
                    "rotation_slot_start": batch["rotation_slot_start"],
                }
            )
            for i, (group, plan) in enumerate(chunk):
                t = int(plan["expected_controls"])
                summaries = {}
                targets = (
                    [("primary", int(spec["open_primary_controls"])), ("long", t)] if mode == "open" else [("full", t)]
                )
                if mode == "open":
                    targets += [(f"up_to_{h}", int(h)) for h in spec["horizon_controls"]]
                    targets += [(f"at_{h}", int(h)) for h in spec["horizon_controls"]]
                for key, h in targets:
                    summaries[key] = _summary(
                        pred[i, 1 : 1 + simulated[i]],
                        truth[i, 1 : 1 + available[i]],
                        h,
                        int(tracker.first[i]),
                        at_step=key.startswith("at_"),
                    )
                row = {
                    k: plan[k]
                    for k in ("robot_id", "rotation_id", "trajectory_id", "start_control", "expected_controls")
                }
                row.update(
                    {
                        "seed": int(seeds[i]),
                        "available_reference_controls": int(available[i]),
                        "simulated_controls": int(simulated[i]),
                        "failed": bool(tracker.first[i]) or not bool(parameter_valid[i]),
                        "failure_step": int(tracker.first[i]) or None,
                        "failure_reason": tracker.reason[i]
                        if parameter_valid[i]
                        else parameter_status[group][plan["robot_id"]]["status"],
                        "parameter_status": parameter_status[group][plan["robot_id"]]["status"],
                        "bookkeeping_dummy": bool(dummy[i]),
                        "execution_error": execution_error,
                        "raw_path": str(raw_path.resolve()),
                        "solver_overflow_control_steps": int(np.count_nonzero(overflow[i])),
                        "batch_index": batch_index,
                        "physical_env_index": i,
                        "simulator_env_slot": i if len(active_indices) else None,
                        "rotation_slot": batch["rotation_slot_start"] + i,
                        "raw_sha256": raw_hash,
                        "raw_index": i,
                        "summaries": summaries,
                    }
                )
                records[group].append(row)
            processed += n
            print(
                f"P7 {mode}: {processed}/{total_rollouts} rollouts; batch {time.perf_counter() - sim_started:.1f}s",
                flush=True,
            )
        mode_result = {"raw_artifacts": raw_manifest, "groups": {}}
        for group in GROUPS:
            rows = records[group]
            keys = list(rows[0]["summaries"])
            rotations = spec["open_rotations"] if mode == "open" else spec["rotations"]
            summaries = {key: balanced_aggregate(rows, spec["robot_ids"], rotations, key) for key in keys}
            mode_result["groups"][group] = {
                "records": rows,
                "summaries": summaries,
                "coverage": {
                    "expected_rollouts": len(plans),
                    "observed_rollouts": len(rows),
                    "expected_control_steps": sum(r["expected_controls"] for r in rows),
                    "available_reference_control_steps": sum(r["available_reference_controls"] for r in rows),
                    "simulated_control_steps": sum(r["simulated_controls"] for r in rows),
                    "failed_rollouts": sum(r["failed"] for r in rows),
                    "invalid_parameter_rollouts": sum(r["parameter_status"] != "valid" for r in rows),
                    "solver_overflow_rollouts": sum(r["solver_overflow_control_steps"] > 0 for r in rows),
                    "solver_overflow_control_steps": sum(r["solver_overflow_control_steps"] for r in rows),
                    "short_rollouts": sum(r["simulated_controls"] < r["expected_controls"] for r in rows),
                    "execution_error_rollouts": sum(r["execution_error"] is not None for r in rows),
                },
            }
        report["modes"][mode] = mode_result
        report["timings_s"][mode] = time.perf_counter() - mode_start
        report["timings_s"]["total"] = time.perf_counter() - started
        report["ended_at_utc"] = datetime.now(UTC).isoformat()
        report["complete"] = bool(
            report["reference_coverage"]["complete"]
            and set(report["modes"]) == {"open", "closed"}
            and all(
                g["summaries"]["long" if m == "open" else "full"]["complete"]
                for m, result in report["modes"].items()
                for g in result["groups"].values()
            )
        )
        write_json(report_path, report)
    return report


def _artifact(path, *, expected=None):
    path = Path(path).resolve()
    digest = sha256(path)
    if expected is not None and expected != digest:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return {"path": str(path), "sha256": digest}


def _selected_protocol(protocol, robot_ids, rotations, window_control_steps, score_control_steps):
    """Keep the frozen numerical contract while permitting explicit pilot subsets."""
    selected = json.loads(json.dumps(protocol))
    spec = evaluation_spec(selected)
    if window_control_steps != int(spec["open_window_controls"]) or score_control_steps != int(
        spec["open_primary_controls"]
    ):
        raise ValueError("Replay/score horizons must match the frozen evaluation protocol")
    evaluation = selected.setdefault("evaluation", dict(spec))
    for name, values in (("robot_ids", robot_ids), ("rotations", rotations)):
        if values is None:
            continue
        selected_values = [str(value) for value in values]
        if (
            not selected_values
            or len(selected_values) != len(set(selected_values))
            or not set(selected_values).issubset(spec[name])
        ):
            raise ValueError(f"Evaluation {name} must be a nonempty unique subset of the protocol")
        evaluation[name] = selected_values
        if selected_values != spec[name]:
            selected["formal"] = False
    if not set(spec["open_rotations"]).issubset(evaluation["rotations"]):
        evaluation["open_rotations"] = evaluation["rotations"][:1]
    evaluation_spec(selected)
    return selected


def _fit_entry(fits, robot):
    if isinstance(fits, Mapping):
        if robot not in fits and not any(str(key) == robot for key in fits):
            raise ValueError(f"Missing WM fit for robot {robot}")
        return next(value for key, value in fits.items() if str(key) == robot)
    root = Path(fits)
    for directory in (root / f"robot_{robot}", root / f"r{robot}", root / robot):
        if directory.is_dir():
            return directory
    if (root / "complete.json").is_file():
        return root
    raise FileNotFoundError(f"No completed WM fit for robot {robot} in {root}")


def _load_fits(fits, robots, protocol, *, corpus_sha256, ideal_sha256, model_artifact, data_identities=None):
    """Read only completed last-update fits; hidden target parameters are absent."""
    from .params import DIM

    theta, artifacts, model_hashes = {}, {}, set()
    spec = evaluation_spec(protocol)
    for robot in robots:
        entry = _fit_entry(fits, robot)
        entry = dict(entry) if isinstance(entry, Mapping) else {"path": str(entry)}
        supplied = Path(entry["path"]).resolve()
        directory = supplied if supplied.is_dir() else supplied.parent
        receipt_path = Path(entry.get("receipt", directory / "complete.json"))
        if not receipt_path.is_absolute():
            receipt_path = directory / receipt_path
        receipt = json.loads(receipt_path.read_text())
        candidate = receipt.get("main_evaluation_theta")
        if candidate is None:
            candidate = "theta_hat.npy" if (directory / "theta_hat.npy").is_file() else "theta_last.npy"
        if Path(candidate).name not in ("theta_last.npy", "theta_hat.npy"):
            raise ValueError("Go2 WM evaluation requires the final parameter update")
        theta_path = directory / candidate if supplied.is_dir() else supplied
        if theta_path.resolve() != (directory / candidate).resolve():
            raise ValueError("The supplied candidate must be the receipt's final parameter artifact")
        artifact = _artifact(theta_path, expected=entry.get("sha256"))
        hashes = receipt.get("artifact_sha256", {})
        expected_hash = hashes.get(theta_path.name, receipt.get("theta_hat_sha256"))
        data_identity = receipt.get("data_sha256", {})
        data_identity = data_identity if isinstance(data_identity, Mapping) else {}
        bindings = receipt.get("bindings", {})
        inputs = receipt.get("input_sha256", {})
        robot_binding = receipt.get("robot_id", data_identity.get("robot_id", bindings.get("robot_id")))
        corpus_binding = data_identity.get(
            "corpus_sha256", receipt.get("data_corpus_sha256", inputs.get("data_manifest"))
        )
        model_hash = receipt.get("model_sha256", inputs.get("model"))
        updates = receipt.get("optimizer_updates", receipt.get("completed_updates", 0))
        identification = protocol.get("identification", {})
        canonical = {
            "steps": "updates",
            "batch_size": "batch",
            "learning_rate": "lr",
            "window": None,
            "adam_betas": None,
            "adam_epsilon": None,
            "seed": None,
            "eval_every": None,
        }
        expected_training = {}
        for name, alias in canonical.items():
            if (
                alias is not None
                and name in identification
                and alias in identification
                and identification[name] != identification[alias]
            ):
                raise ValueError(f"Conflicting identification settings: {name}/{alias}")
            if name in identification or alias in identification:
                expected_training[name] = identification[name] if name in identification else identification[alias]
        expected_updates = expected_training.get("steps")
        training = receipt.get("training", {})
        expected_profile = protocol.get("robot_profile")
        actual_profile = receipt.get("robot_config", {})
        expected_data = None if data_identities is None else data_identities.get(robot)
        conditions = {
            "completed": receipt.get("status") == "complete",
            "method": receipt.get("method") == "wm",
            "frozen_model": receipt.get("world_model_frozen") is True,
            "unretrained_model": receipt.get("world_model_retrained") is False,
            "last_theta_hash": expected_hash == artifact["sha256"],
            "robot": robot_binding is not None and str(robot_binding) == robot,
            "corpus": corpus_binding == corpus_sha256,
            "ideal": inputs.get("ideal", bindings.get("ideal_sha256")) == ideal_sha256,
            "model": isinstance(model_hash, str)
            and len(model_hash) == 64
            and (model_artifact is None or model_hash == model_artifact["sha256"]),
            "updates": isinstance(updates, int)
            and updates > 0
            and (expected_updates is None or updates == expected_updates),
            "training": isinstance(training, Mapping)
            and all(training.get(name) == value for name, value in expected_training.items()),
            "robot_profile": expected_profile is None
            or (
                isinstance(expected_profile, Mapping)
                and isinstance(actual_profile, Mapping)
                and actual_profile.get("robot") == "go2"
                and all(
                    isinstance(expected_profile.get(name), str) and actual_profile.get(name) == expected_profile[name]
                    for name in ("config_sha256", "profile_sha256")
                )
            ),
            "observed_data_view": expected_profile is None
            or (
                isinstance(expected_data, Mapping)
                and all(
                    data_identity.get(name) == expected_data[name]
                    for name in (
                        "corpus_sha256",
                        "table_sha256",
                        "protocol_sha256",
                        "robot_id",
                        "episode_ids",
                    )
                )
            ),
            "sampling": sampling_timing_matches(receipt, spec, nested=("timing", "data_sha256", "bindings")),
        }
        if not all(conditions.values()):
            failed = [key for key, value in conditions.items() if not value]
            raise ValueError(f"Invalid completed WM fit for robot {robot}: {failed}")
        vector = np.asarray(np.load(theta_path, allow_pickle=False), dtype=np.float64)
        if vector.shape != (DIM,) or not np.isfinite(vector).all() or np.any(np.abs(vector) > 1 + 1e-6):
            raise ValueError(f"Invalid normalized Go2 theta for robot {robot}")
        theta[robot] = vector
        artifacts[robot] = {**artifact, "fit_receipt": _artifact(receipt_path), "selection": "last_parameter_update"}
        model_hashes.add(model_hash)
    if len(model_hashes) != 1:
        raise ValueError("All Go2 WM fits must bind the same frozen world model")
    return theta, artifacts, next(iter(model_hashes))


def _load_truth(path, robots, protocol):
    """Open hidden target parameters only after every fitted candidate is bound."""
    from .params import DIM

    artifact = _artifact(path, expected=protocol.get("parameter_family", {}).get("target_generation_sha256"))
    with np.load(path, allow_pickle=False) as archive:
        theta = np.asarray(archive["theta"], dtype=np.float64)
        identifiers = archive["robot_ids"] if "robot_ids" in archive else archive["config_ids"]
        identifiers = [str(value) for value in identifiers]
    if theta.shape != (len(identifiers), DIM) or len(identifiers) != len(set(identifiers)):
        raise ValueError("Private Go2 configs must contain unique robot_ids and theta[N,139]")
    if not np.isfinite(theta).all() or np.any(np.abs(theta) > 1 + 1e-6):
        raise ValueError("Private Go2 configs contain invalid normalized parameters")
    lookup = dict(zip(identifiers, theta, strict=True))
    if not set(robots).issubset(lookup):
        raise ValueError("Private Go2 configs do not cover the evaluated robot IDs")
    return {robot: lookup[robot] for robot in robots}, artifact


class _NumpyGo2Plant:
    """Adapt Newton's control-step state to the simulator-independent scorer."""

    def __init__(self, theta, seeds, *, device, assets, spec, ideal, asset_sha256):
        from .sim import Go2Sim

        self.sim = Go2Sim(
            num_envs=len(theta),
            device=device,
            theta=theta,
            physics_dt=float(spec["physics_dt_s"]),
            control_dt=float(spec["control_dt_s"]),
            asset_root=assets,
        )
        self.seeds = np.asarray(seeds).copy()
        try:
            if asset_sha256 is not None and self.sim.asset_sha256 != asset_sha256:
                raise ValueError("Evaluation plant differs from the frozen policy asset")
            expected, actual = ideal.physical(ideal.theta()), self.sim.ideal.physical(self.sim.ideal.theta())
            if any(not np.allclose(actual[key], value, rtol=1e-6, atol=1e-10) for key, value in expected.items()):
                raise ValueError("Evaluation plant nominal parameters differ from ideal.json")
        except Exception:
            self.sim.close()
            raise

    def reset(self, states):
        self.sim.set_state(states)

    def step(self, actions):
        return self.sim.step(actions).detach().cpu().numpy()

    def solver_overflow(self):
        return self.sim.solver_overflow().detach().cpu().numpy()

    def close(self):
        self.sim.close()


def run_evaluation(
    *,
    protocol,
    corpus,
    ideal,
    private_configs,
    fits,
    out,
    assets=None,
    policy,
    model=None,
    device="cpu",
    robot_ids=None,
    rotations=None,
    window_control_steps=256,
    score_control_steps=100,
    batch_size=512,
    mode="both",
    verify_hashes=True,
    robot_profile=None,
):
    """Run the experimental Go2 Newton evaluation for Ideal, WM-only, and Truth.

    Args:
        protocol: Frozen experiment mapping or JSON path.
        corpus: Completed observable target corpus directory or manifest path.
        ideal: Nominal Go2 parameter JSON path.
        private_configs: Hidden target-config NPZ path, used only for final evaluation.
        fits: Fit root containing ``robot_{id}`` directories, or robot-to-fit mapping.
        out: Fresh evaluation output directory.
        assets: Optional Go2 asset directory supplied to Newton.
        policy: Frozen policy checkpoint path with its adjacent JSON contract.
        model: Optional world-model path to verify against the completed fit bindings.
        device: Newton and Torch device.
        robot_ids: Optional explicit subset of frozen target robot IDs.
        rotations: Optional explicit subset of frozen physical slot rotations.
        window_control_steps: Frozen replay length, in control steps.
        score_control_steps: Frozen primary scoring length, in control steps.
        batch_size: Maximum simulator environment count per batch.
        mode: ``both``, ``open``, or ``closed``.
        verify_hashes: Verify held-out array files against their corpus bindings.
        robot_profile: Optional effective shared configuration used by identification.

    Returns:
        Numerical metrics and provenance, also written to ``evaluation.json``.
        Incomplete or failed rollouts retain raw evidence and null full-horizon means.
    """
    import platform

    from .metrics import parameter_recovery
    from .params import BLOCKS, Ideal

    started = time.perf_counter()
    if mode not in ("both", "open", "closed"):
        raise ValueError("mode must be both, open, or closed")
    destination = Path(out)
    if any((destination / name).exists() for name in ("evaluation.json", "complete.json", "raw")):
        raise FileExistsError("Evaluation output already exists; use a fresh directory")
    protocol_path = None if isinstance(protocol, Mapping) else Path(protocol).resolve()
    original_protocol = dict(protocol) if protocol_path is None else json.loads(protocol_path.read_text())
    selected = _selected_protocol(original_protocol, robot_ids, rotations, window_control_steps, score_control_steps)
    if robot_profile is not None:
        from examples.wm_calibration.config import profile_identity

        if robot_profile["robot"]["name"] != "go2" or robot_profile["timing"] != {
            "physics_dt": 0.002,
            "control_dt": 0.02,
        }:
            raise ValueError("Go2 evaluation requires the effective Go2 robot profile")
        selected["robot_profile"] = profile_identity(robot_profile)
        selected.setdefault("identification", {}).update(robot_profile["identification"])
    spec = evaluation_spec(selected)
    nominal = Ideal.load(ideal)
    ideal_artifact = _artifact(ideal)
    protocol_artifacts = original_protocol.get("artifacts", {})
    policy_artifact = _artifact(policy, expected=protocol_artifacts.get("policy", {}).get("sha256"))
    contract_artifact = _artifact(Path(policy).with_suffix(".json"))
    contract = json.loads(Path(contract_artifact["path"]).read_text())
    if (
        contract.get("checkpoint_sha256") != policy_artifact["sha256"]
        or contract.get("ideal_sha256") != ideal_artifact["sha256"]
    ):
        raise ValueError("Frozen policy contract differs from the policy or ideal artifact")
    if contract.get("policy_receives_theta") is not False:
        raise ValueError("Evaluation policy must not receive candidate or true parameters")
    episodes, data_provenance = load_episodes(corpus, selected, verify_hashes=verify_hashes)
    if data_provenance["collection_policy_sha256"] not in (None, policy_artifact["sha256"]):
        raise ValueError("Evaluation policy differs from the observable corpus collection policy")
    if data_provenance["experiment_protocol_sha256"] not in (None, canonical_sha256(original_protocol)):
        raise ValueError("Observable target corpus belongs to a different frozen experiment")
    model_artifact = None if model is None else _artifact(model)
    if model_artifact is not None:
        model_artifact["sampling"] = model_sampling_metadata(model, selected)
    data_identities = None
    if selected.get("robot_profile") is not None:
        from .data import Trajectories

        corpus_root = Path(corpus)
        corpus_root = corpus_root.parent if corpus_root.is_file() else corpus_root
        data_identities = {}
        for robot in spec["robot_ids"]:
            observed = Trajectories(corpus_root, robot_ids=[robot], load_theta=False)
            data_identities[robot] = {
                "corpus_sha256": observed.corpus_sha256,
                "table_sha256": observed.table_sha256,
                "protocol_sha256": observed.protocol_sha256,
                "robot_id": robot,
                "episode_ids": [row["episode_id"] for row in observed.episodes],
            }
    fitted, fit_artifacts, model_hash = _load_fits(
        fits,
        spec["robot_ids"],
        selected,
        corpus_sha256=data_provenance["manifest_sha256"],
        ideal_sha256=ideal_artifact["sha256"],
        model_artifact=model_artifact,
        data_identities=data_identities,
    )
    truth, private_artifact = _load_truth(private_configs, spec["robot_ids"], original_protocol)
    theta = {"ideal": {robot: nominal.theta() for robot in spec["robot_ids"]}, "wm": fitted, "truth": truth}
    provenance = {
        "ideal": ideal_artifact,
        "policy": policy_artifact,
        "policy_contract": contract_artifact,
        "raw_data": data_provenance,
        "private_configs": private_artifact,
        "theta": {"wm": fit_artifacts},
        "models": {"wm": model_artifact or {"sha256": model_hash, "source": "completed_fit_receipts"}},
        "original_protocol_sha256": canonical_sha256(original_protocol),
        "code_sha256": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "device": str(device),
        },
    }
    if protocol_path is not None:
        provenance["protocol_file"] = _artifact(protocol_path)
    if assets is not None:
        provenance["asset_root"] = str(Path(assets).resolve())
    # Optional policy and simulator dependencies are initialized only after the
    # observable data, completed fits, and frozen artifact identities pass.
    import torch

    from .policy import load_policy

    provenance["runtime"].update(torch=str(torch.__version__), cuda=torch.version.cuda)
    frozen_policy = load_policy(policy, device=device) if mode in ("both", "closed") else None
    report = evaluate(
        selected,
        episodes,
        theta,
        lambda values, seeds: _NumpyGo2Plant(
            values,
            seeds,
            device=device,
            assets=assets,
            spec=spec,
            ideal=nominal,
            asset_sha256=contract.get("source_asset_sha256"),
        ),
        lambda: frozen_policy,
        output_dir=destination,
        provenance=provenance,
        modes=("open", "closed") if mode == "both" else (mode,),
        batch_size=batch_size,
    )
    report["parameter_recovery"] = {group: parameter_recovery(theta[group], truth, nominal, BLOCKS) for group in GROUPS}
    report["timings_s"]["load_and_evaluation_and_recovery"] = time.perf_counter() - started
    write_json(destination / "evaluation.json", report)
    write_json(
        destination / "complete.json",
        {
            "schema_version": 1,
            "status": "complete" if report["complete"] else "incomplete",
            "morphology": "go2",
            "formal": report["formal"],
            "evaluation_sha256": sha256(destination / "evaluation.json"),
            "protocol_sha256": canonical_sha256(selected),
            "policy_sha256": policy_artifact["sha256"],
            "model_sha256": model_hash,
            "groups": list(GROUPS),
            "timings_s": report["timings_s"],
        },
    )
    return report
