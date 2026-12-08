# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Load optional simulation dependencies only after verifying inputs.

"""Replay held-out Franka commands with Ideal, fitted WM and true plants.

Commands remain fixed across plants. Each plant's position PD controller uses
its own encoder feedback at every physics step. No external policy is used.
All planned rollouts must finish before a full-horizon mean is reported.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .data import (
    CONTROL_DT,
    CONTROL_STRIDE,
    PHYSICS_DT,
    Trajectories,
    atomic_json,
    canonical_sha256,
    runtime_signature,
    sha256_file,
    source_identity,
    timing_metadata,
)
from .params import DIM, Ideal, triangle_ok
from .protocol import load_protocol

GROUPS = ("ideal", "wm", "truth")


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _identity(data):
    return {
        "corpus_sha256": data.corpus_sha256,
        "table_sha256": data.table_sha256,
        "episode_ids": [episode["episode_id"] for episode in data.episodes],
        "physics_dt": data.physics_dt,
        "control_dt": data.control_dt,
    }


def _fit_directory(fits, robot):
    return (
        Path(fits[robot] if robot in fits else fits[int(robot)])
        if isinstance(fits, Mapping)
        else Path(fits) / f"robot_{robot}"
    )


def _load_fits(paths, robots, profile):
    """Verify every last-update candidate before any private parameters are read."""
    model_hash, ideal_hash = sha256_file(paths["model"]), sha256_file(paths["ideal"])
    fitted, artifacts = {}, {}
    for robot in robots:
        directory = _fit_directory(paths["fits"], robot)
        receipt_path, theta_path = directory / "complete.json", directory / "theta_last.npy"
        receipt = json.loads(receipt_path.read_text())
        observed = Trajectories(paths["target"], robot_ids=[robot], load_theta=False, verify_files=True)
        inputs, config = receipt.get("input_sha256", {}), receipt.get("system_config", {})
        expected_steps = profile["identification"]["steps"]
        conditions = {
            "completed": receipt.get("status") == "complete" and receipt.get("method") == "wm",
            "system": receipt.get("system") == "franka" and config.get("system") == "franka",
            "updates": receipt.get("optimizer_updates") == expected_steps
            and receipt.get("last_iteration") == expected_steps
            and receipt.get("skipped_non_finite") == 0,
            "training": receipt.get("training") == profile["identification"],
            "last_update": receipt.get("main_evaluation_theta") == "theta_last.npy",
            "frozen_model": receipt.get("world_model_frozen") is True and receipt.get("world_model_retrained") is False,
            "model": receipt.get("model_sha256") == model_hash and inputs.get("model") == model_hash,
            "ideal": inputs.get("ideal") == ideal_hash,
            "data": receipt.get("data_sha256") == _identity(observed)
            and inputs.get("data_manifest") == observed.corpus_sha256,
            "timing": receipt.get("timing") == profile["timing"],
            "dimensions": receipt.get("dimensions") == {"state_dim": 14, "action_dim": 7, "parameter_dim": DIM},
            "theta_hash": receipt.get("artifact_sha256", {}).get("theta_last.npy") == sha256_file(theta_path),
            "profile": all(
                config.get(key) == profile[key] for key in ("config_sha256", "profile_sha256") if key in profile
            ),
        }
        if not all(conditions.values()):
            raise ValueError(
                f"Invalid completed Franka fit for robot {robot}: {[key for key, valid in conditions.items() if not valid]}"
            )
        for name, digest in receipt.get("artifact_sha256", {}).items():
            artifact = (directory / name).resolve()
            if not artifact.is_relative_to(directory.resolve()) or sha256_file(artifact) != digest:
                raise ValueError(f"Franka fit artifact changed for robot {robot}: {name}")
        theta = np.asarray(np.load(theta_path, allow_pickle=False), dtype=np.float32)
        if theta.shape != (DIM,) or not np.isfinite(theta).all() or np.any(np.abs(theta) > 1.000001):
            raise ValueError(f"Invalid normalized Franka candidate for robot {robot}")
        fitted[robot] = theta
        artifacts[robot] = {"receipt_sha256": sha256_file(receipt_path), "theta_last_sha256": sha256_file(theta_path)}
        observed.verify_unchanged()
    return fitted, artifacts, model_hash


def _load_truth(prepared, protocol, robots):
    info = protocol["target_configs"]
    path = (prepared / info["path"]).resolve()
    if not path.is_relative_to(prepared.resolve()) or sha256_file(path) != info["sha256"]:
        raise ValueError("Private Franka parameter table SHA mismatch")
    with np.load(path, allow_pickle=False) as payload:
        theta = np.asarray(payload["theta"], dtype=np.float32)
        ids = np.asarray(payload["config_ids"])
    if theta.shape != (len(ids), DIM) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Invalid private Franka parameter table layout")
    if not np.isfinite(theta).all() or np.any(np.abs(theta) > 1.000001):
        raise ValueError("Invalid private normalized Franka parameters")
    lookup = {str(int(identifier)): row for identifier, row in zip(ids, theta, strict=True)}
    if not set(robots) <= lookup.keys():
        raise ValueError("Private Franka parameters do not cover every selected robot")
    return {robot: lookup[robot] for robot in robots}, info["sha256"]


def _load_episodes(paths, protocol, robots):
    """Bind every frozen held-out episode, retaining incomplete prefixes as failures."""
    observed = Trajectories(paths["target"], splits=("heldout",), robot_ids=robots, verify_files=True)
    if observed.manifest["kind"] != "target" or observed.theta is not None:
        raise ValueError("Franka evaluation requires blind target recordings")
    if observed.manifest["protocol"]["experiment_protocol_sha256"] != canonical_sha256(protocol):
        raise ValueError("Franka target corpus belongs to a different experiment")
    if (observed.physics_dt, observed.control_dt) != (PHYSICS_DT, CONTROL_DT):
        raise ValueError("Franka evaluation requires 2 ms recordings and 20 ms controls")
    plan = [
        row for row in protocol["target"]["episodes"] if row["split"] == "heldout" and str(row["robot_id"]) in robots
    ]
    records = {record["episode_id"]: (index, record) for index, record in enumerate(observed.episodes)}
    if set(records) != {row["episode_id"] for row in plan}:
        raise ValueError("Held-out Franka episode coverage differs from the frozen plan")
    episodes = []
    for specification in plan:
        index, record = records[specification["episode_id"]]
        complete = int(record["steps"]) == int(protocol["physics_steps"]) and not record.get("failed", False)
        controls = int(protocol["control_steps"])
        states = np.full((controls + 1, 14), np.nan, dtype=np.float64)
        actions = np.full((controls, 7), np.nan, dtype=np.float32)
        if complete:
            state, action, _ = observed.gather(np.array([index]), np.array([0]), int(protocol["physics_steps"]))
            blocks = action[0].reshape(controls, CONTROL_STRIDE, 7)
            if not np.array_equal(blocks, np.repeat(blocks[:, :1], CONTROL_STRIDE, axis=1)):
                raise ValueError("A Franka joint target was not held for all ten physics steps")
            states, actions = state[0, ::CONTROL_STRIDE].astype(np.float64), blocks[:, 0]
        episodes.append(
            {
                "robot": str(specification["robot_id"]),
                "episode_id": record["episode_id"],
                "states": states,
                "actions": actions,
                "complete": complete,
            }
        )
    return episodes, observed


def _metrics(records):
    expected, completed = len(records), sum(record["complete"] for record in records)
    valid = expected > 0 and expected == completed
    count = sum(record["sample_count"] for record in records) if valid else 0
    return {
        "expected_rollouts": expected,
        "completed_rollouts": completed,
        "failed_rollouts": expected - completed,
        "complete": valid,
        "expected_control_steps": sum(record["horizon"] for record in records),
        "executed_control_steps": sum(record["executed"] for record in records),
        "scored_joint_samples": count,
        "joint_pos_rmse_deg": math.degrees(math.sqrt(sum(row["position_sse"] for row in records) / count))
        if count
        else None,
        "joint_vel_rmse_rad_s": math.sqrt(sum(row["velocity_sse"] for row in records) / count) if count else None,
    }


def invalid_physical_parameters(ideal, theta):
    """Identify unrealizable plant parameters without projecting the candidates."""
    invalid = {}
    for group in GROUPS:
        for robot, values in theta[group].items():
            try:
                physical = ideal.physical(values)
                if any(not np.isfinite(value).all() for value in physical.values()):
                    reason = "nonfinite physical properties"
                elif not triangle_ok(physical["diag"]).all():
                    reason = "non-realizable principal inertia (positive triangle inequalities)"
                elif np.any(physical["mass"] <= 0) or np.any(physical["armature"] < 0):
                    reason = "nonpositive mass or negative armature"
                elif np.any(physical["friction"] < 0) or np.any(physical["damping"] < 0):
                    reason = "negative joint friction or damping"
                else:
                    continue
            except ValueError as error:
                reason = str(error)
            invalid[(group, robot)] = reason
    return invalid


def evaluate_rollouts(
    episodes,
    theta,
    plant_factory,
    *,
    window_control_steps=256,
    score_control_steps=100,
    rotations=3,
    raw_writer=None,
    invalid_parameters=None,
    placeholder_theta=None,
):
    """Evaluate complete physical rollouts with three independently created scenes.

    ``plant_factory(theta)`` returns a plant exposing ``set_state``, ``step``,
    ``failed`` and ``close``. All arrays use environment-first layout.
    """
    if min(window_control_steps, score_control_steps, rotations) < 1 or score_control_steps > window_control_steps:
        raise ValueError("Invalid Franka replay window/scoring/rotation settings")
    if not episodes or any(len(episode["actions"]) < window_control_steps for episode in episodes):
        raise ValueError("Every held-out episode must contain a complete open replay window")
    invalid_parameters = invalid_parameters or {}
    if invalid_parameters and placeholder_theta is None:
        raise ValueError("Invalid Franka parameters require an explicit nominal placeholder")
    records, coverage = [], {}
    robots = sorted({episode["robot"] for episode in episodes}, key=int)
    for mode in ("open", "closed"):
        jobs = []
        for episode in episodes:
            controls = len(episode["actions"])
            starts = range(0, controls - window_control_steps + 1, window_control_steps) if mode == "open" else (0,)
            for start in starts:
                horizon = window_control_steps if mode == "open" else controls
                jobs.append(
                    {
                        **episode,
                        "start": start,
                        "horizon": horizon,
                        "score": score_control_steps if mode == "open" else controls,
                    }
                )
        expected_per_episode = {
            episode["episode_id"]: (len(episode["actions"]) // window_control_steps if mode == "open" else 1)
            for episode in episodes
        }
        coverage[mode] = {
            "heldout_episodes": len(episodes),
            "windows_per_episode": expected_per_episode,
            "scene_rotations": rotations,
            "expected_rollouts": len(jobs) * len(GROUPS) * rotations,
            "unscored_tail_controls": sum(len(episode["actions"]) % window_control_steps for episode in episodes)
            if mode == "open"
            else 0,
        }
        if not jobs:
            coverage[mode].update(completed_rollouts=0, failed_rollouts=0, complete=False)
            continue
        horizon = max(job["horizon"] for job in jobs)
        for rotation in range(rotations):
            order = GROUPS[rotation % len(GROUPS) :] + GROUPS[: rotation % len(GROUPS)]
            slots = [(group, job) for group in order for job in jobs]
            initial = np.asarray([job["states"][job["start"]] for _, job in slots], dtype=np.float32)
            reference = np.full((len(slots), horizon, 14), np.nan, dtype=np.float64)
            predictions = np.full_like(reference, np.nan)
            invalid_reference = np.asarray([not job["complete"] for _, job in slots], dtype=bool)
            invalid_parameter = np.asarray([(group, job["robot"]) in invalid_parameters for group, job in slots])
            failed = invalid_reference | invalid_parameter
            first_failure = np.where(failed, 0, -1).astype(np.int64)
            executed = np.zeros(len(slots), dtype=np.int64)
            placeholder_executed = np.zeros(len(slots), dtype=np.int64)
            for index, (_, job) in enumerate(slots):
                reference[index, : job["horizon"]] = job["states"][job["start"] + 1 : job["start"] + job["horizon"] + 1]
            # Keep invalid reference prefixes in coverage without feeding NaNs into a solver.
            initial[invalid_reference] = 0
            values = np.stack([theta[group][job["robot"]] for group, job in slots])
            if invalid_parameter.any():
                values[invalid_parameter] = placeholder_theta
            plant = plant_factory(values)
            solver_error = ""
            try:
                plant.set_state(initial)
                for step in range(horizon):
                    active = np.asarray([step < job["horizon"] for _, job in slots])
                    actions = np.asarray(
                        [job["actions"][min(job["start"] + step, len(job["actions"]) - 1)] for _, job in slots]
                    )
                    actions[~np.isfinite(actions).all(axis=1)] = 0
                    try:
                        state = np.asarray(_numpy(plant.step(actions)), dtype=np.float64)
                    except Exception as error:
                        solver_error = repr(error)
                        first_failure[(first_failure < 0) & active] = step + 1
                        failed |= active
                        break
                    if state.shape != (len(slots), 14):
                        raise ValueError("Franka evaluation plant returned an incompatible state shape")
                    current_failed = np.asarray(_numpy(plant.failed()), dtype=bool) | ~np.isfinite(state).all(axis=1)
                    first_failure[(first_failure < 0) & current_failed & active] = step + 1
                    failed |= current_failed & active
                    measured = active & ~invalid_parameter
                    predictions[measured, step] = state[measured]
                    executed += measured
                    placeholder_executed += active & invalid_parameter
            finally:
                plant.close()
            for index, (group, job) in enumerate(slots):
                complete = not failed[index] and executed[index] == job["horizon"]
                residual = predictions[index, : job["score"]] - reference[index, : job["score"]]
                records.append(
                    {
                        "mode": mode,
                        "group": group,
                        "robot": job["robot"],
                        "episode_id": job["episode_id"],
                        "rotation": rotation,
                        "complete": bool(complete),
                        "sample_count": job["score"] * 7,
                        "horizon": job["horizon"],
                        "executed": int(executed[index]),
                        "position_sse": float(np.square(residual[:, :7]).sum()) if complete else 0.0,
                        "velocity_sse": float(np.square(residual[:, 7:]).sum()) if complete else 0.0,
                    }
                )
            if raw_writer is not None:
                raw_writer(
                    mode,
                    rotation,
                    {
                        "prediction": predictions,
                        "reference": reference,
                        "failed": failed,
                        "first_failure_control_step": first_failure,
                        "executed_control_steps": executed,
                        "invalid_parameters": invalid_parameter,
                        "invalid_parameter_reasons": np.asarray(
                            [invalid_parameters.get((group, job["robot"]), "") for group, job in slots]
                        ),
                        "nominal_placeholder_control_steps": placeholder_executed,
                        "groups": np.asarray([group for group, _ in slots]),
                        "robots": np.asarray([job["robot"] for _, job in slots]),
                        "episode_ids": np.asarray([job["episode_id"] for _, job in slots]),
                        "window_starts": np.asarray([job["start"] for _, job in slots]),
                        "score_control_steps": np.asarray([job["score"] for _, job in slots]),
                        "solver_error": np.asarray(solver_error),
                    },
                )
        mode_records = [row for row in records if row["mode"] == mode]
        coverage[mode].update(
            {
                key: value
                for key, value in _metrics(mode_records).items()
                if key in ("completed_rollouts", "failed_rollouts", "complete")
            }
        )
        coverage[mode]["complete"] &= all(expected_per_episode.values())
    groups = {
        group: {
            mode: _metrics([row for row in records if row["group"] == group and row["mode"] == mode])
            for mode in ("open", "closed")
        }
        for group in GROUPS
    }
    per_robot = {
        robot: {
            "groups": {
                group: {
                    mode: _metrics(
                        [
                            row
                            for row in records
                            if row["robot"] == robot and row["group"] == group and row["mode"] == mode
                        ]
                    )
                    for mode in ("open", "closed")
                }
                for group in GROUPS
            }
        }
        for robot in robots
    }
    return {
        "complete": all(value["complete"] for value in coverage.values()),
        "groups": groups,
        "robots": per_robot,
        "coverage": coverage,
        "invalid_parameters": [
            {"group": group, "robot": robot, "reason": reason} for (group, robot), reason in invalid_parameters.items()
        ],
    }


class _Plant:
    def __init__(self, theta, *, device, assets, ideal):
        from .sim import FrankaSim

        self.sim = FrankaSim(len(theta), device, theta=theta, asset_root=assets)
        expected, actual = ideal.physical(ideal.theta()), self.sim.ideal.physical(self.sim.ideal.theta())
        if any(not np.allclose(actual[key], value, rtol=1e-6, atol=1e-9) for key, value in expected.items()):
            self.sim.close()
            raise ValueError("Evaluation Newton nominal plant differs from the frozen ideal")

    def set_state(self, states):
        self.sim.reset(state=states)

    def step(self, actions):
        return self.sim.step(actions)

    def failed(self):
        return self.sim.failed()

    def close(self):
        self.sim.close()


def run_evaluation(paths, *, robot_ids, profile, device="cpu"):
    """Verify blind candidates, then evaluate complete held-out physical replays."""
    started = time.perf_counter()
    robots = [str(int(robot)) for robot in robot_ids]
    if not robots or len(set(robots)) != len(robots):
        raise ValueError("Select a nonempty unique Franka robot set")
    if profile["system"]["name"] != "franka" or profile["timing"] != {
        "physics_dt": PHYSICS_DT,
        "control_dt": CONTROL_DT,
    }:
        raise ValueError("Franka evaluation requires its native morphology and timing")
    if not set(map(int, robots)) <= set(profile["dataset"]["targets"]):
        raise ValueError("Selected targets differ from the Franka profile")
    smoke = profile.get("adapter_options", {}).get("smoke", False)
    if not smoke and (
        set(map(int, robots)) != set(range(5))
        or profile["evaluation"] != {"window_control_steps": 256, "score_control_steps": 100, "rotations": 3}
    ):
        raise ValueError("Formal Franka evaluation requires all five robots and the full replay protocol")
    destination = Path(paths["evaluations"])
    for name in ("results.json", "complete.json", "raw"):
        if (destination / name).exists():
            raise FileExistsError(destination / name)
    prepared, protocol = load_protocol(paths["protocol"])
    if sha256_file(paths["ideal"]) != protocol["ideal"]["sha256"]:
        raise ValueError("Evaluation ideal differs from the frozen protocol")
    episodes, observed = _load_episodes(paths, protocol, robots)
    fitted, fit_hashes, model_hash = _load_fits(paths, robots, profile)
    from .wm import load_world_model

    # Metadata and tensor shapes must belong to this morphology before unblinding.
    load_world_model(paths["model"], "cpu", **profile["timing"])
    truth, private_hash = _load_truth(prepared, protocol, robots)
    ideal = Ideal.load(paths["ideal"])
    theta = {"ideal": {robot: ideal.theta() for robot in robots}, "wm": fitted, "truth": truth}
    invalid_parameters = invalid_physical_parameters(ideal, theta)
    raw = destination / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    raw_hashes = {}

    def write_raw(mode, rotation, values):
        path = raw / f"{mode}_rotation_{rotation}.npz"
        np.savez_compressed(path, **values)
        raw_hashes[str(path.relative_to(destination))] = sha256_file(path)

    report = evaluate_rollouts(
        episodes,
        theta,
        lambda values: _Plant(values, device=device, assets=paths.get("assets"), ideal=ideal),
        **profile["evaluation"],
        raw_writer=write_raw,
        invalid_parameters=invalid_parameters,
        placeholder_theta=ideal.theta(),
    )
    observed.verify_unchanged()
    # Recheck all public candidate/data bindings after replay as well.
    _, final_fit_hashes, final_model_hash = _load_fits(paths, robots, profile)
    if final_fit_hashes != fit_hashes or final_model_hash != model_hash:
        raise ValueError("Franka candidates changed during evaluation")
    formal = bool(report["complete"] and not smoke and protocol["formal"] and observed.manifest["formal"])
    report.update(
        {
            "version": 1,
            "morphology": "franka",
            "status": "complete" if report["complete"] else "incomplete",
            "formal": formal,
            "timing": timing_metadata(),
            "protocol": profile["evaluation"],
            "controller": "Frozen desired encoder position commands; each plant uses its own inner PD feedback at 2 ms",
            "initialization": "Observed encoder q7,dq7 at each open window or complete closed episode start",
            "metrics": "Float64 RMSE over all seven joints; position in degrees, velocity in rad/s; open first score_control_steps, closed full episode",
            "invalid_parameter_handling": "Unchanged candidates with invalid physical properties fail full coverage; nominal batch placeholders are marked and never scored",
            "source_sha256": source_identity(),
            "runtime": runtime_signature(),
            "device": str(device),
            "model_sha256": model_hash,
            "fit_sha256": fit_hashes,
            "private_table_sha256": private_hash,
            "corpus_sha256": observed.corpus_sha256,
            "experiment_protocol_sha256": canonical_sha256(protocol),
            "raw_sha256": raw_hashes,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    atomic_json(destination / "results.json", report)
    atomic_json(
        destination / "complete.json",
        {
            "version": 1,
            "morphology": "franka",
            "status": report["status"],
            "formal": formal,
            "results_sha256": sha256_file(destination / "results.json"),
            "model_sha256": model_hash,
            "raw_sha256": raw_hashes,
        },
    )
    return report
