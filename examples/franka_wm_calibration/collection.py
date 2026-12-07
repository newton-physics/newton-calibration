# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Initialize optional physics only after input verification.

"""Collect frozen Franka commands through the common world-model collection loop."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from newton_calibration.world_model import collect_world_model_data

from .data import (
    ACTION_DIM,
    CONTROL_DT,
    CONTROL_STRIDE,
    PHYSICS_DT,
    STATE_DIM,
    CorpusWriter,
    EpisodeWriter,
    atomic_json,
    canonical_sha256,
    runtime_signature,
    sha256_file,
    source_identity,
)
from .params import DIM, Ideal
from .protocol import load_protocol


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _same_ideal(left, right):
    return (
        all(
            np.allclose(getattr(left, key), getattr(right, key), rtol=1e-6, atol=1e-9)
            for key in ("mass", "com", "diag", "quat", "armature", "effort", "kd")
        )
        and left.joints == right.joints
    )


def collect(*, protocol, ideal, kind, out, device="cpu", assets=None, num_envs=64, smoke=False):
    """Collect a complete frozen plan while keeping unknown target theta private.

    Each vectorized batch owns at most ``num_envs`` open episode maps. Targets
    contain only encoder q/dq, held absolute joint targets and public metadata.
    Early plant failures terminate episodes and make the receipt non-formal.
    """
    if kind not in ("wm", "target"):
        raise ValueError("Collection kind must be wm or target")
    if isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer)) or num_envs < 1:
        raise ValueError("num_envs must be a positive integer")
    prepared, frozen = load_protocol(protocol)
    if (frozen["physics_dt_s"], frozen["control_dt_s"], frozen["command_stride"]) != (
        PHYSICS_DT,
        CONTROL_DT,
        CONTROL_STRIDE,
    ):
        raise ValueError("Franka collection requires the frozen 2 ms / 20 ms protocol")
    ideal = Ideal.load(ideal) if isinstance(ideal, (str, Path)) else ideal
    frozen_ideal = Ideal.load(prepared / frozen["ideal"]["path"])
    if not _same_ideal(ideal, frozen_ideal):
        raise ValueError("Collection nominal plant differs from the prepared ideal")
    table_info = frozen["wm_configs" if kind == "wm" else "target_configs"]
    table_path = (prepared / table_info["path"]).resolve()
    if not table_path.is_relative_to(prepared.resolve()) or sha256_file(table_path) != table_info["sha256"]:
        raise ValueError("Frozen plant configuration table SHA mismatch")
    with np.load(table_path, allow_pickle=False) as payload:
        theta = np.asarray(payload["theta"], dtype=np.float32)
        config_ids = np.asarray(payload["config_ids"], dtype=np.int64)
    if theta.shape != (frozen[kind]["config_count"], DIM):
        raise ValueError("Frozen configuration table shape differs from the protocol")
    if config_ids.shape != (len(theta),) or len(np.unique(config_ids)) != len(theta):
        raise ValueError("Frozen configuration ids must be unique")
    if not np.isfinite(theta).all() or np.any(np.abs(theta) > 1.000001):
        raise ValueError("Frozen normalized parameters must be finite and bounded")
    theta_index = {int(config): row for row, config in enumerate(config_ids)}
    plans = frozen[kind]["episodes"]
    expected_count = frozen[kind]["config_count"] * frozen[kind]["episodes_per_config"]
    if len(plans) != expected_count or len({p["episode_id"] for p in plans}) != expected_count:
        raise ValueError("Frozen episode plan has an inconsistent count or duplicate ids")
    commands = {}
    for command_id in {p["command_id"] for p in plans}:
        info = frozen["commands"][command_id]
        command = np.load(prepared / info["path"], mmap_mode="r", allow_pickle=False)
        if command.shape != (frozen["control_steps"], ACTION_DIM) or command.dtype != np.float32:
            raise ValueError("Frozen command shape or dtype differs from protocol")
        if not np.isfinite(command).all():
            raise ValueError("Frozen commands must be finite")
        commands[command_id] = command
    for plan in plans:
        if int(plan["config_id"]) not in theta_index:
            raise ValueError("Frozen episode has no matching plant configuration")
    destination = Path(out)
    collection_protocol = {
        "type": "franka_frozen_command_collection",
        "experiment_protocol_sha256": canonical_sha256(frozen),
        "formal": bool(frozen["formal"] and not smoke),
        "controller": frozen["controller"],
        "commands": {key: frozen["commands"][key] for key in sorted(commands)},
        "expected_episodes": expected_count,
        "expected_plan_sha256": canonical_sha256(plans),
        "config_generation_sha256": table_info["sha256"],
        "ideal_sha256": frozen["ideal"]["sha256"],
        "source_identity": source_identity(),
        "runtime": runtime_signature(),
    }
    corpus = CorpusWriter(
        destination,
        kind=kind,
        protocol=collection_protocol,
        theta=theta if kind == "wm" else None,
        config_ids=config_ids if kind == "wm" else None,
    )
    from .sim import FrankaSim

    started = time.perf_counter()
    env_count = min(int(num_envs), len(plans))
    sim = FrankaSim(num_envs=env_count, device=device, asset_root=assets)
    try:
        if not _same_ideal(sim.ideal, frozen_ideal):
            raise ValueError("Actual Newton asset nominal parameters differ from the prepared ideal")
        traces, failures = [], 0
        for offset in range(0, len(plans), env_count):
            group = plans[offset : offset + env_count]
            size = len(group)
            selected_theta = np.stack([theta[theta_index[int(plan["config_id"])]] for plan in group])
            padded_theta = np.repeat(selected_theta[:1], env_count, axis=0)
            padded_theta[:size] = selected_theta
            sim.set_theta(padded_theta)
            sim.reset()
            initial = _numpy(sim.get_state())
            if initial.shape != (env_count, STATE_DIM):
                raise ValueError("Simulator must expose encoder q7,dq7")
            writers = []
            for env, plan in enumerate(group):
                writer = EpisodeWriter(destination, plan["episode_id"], frozen["physics_steps"], plan)
                writer.start(initial[env])
                writers.append(writer)

            def step(control, active, *, group=group, size=size):
                action = np.repeat(commands[group[0]["command_id"]][control][None], env_count, axis=0)
                action[:size] = np.stack([commands[plan["command_id"]][control] for plan in group])
                _, fine = sim.step(action, return_fine=True)
                fine = _numpy(fine)
                if fine.shape != (env_count, CONTROL_STRIDE, STATE_DIM):
                    raise ValueError("Simulator fine states must have shape (env,10,14)")
                failed = _numpy(sim.failed())[:size].astype(bool)
                return {
                    "states": fine[:size].transpose(1, 0, 2),
                    "actions": action[:size],
                    "done": failed | (control + 1 == frozen["control_steps"]),
                    "failed": failed,
                }

            def write_step(control, packet, active, terminal, finite_states, *, writers=writers):
                nonlocal failures
                for env in np.flatnonzero(active):
                    writer = writers[env]
                    nonfinite = not finite_states[:, env].all()
                    for substep in range(CONTROL_STRIDE):
                        if not finite_states[substep, env]:
                            break
                        writer.append(packet["states"][substep, env], packet["actions"][env])
                    if terminal[env]:
                        failed = bool(packet["failed"][env] or nonfinite)
                        failures += int(failed)
                        record = writer.finish(
                            failed=failed,
                            failure_reason="nonfinite" if nonfinite else "plant_failure" if failed else None,
                        )
                        corpus.add_episode(record)

            trace = collect_world_model_data(
                step,
                write_step,
                physics_dt=PHYSICS_DT,
                control_dt=CONTROL_DT,
                max_control_steps=frozen["control_steps"],
                num_envs=size,
            )
            traces.append(trace)
            if trace["truncated"]:
                raise RuntimeError("Collection stopped before the frozen termination contract")
            atomic_json(
                destination / "progress.json",
                {"episodes": min(offset + size, len(plans)), "expected_episodes": len(plans), "failed": failures},
            )
    finally:
        if hasattr(sim, "close"):
            sim.close()
    formal = collection_protocol["formal"] and failures == 0 and all(trace["formal"] for trace in traces)
    result = {
        "status": "complete",
        "kind": kind,
        **corpus.finish(expected_episodes=expected_count, formal=formal),
        "experiment_protocol_sha256": canonical_sha256(frozen),
        "failed_episodes": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "num_envs": env_count,
        "device": str(device),
        "collection_traces": traces,
    }
    atomic_json(destination / "complete.json", result)
    return result
