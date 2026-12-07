# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Freeze portable Go2 parameter draws, command arrays, plans, and protocol.

This only prepares inputs. It neither simulates nor trains. Hidden target
parameters live in private/target_configs.npz; target plans contain identifiers
and observable command schedules only. Existing output directories are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import shutil
from pathlib import Path

import numpy as np

from .params import BLOCKS, BODIES, DIM, JOINTS, Ideal, sample_valid, triangle_ok

CONTROL_DT, PHYSICS_DT, BURNIN_SECONDS = 0.02, 0.002, 2.0
MODES = ("straight_sweep", "turn", "side", "combined", "start_stop", "backward")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def profile(seconds, seed, index, *, heldout=False, control_dt=CONTROL_DT):
    """Numerical command schedules fixed independently of any simulation score."""
    rng = np.random.default_rng(seed)
    count = int(round(seconds / control_dt))
    t = np.arange(count, dtype=np.float64) * control_dt
    phase = rng.uniform(-np.pi, np.pi, 3)
    periods = rng.uniform([8.0, 9.0, 10.0], [19.0, 23.0, 27.0])
    z = np.zeros(count)
    mode = MODES[index % len(MODES)]
    if heldout:
        mode = ("heldout_chirp", "heldout_multisine", "heldout_smooth_switch", "heldout_combined_sweep")[index]
        if index == 0:
            vx = 0.20 + 0.34 * np.sin(2 * np.pi * (t / 23.0 + 0.00032 * t * t) + phase[0])
            vy = 0.12 * np.sin(2 * np.pi * t / 17.0 + phase[1])
            wz = 0.34 * np.sin(2 * np.pi * (t / 31.0 + 0.00021 * t * t) + phase[2])
        elif index == 1:
            vx = 0.20 + 0.24 * np.sin(2 * np.pi * t / 13.0 + phase[0]) + 0.14 * np.sin(2 * np.pi * t / 29.0)
            vy = 0.10 * np.sin(2 * np.pi * t / 19.0 + phase[1]) + 0.04 * np.sin(2 * np.pi * t / 7.0)
            wz = 0.25 * np.sin(2 * np.pi * t / 21.0 + phase[2]) + 0.12 * np.sin(2 * np.pi * t / 11.0)
        elif index == 2:
            # Analytic smooth switches avoid introducing discontinuous commands.
            vx = 0.20 + 0.36 * np.tanh(2 * np.sin(2 * np.pi * t / 24.0 + phase[0]))
            vy = 0.13 * np.tanh(1.5 * np.sin(2 * np.pi * t / 18.0 + phase[1]))
            wz = 0.36 * np.tanh(1.8 * np.sin(2 * np.pi * t / 27.0 + phase[2]))
        else:
            vx = 0.20 + 0.38 * np.sin(2 * np.pi * t / 37.0 + phase[0])
            vy = 0.145 * np.sin(2 * np.pi * t / 26.0 + phase[1]) * np.cos(2 * np.pi * t / 61.0)
            wz = 0.38 * np.sin(2 * np.pi * t / 33.0 + phase[2]) * np.cos(2 * np.pi * t / 79.0)
    elif mode == "straight_sweep":
        vx, vy, wz = 0.20 + 0.40 * np.sin(2 * np.pi * t / periods[0] + phase[0]), z, z
    elif mode == "turn":
        vx, vy = 0.30 + 0.15 * np.sin(2 * np.pi * t / periods[0] + phase[0]), z
        wz = 0.40 * np.sin(2 * np.pi * t / periods[2] + phase[2])
    elif mode == "side":
        vx, vy, wz = z, 0.15 * np.sin(2 * np.pi * t / periods[1] + phase[1]), z
    elif mode == "combined":
        vx = 0.20 + 0.40 * np.sin(2 * np.pi * t / periods[0] + phase[0])
        vy = 0.15 * np.sin(2 * np.pi * t / periods[1] + phase[1])
        wz = 0.40 * np.sin(2 * np.pi * t / periods[2] + phase[2])
    elif mode == "start_stop":
        gate = 0.5 + 0.5 * np.sin(2 * np.pi * t / periods[0] + phase[0])
        vx, vy, wz = 0.60 * smoothstep(gate), z, z
    else:
        vx = -0.20 * (0.5 + 0.5 * np.sin(2 * np.pi * t / periods[0] + phase[0]))
        vy, wz = (
            0.06 * np.sin(2 * np.pi * t / periods[1] + phase[1]),
            0.12 * np.sin(2 * np.pi * t / periods[2] + phase[2]),
        )
    commands = np.column_stack((vx, vy, wz)) * smoothstep(t / 3.0)[:, None]
    commands = np.clip(commands, [-0.2, -0.15, -0.4], [0.6, 0.15, 0.4]).astype(np.float32)
    meta = {
        "seed": int(seed),
        "mode": mode,
        "seconds": seconds,
        "control_steps": count,
        "sample_dt_s": control_dt,
        "initial_ramp_s": 3.0,
        "ramp": "cubic_smoothstep",
        "phase_rad": phase.tolist(),
        "base_periods_s": periods.tolist(),
        "observed_min": commands.min(0).tolist(),
        "observed_max": commands.max(0).tolist(),
        "selection": "predeclared analytic function; no P7 outcome selection",
    }
    return commands, meta


def artifact(root, path):
    return {"path": str(Path(path).relative_to(root)), "sha256": sha256(path)}


def sanitize_asset_metadata(ideal_path, policy_contract):
    result = {
        "name": "unitree_go2",
        "usd_relative_path": "usd/go2.usda",
        "usd_sha256": policy_contract["source_asset_sha256"],
        "identified_bodies": list(BODIES),
        "actuated_joints": list(JOINTS),
    }
    layout_path = ideal_path.parent / "layout.json"
    if layout_path.is_file():
        layout = json.loads(layout_path.read_text())
        if layout.get("asset_sha256") != result["usd_sha256"]:
            raise ValueError("Policy and nominal layout bind different Go2 assets")
        for key in (
            "newton_version",
            "warp_version",
            "asset_files_sha256",
            "body_indices_local",
            "all_body_labels",
            "body_count_per_env",
            "shape_count_per_env",
            "terrain",
        ):
            if key in layout:
                result[key] = layout[key]
        result["source_layout_sha256"] = sha256(layout_path)
    return result


def prepare(args):
    out, ideal_path, policy_path = args.out.resolve(), args.ideal.resolve(), args.policy.resolve()
    physics_dt = float(getattr(args, "physics_dt", PHYSICS_DT))
    control_dt = float(getattr(args, "control_dt", CONTROL_DT))
    if not (math.isfinite(physics_dt) and physics_dt > 0 and math.isfinite(control_dt) and control_dt > 0):
        raise ValueError("Physics/control periods must be finite and positive")
    if not math.isclose(physics_dt, PHYSICS_DT, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Go2 WM profile requires physics/recording dt=0.002 s")
    if not math.isclose(control_dt, CONTROL_DT, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("The frozen Go2 policy and P7 protocol require control_dt=0.02 s")
    decimation = round(control_dt / physics_dt)
    if decimation < 1 or not math.isclose(decimation * physics_dt, control_dt, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Control period must be an integer multiple of the physics/data period")
    if out.exists():
        raise FileExistsError(f"Output must be fresh: {out}")
    if args.seed < 0 or args.wm_shards < 1:
        raise ValueError("seed must be nonnegative and wm-shards positive")
    ideal = Ideal.load(ideal_path)
    contract_path = policy_path.with_suffix(".json")
    contract = json.loads(contract_path.read_text())
    if contract["checkpoint_sha256"] != sha256(policy_path):
        raise ValueError("Policy checkpoint SHA differs from adjacent contract")
    if contract.get("ideal_sha256") != sha256(ideal_path):
        raise ValueError("Policy nominal convention was frozen against a different ideal.json")
    if contract.get("action_scale") != 0.25 or contract.get("raw_action_clip") != 100.0:
        raise ValueError("Policy action scale/guard differs from the frozen contract")
    if contract.get("kp") != [50.0] * 12 or contract.get("kd") != [1.0] * 12:
        raise ValueError("Policy PD gains differ from the frozen contract")
    if contract.get("policy_receives_theta") is not False:
        raise ValueError("Frozen policy must not receive target parameters")
    ntrain, ndev, nrobots = (2, 1, 1) if args.pilot else (1024, 64, 5)
    episodes_per_config = 2 if args.pilot else 4
    wm_seconds, id_seconds, heldout_seconds = (1.0, 2.0, 6.0) if args.pilot else (10.0, 30.0, 60.0)
    wm_ids = [f"wm_{i:04d}" for i in range(ntrain + ndev)]
    target_ids = [f"target_r{i}" for i in range(nrobots)]
    wm_theta = sample_valid(ideal, len(wm_ids), args.seed).astype(np.float32)
    target_seed = secrets.randbits(128)
    target_theta = sample_valid(ideal, nrobots, target_seed).astype(np.float32)
    if (
        not triangle_ok(ideal.physical(wm_theta)["diag"]).all()
        or not triangle_ok(ideal.physical(target_theta)["diag"]).all()
    ):
        raise ValueError("Float32 parameter serialization broke inertia realizability")
    model_asset = sanitize_asset_metadata(ideal_path, contract)
    for directory in (out / "artifacts", out / "configs", out / "private", out / "commands", out / "plans"):
        directory.mkdir(parents=True, exist_ok=False)
    # Copy bytes so every path stored in the protocol remains portable.
    shutil.copyfile(ideal_path, out / "artifacts/ideal.json")
    shutil.copyfile(policy_path, out / "artifacts/policy.pt")
    shutil.copyfile(contract_path, out / "artifacts/policy.json")
    for filename in ("source_go2.yaml", "SOURCE_LICENSE"):
        source = policy_path.parent / filename
        if source.is_file():
            shutil.copyfile(source, out / "artifacts" / filename)
    json_write(out / "artifacts/model_asset.json", model_asset)
    np.savez(
        out / "configs/wm_configs.npz",
        theta=wm_theta,
        config_ids=np.asarray(wm_ids),
        split=np.asarray(["train"] * ntrain + ["wm_dev"] * ndev),
        sampler_seed=np.int64(args.seed),
    )
    np.savez(
        out / "private/target_configs.npz",
        theta=target_theta,
        config_ids=np.asarray(target_ids),
        robot_ids=np.asarray([str(i) for i in range(nrobots)]),
        sampler_seed=np.asarray(str(target_seed)),
    )
    command_index = {"schema_version": 1, "commands": {}}

    def save_command(command_id, seconds, seed, index, heldout=False):
        values, meta = profile(seconds, seed, index, heldout=heldout, control_dt=control_dt)
        path = out / "commands" / f"{command_id}.npy"
        np.save(path, values, allow_pickle=False)
        command_index["commands"][command_id] = {**meta, **artifact(out, path)}

    for i in range(256):
        save_command(f"wm_profile_{i:03d}", wm_seconds, args.seed + 1000 + i, i)
    for i in range(36):
        save_command(f"id_{i:02d}", id_seconds, args.seed + 2000 + i, i)
    for i in range(4):
        save_command(f"heldout_{i}", heldout_seconds, args.seed + 3000 + i, i, heldout=True)
    json_write(out / "commands/index.json", command_index)
    burnin = int(round(BURNIN_SECONDS / control_dt))

    def episode(episode_id, config_id, command_id, split, seed, **extra):
        info = command_index["commands"][command_id]
        return {
            "episode_id": episode_id,
            "config_id": config_id,
            "command_id": command_id,
            "trajectory_id": command_id,
            "split": split,
            "seed": int(seed),
            "commands_path": f"../commands/{command_id}.npy",
            "commands_sha256": info["sha256"],
            "command_profile_seed": info["seed"],
            "control_steps": info["control_steps"],
            "physics_steps": info["control_steps"] * decimation,
            "burnin_controls": burnin,
            "initial_perturbation": False,
            **extra,
        }

    wm_shards = [[] for _ in range(args.wm_shards)]
    for i, config_id in enumerate(wm_ids):
        choices = np.random.default_rng(args.seed + 5000 + i).choice(256, episodes_per_config, replace=False)
        for offset, choice in enumerate(choices):
            wm_shards[i % args.wm_shards].append(
                episode(
                    f"{config_id}_offset{offset}",
                    config_id,
                    f"wm_profile_{choice:03d}",
                    "train" if i < ntrain else "wm_dev",
                    args.seed + 100000 + i * episodes_per_config + offset,
                    profile_offset=offset,
                )
            )
    plan_artifacts = {"wm_shards": [], "target_robots": []}
    for shard, rows in enumerate(wm_shards):
        path = out / "plans" / f"wm_shard_{shard}.json"
        json_write(
            path,
            {
                "schema_version": 1,
                "kind": "wm",
                "shard_id": shard,
                "shard_count": args.wm_shards,
                "config_assignment": "numeric_config_id_modulo_shard_count",
                "episodes": rows,
            },
        )
        plan_artifacts["wm_shards"].append(
            {**artifact(out, path), "episode_count": len(rows), "config_count": len({e["config_id"] for e in rows})}
        )
    targets = []
    for robot, config_id in enumerate(target_ids):
        rows = []
        for i in range(40):
            command_id = f"id_{i:02d}" if i < 36 else f"heldout_{i - 36}"
            rows.append(
                episode(
                    f"r{robot}_{command_id}",
                    config_id,
                    command_id,
                    "identification" if i < 36 else "heldout",
                    args.seed + 200000 + i,
                    robot_id=str(robot),
                    shared_for_rotations=["0", "1", "2"],
                )
            )
        targets.extend(rows)
        path = out / "plans" / f"target_r{robot}.json"
        json_write(path, {"schema_version": 1, "kind": "target", "robot_id": str(robot), "episodes": rows})
        plan_artifacts["target_robots"].append({**artifact(out, path), "episode_count": len(rows)})
    json_write(out / "plans/targets.json", {"schema_version": 1, "kind": "target", "episodes": targets})
    plan_artifacts["targets"] = {**artifact(out, out / "plans/targets.json"), "episode_count": len(targets)}
    all_episodes = [e for shard in wm_shards for e in shard] + targets
    if len({e["episode_id"] for e in all_episodes}) != len(all_episodes):
        raise ValueError("Episode names are not globally unique")
    public_artifacts = {
        "ideal": artifact(out, out / "artifacts/ideal.json"),
        "policy": artifact(out, out / "artifacts/policy.pt"),
        "policy_contract": artifact(out, out / "artifacts/policy.json"),
        "model_asset": artifact(out, out / "artifacts/model_asset.json"),
        "commands_index": artifact(out, out / "commands/index.json"),
        "wm_configs": artifact(out, out / "configs/wm_configs.npz"),
    }
    # The public protocol binds target generation only by digest. Its hidden
    # parameter file path is not propagated into observable target corpora.
    target_sha = sha256(out / "private/target_configs.npz")
    protocol = {
        "schema_version": 1,
        "morphology": "go2",
        "formal": not args.pilot,
        "pilot": args.pilot,
        "generator": {"source_sha256": sha256(__file__), "seed": args.seed, "wm_shards": args.wm_shards},
        "artifacts": public_artifacts,
        "plans": plan_artifacts,
        "state_layout": "root_link_p3,quat_xyzw4,root_link_world_v3,world_omega3,encoder_q12,dq12",
        "encoder_convention": "q_encoder=q_physical-offset; set_state adds candidate offset",
        "physics_dt_s": physics_dt,
        "control_dt_s": control_dt,
        "controller": {
            "kp": 50.0,
            "kd": 1.0,
            "action_scale": 0.25,
            "sim_raw_clip": None,
            "policy_raw_action_clip": 100.0,
            "policy_receives_theta": False,
            "raw_guard": "policy clamps raw network outputs to [-100,100] before the unclipped plant",
            "frozen": True,
            "trained_here": False,
        },
        "parameter_family": {
            "dim": DIM,
            "bodies": list(BODIES),
            "joints": list(JOINTS),
            "blocks": {k: list(v) for k, v in BLOCKS.items()},
            "sampler": "independent uniform [-1,1], conditioned per-body on principal-inertia triangle inequalities",
            "sampler_implementation": "examples.go2_wm_calibration.params.sample_valid",
            "sobol": False,
            "wm_seed": args.seed,
            "target_generation_sha256": target_sha,
            "hidden_target_access": "collector and truth evaluation only; forbidden to fitting",
        },
        "commands": {
            "index": public_artifacts["commands_index"],
            "pool_size_wm": 256,
            "bounds_vx_vy_yaw": [[-0.2, 0.6], [-0.15, 0.15], [-0.4, 0.4]],
            "initial_ramp_s": 3.0,
            "selection": "predeclared before experiments; no P7-based profile selection",
        },
        "collection": {
            "wm_train_configs": ntrain,
            "wm_development_configs": ndev,
            "wm_episodes_per_config": episodes_per_config,
            "wm_record_seconds": wm_seconds,
            "wm_episode_count": (ntrain + ndev) * episodes_per_config,
            "target_robots": nrobots,
            "target_identification_episodes_per_robot": 36,
            "target_heldout_episodes_per_robot": 4,
            "target_identification_seconds": id_seconds,
            "target_heldout_seconds": heldout_seconds,
            "burnin_seconds": BURNIN_SECONDS,
            "fine_state_action_dt_s": physics_dt,
            "command_dt_s": control_dt,
            "action_held_for_physics_steps": decimation,
            "initial_perturbation": False,
        },
        "world_model": {
            "global_batch": 2048,
            "window": 32,
            "optimizer": "Adam",
            "floor_scale": 0.1,
            "baseline": {
                "lr": 2e-4,
                "max_updates": 27000,
                "fixed_steps": True,
                "eval_every": 1000,
                "patience": 5,
                "lr_schedule": "constant",
                "min_improvement": 0.01,
                "seed": 0,
                "prefetch_workers": 4,
            },
            "continuation": {
                "lr": 3e-5,
                "max_updates": 3000,
                "fixed_steps": True,
                "eval_every": 400,
                "patience": 9,
                "warmup_updates": 100,
                "lr_schedule": "cosine",
                "fresh_optimizer": True,
                "min_lr_ratio": 0.1,
                "min_improvement": 0.01,
                "seed": 0,
                "prefetch_workers": 1,
            },
            "selection": "fixed WM development full-state rollout loss",
        },
        "identification": {
            "window": 32,
            "batch_size": 512,
            "optimizer": "Adam",
            "learning_rate": 0.01,
            "development_windows": 288,
            "eval_every": 25,
            "steps": 800,
            "initial_theta": "ideal",
            "seed": 0,
            "adam_betas": [0.9, 0.999],
            "adam_epsilon": 1e-8,
            "objective": "sensor_observable_27_over_36",
            "selection": "last_theta",
            "heldout_command_ids": [f"heldout_{i}" for i in range(4)],
            "fit_command_ids": [f"id_{i:02d}" for i in range(36)],
            "rotations": [{"rotation_id": str(i), "split_seed": args.seed + 4000 + i} for i in range(3)],
            "state_overlap_fit_development": False,
            "heldout_excluded_from_fit_and_selection": True,
        },
        "evaluation": {
            "robot_ids": [str(i) for i in range(nrobots)],
            "rotations": ["0", "1", "2"],
            "open_rotations": ["0"],
            "shared_reference_across_rotations": True,
            "heldout_trajectory_ids": [f"heldout_{i}" for i in range(4)],
            "trajectory_controls": {f"heldout_{i}": int(round(heldout_seconds / control_dt)) for i in range(4)},
            "physics_dt_s": physics_dt,
            "control_dt_s": control_dt,
            "open_window_controls": 256,
            "open_window_stride_controls": 256,
            "open_primary_controls": 100,
            "horizon_controls": [1, 5, 10, 25, 50, 100, 150, 200, 256],
            "failure_rule": {
                "min_root_height_m": 0.16,
                "max_root_height_m": 0.8,
                "max_tilt_deg": 75.0,
                "sustain_s": 0.2,
                "nonfinite_state": "immediate",
                "solver_overflow": "immediate",
            },
        },
    }
    selected = getattr(args, "robot_profile", None)
    if selected is not None:
        from examples.wm_calibration.config import profile_identity

        protocol["robot_profile"] = profile_identity(selected)
        for phase in ("baseline", "continuation"):
            protocol["world_model"][phase].update(selected["world_model"][phase])
        protocol["world_model"]["floor_scale"] = selected["world_model"]["floor_scale"]
        protocol["identification"].update(selected["identification"])
        protocol["identification"]["development_windows"] = selected["dataset"]["development_windows"]
        for source, target in (
            ("window_control_steps", "open_window_controls"),
            ("score_control_steps", "open_primary_controls"),
        ):
            protocol["evaluation"][target] = selected["evaluation"][source]
    json_write(out / "protocol.json", protocol)
    inventory = {str(path.relative_to(out)): sha256(path) for path in sorted(out.rglob("*")) if path.is_file()}
    summary = {
        "status": "prepared",
        "formal": not args.pilot,
        "pilot": args.pilot,
        "wm_configs": len(wm_ids),
        "target_configs": nrobots,
        "wm_episodes": (ntrain + ndev) * episodes_per_config,
        "target_episodes": len(targets),
        "command_profiles": len(command_index["commands"]),
        "sha256": inventory,
        "private_target_file": "private/target_configs.npz",
        "protocol_sha256": sha256(out / "protocol.json"),
    }
    json_write(out / "prepared.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "sha256"}, sort_keys=True))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ideal", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wm-shards", type=int, default=1)
    p.add_argument(
        "--physics-dt", type=float, default=PHYSICS_DT, help="Recorded physics-step period, 0.002 for 500 Hz"
    )
    p.add_argument("--control-dt", type=float, default=CONTROL_DT, help="Frozen policy period (0.02 s)")
    args = p.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
