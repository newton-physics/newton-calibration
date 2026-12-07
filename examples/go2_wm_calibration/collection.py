# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Collect a predeclared Go2 policy experiment into bounded-memory mmap files.

The plan is ``{episodes:[{episode_id,config_id,robot_id?,split,command_id,seed,
commands:[[vx,vy,wz],...]}]}``. ``commands_path`` may replace inline commands
with a relative .npy path. Commands follow the control timestep; all fine states/actions are
stored for every control. Hidden target theta is used solely to configure the
simulation and is deliberately absent from the observable target manifest.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from newton_calibration.world_model import collect_world_model_data

from .data import (
    CONTROL_DT,
    PHYSICS_DT,
    CorpusWriter,
    EpisodeWriter,
    atomic_json,
    canonical_sha256,
    merge_corpora,
    runtime_signature,
    sampling_timing,
    sha256_file,
    source_identity,
    timing_metadata,
)
from .params import DIM


def load_configs(path):
    """Collector-only true config reader. SysID never imports or invokes this."""
    raw = np.load(path, allow_pickle=False)
    if isinstance(raw, np.lib.npyio.NpzFile):
        theta = raw["theta"]
        ids = raw["config_ids"].tolist() if "config_ids" in raw else list(range(len(theta)))
    else:
        theta, ids = raw, list(range(len(raw)))
    theta = np.asarray(theta, dtype=np.float32)
    if theta.ndim != 2 or theta.shape[1] != DIM or not np.isfinite(theta).all() or np.any(np.abs(theta) > 1 + 1e-6):
        raise ValueError(f"Collection configs must be finite normalized (N,{DIM})")
    if len(ids) != len(theta) or len(set(map(str, ids))) != len(ids):
        raise ValueError("Config ids must be unique and match theta rows")
    return theta, ids


def load_plan(path, *, physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    path = Path(path)
    physics_dt, control_dt, control_stride = sampling_timing(physics_dt, control_dt)
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        for key, value in timing_metadata(physics_dt, control_dt).items():
            if key in raw and raw[key] != value:
                raise ValueError(f"Collection plan {key} differs from experiment timing")
    rows = raw["episodes"] if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise ValueError("Collection plan needs a nonempty episode list")
    plans, names = [], set()
    for original in rows:
        row = dict(original)
        for key, value in timing_metadata(physics_dt, control_dt).items():
            if key in row and row[key] != value:
                raise ValueError(f"Planned episode {key} differs from experiment timing")
        for required in ("episode_id", "config_id", "split", "command_id", "seed"):
            if required not in row:
                raise ValueError(f"Episode is missing {required}")
        if row["episode_id"] in names:
            raise ValueError("Duplicate planned episode id")
        names.add(row["episode_id"])
        if "commands_path" in row:
            source = (path.parent / row["commands_path"]).resolve()
            digest = sha256_file(source)
            if row.get("commands_sha256") != digest:
                raise ValueError("Prepared command checksum mismatch")
            commands = np.array(np.load(source, allow_pickle=False), copy=True)
            command_source = {"path": str(source), "sha256": digest}
        else:
            commands = np.asarray(row["commands"], dtype=np.float32)
            command_source = {"inline_sha256": canonical_sha256(row["commands"])}
        commands = np.asarray(commands, dtype=np.float32)
        if commands.ndim != 2 or commands.shape[1] != 3 or len(commands) < 1 or not np.isfinite(commands).all():
            raise ValueError("Commands must be a finite (positive controlT,3) array")
        burnin = int(row.get("burnin_controls", 100))
        if burnin < 0:
            raise ValueError("Negative burnin length")
        if "physics_steps" in row and int(row["physics_steps"]) != len(commands) * control_stride:
            raise ValueError("Planned physics steps disagree with commands")
        if "control_steps" in row and int(row["control_steps"]) != len(commands):
            raise ValueError("Planned control steps disagree with commands")
        metadata = {k: v for k, v in row.items() if k not in ("commands", "commands_path", "theta", "theta_true")}
        metadata.update(
            physics_steps=len(commands) * control_stride,
            burnin_controls=burnin,
            command_source=command_source,
            trajectory_id=row.get("trajectory_id", row["command_id"]),
        )
        plans.append({"metadata": metadata, "commands": commands, "commands_snapshot": commands.copy()})
    return plans


def verify_prepared_inputs(
    protocol_path, plan_path, configs_path, policy_path, *, kind, physics_dt, control_dt, expected_protocol_sha256=None
):
    """Verify the frozen preparation artifacts before initializing the plant."""
    protocol_path, plan_path = Path(protocol_path).resolve(), Path(plan_path).resolve()
    root = protocol_path.parent
    experiment = json.loads(protocol_path.read_text())
    if expected_protocol_sha256 is not None and canonical_sha256(experiment) != expected_protocol_sha256:
        raise ValueError("Prepared protocol changed before collection")
    if experiment.get("morphology") != "go2":
        raise ValueError("Collection requires a frozen Go2 protocol")
    expected_timing = timing_metadata(physics_dt, control_dt)
    for name, value in expected_timing.items():
        if name in ("physics_dt_s", "control_dt_s") and experiment.get(name) != value:
            raise ValueError("Collection timing differs from the prepared protocol")
    if physics_dt != PHYSICS_DT or control_dt != CONTROL_DT:
        raise ValueError("Go2 collection requires 2 ms physics/recording and 20 ms control")
    for name, value in (
        ("fine_state_action_dt_s", physics_dt),
        ("command_dt_s", control_dt),
        ("action_held_for_physics_steps", int(round(control_dt / physics_dt))),
    ):
        if experiment.get("collection", {}).get(name) != value:
            raise ValueError("Collection data profile differs from the prepared timing")

    def verify(path, binding, description):
        if not isinstance(binding, dict) or binding.get("sha256") != sha256_file(path):
            raise ValueError(f"Prepared {description} checksum mismatch")

    artifacts = experiment.get("artifacts", {})
    verify(policy_path, artifacts.get("policy"), "policy")
    verify(Path(policy_path).with_suffix(".json"), artifacts.get("policy_contract"), "policy contract")
    config_binding = (
        artifacts.get("wm_configs")
        if kind == "wm"
        else {"sha256": experiment.get("parameter_family", {}).get("target_generation_sha256")}
    )
    verify(configs_path, config_binding, "configuration")
    plans = experiment.get("plans", {})
    allowed = plans.get("wm_shards", []) if kind == "wm" else [*plans.get("target_robots", []), plans.get("targets")]
    binding = next(
        (item for item in allowed if isinstance(item, dict) and (root / item.get("path", "")).resolve() == plan_path),
        None,
    )
    verify(plan_path, binding, "collection plan")
    index_binding = artifacts.get("commands_index", {})
    index_path = (root / index_binding.get("path", "")).resolve()
    verify(index_path, index_binding, "command index")
    commands = json.loads(index_path.read_text())["commands"]
    prepared = load_plan(plan_path, physics_dt=physics_dt, control_dt=control_dt)
    for plan in prepared:
        metadata = plan["metadata"]
        binding = commands.get(str(metadata["command_id"]), {})
        source = metadata["command_source"]
        expected_path = (root / binding.get("path", "")).resolve()
        if source.get("path") != str(expected_path) or source.get("sha256") != binding.get("sha256"):
            raise ValueError("Planned command differs from the frozen command index")
        if binding.get("sample_dt_s") != control_dt:
            raise ValueError("Prepared command sampling differs from the control period")
    return experiment, prepared


@torch.inference_mode()
def collect_plan(sim, policy, plans, theta, config_ids, out, *, kind, protocol, progress=None, verify_inputs=None):
    if verify_inputs is not None:
        verify_inputs()
    physics_dt, control_dt, control_stride = sampling_timing(sim.physics_dt, sim.control_dt)
    for plan in plans:
        source = plan["metadata"].get("command_source", {})
        if source.get("path") and sha256_file(source["path"]) != source.get("sha256"):
            raise ValueError("Prepared command changed before collection")
        if "commands_snapshot" in plan and not np.array_equal(plan["commands"], plan["commands_snapshot"]):
            raise ValueError("Prepared command array changed before collection")
        if plan["metadata"]["physics_steps"] != len(plan["commands"]) * control_stride:
            raise ValueError("Collection plan physics steps differ from simulator timestep")
    index = {str(c): i for i, c in enumerate(config_ids)}
    for plan in plans:
        if str(plan["metadata"]["config_id"]) not in index:
            raise ValueError("Planned episode references an absent config")
    corpus = CorpusWriter(
        out,
        kind=kind,
        protocol=protocol,
        theta=theta if kind == "wm" else None,
        config_ids=config_ids if kind == "wm" else None,
        physics_dt=physics_dt,
        control_dt=control_dt,
    )
    current = json.loads((Path(out) / "manifest.json").read_text())
    if current["episodes"]:
        raise FileExistsError("Collection output already contains episodes; use a fresh shard directory")
    started, count = time.perf_counter(), 0
    # Group equal horizons/burnin to avoid padding short trajectories to 60 s.
    plans = sorted(
        plans, key=lambda p: (len(p["commands"]), p["metadata"]["burnin_controls"], p["metadata"]["episode_id"])
    )
    position = 0
    while position < len(plans):
        key = (len(plans[position]["commands"]), plans[position]["metadata"]["burnin_controls"])
        group = []
        while position < len(plans) and len(group) < sim.num_envs:
            candidate = plans[position]
            if (len(candidate["commands"]), candidate["metadata"]["burnin_controls"]) != key:
                break
            group.append(candidate)
            position += 1
        size, controls, burnin = len(group), key[0], key[1]
        selected_theta = np.stack([theta[index[str(p["metadata"]["config_id"])]] for p in group])
        padded_theta = np.repeat(selected_theta[:1], sim.num_envs, axis=0)
        padded_theta[:size] = selected_theta
        sim.set_theta(padded_theta)
        sim.reset()
        for env, plan in enumerate(group):
            sim.reset(
                env_ids=[env],
                seed=int(plan["metadata"]["seed"]),
                perturb=bool(plan["metadata"].get("initial_perturbation", False)),
            )
        previous = torch.zeros((sim.num_envs, 12), dtype=torch.float32, device=sim.torch_device)
        commands = torch.zeros((sim.num_envs, 3), dtype=torch.float32, device=sim.torch_device)
        commands[:size] = torch.from_numpy(np.stack([p["commands"][0] for p in group])).to(sim.torch_device)
        for control in range(burnin):
            action = policy.act(sim.get_state(), commands, step=control, previous_action=previous)
            sim.step(action)
            previous.copy_(action)
            if bool(sim.failed()[:size].any()):
                failures = sim.failed()[:size].nonzero().flatten().tolist()
                atomic_json(
                    Path(out) / "collection_failure.json",
                    {
                        "stage": "burnin",
                        "control": control,
                        "episode_ids": [group[i]["metadata"]["episode_id"] for i in failures],
                    },
                )
                raise RuntimeError("Policy/plant failed the frozen burnin; corpus remains incomplete")
        writers, group_started = [], time.perf_counter()
        state = sim.get_state().detach().cpu().numpy()
        for env, plan in enumerate(group):
            metadata = {
                **plan["metadata"],
                "initial_previous_action": previous[env].detach().cpu().tolist(),
                "initial_control_step": burnin,
            }
            writer = EpisodeWriter(
                out,
                metadata["episode_id"],
                controls * control_stride,
                metadata,
                physics_dt=physics_dt,
                control_dt=control_dt,
            )
            writer.start(state[env])
            writers.append(writer)

        def step(
            control,
            active,
            *,
            commands=commands,
            size=size,
            group=group,
            burnin=burnin,
            previous=previous,
            controls=controls,
        ):
            commands[:size] = torch.from_numpy(np.stack([p["commands"][control] for p in group])).to(sim.torch_device)
            action = policy.act(sim.get_state(), commands, step=burnin + control, previous_action=previous)
            action[torch.from_numpy(np.flatnonzero(~active[:size])).to(sim.torch_device)] = 0
            _, fine = sim.step(action, return_fine=True)
            fine_np, action_np = fine.detach().cpu().numpy(), action.detach().cpu().numpy()
            if fine_np.shape != (sim.num_envs, control_stride, 37):
                raise ValueError("Simulator fine-state count differs from declared physics/control timing")
            failed = sim.failed()[:size].detach().cpu().numpy()
            return {
                "states": fine_np[:size].transpose(1, 0, 2),
                "actions": action_np[:size],
                "done": failed | (control + 1 == controls),
                "failed": failed,
                "action_tensor": action,
            }

        def write_step(
            control,
            packet,
            active,
            terminal,
            finite_states,
            *,
            writers=writers,
            group=group,
            group_started=group_started,
            size=size,
            previous=previous,
        ):
            nonlocal count
            fine_np, action_np, failed = packet["states"], packet["actions"], packet["failed"]
            for env in np.flatnonzero(active):
                writer, nonfinite = writers[env], False
                for substep in range(control_stride):
                    if not finite_states[substep, env]:
                        nonfinite = True
                        break
                    writer.append(
                        fine_np[substep, env], action_np[env], group[env]["commands"][control] if substep == 0 else None
                    )
                if terminal[env]:
                    record = writer.finish(
                        failed=bool(failed[env] or nonfinite),
                        failure_reason="nonfinite" if nonfinite else "plant_failure" if failed[env] else None,
                        timing={
                            "group_simulation_seconds": time.perf_counter() - group_started,
                            "vectorized_envs": sim.num_envs,
                            "recorded_envs": size,
                        },
                    )
                    corpus.add_episode(record)
                    count += 1
                    if progress:
                        progress(count, len(plans), record)
                    if failed[env] or nonfinite:
                        sim.reset(env_ids=[int(env)])
            previous.copy_(packet["action_tensor"])

        collection_trace = collect_world_model_data(
            step,
            write_step,
            physics_dt=physics_dt,
            control_dt=control_dt,
            max_control_steps=controls,
            num_envs=size,
        )
        if collection_trace["truncated"]:
            raise RuntimeError("Collection stopped before the planned episodes completed")
    result = corpus.finish(expected_episodes=len(plans))
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "configs", "policy", "protocol"):
        parser.add_argument("--" + name)
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", choices=("wm", "target"))
    parser.add_argument("--merge-shards", nargs="+", help="Index these child corpus directories without copying arrays")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--physics-dt", type=float, help="Seconds; defaults to the experiment protocol")
    parser.add_argument("--control-dt", type=float, help="Seconds; defaults to the experiment protocol")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.merge_shards:
        result = merge_corpora(args.out, args.merge_shards)
        print(json.dumps(result), flush=True)
        return
    for name in ("plan", "configs", "policy", "protocol", "kind"):
        if not getattr(args, name):
            parser.error(f"--{name} is required for collection")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    from .policy import load_policy
    from .sim import Go2Sim

    theta, config_ids = load_configs(args.configs)
    original_protocol = json.loads(Path(args.protocol).read_text())
    physics_dt = original_protocol.get("physics_dt_s", PHYSICS_DT)
    control_dt = original_protocol.get("control_dt_s", CONTROL_DT)
    for name, expected in (("physics_dt", physics_dt), ("control_dt", control_dt)):
        provided = getattr(args, name)
        if provided is not None and name + "_s" in original_protocol and provided != expected:
            parser.error(f"--{name.replace('_', '-')} conflicts with the experiment protocol")
    physics_dt = args.physics_dt if args.physics_dt is not None else physics_dt
    control_dt = args.control_dt if args.control_dt is not None else control_dt
    physics_dt, control_dt, _ = sampling_timing(physics_dt, control_dt)
    original_protocol, plans = verify_prepared_inputs(
        args.protocol,
        args.plan,
        args.configs,
        args.policy,
        kind=args.kind,
        physics_dt=physics_dt,
        control_dt=control_dt,
    )
    policy = load_policy(args.policy, args.device)
    protocol = {
        "experiment": original_protocol,
        "experiment_protocol_sha256": canonical_sha256(original_protocol),
        "collection_plan_sha256": sha256_file(args.plan),
        "formal": not args.smoke,
        "policy_sha256": sha256_file(args.policy),
        "policy_contract": policy.contract,
        "source_identity": source_identity(sorted(Path(__file__).parent.glob("*.py"))),
        "runtime": runtime_signature(),
    }
    protocol.update(timing_metadata(physics_dt, control_dt))
    # The config file SHA binds generation without exposing its path or rows to
    # target fitting; only a WM corpus also contains theta supervision.
    protocol["config_generation_sha256"] = sha256_file(args.configs)
    out = Path(args.out)
    if (out / "complete.json").exists():
        raise FileExistsError("Collection is already complete")
    sim = Go2Sim(
        num_envs=args.num_envs, device=args.device, physics_dt=physics_dt, control_dt=control_dt, asset_root=args.assets
    )
    try:

        def progress(done, total, record):
            print(
                json.dumps(
                    {
                        "episodes": done,
                        "total": total,
                        "episode_id": record["episode_id"],
                        "steps": record["steps"],
                        "failed": record["failed"],
                    }
                ),
                flush=True,
            )

        result = collect_plan(
            sim,
            policy,
            plans,
            theta,
            config_ids,
            out,
            kind=args.kind,
            protocol=protocol,
            progress=progress,
            verify_inputs=lambda: verify_prepared_inputs(
                args.protocol,
                args.plan,
                args.configs,
                args.policy,
                kind=args.kind,
                physics_dt=physics_dt,
                control_dt=control_dt,
                expected_protocol_sha256=protocol["experiment_protocol_sha256"],
            ),
        )
        atomic_json(
            out / "complete.json",
            {
                "status": "complete",
                "morphology": "go2",
                "formal": not args.smoke,
                "kind": args.kind,
                **timing_metadata(physics_dt, control_dt),
                "protocol_sha256": canonical_sha256(protocol),
                **result,
            },
        )
    finally:
        sim.close()
    print("GO2_COLLECT_DONE", flush=True)


if __name__ == "__main__":
    main()
