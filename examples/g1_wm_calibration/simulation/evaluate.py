# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Evaluate ideal, WM-fitted, and optional truth parameters in Newton.

Reference arrays retain all original 500 Hz states. P7 compares their actual
50 Hz timestamps (stride ten), while simulating ten 2 ms steps per action.
Open-loop predictions after each action compare with reference rows 1..W;
closed-loop states before each action compare with reference rows 0..L-1.

Three cyclic rotations use ideal/wm/truth, wm/truth/ideal, truth/ideal/wm.
This three-group layout differs from the former four-group experiment, so its
physical scores are new measurements even though timing and scoring agree.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..artifacts import sha256_file as sha256
from ..artifacts import write_json
from ..parameters import DIM, Ideal
from ._artifacts import require_empty
from .session import create_parser as _runtime_parser
from .session import (
    parse_runtime_args,
    require_motion_order,
    runtime_input_manifest,
    session,
    simulator_timing_evidence,
)
from .timing import PhysicsTiming

HELDOUT_CONTROL_STEPS = {
    "walk1_subject1": 13065,
    "run1_subject2": 11890,
    "dance2_subject1": 11283,
    "jumps1_subject1": 12221,
}
VALIDATION = tuple(HELDOUT_CONTROL_STEPS)


def quat_xyzw_matrix(q):
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def squared_errors(pred: np.ndarray, real: np.ndarray) -> dict[str, np.ndarray]:
    """Per state squared errors by group, arrays shaped like the leading dims of the states."""
    Rp, Rr = quat_xyzw_matrix(pred[..., 3:7]), quat_xyzw_matrix(real[..., 3:7])
    rel = np.einsum("...ji,...jk->...ik", Rr, Rp)
    angle = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    return {
        "joint_pos_deg": np.degrees(pred[..., 13:42] - real[..., 13:42]) ** 2,
        "joint_vel": (pred[..., 42:71] - real[..., 42:71]) ** 2,
        "root_pos_m": ((pred[..., :3] - real[..., :3]) ** 2).sum(-1),
        "root_ori_deg": np.degrees(angle) ** 2,
        "root_lin_vel": ((pred[..., 7:10] - real[..., 7:10]) ** 2).sum(-1),
        "root_ang_vel": ((pred[..., 10:13] - real[..., 10:13]) ** 2).sum(-1),
    }


def rmse(errors: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.sqrt(v.mean())) for k, v in errors.items()}


def capture(native):
    import torch  # noqa: PLC0415

    robot, command = native.scene["robot"], native.command_manager.get_term("motion")
    d = robot.data
    pose = d.root_link_pose_w.torch.clone()
    pose[:, :3] -= command.origins
    return torch.cat((pose, d.root_link_vel_w.torch, d.joint_pos.torch, d.joint_vel.torch), -1)


def write_state(native, s):
    import torch  # noqa: PLC0415

    robot, command = native.scene["robot"], native.command_manager.get_term("motion")
    ids = torch.arange(native.num_envs, device=native.device)
    pose = s[:, :7].clone()
    pose[:, :3] += command.origins
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=s[:, 7:13].contiguous(), env_ids=ids)
    robot.write_joint_state_to_sim_index(
        position=s[:, 13:42].contiguous(), velocity=s[:, 42:71].contiguous(), env_ids=ids
    )


def step_open_loop(native, a):
    """One control step with the given actions, without the environment's terminations and resets."""
    native.action_manager.process_action(a)
    for _ in range(native.cfg.decimation):
        native.action_manager.apply_action()
        native.scene.write_data_to_sim()
        native.sim.step(render=False)
        native.scene.update(dt=native.physics_dt)


def group_names(rotation: int, *, include_truth: bool = True) -> list[str]:
    """Return a predetermined cyclic group ordering for one of three replays."""
    if rotation not in range(3):
        raise ValueError("rotation must be 0, 1, or 2")
    ordered = ["ideal", "wm", "truth"] if include_truth else ["ideal", "wm"]
    offset = rotation * len(ordered) // 3
    return ordered[offset:] + ordered[:offset]


def control_reference(index: np.ndarray, states, actions, clip_names: list[str], *, stride: int = 10):
    """Select true control boundaries without changing the stored fine-grid data."""
    ctrl, coverage = {}, {}
    for row in index:
        _config, clip, first, count, failed, _offset = map(int, row)
        if clip in ctrl or clip not in range(len(clip_names)):
            raise ValueError("Target data must contain one trajectory per motion clip")
        if count <= 1 or (count - 1) % stride:
            raise ValueError("Target trajectory must have positive transitions and end at a control boundary")
        indices = np.arange(first, first + count, stride)
        ctrl[clip] = (np.asarray(states[indices]), np.asarray(actions[indices]))
        if clip_names[clip] in VALIDATION:
            coverage[clip_names[clip]] = {
                "reference_control_steps": (count - 1) // stride,
                "target_failed": bool(failed),
            }
    return ctrl, coverage


def require_target_coverage(coverage: dict, *, expected: dict | None = None) -> None:
    """Require every held-out clip's complete, positive, nonfailed target trajectory."""
    expected = HELDOUT_CONTROL_STEPS if expected is None else expected
    if set(coverage) != set(expected):
        raise ValueError("Target data is missing held-out motion clips")
    for name, steps in expected.items():
        row = coverage[name]
        if steps <= 0 or row["reference_control_steps"] != steps or row["target_failed"]:
            raise ValueError(f"Target clip {name} lacks its complete positive nonfailed reference coverage")


def open_windows(ctrl: dict, validation: list[int], window: int) -> list[tuple[int, int]]:
    """Keep disjoint full windows inside each held-out motion clip."""
    if window <= 0:
        raise ValueError("window-control-steps must be positive")
    windows = [(clip, start) for clip in validation for start in range(0, len(ctrl[clip][0]) - window, window)]
    if not windows:
        raise ValueError("No full held-out open-loop windows")
    return windows


def closed_group_metrics(record: dict, ctrl: dict, validation: list[int], clip_names: list[str], group: int) -> dict:
    """Compare pre-action states and expose whether every held-out step was scored."""
    errors, compared = [], {}
    clips_per_group = len(clip_names)
    for clip in validation:
        environment = group * clips_per_group + clip
        predicted = int(record["length"][environment])
        reference = len(ctrl[clip][0]) - 1
        count = min(predicted, reference)
        if count <= 0:
            raise ValueError(f"No positive closed-loop overlap for {clip_names[clip]}")
        errors.append(squared_errors(record["states"][:count, environment], ctrl[clip][0][:count]))
        compared[clip_names[clip]] = {
            "predicted_control_steps": predicted,
            "reference_control_steps": reference,
            "compared_control_steps": count,
            "failed": bool(record["failed"][environment]),
        }
    merged = {key: np.concatenate([error[key].reshape(len(error[key]), -1) for error in errors]) for key in errors[0]}
    return {
        "all_steps": rmse(merged),
        "failed_validation_clips": sum(row["failed"] for row in compared.values()),
        "validation_clip_steps": compared,
        "compared_control_steps": sum(row["compared_control_steps"] for row in compared.values()),
        "reference_control_steps": sum(row["reference_control_steps"] for row in compared.values()),
        "full_coverage_eligible": bool(compared)
        and all(
            row["reference_control_steps"] > 0
            and row["predicted_control_steps"] == row["reference_control_steps"] == row["compared_control_steps"]
            and not row["failed"]
            for row in compared.values()
        ),
    }


def create_parser():
    parser = _runtime_parser(__doc__)
    parser.add_argument("--data", type=Path, required=True, help="500 Hz target shard directory.")
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--ideal", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument(
        "--theta", type=Path, required=True, help="The fitted normalized 326-value WM parameter vector."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("open", "closed"), required=True)
    parser.add_argument("--rotation", type=int, choices=range(3), default=0)
    parser.add_argument("--window-control-steps", type=int, default=256)
    parser.add_argument("--score-control-steps", type=int, default=100)
    parser.add_argument("--include-truth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-truth", dest="include_truth", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--log-every", type=int, default=2000)
    return parser


def _load_target(args):
    from ..data import DenseTrajectories  # noqa: PLC0415

    target = DenseTrajectories(args.data, args.configs)
    if target.raw_index.shape != (40, 6):
        raise ValueError("Expected a target shard with exactly 40 motion trajectories")
    summary = target.receipts[0].get("summary", {})
    ideal_hash = summary.get("inputs", {}).get("ideal", {}).get("sha256")
    if ideal_hash is not None and ideal_hash != sha256(args.ideal):
        raise ValueError("Evaluation ideal values differ from the target collection")
    motion_names = summary.get("motion_names")
    if motion_names is not None and motion_names != json.loads(args.probe.read_text())["clips"]:
        raise ValueError("Probe motion ordering differs from the target collection")
    return target.states, target.actions, target.raw_index, target.data_sha256


def _fit_provenance(args, data_sha256: dict) -> dict | None:
    path = args.theta.parent / "complete.json"
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    expected = receipt.get("artifact_sha256", {}).get(args.theta.name)
    if receipt.get("status") != "complete" or expected != sha256(args.theta):
        raise ValueError("Theta differs from its sibling completed fit receipt")
    if receipt.get("data_sha256") != data_sha256:
        raise ValueError("Theta fit and physical evaluation target different source data")
    return {"receipt_sha256": sha256(path), "model_sha256": receipt.get("model_sha256"), "theta_sha256": expected}


def main(argv: list[str] | None = None):
    args = parse_runtime_args(create_parser(), argv)
    timing = PhysicsTiming(args.physics_dt, args.control_dt)
    if args.mode == "open" and args.rotation != 0:
        raise ValueError("Open-loop P7 runs once, at rotation 0")
    if not 0 < args.score_control_steps <= args.window_control_steps:
        raise ValueError("score-control-steps must be positive and no greater than window-control-steps")
    outputs = [args.out / f"dyn_{args.mode}.json", args.out / f"{args.mode}.complete.json"]
    if args.mode == "open":
        outputs.append(args.out / "open_loop.npz")
    require_empty(outputs)
    states, actions, index, hashes = _load_target(args)
    probe = json.loads(args.probe.read_text())
    clips = probe["clips"]
    if len(clips) != 40:
        raise ValueError("P7 requires the original 40 motion clips")
    validation = [clips.index(name) for name in VALIDATION]
    ctrl, coverage = control_reference(index, states, actions, clips)
    require_target_coverage(coverage)
    ideal = Ideal.load(args.ideal)
    theta = {"ideal": ideal.theta(), "wm": np.load(args.theta, allow_pickle=False)}
    with np.load(args.configs, allow_pickle=False) as configs:
        real = np.flatnonzero(configs["split"] == "real")
        if len(real) != 1 or not np.all(index[:, 0] == real[0]):
            raise ValueError("P7 target data must use the configs' single real row")
        if args.include_truth:
            theta["truth"] = configs["theta"][int(real[0])]
    if any(
        value.shape != (DIM,) or not np.isfinite(value).all() or np.abs(value).max() > 1.000001
        for value in theta.values()
    ):
        raise ValueError("Every parameter vector must have 326 finite normalized values in [-1, 1]")
    names = group_names(args.rotation, include_truth=args.include_truth)
    body_index = json.loads(args.ideal.read_text())["scene_body_index"]
    runtime_hashes, runtime_files = runtime_input_manifest(args)
    result = {
        "mode": args.mode,
        "rotation": args.rotation,
        "groups": names,
        "timing": timing.to_dict(),
        "reference_stride": timing.control_stride,
        "reference_grid_dt": timing.control_dt,
        "simulation_substeps_per_control": timing.control_stride,
        "training_loss_stride_is_distinct": 1,
        "validation_target_coverage": coverage,
        "data_sha256": hashes,
        "theta_sha256": sha256(args.theta),
        "fit_provenance": _fit_provenance(args, hashes),
        "runtime_inputs_sha256": runtime_hashes,
        "runtime_input_files_sha256": runtime_files,
        "probe_sha256": sha256(args.probe),
        "ideal_sha256": sha256(args.ideal),
        "started_unix": time.time(),
        "open_selection_control_steps": args.score_control_steps,
        "open_selection_seconds": args.score_control_steps * timing.control_dt,
        "reference_source": "Original 500 Hz observations from 2 ms simulation, scored at actual 20 ms timestamps",
    }
    import torch  # noqa: PLC0415

    from .apply import apply_configs  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if args.mode == "open":
            window = args.window_control_steps
            windows = open_windows(ctrl, validation, window)
            count = len(windows)
            initial = np.stack([ctrl[clip][0][start] for clip, start in windows])
            recorded_actions = np.stack([ctrl[clip][1][start : start + window] for clip, start in windows])
            truth = np.stack([ctrl[clip][0][start + 1 : start + window + 1] for clip, start in windows])
            theta_env = np.concatenate([np.repeat(theta[name][None], count, 0) for name in names])
            with session(args, num_envs=len(theta_env)) as (env, native, _checkpoint, _cfg):
                require_motion_order(native, clips)
                result["actual_timing"] = simulator_timing_evidence(native, timing)
                apply_configs(native, ideal.physical(theta_env), body_index)
                env.reset()
                step_open_loop(native, torch.zeros(native.num_envs, 29, device=native.device))
                write_state(native, torch.as_tensor(np.tile(initial, (len(names), 1)), device=native.device))
                all_actions = torch.as_tensor(np.tile(recorded_actions, (len(names), 1, 1)), device=native.device)
                prediction = np.empty((len(theta_env), window, 71), dtype=np.float32)
                for step in range(window):
                    step_open_loop(native, all_actions[:, step])
                    prediction[:, step] = capture(native).cpu().numpy()
            horizons = sorted(
                {step for step in (1, 5, 10, 25, 50, 100, 150, 200, 256, args.score_control_steps) if step <= window}
            )
            result.update(
                windows=count,
                open_window_control_steps=window,
                open_window_seconds=window * timing.control_dt,
                horizons=horizons,
                windows_by_clip={clips[clip]: sum(one == clip for one, _start in windows) for clip in validation},
            )
            for i, name in enumerate(names):
                pred = prediction[i * count : (i + 1) * count]
                errors = squared_errors(pred, truth)
                result[name] = {
                    "all_steps": rmse(errors),
                    "last_step": rmse({key: value[:, -1] for key, value in errors.items()}),
                    "score_steps": rmse({key: value[:, : args.score_control_steps] for key, value in errors.items()}),
                    "at_step": {
                        key: [float(np.sqrt(value[:, step - 1].mean())) for step in horizons]
                        for key, value in errors.items()
                    },
                    "up_to_step": {
                        key: [float(np.sqrt(value[:, :step].mean())) for step in horizons]
                        for key, value in errors.items()
                    },
                    "fallen_at_end": float((pred[:, -1, 2] < 0.4).mean()),
                }
            np.savez(args.out / "open_loop.npz", pred=prediction, truth=truth, names=np.asarray(names))
        else:
            from .rollout import play  # noqa: PLC0415
            from .session import load_policy  # noqa: PLC0415

            theta_env = np.concatenate([np.repeat(theta[name][None], 40, 0) for name in names])
            with session(args, num_envs=len(theta_env)) as (env, native, checkpoint, cfg):
                require_motion_order(native, clips)
                result["actual_timing"] = simulator_timing_evidence(native, timing)
                apply_configs(native, ideal.physical(theta_env), body_index)
                record = play(env, native, load_policy(checkpoint, native, cfg), offset=0, log_every=args.log_every)
            for i, name in enumerate(names):
                result[name] = closed_group_metrics(record, ctrl, validation, clips, i)
    result["finished_unix"] = time.time()
    write_json(args.out / f"dyn_{args.mode}.json", result)
    write_json(
        args.out / f"{args.mode}.complete.json",
        {
            "kind": "g1_wm_dense500_physical_evaluation",
            "schema_version": 1,
            "status": "complete",
            "timing": timing.to_dict(),
            "data_sha256": hashes,
            "theta_sha256": result["theta_sha256"],
            "runtime_inputs_sha256": runtime_hashes,
            "fit_provenance": result["fit_provenance"],
            "result_sha256": sha256(args.out / f"dyn_{args.mode}.json"),
            "raw_npz_sha256": sha256(args.out / "open_loop.npz") if args.mode == "open" else None,
        },
    )
    print("EVAL_DONE", json.dumps({name: result[name] for name in names}), flush=True)


if __name__ == "__main__":
    main()
