# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Aggregate complete held-out physical evaluations and measured fit times."""

from pathlib import Path

import numpy as np

from .artifacts import read_json, sha256_file, write_json
from .simulation.evaluate import VALIDATION, require_target_coverage


def _evaluation(
    directory: Path,
    mode: str,
    theta_sha256: str,
    *,
    rotation: int,
    fit: dict,
    probe_sha256: str,
    score_control_steps: int,
    window_control_steps: int,
) -> dict | None:
    marker = directory / f"{mode}.complete.json"
    if not marker.exists():
        return None
    receipt = read_json(marker)
    path = directory / f"dyn_{mode}.json"
    if receipt["status"] != "complete" or sha256_file(path) != receipt["result_sha256"]:
        raise ValueError(f"Invalid completed evaluation: {directory}/{mode}")
    if receipt["theta_sha256"] != theta_sha256:
        raise ValueError("Evaluation used a different fitted parameter vector")
    value = read_json(path)
    if value["theta_sha256"] != theta_sha256 or set(value["groups"]) != {"ideal", "wm", "truth"}:
        raise ValueError("A three-group evaluation of the current fitted candidate is required")
    names = ["ideal", "wm", "truth"]
    if (
        value.get("mode") != mode
        or value.get("rotation") != rotation
        or value["groups"] != names[rotation:] + names[:rotation]
    ):
        raise ValueError("Evaluation mode, rotation, or environment-group order differs from its requested replay")
    if (
        value.get("data_sha256") != fit["data_sha256"]
        or receipt.get("data_sha256") != fit["data_sha256"]
        or value.get("ideal_sha256") != fit["input_sha256"]["ideal"]
        or value.get("probe_sha256") != probe_sha256
    ):
        raise ValueError("Evaluation data, Ideal, or motion probe differs from the fitted case")
    if value.get("reference_grid_dt") != 0.02 or value.get("reference_stride") != 10:
        raise ValueError("Evaluation must score the original 50 Hz reference grid")
    actual_timing = value.get("actual_timing", {})
    for key, expected in (("physics_dt", 0.002), ("control_dt", 0.02), ("control_stride", 10), ("solver_substeps", 1)):
        if actual_timing.get(key) != expected:
            raise ValueError("Evaluation timing differs from the instantiated 2 ms simulator")
    if value.get("open_selection_control_steps") != score_control_steps:
        raise ValueError("Evaluation score horizon differs from the requested report")
    inputs = value.get("runtime_inputs_sha256", {})
    if not all(
        isinstance(inputs.get(name), str) and len(inputs[name]) == 64
        for name in ("controller", "usd", "mjcf", "motions")
    ):
        raise ValueError("Evaluation must identify its controller, robot assets, and motions")
    require_target_coverage(value["validation_target_coverage"])
    if mode == "closed":
        for name in names:
            group = value[name]
            rows = group["validation_clip_steps"]
            if set(rows) != set(VALIDATION):
                raise ValueError("Closed-loop evaluation must cover all four held-out clips")
            if any(
                row["reference_control_steps"] != value["validation_target_coverage"][clip]["reference_control_steps"]
                for clip, row in rows.items()
            ):
                raise ValueError("Closed-loop clip lengths differ from the complete target references")
            for key in ("reference_control_steps", "compared_control_steps"):
                if group[key] != sum(row[key] for row in rows.values()):
                    raise ValueError("Closed-loop totals differ from the per-clip coverage")
            if group["failed_validation_clips"] != sum(bool(row["failed"]) for row in rows.values()):
                raise ValueError("Closed-loop failure count differs from the per-clip outcomes")
            eligible = all(
                row["reference_control_steps"] > 0
                and row["predicted_control_steps"] == row["reference_control_steps"] == row["compared_control_steps"]
                and not row["failed"]
                for row in rows.values()
            )
            if group["full_coverage_eligible"] != eligible:
                raise ValueError("Closed-loop eligibility differs from its actual per-clip coverage")
    if mode == "open":
        if value.get("open_window_control_steps") != window_control_steps:
            raise ValueError("Open-loop replay window differs from the requested report")
        if sha256_file(directory / "open_loop.npz") != receipt["raw_npz_sha256"]:
            raise ValueError("Open-loop prediction bytes changed after evaluation")
        with np.load(directory / "open_loop.npz", allow_pickle=False) as arrays:
            truth, prediction = arrays["truth"], arrays["pred"]
            names = arrays["names"].tolist()
            count, horizon = len(truth), int(value["open_selection_control_steps"])
            expected_windows = sum(
                row["reference_control_steps"] // window_control_steps
                for row in value["validation_target_coverage"].values()
            )
            if (
                names != value["groups"]
                or count != expected_windows
                or value.get("windows") != count
                or truth.shape != (count, window_control_steps, 71)
                or prediction.shape != (3 * count, window_control_steps, 71)
            ):
                raise ValueError("Open-loop arrays differ from the complete held-out window/group layout")
            for index, name in enumerate(names):
                error = np.degrees(
                    prediction[index * count : (index + 1) * count, :horizon, 13:42].astype(np.float64)
                    - truth[:, :horizon, 13:42].astype(np.float64)
                )
                independently_scored = float(np.sqrt(np.mean(error**2)))
                reported = value[name]["score_steps"]["joint_pos_deg"]
                if not np.isclose(independently_scored, reported, rtol=2e-6, atol=1e-7):
                    raise ValueError("Open-loop reported RMSE differs from raw predictions")
    return value


def summarize(
    workspace: str | Path,
    robots,
    *,
    rotations: int = 3,
    score_control_steps: int = 100,
    window_control_steps: int = 256,
) -> dict:
    """Publish per-robot results; report a five-robot mean only with full coverage."""
    workspace = Path(workspace).resolve()
    rows, missing = {}, []
    runtime_inputs = None
    probe_sha256 = sha256_file(workspace / "inputs/probe.json")
    for robot in robots:
        fit = workspace / f"fits/r{robot}"
        if not (fit / "complete.json").exists():
            missing.append(f"r{robot}/fit")
            continue
        receipt = read_json(fit / "complete.json")
        theta_sha = sha256_file(fit / "theta_last.npy")
        if receipt["artifact_sha256"]["theta_last.npy"] != theta_sha:
            raise ValueError("The last-update fitted parameters changed after training")
        options = {
            "fit": receipt,
            "probe_sha256": probe_sha256,
            "score_control_steps": score_control_steps,
            "window_control_steps": window_control_steps,
        }
        opened = _evaluation(workspace / f"evaluations/r{robot}/rotation0", "open", theta_sha, rotation=0, **options)
        closed = [
            _evaluation(
                workspace / f"evaluations/r{robot}/rotation{rotation}",
                "closed",
                theta_sha,
                rotation=rotation,
                **options,
            )
            for rotation in range(rotations)
        ]
        for replay in [opened, *closed]:
            if replay is not None:
                identity = replay["runtime_inputs_sha256"]
                if runtime_inputs is not None and identity != runtime_inputs:
                    raise ValueError("Evaluation controller, assets, or motions changed between replays")
                runtime_inputs = identity
        if opened is None:
            missing.append(f"r{robot}/open")
        missing.extend(f"r{robot}/closed/{rotation}" for rotation, result in enumerate(closed) if result is None)
        groups = {}
        for name in ("ideal", "wm", "truth"):
            eligible = all(result is not None and result[name]["full_coverage_eligible"] for result in closed)
            groups[name] = {
                "open_joint_pos_deg": opened[name]["score_steps"]["joint_pos_deg"] if opened is not None else None,
                "open2s_joint_pos_deg": opened[name]["score_steps"]["joint_pos_deg"]
                if opened is not None and score_control_steps == 100
                else None,
                "closed_joint_pos_deg": float(
                    np.mean([result[name]["all_steps"]["joint_pos_deg"] for result in closed])
                )
                if eligible
                else None,
                "closed_full_coverage_eligible": eligible,
            }
        rows[str(robot)] = {
            "groups": groups,
            "optimizer_updates": receipt["optimizer_updates"],
            "timers": {
                "training_seconds": receipt["training_seconds"],
                "total_training_loop_seconds": receipt["total_training_loop_seconds"],
            },
            "model_sha256": receipt["model_sha256"],
        }
    complete = not missing and set(rows) == {str(robot) for robot in range(5)}
    models = {row["model_sha256"] for row in rows.values()}
    if len(models) > 1:
        raise ValueError("Do not aggregate fits made with different world models")
    aggregate = {}
    if complete:
        for name in ("ideal", "wm", "truth"):
            eligible = all(row["groups"][name]["closed_full_coverage_eligible"] for row in rows.values())
            aggregate[name] = {
                "open_joint_pos_deg": float(
                    np.mean([row["groups"][name]["open_joint_pos_deg"] for row in rows.values()])
                ),
                "open2s_joint_pos_deg": float(
                    np.mean([row["groups"][name]["open2s_joint_pos_deg"] for row in rows.values()])
                )
                if score_control_steps == 100
                else None,
                "closed_joint_pos_deg": float(
                    np.mean([row["groups"][name]["closed_joint_pos_deg"] for row in rows.values()])
                )
                if eligible
                else None,
                "closed_full_coverage_eligible": eligible,
            }
    result = {
        "status": "complete" if complete else "partial",
        "robots": rows,
        "missing": missing,
        "aggregate": aggregate,
        "aggregation": "mean rotation RMSE within robot, then equal mean over five robots",
        "rotations": rotations,
        "reference_grid_dt": 0.02,
        "model_sha256": next(iter(models), None),
        "open_score_seconds": score_control_steps * 0.02,
        "runtime_inputs_sha256": runtime_inputs,
        "framework_accepted_asset": False,
    }
    write_json(workspace / "report.json", result)
    return result
