# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""CPU-only P7 metrics for Go2 flat37 states.

Joint errors pool time and the twelve joints before taking a square root.
Root vector errors use the Euclidean norm.  Repetitions are pooled within one
robot/slot rotation; rotations, then robots, receive equal weight.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

STATE_DIM = 37
ACTION_DIM = 12
METRIC_UNITS = {
    "joint_pos_deg": "deg",
    "joint_vel": "rad/s",
    "root_pos_m": "m",
    "root_ori_deg": "deg",
    "root_lin_vel": "m/s",
    "root_ang_vel": "rad/s",
}


def squared_errors(prediction: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    """Return squared errors without silently discarding any nonfinite samples."""
    pred, truth = np.asarray(prediction, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if pred.shape != truth.shape or pred.ndim < 2 or pred.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected matching (..., time, {STATE_DIM}) states, got {pred.shape}, {truth.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Metric input contains nonfinite state values")
    qp, qr = pred[..., 3:7], truth[..., 3:7]
    np_, nr = np.linalg.norm(qp, axis=-1), np.linalg.norm(qr, axis=-1)
    if np.any(np_ < 1e-12) or np.any(nr < 1e-12):
        raise ValueError("Metric input contains a zero quaternion")
    # q and -q represent the same orientation. Quaternion chord lengths avoid
    # arccos cancellation, and give exactly zero for identical orientations.
    qp, qr = qp / np_[..., None], qr / nr[..., None]
    qr = qr * np.where(np.sum(qp * qr, axis=-1, keepdims=True) < 0, -1.0, 1.0)
    angle = 4 * np.arctan2(np.linalg.norm(qp - qr, axis=-1), np.linalg.norm(qp + qr, axis=-1))
    return {
        "joint_pos_deg": np.rad2deg(pred[..., 13:25] - truth[..., 13:25]) ** 2,
        "joint_vel": (pred[..., 25:37] - truth[..., 25:37]) ** 2,
        "root_pos_m": np.sum((pred[..., :3] - truth[..., :3]) ** 2, axis=-1),
        "root_ori_deg": np.rad2deg(angle) ** 2,
        "root_lin_vel": np.sum((pred[..., 7:10] - truth[..., 7:10]) ** 2, axis=-1),
        "root_ang_vel": np.sum((pred[..., 10:13] - truth[..., 10:13]) ** 2, axis=-1),
    }


def statistics(errors: Mapping[str, np.ndarray]) -> dict:
    """Sufficient statistics make pooling and independent verification explicit."""
    out = {}
    for name in METRIC_UNITS:
        value = np.asarray(errors[name], dtype=np.float64)
        if not value.size or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError(f"Empty or invalid squared errors for {name}")
        out[name] = {"sum_squared_error": float(value.sum()), "count": int(value.size)}
    return out


def pool_statistics(rows: Iterable[Mapping]) -> dict | None:
    rows = list(rows)
    if not rows:
        return None
    return {
        name: {
            "sum_squared_error": float(sum(row[name]["sum_squared_error"] for row in rows)),
            "count": int(sum(row[name]["count"] for row in rows)),
        }
        for name in METRIC_UNITS
    }


def rmse(stats: Mapping | None) -> dict | None:
    if stats is None or any(stats[name]["count"] <= 0 for name in METRIC_UNITS):
        return None
    return {name: float(np.sqrt(stats[name]["sum_squared_error"] / stats[name]["count"])) for name in METRIC_UNITS}


def balanced_aggregate(rows: list[dict], robot_ids: list[str], rotations: list[str], key: str) -> dict:
    """Pool squared errors within each rotation, then mean rotations and robots.

    A failed or short expected record makes the corresponding cell and the
    overall primary mean null.  Observed prefixes remain explicitly diagnostic.
    """
    per_robot, all_complete = {}, True
    for robot in robot_ids:
        cells = {}
        for rotation in rotations:
            selected = [r for r in rows if str(r["robot_id"]) == str(robot) and str(r["rotation_id"]) == str(rotation)]
            entries = [r["summaries"][key] for r in selected]
            complete = bool(entries) and all(e["complete"] for e in entries)
            pooled = pool_statistics(e["statistics"] for e in entries if e["statistics"] is not None)
            observed = rmse(pooled)
            cells[str(rotation)] = {
                "complete": complete,
                "records": len(entries),
                "expected_control_steps": sum(e["expected_control_steps"] for e in entries),
                "compared_control_steps": sum(e["compared_control_steps"] for e in entries),
                "mean": observed if complete else None,
                "diagnostic_observed_prefix_rmse": observed,
                "statistics": pooled,
            }
            all_complete &= complete
        robot_complete = all(c["complete"] for c in cells.values())
        mean = (
            {m: float(np.mean([c["mean"][m] for c in cells.values()])) for m in METRIC_UNITS}
            if robot_complete
            else None
        )
        per_robot[str(robot)] = {"complete": robot_complete, "mean": mean, "rotations": cells}
    overall = (
        {m: float(np.mean([r["mean"][m] for r in per_robot.values()])) for m in METRIC_UNITS} if all_complete else None
    )
    return {
        "complete": bool(all_complete),
        "mean": overall,
        "per_robot": per_robot,
        "aggregation": "sqrt(pooled time/joint squared errors) per robot/rotation; arithmetic mean of rotations, then equal mean of robots",
    }


def physical_validity(physical: Mapping[str, np.ndarray], *, inertia_margin=1e-9) -> dict:
    """Report physical feasibility separately from recovery accuracy."""
    result = {"all_finite": bool(all(np.isfinite(np.asarray(v)).all() for v in physical.values()))}
    if "mass" in physical:
        result["positive_mass"] = bool(np.all(np.asarray(physical["mass"]) > 0))
        result["minimum_mass_kg"] = float(np.min(physical["mass"]))
    diag = physical.get("diag")
    if "inertia" in physical:
        inertia = np.asarray(physical["inertia"], dtype=np.float64)
        result["symmetric_inertia"] = bool(np.allclose(inertia, np.swapaxes(inertia, -1, -2), rtol=1e-9, atol=1e-12))
        if np.isfinite(inertia).all():
            diag = np.linalg.eigvalsh((inertia + np.swapaxes(inertia, -1, -2)) / 2)
    if diag is not None:
        diag = np.asarray(diag, dtype=np.float64)
        result["positive_principal_inertia"] = bool(np.all(diag > 0))
        result["inertia_triangle_margin_kg_m2"] = float(inertia_margin)
        result["inertia_triangle_inequality"] = bool(
            np.all(2 * np.max(diag, axis=-1) + inertia_margin <= np.sum(diag, axis=-1))
        )
        result["minimum_principal_inertia_kg_m2"] = float(np.min(diag))
    for name in ("armature", "friction", "damping"):
        if name in physical:
            result[f"nonnegative_{name}"] = bool(np.all(np.asarray(physical[name]) >= 0))
    result["valid"] = all(v for k, v in result.items() if isinstance(v, bool))
    return result


def plant_parameter_status(ideal, theta) -> dict:
    """The exact preflight used by Go2Sim.set_theta, including float32 input."""
    from .params import triangle_ok

    physical = ideal.physical(np.asarray(theta, dtype=np.float32))
    valid = bool(triangle_ok(physical["diag"], margin=1e-9).all())
    return {
        "valid": valid,
        "status": "valid" if valid else "invalid_inertia",
        "guard": "theta cast to float32; Ideal.physical; params.triangle_ok(margin=1e-9 kg*m^2)",
        "physical_validity": physical_validity(physical),
    }


def parameter_recovery(
    estimates: Mapping[str, np.ndarray], truth: Mapping[str, np.ndarray], ideal, blocks: Mapping[str, tuple[int, int]]
) -> dict:
    """Final-only comparison; this function is never used by fitting/selection."""
    per_robot = {}
    for robot in truth:
        estimate, target = np.asarray(estimates[robot], dtype=float), np.asarray(truth[robot], dtype=float)
        if estimate.shape != target.shape or estimate.ndim != 1:
            raise ValueError(f"Parameter shape mismatch for {robot}")
        normalized = {}
        for name, (start, size) in blocks.items():
            error = estimate[start : start + size] - target[start : start + size]
            normalized[name] = {
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.mean(np.abs(error))),
                "max_abs": float(np.max(np.abs(error))),
            }
        ep, tp = ideal.physical(estimate), ideal.physical(target)
        physical = {
            name: {
                "rmse": float(np.sqrt(np.mean((np.asarray(ep[name]) - np.asarray(tp[name])) ** 2))),
                "mae": float(np.mean(np.abs(np.asarray(ep[name]) - np.asarray(tp[name])))),
            }
            for name in ep
            if name in tp
        }
        per_robot[str(robot)] = {
            "normalized_blocks": normalized,
            "physical_blocks": physical,
            "normalized_within_bounds": bool(np.isfinite(estimate).all() and np.all(np.abs(estimate) <= 1 + 1e-7)),
            "estimated_physical_validity": physical_validity(ep),
            "truth_physical_validity": physical_validity(tp),
            "estimated_plant_float32_admissibility": plant_parameter_status(ideal, estimate),
            "truth_plant_float32_admissibility": plant_parameter_status(ideal, target),
        }
    return {
        "role": "final evaluation only; excluded from optimization and model selection",
        "per_robot": per_robot,
        "normalized_blocks_equal_robot_mean": {
            name: {
                metric: float(np.mean([r["normalized_blocks"][name][metric] for r in per_robot.values()]))
                for metric in ("rmse", "mae", "max_abs")
            }
            for name in blocks
        },
        "physical_blocks_equal_robot_mean": {
            name: {
                metric: float(np.mean([r["physical_blocks"][name][metric] for r in per_robot.values()]))
                for metric in ("rmse", "mae")
            }
            for name in next(iter(per_robot.values()))["physical_blocks"]
        },
        "physical_units": {
            "mass": "kg",
            "com": "m",
            "diag": "kg*m^2",
            "inertia": "kg*m^2",
            "offset": "rad",
            "armature": "kg*m^2",
            "friction": "N*m",
            "damping": "N*m*s/rad",
        },
    }
