# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Train a Go2 ParallelNeRD baseline/continuation on immutable fine-step data.

Global B2048/W32; baseline Adam2e-4, 27000 updates, eval1000.
Continuation restores all buffers/weights and starts fresh Adam3e-5 with
100-update linear warmup and cosine through update3000, eval400. Fixed-step
training fails on nonfinite updates and does not stop for patience. Selection
uses normal fixed WM-development loss. Training runs on the selected device; data and profiles bind the checkpoint.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from newton_calibration.world_model import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)

from .data import Trajectories, atomic_json, runtime_signature, sha256_file, source_identity
from .state import state_difference, unflatten_state
from .wm import ParamWorldModel, assert_model_timing, load_world_model, rmse_parts


def lr_multiplier(update, *, schedule, warmup_updates, max_updates, min_lr_ratio=0.1):
    return world_model_learning_rate(
        update,
        {
            "lr_schedule": schedule,
            "warmup_updates": warmup_updates,
            "max_updates": max_updates,
            "min_lr_ratio": min_lr_ratio,
        },
    )


def fit_norms(model, data, device, *, samples=4_000_000, chunk=100_000, seed=1):
    assert_model_timing(model, data)
    fit_world_model_normalizers(
        model,
        data,
        theta_for_configs=lambda configs: data.theta.to(device)[
            torch.from_numpy(data.theta_indices(configs)).to(device)
        ],
        unflatten_state=unflatten_state,
        state_difference=state_difference,
        device=device,
        samples=samples,
        chunk=chunk,
        seed=seed,
    )


def evaluation_sets(data, W, *, seed=12345, smoke=False):
    selected = world_model_evaluation_sets(data, W, seed=seed, smoke=smoke)
    return {
        str(horizon): {"window": horizon, "windows": np.column_stack((trajectories, starts)).tolist()}
        for trajectories, starts, horizon in selected.values()
    }


def evaluate(model, data, sets, device, *, batch=4096, loss_window=32):
    assert_model_timing(model, data)
    selected = {}
    for specification in sets.values():
        horizon = specification["window"]
        windows = np.asarray(specification["windows"], dtype=np.int64)
        selected[horizon] = (windows[:, 0], windows[:, 1], horizon)
    theta_all = data.theta.to(device)
    return evaluate_world_model(
        model,
        data,
        selected,
        theta_for_configs=lambda configs: theta_all[torch.from_numpy(data.theta_indices(configs)).to(device)],
        rmse_parts=rmse_parts,
        device=device,
        window=loss_window,
        batch=batch,
    )


def train(*, data, out, profile, device="cpu", seed=0, init_checkpoint=None, smoke=False, overrides=None):
    """Train the baseline or continuation using the selected robot profile."""
    from .params import DIM

    continued = init_checkpoint is not None
    phase = "continuation" if continued else "baseline"
    settings = dict(profile["world_model"][phase])
    common = profile["world_model"]
    defaults = {
        "batch": common.get("batch", common.get("global_batch", 2048)),
        "window": common.get("window", 32),
        "norm_samples": 4_000_000,
        "fixed_steps": common.get("fixed_steps", True),
        "eval_batch": 4096,
        "norm_seed": 1,
        "eval_seed": 12345,
        "min_improvement": 0.01,
        "min_lr_ratio": 0.1,
        "prefetch_workers": 1 if continued else 4,
        "seed": 0,
    }
    settings = {**defaults, **settings}
    if overrides:
        if not smoke:
            raise ValueError("Training overrides require --smoke")
        settings.update({key: value for key, value in overrides.items() if value is not None})
    seed = int(settings.get("seed", seed))
    cap = int(settings.get("max_updates", settings.get("updates", 3000 if continued else 27000)))
    batch, window = int(settings["batch"]), int(settings["window"])
    every, patience = int(settings["eval_every"]), int(settings["patience"])
    lr = float(settings.get("lr", settings.get("learning_rate", 3e-5 if continued else 2e-4)))
    schedule = settings.get("lr_schedule", settings.get("schedule", "cosine" if continued else "constant"))
    warmup = int(settings.get("warmup_updates", 100 if continued else 0))
    if (
        min(
            cap,
            batch,
            window,
            every,
            patience,
            int(settings["norm_samples"]),
            int(settings["prefetch_workers"]),
            int(settings["eval_batch"]),
        )
        < 1
        or not 0 <= warmup < cap
    ):
        raise ValueError("Invalid WM training budget")
    if lr <= 0 or not math.isfinite(lr):
        raise ValueError("Invalid WM learning rate")
    if not isinstance(settings["fixed_steps"], bool):
        raise ValueError("fixed_steps must be a boolean")
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "run.json", "log.json", "complete.json", ".training.lock"):
        if (destination / name).exists():
            raise FileExistsError(destination / name)
    lock = destination / ".training.lock"
    lock.open("x").close()
    started = time.perf_counter()
    torch.manual_seed(seed)
    training = Trajectories(data, ("train",), load_theta=True, verify_files=True)
    development = Trajectories(data, ("wm_dev", "dev"), load_theta=True, verify_files=True)
    if training.timing != development.timing:
        raise ValueError("WM train/development sampling differs")
    expected = profile["timing"]
    if (training.physics_dt, training.control_dt) != (expected["physics_dt"], expected["control_dt"]):
        raise ValueError("WM corpus timing differs from selected robot profile")
    train_ids, dev_ids = set(training.table[:, 1]), set(development.table[:, 1])
    if not train_ids or not dev_ids or train_ids & dev_ids:
        raise ValueError("WM train/development configs must be nonempty and disjoint")
    if not smoke and (len(train_ids), len(dev_ids)) != (1024, 64):
        raise ValueError("Go2 WM requires 1024 train and 64 development configs")
    source = None
    if continued:
        source_path = Path(init_checkpoint)
        parent_path = source_path.parent / "complete.json"
        parent = json.loads(parent_path.read_text())
        if parent.get("status") != "complete" or parent.get("phase") != "baseline":
            raise ValueError("Continuation requires a completed baseline")
        if (
            parent.get("best_sha256") != sha256_file(source_path)
            or parent.get("data_corpus_sha256") != training.corpus_sha256
        ):
            raise ValueError("Baseline checkpoint/corpus binding mismatch")
        model = load_world_model(source_path, device, **profile["timing"])
        source = {"sha256": sha256_file(source_path), "receipt_sha256": sha256_file(parent_path)}
    else:
        model = ParamWorldModel(
            theta_dim=DIM,
            floor_scale=float(common.get("floor_scale", 0.1)),
            physics_dt=training.physics_dt,
            control_dt=training.control_dt,
        ).to(device)
        fit_norms(model, training, device, samples=int(settings["norm_samples"]), seed=int(settings["norm_seed"]))
    assert_model_timing(model, training)
    if model.floor_scale != float(common["floor_scale"]):
        raise ValueError("WM checkpoint output floor differs from selected robot profile")
    settings.update(
        max_updates=cap,
        batch=batch,
        window=window,
        eval_every=every,
        patience=patience,
        lr=lr,
        lr_schedule=schedule,
        warmup_updates=warmup,
        seed=seed,
    )
    sets = evaluation_sets(development, window, seed=int(settings["eval_seed"]), smoke=smoke)
    metadata = {
        "morphology": "go2",
        "phase": phase,
        "formal": not smoke,
        "settings": settings,
        "requested_updates": cap,
        "fixed_steps": settings["fixed_steps"],
        "early_stopping": not settings["fixed_steps"],
        "model_config": model.model_config(),
        **training.timing,
        "global_batch": batch,
        "world_size": 1,
        "seed": seed,
        "data_corpus_sha256": training.corpus_sha256,
        "data_protocol_sha256": training.protocol_sha256,
        "source_identity": source_identity(),
        "runtime": runtime_signature(),
        "initial_checkpoint": source,
        "optimizer": {
            "name": "Adam",
            "fresh": True,
            "lr": lr,
            "schedule": schedule,
            "warmup_updates": warmup,
            "min_lr_ratio": settings["min_lr_ratio"],
        },
        "selection_criterion": "wm_development_normalized_full36_window_sum",
        "evaluation_sets": sets,
    }
    from examples.wm_calibration.config import profile_identity

    metadata["robot_profile"] = profile_identity(profile)
    atomic_json(destination / "run.json", metadata)
    theta_all = training.theta.to(device)

    def save_best(metrics, at_update, skipped):
        temporary = destination / "best.pt.tmp"
        torch.save(
            {
                "version": 1,
                "morphology": "go2",
                "model": model.state_dict(),
                "model_config": model.model_config(),
                "update": at_update,
                "metrics": metrics,
                **training.timing,
                "data_corpus_sha256": training.corpus_sha256,
                "source_identity": metadata["source_identity"],
                "robot_profile": metadata["robot_profile"],
            },
            temporary,
        )
        temporary.replace(destination / "best.pt")

    # Device lookup keeps configuration translation outside the numerical loss.
    theta_indices = torch.full((len(training.config_keys),), -1, dtype=torch.long, device=device)
    for config_id, theta_index in training.theta_by_config.items():
        theta_indices[config_id] = theta_index

    def initial_metrics(metrics):
        metadata["initial_metrics"] = metrics
        atomic_json(destination / "run.json", metadata)

    def record_history(log, entry):
        atomic_json(destination / "log.json", log)
        print(json.dumps(entry), flush=True)

    result = run_world_model_training(
        model,
        training,
        theta_for_configs=lambda config_ids: theta_all[theta_indices[config_ids]],
        evaluate=lambda: evaluate(
            model,
            development,
            sets,
            device,
            batch=int(settings["eval_batch"]),
            loss_window=window,
        ),
        save_checkpoint=save_best,
        record_history=record_history,
        settings=settings,
        device=device,
        initial_evaluation=continued,
        on_initial=initial_metrics,
        sample_lock=True,
        progress=lambda update, skipped: print(
            json.dumps({"event": "progress", "update": update, "skipped_total": skipped}),
            flush=True,
        ),
    )
    attempt, completed = result["attempted_updates"], result["completed_updates"]
    skipped, best = result["skipped_total"], result["best_development_loss"]
    stop_reason = result["stop_reason"]
    training.verify_unchanged()
    development.verify_unchanged()
    if completed == 0:
        raise RuntimeError("Every attempted WM update was skipped")
    receipt = {
        "status": "complete",
        "morphology": "go2",
        "phase": phase,
        "formal": not smoke,
        **training.timing,
        "settings": settings,
        "attempted_updates": attempt,
        "completed_updates": completed,
        "optimizer_updates": result["optimizer_updates"],
        "requested_updates": result["requested_updates"],
        "fixed_steps": result["fixed_steps"],
        "early_stopping": result["early_stopping"],
        "skipped_total": skipped,
        "stop_reason": stop_reason,
        "best_development_loss": best,
        "best_sha256": sha256_file(destination / "best.pt"),
        "data_corpus_sha256": training.corpus_sha256,
        "source_identity": metadata["source_identity"],
        "robot_profile": metadata["robot_profile"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata.update(receipt)
    atomic_json(destination / "run.json", metadata)
    receipt.update(run_sha256=sha256_file(destination / "run.json"), log_sha256=sha256_file(destination / "log.json"))
    atomic_json(destination / "complete.json", receipt)
    lock.unlink()
    return receipt
