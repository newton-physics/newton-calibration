# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional workflow imports at execution boundaries.

"""Train a Franka ParallelNeRD with one Adam state and a fixed update budget.

Formal training uses B2048/W32, a constant learning rate of 2e-4 and exactly
30000 optimizer updates. Development data select the saved checkpoint.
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
)

from .data import Trajectories, atomic_json, runtime_signature, sha256_file, source_identity
from .params import DIM
from .state import state_difference, unflatten_state
from .wm import ParamWorldModel, assert_model_timing, rmse_parts


def fit_norms(model, data, device, *, samples=4_000_000, chunk=100_000, seed=1):
    """Fit normalization solely from selected WM training configurations."""
    assert_model_timing(model, data)
    theta = torch.as_tensor(data.theta, dtype=torch.float32, device=device)
    fit_world_model_normalizers(
        model,
        data,
        theta_for_configs=lambda configs: theta[torch.as_tensor(data.theta_indices(configs), device=device)],
        unflatten_state=unflatten_state,
        # The shared helper supplies (initial, next); this state algebra uses target minus prediction.
        state_difference=lambda initial, following: state_difference(following, initial),
        device=device,
        samples=samples,
        chunk=chunk,
        seed=seed,
    )


def evaluation_sets(data, window, *, seed=12345, smoke=False):
    selected = world_model_evaluation_sets(data, window, seed=seed, smoke=smoke)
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
    theta = torch.as_tensor(data.theta, dtype=torch.float32, device=device)
    return evaluate_world_model(
        model,
        data,
        selected,
        theta_for_configs=lambda configs: theta[torch.as_tensor(data.theta_indices(configs), device=device)],
        rmse_parts=rmse_parts,
        device=device,
        window=loss_window,
        batch=batch,
    )


def _settings(profile, *, smoke, overrides, seed):
    settings = {
        "norm_samples": 4_000_000,
        "eval_batch": 4096,
        "norm_seed": 1,
        "eval_seed": 12345,
        "patience": 5,
        "min_improvement": 0.01,
        "min_lr_ratio": 0.1,
        "prefetch_workers": 4,
        "seed": seed,
        **profile["world_model"]["training"],
    }
    if overrides:
        if not smoke:
            raise ValueError("Training overrides require smoke validation mode")
        unknown = overrides.keys() - settings.keys()
        if unknown:
            raise ValueError(f"Unknown WM training overrides: {sorted(unknown)}")
        settings.update({key: value for key, value in overrides.items() if value is not None})
    for key in (
        "max_updates",
        "batch",
        "window",
        "eval_every",
        "patience",
        "norm_samples",
        "prefetch_workers",
        "eval_batch",
    ):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"WM {key} must be a positive integer")
    if not isinstance(settings.get("fixed_steps"), bool) or not settings["fixed_steps"]:
        raise ValueError("Franka WM requires fixed_steps=True")
    if not isinstance(settings["lr"], (int, float)) or not math.isfinite(settings["lr"]) or settings["lr"] <= 0:
        raise ValueError("WM learning rate must be finite and positive")
    formal = {"max_updates": 30000, "batch": 2048, "window": 32, "lr": 2e-4, "eval_every": 1000}
    if not smoke and any(settings[key] != value for key, value in formal.items()):
        raise ValueError("Formal Franka WM training requires 30000 updates, B2048/W32, Adam 2e-4 and eval1000")
    settings.update(lr_schedule="constant", warmup_updates=0)
    return settings


def train(*, data, out, profile, device="cpu", seed=0, smoke=False, overrides=None):
    """Train, select and record a fresh fixed-budget Franka world model."""
    from examples.wm_calibration.config import profile_identity

    settings = _settings(profile, smoke=smoke, overrides=overrides, seed=seed)
    training = Trajectories(data, ("train",), load_theta=True, verify_files=True)
    development = Trajectories(data, ("wm_dev", "dev"), load_theta=True, verify_files=True)
    if training.timing != development.timing or training.corpus_sha256 != development.corpus_sha256:
        raise ValueError("WM train/development must use one immutable corpus and sampling rate")
    if not smoke and training.manifest.get("formal") is not True:
        raise ValueError("Formal Franka WM training requires a complete formal corpus")
    expected = profile["timing"]
    if (training.physics_dt, training.control_dt) != (expected["physics_dt"], expected["control_dt"]):
        raise ValueError("WM corpus timing differs from the selected robot profile")
    train_ids, dev_ids = set(training.config_ids), set(development.config_ids)
    if not train_ids or not dev_ids or train_ids & dev_ids:
        raise ValueError("WM train/development configurations must be nonempty and disjoint")
    if not smoke and (len(train_ids), len(dev_ids)) != (1024, 64):
        raise ValueError("Formal Franka WM requires 1024 training and 64 development configurations")
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "run.json", "log.json", "complete.json", ".training.lock"):
        if (destination / name).exists():
            raise FileExistsError(destination / name)
    lock = destination / ".training.lock"
    lock.open("x").close()
    started = time.perf_counter()
    try:
        torch.manual_seed(settings["seed"])
        model = ParamWorldModel(
            theta_dim=DIM,
            floor_scale=float(profile["world_model"]["floor_scale"]),
            physics_dt=training.physics_dt,
            control_dt=training.control_dt,
        ).to(device)
        fit_norms(model, training, device, samples=settings["norm_samples"], seed=settings["norm_seed"])
        sets = evaluation_sets(development, settings["window"], seed=settings["eval_seed"], smoke=smoke)
        metadata = {
            "version": 1,
            "morphology": "franka",
            "phase": "training",
            "formal": not smoke,
            "settings": settings,
            "requested_updates": settings["max_updates"],
            "fixed_steps": True,
            "early_stopping": False,
            "model_config": model.model_config(),
            **training.timing,
            "global_batch": settings["batch"],
            "world_size": 1,
            "seed": settings["seed"],
            "data_corpus_sha256": training.corpus_sha256,
            "data_sha256": training.data_sha256,
            "source_identity": source_identity(),
            "runtime": runtime_signature(),
            "robot_profile": profile_identity(profile),
            "initial_checkpoint": None,
            "optimizer": {
                "name": "Adam",
                "fresh": True,
                "lr": settings["lr"],
                "schedule": "constant",
                "warmup_updates": 0,
            },
            "selection_criterion": "wm_development_normalized_full14_window_sum",
            "evaluation_sets": sets,
        }
        atomic_json(destination / "run.json", metadata)
        theta = torch.as_tensor(training.theta, dtype=torch.float32, device=device)
        config_keys = np.asarray(sorted(train_ids), dtype=np.int64)
        keys = torch.as_tensor(config_keys, device=device)
        rows = torch.as_tensor(training.theta_indices(config_keys), device=device)

        def save_best(metrics, at_update, skipped):
            temporary = destination / "best.pt.tmp"
            torch.save(
                {
                    "version": 1,
                    "morphology": "franka",
                    "model": model.state_dict(),
                    "model_config": model.model_config(),
                    "update": at_update,
                    "metrics": metrics,
                    **training.timing,
                    "data_corpus_sha256": training.corpus_sha256,
                    "data_sha256": training.data_sha256,
                    "source_identity": metadata["source_identity"],
                    "robot_profile": metadata["robot_profile"],
                },
                temporary,
            )
            temporary.replace(destination / "best.pt")

        def record_history(log, entry):
            atomic_json(destination / "log.json", log)
            print(json.dumps(entry), flush=True)

        result = run_world_model_training(
            model,
            training,
            theta_for_configs=lambda config_ids: theta[rows[torch.searchsorted(keys, config_ids)]],
            evaluate=lambda: evaluate(
                model,
                development,
                sets,
                device,
                batch=settings["eval_batch"],
                loss_window=settings["window"],
            ),
            save_checkpoint=save_best,
            record_history=record_history,
            settings=settings,
            device=device,
            sample_lock=True,
            progress=lambda update, skipped: print(
                json.dumps({"event": "progress", "update": update, "skipped_total": skipped}), flush=True
            ),
        )
        training.verify_unchanged()
        development.verify_unchanged()
        if result["completed_updates"] != settings["max_updates"] or result["skipped_total"]:
            raise RuntimeError("Franka WM did not complete every requested optimizer update")
        receipt = {
            "version": 1,
            "status": "complete",
            "morphology": "franka",
            "phase": "training",
            "formal": not smoke,
            **training.timing,
            "settings": settings,
            **{
                key: result[key]
                for key in (
                    "attempted_updates",
                    "completed_updates",
                    "optimizer_updates",
                    "requested_updates",
                    "fixed_steps",
                    "early_stopping",
                    "skipped_total",
                    "stop_reason",
                    "best_development_loss",
                    "training_seconds",
                )
            },
            "seconds_per_optimizer_update": result["training_seconds"] / result["optimizer_updates"],
            "best_sha256": sha256_file(destination / "best.pt"),
            "data_corpus_sha256": training.corpus_sha256,
            "data_sha256": training.data_sha256,
            "source_identity": metadata["source_identity"],
            "robot_profile": metadata["robot_profile"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        metadata.update(receipt)
        atomic_json(destination / "run.json", metadata)
        receipt.update(
            run_sha256=sha256_file(destination / "run.json"), log_sha256=sha256_file(destination / "log.json")
        )
        atomic_json(destination / "complete.json", receipt)
        return receipt
    finally:
        lock.unlink(missing_ok=True)
