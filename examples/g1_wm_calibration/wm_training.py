# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""Train fixed-step baseline and continuation stages with a fresh Adam each.

World-model training uses all 70 state-difference channels. The sensor-only
61-channel objective is confined to parameter identification.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from newton_calibration.world_model import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)

from .arguments import WM_BASELINE, WM_CONTINUATION
from .artifacts import sha256_file, write_json
from .data import DenseTrajectories

__all__ = ["train_world_model"]


def _settings(stage, overrides):
    if stage not in ("baseline", "continuation"):
        raise ValueError("Training stage must be baseline or continuation")
    values = dict(WM_BASELINE if stage == "baseline" else WM_CONTINUATION)
    values.update({} if overrides is None else overrides if isinstance(overrides, dict) else vars(overrides))
    for name in ("window", "batch", "max_updates", "eval_every", "patience", "prefetch_workers"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(values["lr"]) or values["lr"] <= 0:
        raise ValueError("Training learning rate must be finite and positive")
    if not 0 <= values["min_improvement"] < 1:
        raise ValueError("min_improvement must be in [0,1)")
    values.setdefault("warmup_updates", 0)
    values.setdefault("fixed_steps", True)
    if not isinstance(values["fixed_steps"], bool):
        raise ValueError("fixed_steps must be a boolean")
    values.setdefault("norm_samples", 4_000_000)
    values.setdefault("norm_seed", 1)
    values.setdefault("eval_seed", 12345)
    values.setdefault("eval_batch", 4096)
    values.setdefault("min_lr_ratio", 0.1)
    if not 0 <= values["warmup_updates"] < values["max_updates"]:
        raise ValueError("warmup_updates must be smaller than max_updates")
    if not 0 <= values["min_lr_ratio"] <= 1:
        raise ValueError("min_lr_ratio must be in [0,1]")
    # Only these two current recipes are exposed; their schedules are intrinsic.
    values["lr_schedule"] = "constant" if stage == "baseline" else "cosine"
    return values


def _lr_multiplier(update, settings):
    return world_model_learning_rate(update, settings)


def _fit_norms(model, data, device, *, samples=4_000_000, seed=1):
    import torch
    from isaaclab_rl.supermimic.networks import state_difference
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    fit_world_model_normalizers(
        model,
        data,
        theta_for_configs=lambda configs: torch.as_tensor(data.theta, device=device)[
            torch.from_numpy(configs).to(device)
        ],
        unflatten_state=unflatten_state,
        state_difference=state_difference,
        device=device,
        samples=samples,
        seed=seed,
    )


def _evaluation_sets(data, window, *, seed=12345):
    return world_model_evaluation_sets(data, window, seed=seed)


def _evaluate(model, data, sets, device, window, *, batch=4096):
    import torch

    from .model import rmse_parts

    theta_all = torch.as_tensor(data.theta, device=device)
    return evaluate_world_model(
        model,
        data,
        sets,
        theta_for_configs=lambda configs: theta_all[torch.from_numpy(configs).to(device)],
        rmse_parts=rmse_parts,
        device=device,
        window=window,
        batch=batch,
    )


def _training_shards(data, configs) -> list[Path]:
    """Require all four original configuration/clip mappings before training."""
    if isinstance(data, (list, tuple)):
        paths = [Path(path) for path in data]
        names = [path.name for path in paths]
        if len(paths) != 4 or set(names) != {f"train_o{offset}" for offset in range(4)}:
            raise ValueError("World-model training requires exactly train_o0 through train_o3")
        shards = sorted(paths)
    else:
        shards = [Path(data) / f"train_o{offset}" for offset in range(4)]
    with np.load(configs, allow_pickle=False) as values:
        split = values["split"]
        selected = np.flatnonzero(np.isin(split, ("train", "test")))
        if (
            len(selected) != 1088
            or np.count_nonzero(split == "train") != 1024
            or np.count_nonzero(split == "test") != 64
        ):
            raise ValueError("World-model training requires 1024 training and 64 development configurations")
    for offset, shard in enumerate(shards):
        for name in ("states.npy", "actions.npy", "index.npy", "configs.npz", "complete.json"):
            if not (shard / name).is_file():
                raise FileNotFoundError(f"All four complete world-model shards are required: {shard / name}")
        index = np.load(shard / "index.npy", allow_pickle=False)
        if index.shape != (1088, 6) or index.dtype != np.dtype("int64"):
            raise ValueError(f"{shard.name}: expected an int64 (1088,6) trajectory index")
        if not np.array_equal(index[:, 0], selected) or not np.array_equal(
            index[:, 1], (np.arange(1088) + offset) % 40
        ):
            raise ValueError(f"{shard.name}: configuration/clip mapping differs from the four-offset recipe")
        if not np.all(index[:, 5] == offset) or not np.isin(index[:, 4], (0, 1)).all():
            raise ValueError(f"{shard.name}: wrong collection offset or failure flag")
        if np.any(index[:, 3] <= 256) or np.any((index[:, 3] - 1) % 10):
            raise ValueError(f"{shard.name}: incomplete trajectories cannot train the selected world model")
    return shards


def _completed_baseline(checkpoint, corpus_sha256) -> dict:
    """Reject an intermediate checkpoint from an unfinished or changed baseline."""
    checkpoint = Path(checkpoint)
    receipt = json.loads((checkpoint.parent / "complete.json").read_text())
    if (
        receipt.get("kind") != "g1_wm_training"
        or receipt.get("status") != "complete"
        or receipt.get("stage") != "baseline"
        or receipt.get("corpus_sha256") != corpus_sha256
        or receipt.get("best_sha256") != sha256_file(checkpoint)
    ):
        raise ValueError("Continuation requires the completed baseline's verified best checkpoint")
    for name in ("run", "log"):
        if sha256_file(checkpoint.parent / f"{name}.json") != receipt.get(f"{name}_sha256"):
            raise ValueError("Completed baseline metadata changed after training")
    return receipt


def train_world_model(
    data,
    configs,
    out,
    *,
    stage="baseline",
    init_checkpoint=None,
    device="cuda",
    settings=None,
    floor_scale=0.1,
    robot_profile=None,
):
    """Train a baseline or continuation and publish its selected best checkpoint.

    Baseline: W32/B2048, Adam 2e-4 constant, evaluate every 1000 updates,
    27000 optimizer updates, seed 0, four prefetch workers.
    Continuation: restore all weights/normalizers/floors, start fresh Adam 3e-5,
    warm up 100 updates then cosine to 0.1, 3000 optimizer updates, evaluate every
    400 updates, one prefetch worker. Both stages default to fixed steps and fail
    on nonfinite training. Selection retains the best measured full-state test
    loss, including the unchanged continuation parent.
    """
    import torch

    from .model import PARAMETER_COUNT, ParamWorldModel, load_world_model

    effective = _settings(stage, settings)
    if isinstance(floor_scale, bool) or not math.isfinite(floor_scale) or floor_scale <= 0:
        raise ValueError("World-model error-floor scale must be finite and positive")
    profile_identity = {}
    if robot_profile is not None:
        from examples.wm_calibration.config import profile_identity as identity

        profile_identity = identity(robot_profile)
        if robot_profile["robot"]["name"] != "g1":
            raise ValueError("The G1 world-model trainer requires the G1 robot profile")
    if (stage == "continuation") != (init_checkpoint is not None):
        raise ValueError("Only continuation requires an initialization checkpoint")
    out = Path(out)
    outputs = ("best.pt", "log.json", "run.json", "complete.json", ".training.lock")
    if any((out / name).exists() for name in outputs):
        raise FileExistsError("Training outputs already exist")
    shards = _training_shards(data, configs)
    train = DenseTrajectories(shards, configs, splits=("train",))
    test = DenseTrajectories(shards, configs, splits=("test",))
    corpus = train.data_sha256
    corpus_sha = hashlib.sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest()
    evaluation_sets = _evaluation_sets(test, effective["window"], seed=effective["eval_seed"])
    torch.manual_seed(effective["seed"])
    source = None
    if init_checkpoint is not None:
        _completed_baseline(init_checkpoint, corpus_sha)
        parent = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if parent.get("corpus_sha256") != corpus_sha or parent.get("stage") != "baseline":
            raise ValueError("Continuation requires a baseline trained on this exact corpus")
        model = load_world_model(init_checkpoint, device=device, freeze=False)
        if not math.isclose(model.floor_scale, floor_scale, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Continuation must retain its baseline error-floor scale")
        source = {"sha256": sha256_file(init_checkpoint), "update": parent.get("update")}
    else:
        model = ParamWorldModel(floor_scale=floor_scale).to(device)
        _fit_norms(model, train, device, samples=effective["norm_samples"], seed=effective["norm_seed"])
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".training.lock"
    lock.open("x").close()
    metadata = {
        "robot_config": profile_identity,
        "stage": stage,
        "settings": effective,
        "requested_updates": effective["max_updates"],
        "fixed_steps": effective["fixed_steps"],
        "early_stopping": not effective["fixed_steps"],
        "model_config": model.model_config(),
        "timing": train.timing.to_dict(),
        "window_seconds": effective["window"] * 0.002,
        "parameter_count": PARAMETER_COUNT,
        "corpus": corpus,
        "corpus_sha256": corpus_sha,
        "init_checkpoint": source,
        "training_objective": "full_state70_mean_window_sum",
        "optimizer": "fresh_Adam",
        "normalizer_source": "restored_parent" if source else "training_sample_4000000_seed1",
    }
    write_json(out / "run.json", metadata)
    theta_all = torch.as_tensor(train.theta, device=device)

    def save_best(metrics, at_update, skipped):
        temporary = out / "best.pt.tmp"
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": model.model_config(),
                "stage": stage,
                "timing": train.timing.to_dict(),
                "corpus_sha256": corpus_sha,
                "update": at_update,
                "metrics": metrics,
                "training_config": effective,
                "parameter_count": PARAMETER_COUNT,
                "init_checkpoint": source,
                "skipped_total": skipped,
            },
            temporary,
        )
        temporary.replace(out / "best.pt")

    def initial_metrics(metrics):
        metadata["initial_metrics"] = metrics
        write_json(out / "run.json", metadata)

    def record_history(log, entry):
        write_json(out / "log.json", log)
        print(json.dumps(entry), flush=True)

    result = run_world_model_training(
        model,
        train,
        theta_for_configs=lambda config_ids: theta_all[config_ids],
        evaluate=lambda: _evaluate(
            model, test, evaluation_sets, device, effective["window"], batch=effective["eval_batch"]
        ),
        save_checkpoint=save_best,
        record_history=record_history,
        settings=effective,
        device=device,
        initial_evaluation=bool(source),
        on_initial=initial_metrics,
        progress=lambda update, skipped: print(
            json.dumps({"event": "progress", "update": update, "skipped_total": skipped}), flush=True
        ),
    )
    log, best = result["log"], result["best_development_loss"]
    update, skipped = result["attempted_updates"], result["skipped_total"]
    optimizer_updates = result["optimizer_updates"]
    stop_reason = result["stop_reason"]
    metadata.update(
        attempted_updates=update,
        completed_updates=optimizer_updates,
        optimizer_updates=optimizer_updates,
        skipped_total=skipped,
        stop_reason=stop_reason,
        converged_by_patience=stop_reason == "patience",
        training_seconds=result["training_seconds"],
        best_development_loss=best,
    )
    write_json(out / "run.json", metadata)
    if not (out / "best.pt").is_file() or not log or not math.isfinite(best):
        raise RuntimeError("No evaluated world-model checkpoint was completed")
    complete = {
        "robot_config": profile_identity,
        "schema_version": 1,
        "settings": effective,
        "kind": "g1_wm_training",
        "status": "complete",
        "stage": stage,
        "requested_updates": result["requested_updates"],
        "attempted_updates": update,
        "completed_updates": optimizer_updates,
        "optimizer_updates": optimizer_updates,
        "fixed_steps": result["fixed_steps"],
        "early_stopping": result["early_stopping"],
        "stop_reason": stop_reason,
        "timing": train.timing.to_dict(),
        "best_sha256": sha256_file(out / "best.pt"),
        "run_sha256": sha256_file(out / "run.json"),
        "log_sha256": sha256_file(out / "log.json"),
        "corpus_sha256": corpus_sha,
        "skipped_total": skipped,
        "best_loss": best,
    }
    write_json(out / "complete.json", complete)
    lock.unlink()
    return complete
