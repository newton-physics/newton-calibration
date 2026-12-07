# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415

"""Train the fixed baseline, then its selected continuation with a fresh Adam.

World-model training uses all 70 state-difference channels. The sensor-only
61-channel objective is confined to parameter identification.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np

from .arguments import WM_BASELINE, WM_CONTINUATION
from .artifacts import sha256_file, write_json
from .data import DenseTrajectories

__all__ = ["train_world_model"]


class _Prefetch:
    """Preserve the original seeded worker streams and bounded prefetch queue."""

    def __init__(self, data, batch, window, seed, workers, *, pin):
        self.data, self.batch, self.window, self.pin = data, batch, window, pin
        self.queue = queue.Queue(8)
        self.stopped = threading.Event()
        self.failure, self.failure_lock = None, threading.Lock()
        rng = np.random.default_rng(seed)
        seeds = rng.integers(1 << 31, size=workers) + np.arange(workers)
        self.threads = [threading.Thread(target=self._run, args=(seed,), daemon=True) for seed in seeds]
        for thread in self.threads:
            thread.start()

    def _put(self, value):
        while not self.stopped.is_set():
            try:
                self.queue.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self, seed):
        import torch

        try:
            rng = np.random.default_rng(seed)
            while not self.stopped.is_set():
                states, actions, configs = self.data.sample(self.batch, self.window, rng)
                states, actions = torch.from_numpy(states), torch.from_numpy(actions)
                if self.pin:
                    states, actions = states.pin_memory(), actions.pin_memory()
                self._put((states, actions, torch.from_numpy(configs)))
        except Exception as error:
            with self.failure_lock:
                if self.failure is None:
                    self.failure = error
            self._put(error)

    def next(self, device):
        while True:
            if self.failure is not None:
                raise self.failure
            try:
                value = self.queue.get(timeout=0.1)
                break
            except queue.Empty:
                if not any(thread.is_alive() for thread in self.threads):
                    raise RuntimeError("All training prefetch workers exited") from None
        if isinstance(value, Exception):
            raise value
        states, actions, configs = value
        return states.to(device, non_blocking=True), actions.to(device, non_blocking=True), configs.to(device)

    def close(self):
        self.stopped.set()
        for thread in self.threads:
            thread.join()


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
    values.setdefault("min_lr_ratio", 0.1)
    if not 0 <= values["warmup_updates"] < values["max_updates"]:
        raise ValueError("warmup_updates must be smaller than max_updates")
    if not 0 <= values["min_lr_ratio"] <= 1:
        raise ValueError("min_lr_ratio must be in [0,1]")
    # Only these two current recipes are exposed; their schedules are intrinsic.
    values["lr_schedule"] = "constant" if stage == "baseline" else "cosine"
    return values


def _lr_multiplier(update, settings):
    warmup = settings["warmup_updates"]
    if warmup and update <= warmup:
        return update / warmup
    if settings["lr_schedule"] == "constant":
        return 1.0
    peak = max(warmup, 1)
    if settings["max_updates"] == peak:
        return 1.0
    progress = (update - peak) / (settings["max_updates"] - peak)
    floor = settings["min_lr_ratio"]
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def _fit_norms(model, data, device):
    import torch
    from isaaclab_rl.supermimic.networks import state_difference
    from isaaclab_tasks.contrib.g1_tracking.tracking import unflatten_state

    rng = np.random.default_rng(1)
    with torch.no_grad():
        for _ in range(4_000_000 // 100_000):
            states, actions, configs = data.sample(100_000, 1, rng)
            states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
            first, second = unflatten_state(states[:, 0]), unflatten_state(states[:, 1])
            theta = torch.as_tensor(data.theta, device=device)[torch.from_numpy(configs).to(device)]
            model.in_norm.update(model.inputs(first, actions[:, 0], theta))
            model.out_norm.update(state_difference(first, second))


def _evaluation_sets(data, window):
    rng, sets = np.random.default_rng(12345), {}
    plan = {8: 16384, 1: 16384, 256: 1024, window: 16384 if window <= 8 else 1024}
    for horizon, count in plan.items():
        windows = data.windows(horizon, stride=max(horizon, 50))
        if not len(windows):
            raise ValueError(f"Test trajectories have no legal {horizon}-step evaluation windows")
        pick = windows[rng.choice(len(windows), min(count, len(windows)), replace=False)]
        sets[horizon] = (pick[:, 0], pick[:, 1], horizon)
    return sets


def _evaluate(model, data, sets, device, window, *, batch=4096):
    import torch

    from .model import rmse_parts

    theta_all, result = torch.as_tensor(data.theta, device=device), {}
    with torch.no_grad():
        for trajectories, starts, horizon in sets.values():
            sums, count = {}, 0
            for lo in range(0, len(trajectories), batch):
                states, actions, configs = data.gather(trajectories[lo : lo + batch], starts[lo : lo + batch], horizon)
                states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
                prediction = model.rollout(states[:, 0], actions, theta_all[torch.from_numpy(configs).to(device)])
                if horizon == window:
                    sums["loss"] = sums.get("loss", 0.0) + float(model.errors(prediction, states[:, 1:]).sum(1).sum())
                for name, value in rmse_parts(prediction, states[:, 1:]).items():
                    if horizon > 1:
                        sums[f"{name}@{horizon}"] = sums.get(f"{name}@{horizon}", 0.0) + float(value.mean(1).sum())
                        sums[f"{name}_end@{horizon}"] = sums.get(f"{name}_end@{horizon}", 0.0) + float(
                            value[:, -1].sum()
                        )
                    else:
                        sums[f"{name}@1"] = sums.get(f"{name}@1", 0.0) + float(value[:, 0].sum())
                count += len(states)
            for name, value in sums.items():
                result[name] = value / count if name == "loss" else (value / count) ** 0.5
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite world-model evaluation")
    return result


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


def train_world_model(data, configs, out, *, stage="baseline", init_checkpoint=None, device="cuda", settings=None):
    """Train a baseline or continuation and publish its selected best checkpoint.

    Baseline: W32/B2048, Adam 2e-4 constant, evaluate every 1000 updates,
    patience 5, 1% improvement, cap 39000, seed 0, four prefetch workers.
    Continuation: restore all weights/normalizers/floors, start fresh Adam 3e-5,
    warm up 100 attempted updates then cosine to 0.1, cap 3200, evaluate every
    400 updates, patience 9, one prefetch worker. Selection retains the best
    measured full-state test loss, including the unchanged continuation parent.
    """
    import torch

    from .model import PARAMETER_COUNT, ParamWorldModel, load_world_model

    effective = _settings(stage, settings)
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
    evaluation_sets = _evaluation_sets(test, effective["window"])
    torch.manual_seed(effective["seed"])
    source = None
    if init_checkpoint is not None:
        _completed_baseline(init_checkpoint, corpus_sha)
        parent = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if parent.get("corpus_sha256") != corpus_sha or parent.get("stage") != "baseline":
            raise ValueError("Continuation requires a baseline trained on this exact corpus")
        model = load_world_model(init_checkpoint, device=device, freeze=False)
        source = {"sha256": sha256_file(init_checkpoint), "update": parent.get("update")}
    else:
        model = ParamWorldModel().to(device)
        _fit_norms(model, train, device)
    parameters = list(model.trainable_parameters())
    optimizer = torch.optim.Adam(parameters, lr=effective["lr"])
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".training.lock"
    lock.open("x").close()
    metadata = {
        "stage": stage,
        "settings": effective,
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
    log, best, stale, skipped, update = [], math.inf, 0, 0, 0
    started, feed, stop_reason = time.monotonic(), None, "update_budget"

    def save_best(metrics, at_update):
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

    try:
        if source:
            model.eval()
            initial = _evaluate(model, test, evaluation_sets, device, effective["window"])
            best = initial["loss"]
            save_best(initial, 0)
            metadata["initial_metrics"] = initial
            write_json(out / "run.json", metadata)
        model.train()
        feed = _Prefetch(
            train,
            effective["batch"],
            effective["window"],
            effective["seed"],
            effective["prefetch_workers"],
            pin=torch.device(device).type == "cuda",
        )
        while update < effective["max_updates"]:
            multiplier = _lr_multiplier(update + 1, effective)
            for group in optimizer.param_groups:
                group["lr"] = effective["lr"] * multiplier
            states, actions, config_ids = feed.next(device)
            prediction = model.rollout(states[:, 0], actions, theta_all[config_ids])
            loss = model.errors(prediction, states[:, 1:]).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if torch.isfinite(norm) and torch.isfinite(loss):
                optimizer.step()
            else:
                skipped += 1
            update += 1
            if update % 100 == 0:
                print(json.dumps({"event": "progress", "update": update, "skipped_total": skipped}), flush=True)
            if update % effective["eval_every"] != 0 and update != effective["max_updates"]:
                continue
            model.eval()
            metrics = _evaluate(model, test, evaluation_sets, device, effective["window"])
            model.train()
            entry = {
                "update": update,
                "train_loss": float(loss.detach()),
                "skipped_total": skipped,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "lr_multiplier": multiplier,
                "hours": (time.monotonic() - started) / 3600,
                **metrics,
            }
            log.append(entry)
            improved = metrics["loss"] < best * (1 - effective["min_improvement"])
            if metrics["loss"] < best:
                best = metrics["loss"]
                save_best(metrics, update)
            stale = 0 if improved else stale + 1
            write_json(out / "log.json", log)
            print(json.dumps(entry), flush=True)
            if stale >= effective["patience"]:
                stop_reason = "patience"
                break
    finally:
        if feed is not None:
            feed.close()
    metadata.update(
        completed_updates=update,
        skipped_total=skipped,
        stop_reason=stop_reason,
        converged_by_patience=stop_reason == "patience",
        training_seconds=time.monotonic() - started,
        best_development_loss=best,
    )
    write_json(out / "run.json", metadata)
    if not (out / "best.pt").is_file() or not log or not math.isfinite(best):
        raise RuntimeError("No evaluated world-model checkpoint was completed")
    complete = {
        "schema_version": 1,
        "kind": "g1_wm_training",
        "status": "complete",
        "stage": stage,
        "completed_updates": update,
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
