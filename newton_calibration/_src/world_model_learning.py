# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Share world-model learning arithmetic without assuming a robot or simulator."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


class _Prefetch:
    """Preserve seeded worker streams and the original bounded arrival queue."""

    def __init__(self, data, batch, window, seed, workers, *, pin, sample_lock=False):
        self.data, self.batch, self.window, self.pin = data, batch, window, pin
        self.queue = queue.Queue(8)
        self.stopped = threading.Event()
        self.failure, self.failure_lock = None, threading.Lock()
        self.sample_lock = threading.Lock() if sample_lock else None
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
                if self.sample_lock is None:
                    states, actions, configs = self.data.sample(self.batch, self.window, rng)
                else:
                    with self.sample_lock:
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


def world_model_learning_rate(update: int, settings: Mapping[str, Any]) -> float:
    """Return the experimental learning-rate multiplier for an attempted update.

    Args:
        update: One-based attempted update, including skipped nonfinite steps.
        settings: Schedule, warmup, update budget and minimum-rate ratio.
    """
    if not 1 <= update <= settings["max_updates"]:
        raise ValueError("Scheduled update outside attempted update budget")
    warmup = settings.get("warmup_updates", 0)
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_updates must be a nonnegative integer")
    if warmup and update <= warmup:
        return update / warmup
    schedule = settings.get("lr_schedule", "constant")
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    peak = max(warmup, 1)
    if settings["max_updates"] == peak:
        return 1.0
    progress = (update - peak) / (settings["max_updates"] - peak)
    floor = settings["min_lr_ratio"]
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def fit_world_model_normalizers(
    model: Any,
    data: Any,
    *,
    theta_for_configs: Callable,
    unflatten_state: Callable | None = None,
    state_difference: Callable | None = None,
    device: Any,
    samples: int = 4_000_000,
    chunk: int = 100_000,
    seed: int = 1,
) -> None:
    """Fit experimental world-model normalizers from seeded training samples.

    Args:
        model: Model with input/output normalizers, an ``inputs`` method, and
            optionally a ``state_space`` providing default state algebra hooks.
        data: Dataset whose ``sample(batch, window, rng)`` returns NumPy arrays.
        theta_for_configs: Map NumPy configuration IDs to device parameter tensors.
        unflatten_state: Optional converter from flat device states to the state
            algebra. Defaults to ``model.state_space.unflatten``.
        state_difference: Optional state increment ``(initial, following)``.
            Defaults to ``model.state_space.state_difference``.
        device: Torch device receiving sampled states and actions.
        samples: Number of sampled one-step transitions.
        chunk: Transitions per normalizer update.
        seed: Independent normalizer sampling seed.
    """
    import torch

    if samples < 1 or chunk < 1:
        raise ValueError("Normalizer samples and chunk must be positive")
    unflatten = unflatten_state if unflatten_state is not None else model.state_space.unflatten
    difference = state_difference if state_difference is not None else model.state_space.state_difference
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for lo in range(0, samples, chunk):
            states, actions, configs = data.sample(min(chunk, samples - lo), 1, rng)
            states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
            first, second = unflatten(states[:, 0]), unflatten(states[:, 1])
            theta = theta_for_configs(configs)
            model.in_norm.update(model.inputs(first, actions[:, 0], theta))
            model.out_norm.update(difference(first, second))


def world_model_evaluation_sets(
    data: Any, window: int, *, seed: int = 12345, smoke: bool = False
) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    """Select the experimental fixed development windows in seeded plan order.

    Args:
        data: Dataset exposing ``windows(horizon, stride=...)``.
        window: Training-loss rollout horizon.
        seed: Independent development-window selection seed.
        smoke: Limit each horizon to eight windows and allow absent auxiliary horizons.
    """
    rng, sets = np.random.default_rng(seed), {}
    plan = {8: 16384, 1: 16384, 256: 1024, window: 16384 if window <= 8 else 1024}
    for horizon, count in plan.items():
        windows = data.windows(horizon, stride=max(horizon, 50))
        if not len(windows):
            if smoke and horizon != window:
                continue
            raise ValueError(f"Test trajectories have no legal {horizon}-step evaluation windows")
        requested = min(count, len(windows), 8 if smoke else count)
        pick = windows[rng.choice(len(windows), requested, replace=False)]
        sets[horizon] = (pick[:, 0], pick[:, 1], horizon)
    return sets


def evaluate_world_model(
    model: Any,
    data: Any,
    sets: Mapping,
    *,
    theta_for_configs: Callable,
    rmse_parts: Callable | None = None,
    device: Any,
    window: int,
    batch: int = 4096,
) -> dict[str, float]:
    """Evaluate experimental full-state rollout loss and trajectory/end RMSE.

    Args:
        model: Model exposing ``rollout`` and per-time-step ``errors``.
        data: Dataset exposing ``gather(trajectories, starts, horizon)``.
        sets: Selected windows returned by :func:`world_model_evaluation_sets`.
        theta_for_configs: Map NumPy configuration IDs to device parameter tensors.
        rmse_parts: Optional diagnostic squared-error callable. Defaults to
            ``model.state_space.rmse_parts``.
        device: Torch device receiving sampled states and actions.
        window: Horizon whose summed normalized error selects the checkpoint.
        batch: Evaluation batch size; fixes floating-point reduction grouping.
    """
    import torch

    parts_fn = rmse_parts if rmse_parts is not None else model.state_space.rmse_parts
    result = {}
    with torch.no_grad():
        for trajectories, starts, horizon in sets.values():
            sums, count = {}, 0
            for lo in range(0, len(trajectories), batch):
                states, actions, configs = data.gather(trajectories[lo : lo + batch], starts[lo : lo + batch], horizon)
                states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
                prediction = model.rollout(states[:, 0], actions, theta_for_configs(configs))
                if horizon == window:
                    sums["loss"] = sums.get("loss", 0.0) + float(model.errors(prediction, states[:, 1:]).sum(1).sum())
                for name, value in parts_fn(prediction, states[:, 1:]).items():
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
    if "loss" not in result or not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite or absent world-model evaluation")
    return result


def run_world_model_training(
    model: Any,
    training_data: Any,
    *,
    theta_for_configs: Callable,
    evaluate: Callable,
    save_checkpoint: Callable,
    record_history: Callable,
    settings: Mapping[str, Any],
    device: Any,
    initial_evaluation: bool = False,
    on_initial: Callable | None = None,
    sample_lock: bool = False,
    progress: Callable | None = None,
) -> dict[str, Any]:
    """Run experimental shared fresh-Adam learning and best-checkpoint selection.

    This engine owns prefetching, attempted-update scheduling, full-state loss,
    gradient clipping, finite-step accounting, evaluation and optional early stopping.
    Adapters retain data/model construction, artifact formats and verification.
    With ``settings["fixed_steps"] = True``, it requires exactly ``max_updates``
    successful optimizer steps, ignores patience and fails on a nonfinite step.
    The default permits skipped steps and patience stopping for compatibility.

    Args:
        model: Trainable model with ``trainable_parameters``, ``rollout`` and ``errors``.
        training_data: Dataset returning NumPy state, action and integer ID arrays.
        theta_for_configs: Map device configuration ID tensors to parameter tensors.
        evaluate: Return development metrics including ``loss`` for the current model.
        save_checkpoint: Persist a best model, receiving metrics, update and skipped count.
        record_history: Persist history, receiving the complete log and latest entry.
        settings: Validated batch, window, seed, prefetch, optimizer and stopping
            settings. Optional ``fixed_steps`` defaults to ``False``.
        device: Torch device for batches and configuration ID tensors.
        initial_evaluation: Retain an unchanged continuation parent as a selection candidate.
        on_initial: Persist optional metadata after evaluating the parent.
        sample_lock: Serialize dataset sampling for adapters with a shared mutable cache.
        progress: Receive attempted update and skipped count every hundred attempts.

    Returns:
        History, best loss, attempted/successful update counts and stopping metadata.
    """
    import torch

    fixed_steps = settings.get("fixed_steps", False)
    if not isinstance(fixed_steps, bool):
        raise ValueError("fixed_steps must be a boolean")
    parameters = list(model.trainable_parameters())
    optimizer = torch.optim.Adam(parameters, lr=settings["lr"])
    log, best, stale, skipped, update = [], math.inf, 0, 0, 0
    started, feed, stop_reason = time.monotonic(), None, "update_budget"
    try:
        if initial_evaluation:
            model.eval()
            initial = evaluate()
            best = initial["loss"]
            save_checkpoint(initial, 0, skipped)
            if on_initial is not None:
                on_initial(initial)
        model.train()
        feed = _Prefetch(
            training_data,
            settings["batch"],
            settings["window"],
            settings["seed"],
            settings["prefetch_workers"],
            pin=torch.device(device).type == "cuda",
            sample_lock=sample_lock,
        )
        while update < settings["max_updates"]:
            multiplier = world_model_learning_rate(update + 1, settings)
            for group in optimizer.param_groups:
                group["lr"] = settings["lr"] * multiplier
            states, actions, config_ids = feed.next(device)
            prediction = model.rollout(states[:, 0], actions, theta_for_configs(config_ids))
            loss = model.errors(prediction, states[:, 1:]).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            finite = bool(torch.isfinite(norm) and torch.isfinite(loss))
            if finite:
                optimizer.step()
            elif fixed_steps:
                raise FloatingPointError(
                    f"Nonfinite world-model training at attempted update {update + 1} "
                    f"of {settings['max_updates']}: loss={float(loss.detach())}, "
                    f"gradient_norm={float(norm.detach())}; fixed_steps requires every optimizer step"
                )
            else:
                skipped += 1
            update += 1
            if progress is not None and update % 100 == 0:
                progress(update, skipped)
            if update % settings["eval_every"] != 0 and update != settings["max_updates"]:
                continue
            model.eval()
            metrics = evaluate()
            model.train()
            entry = {
                "update": update,
                "train_loss": float(loss.detach()) if finite else None,
                "skipped": not finite,
                "skipped_total": skipped,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "lr_multiplier": multiplier,
                "hours": (time.monotonic() - started) / 3600,
                **metrics,
            }
            log.append(entry)
            improved = metrics["loss"] < best * (1 - settings["min_improvement"])
            if metrics["loss"] < best:
                best = metrics["loss"]
                save_checkpoint(metrics, update, skipped)
            stale = 0 if improved else stale + 1
            record_history(log, entry)
            if not fixed_steps and stale >= settings["patience"]:
                stop_reason = "patience"
                break
    finally:
        if feed is not None:
            feed.close()
    return {
        "log": log,
        "best_development_loss": best,
        "requested_updates": settings["max_updates"],
        "optimizer_updates": update - skipped,
        "attempted_updates": update,
        "completed_updates": update - skipped,
        "fixed_steps": fixed_steps,
        "early_stopping": not fixed_steps,
        "skipped_total": skipped,
        "stop_reason": stop_reason,
        "training_seconds": time.monotonic() - started,
    }
