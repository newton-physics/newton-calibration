# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0


"""Share world-model learning arithmetic without assuming a robot or simulator."""

from __future__ import annotations

import functools
import math
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

_NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)
"""Quintic Newton-Schulz polynomial coefficients for Muon matrix orthogonalization."""


class _Prefetch:
    """Preserve seeded worker streams and the original bounded arrival queue."""

    def __init__(self, data, batch, window, seed, workers, *, pin, sample_lock=False, queue_size: int = 8):
        self.data, self.batch, self.window, self.pin = data, batch, window, pin
        self.queue = queue.Queue(int(queue_size))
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


def _build_muon_optimizer(
    model: Any,
    parameters: list[Any],
    *,
    lr: float,
    weight_decay: float = 0.01,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    ns_steps: int = 5,
) -> Any:
    """Build hybrid Muon + AdamW optimizer matching ``newton_neural.training.OptimizerMuon``."""
    import torch

    @functools.lru_cache(maxsize=16)
    def _slots(shapes: tuple[tuple[int, int], ...], rows: int, cols: int, device: torch.device) -> torch.Tensor:
        parts = [
            (k * rows * cols + torch.arange(r)[:, None] * cols + torch.arange(c)).flatten()
            for k, (r, c) in enumerate(shapes)
        ]
        return torch.cat(parts).to(device)

    def _orthogonalize(matrices: list[torch.Tensor], steps: int) -> list[torch.Tensor]:
        a, b, c = _NEWTON_SCHULZ
        wide = [m.mT if m.shape[0] > m.shape[1] else m for m in matrices]
        shapes = tuple((int(w.shape[0]), int(w.shape[1])) for w in wide)
        rows, cols = max(r for r, _ in shapes), max(cl for _, cl in shapes)
        slots = _slots(shapes, rows, cols, wide[0].device)
        work_dtype = torch.bfloat16 if wide[0].is_cuda else torch.float32
        flat = torch.cat([w.reshape(-1) for w in wide]).to(work_dtype)
        x = flat.new_zeros(len(wide) * rows * cols).index_copy_(0, slots, flat).view(len(wide), rows, cols)
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        for _ in range(steps):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
        pieces = x.float().view(-1)[slots].split([r * cl for r, cl in shapes])
        return [
            piece.view(w.shape).mT if m.shape[0] > m.shape[1] else piece.view(w.shape)
            for piece, w, m in zip(pieces, wide, matrices, strict=True)
        ]

    class _OptimizerMuon(torch.optim.Optimizer):
        def __init__(self, groups: Iterable[dict[str, Any]]) -> None:
            defaults = {
                "lr": lr,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "betas": betas,
                "eps": eps,
                "ns_steps": ns_steps,
            }
            super().__init__(list(groups), defaults)

        @torch.no_grad()
        def step(self, closure: Callable[[], Any] | None = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                if group["muon"]:
                    self._step_muon(group)
                else:
                    self._step_adamw(group)
            return loss

        def _step_muon(self, group: dict[str, Any]) -> None:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                return
            g_lr, decay, mom = group["lr"], group["weight_decay"], group["momentum"]
            grads = [p.grad for p in ps]
            for p in ps:
                if not self.state[p]:
                    self.state[p]["momentum"] = torch.zeros_like(p)
            bufs = [self.state[p]["momentum"] for p in ps]
            torch._foreach_lerp_(bufs, grads, 1.0 - mom)
            ahead = torch._foreach_lerp(grads, bufs, mom)
            mats = [a.reshape(len(a), -1) for a in ahead]
            updates = [
                u.to(p.dtype).reshape_as(p) for u, p in zip(_orthogonalize(mats, group["ns_steps"]), ps, strict=True)
            ]
            torch._foreach_mul_(updates, [-g_lr * 0.2 * math.sqrt(max(m.shape)) for m in mats])
            torch._foreach_mul_(ps, 1.0 - g_lr * decay)
            torch._foreach_add_(ps, updates)

        def _step_adamw(self, group: dict[str, Any]) -> None:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                return
            g_lr, decay, g_eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            alike: dict[int, list[torch.Tensor]] = defaultdict(list)
            for p in ps:
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["avg"] = torch.zeros_like(p)
                    st["sq"] = torch.zeros_like(p)
                st["step"] += 1
                alike[st["step"]].append(p)
            for step_t, sub_ps in alike.items():
                grads = [p.grad for p in sub_ps]
                avgs = [self.state[p]["avg"] for p in sub_ps]
                sqs = [self.state[p]["sq"] for p in sub_ps]
                torch._foreach_mul_(sub_ps, 1.0 - g_lr * decay)
                torch._foreach_lerp_(avgs, grads, 1.0 - beta1)
                torch._foreach_mul_(sqs, beta2)
                torch._foreach_addcmul_(sqs, grads, grads, value=1.0 - beta2)
                denoms = torch._foreach_sqrt(sqs)
                torch._foreach_div_(denoms, math.sqrt(1.0 - beta2**step_t))
                torch._foreach_add_(denoms, g_eps)
                torch._foreach_addcdiv_(sub_ps, avgs, denoms, value=-g_lr / (1.0 - beta1**step_t))

    hidden_fn = getattr(model, "hidden_weights", None)
    hidden_ids = {id(w) for w in hidden_fn()} if callable(hidden_fn) else {id(p) for p in parameters if p.ndim >= 2}
    groups = [
        {"params": [p for p in parameters if id(p) in hidden_ids and p.ndim >= 2], "muon": True},
        {"params": [p for p in parameters if not (id(p) in hidden_ids and p.ndim >= 2)], "muon": False},
    ]
    return _OptimizerMuon([g for g in groups if g["params"]])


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
    floor = settings.get("min_lr_ratio", 0.0)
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
            optionally ``contact_norm`` / ``contact_features`` and ``state_space``.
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
    contact_norm = getattr(model, "contact_norm", None)
    contact_fn = getattr(model, "contact_features", None)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for lo in range(0, samples, chunk):
            states, actions, configs = data.sample(min(chunk, samples - lo), 1, rng)
            states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
            first, second = unflatten(states[:, 0]), unflatten(states[:, 1])
            theta = theta_for_configs(configs)
            model.in_norm.update(model.inputs(first, actions[:, 0], theta))
            model.out_norm.update(difference(first, second))
            if contact_norm is not None and callable(contact_fn):
                raw_contact = contact_fn(first)
                if raw_contact is not None:
                    contact_norm.update(raw_contact)


def world_model_evaluation_sets(
    data: Any,
    window: int,
    *,
    seed: int = 12345,
    smoke: bool = False,
    eval_plan: Mapping[int, int] | None = None,
    min_stride: int = 50,
    smoke_windows: int = 8,
) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    """Select the experimental fixed development windows in seeded plan order.

    Args:
        data: Dataset exposing ``windows(horizon, stride=...)``.
        window: Training-loss rollout horizon.
        seed: Independent development-window selection seed.
        smoke: Limit each horizon to ``smoke_windows`` and allow absent auxiliary horizons.
        eval_plan: Optional mapping from rollout horizon to requested window count.
        min_stride: Minimum start stride between candidate evaluation windows.
        smoke_windows: Per-horizon cap applied when ``smoke=True``.
    """
    rng, sets = np.random.default_rng(seed), {}
    if eval_plan is None:
        plan = {8: 16384, 1: 16384, 256: 1024, window: 16384 if window <= 8 else 1024}
    else:
        plan = {int(k): int(v) for k, v in eval_plan.items()}
        if window not in plan:
            plan[window] = 16384 if window <= 8 else 1024
    for horizon, count in plan.items():
        windows = data.windows(horizon, stride=max(horizon, int(min_stride)))
        if not len(windows):
            if smoke and horizon != window:
                continue
            raise ValueError(f"Test trajectories have no legal {horizon}-step evaluation windows")
        requested = min(count, len(windows), int(smoke_windows) if smoke else count)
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
        data: Dataset exposing ``gather(trajectories, starts, horizon)`` (and
            optionally ``gather_with_history`` for causal attention warm-up).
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
    receptive = int(getattr(model, "receptive_field", 1) or 1)
    hist_len = max(0, receptive - 1)
    gather_hist = getattr(data, "gather_with_history", None) if hist_len > 0 else None
    result = {}
    with torch.no_grad():
        for trajectories, starts, horizon in sets.values():
            sums, count = {}, 0
            for lo in range(0, len(trajectories), batch):
                bt = trajectories[lo : lo + batch]
                bs = starts[lo : lo + batch]
                if gather_hist is not None:
                    h_s, h_a, v_h, states, actions, configs = gather_hist(bt, bs, horizon, hist_len)
                    states, actions = torch.from_numpy(states).to(device), torch.from_numpy(actions).to(device)
                    prediction = model.rollout(
                        states[:, 0],
                        actions,
                        theta_for_configs(configs),
                        history_states=torch.from_numpy(h_s).to(device),
                        history_actions=torch.from_numpy(h_a).to(device),
                        valid_history=torch.from_numpy(v_h).to(device),
                    )
                else:
                    states, actions, configs = data.gather(bt, bs, horizon)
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


def _one_step_window_loss(
    model: Any,
    forward_module: Any,
    states: Any,
    actions: Any,
    theta: Any,
    *,
    noise: float,
    error_kind: str,
) -> Any:
    """Compute ``newton_neural`` ``LossOneStep`` over a teacher-forced window with state noise."""
    import torch

    space = model.state_space
    current = space.unflatten(states[:, :-1])
    following = space.unflatten(states[:, 1:])
    out_std = model.out_norm.std().detach()
    out_mean = model.out_norm.mean.detach()

    if noise > 0.0:
        b, t = actions.shape[:2]
        perturb = noise * out_std * torch.randn(b, t, space.increment_dim, device=actions.device, dtype=torch.float32)
        current = space.apply_difference(current, perturb)

    target_norm = (space.state_difference(current, following) - out_mean) / out_std
    pred_norm = forward_module(current, actions, theta)
    diff = pred_norm - target_norm
    elem = diff.abs() if error_kind == "absolute" else diff.square()
    frame_err = elem.mean(dim=-1)  # [B, T]

    receptive = int(getattr(model, "receptive_field", 1) or 1)
    hist_frames = max(0, receptive - 1)
    if frame_err.shape[1] > hist_frames:
        return frame_err[:, hist_frames:].mean()
    return frame_err.mean()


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
    forward_module: Any | None = None,
) -> dict[str, Any]:
    """Run experimental world-model learning and best-checkpoint selection.

    Supports both ``training_mode="one_step"`` (``newton_neural`` ``LossOneStep``
    with optional Gaussian input state noise and ``optimizer="muon"``) and
    ``training_mode="rollout"`` (autoregressive multi-step rollout loss with
    ``optimizer="adam"``).

    Args:
        model: Trainable model exposing ``trainable_parameters`` and either
            ``forward_window`` (for ``"one_step"``) or ``rollout`` + ``errors``.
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
        progress: Receive attempted update and skipped count every ``progress_every`` attempts.
        forward_module: Optional ``DistributedDataParallel`` wrapper for ``one_step`` forward passes.

    Returns:
        History, best loss, attempted/successful update counts and stopping metadata.
    """
    import torch

    fixed_steps = settings.get("fixed_steps", False)
    if not isinstance(fixed_steps, bool):
        raise ValueError("fixed_steps must be a boolean")
    grad_clip_norm = float(settings.get("grad_clip_norm", 1.0))
    progress_every = int(settings.get("progress_every", 100))
    prefetch_queue_size = int(settings.get("prefetch_queue_size", 8))
    training_mode = str(settings.get("training_mode", "rollout"))
    optimizer_name = str(settings.get("optimizer", "adam"))
    weight_decay = float(settings.get("weight_decay", 0.01))
    noise = float(settings.get("noise", 0.0))
    error_kind = str(settings.get("error_kind", "absolute"))
    if training_mode not in ("rollout", "one_step"):
        raise ValueError(f"Unsupported training_mode: {training_mode!r}")
    if error_kind not in ("absolute", "squared"):
        raise ValueError(f"Unsupported error_kind: {error_kind!r}")

    parameters = list(model.trainable_parameters())
    if optimizer_name == "muon":
        optimizer = _build_muon_optimizer(model, parameters, lr=settings["lr"], weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(parameters, lr=settings["lr"], weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(parameters, lr=settings["lr"])
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name!r} (expected 'muon', 'adamw', or 'adam')")

    fwd = forward_module if forward_module is not None else getattr(model, "forward_window", None)
    if training_mode == "one_step" and not callable(fwd):
        raise ValueError("training_mode='one_step' requires model.forward_window or forward_module")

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
            queue_size=prefetch_queue_size,
        )
        while update < settings["max_updates"]:
            multiplier = world_model_learning_rate(update + 1, settings)
            for group in optimizer.param_groups:
                group["lr"] = settings["lr"] * multiplier
            states, actions, config_ids = feed.next(device)
            theta_batch = theta_for_configs(config_ids)
            if training_mode == "one_step":
                loss = _one_step_window_loss(
                    model, fwd, states, actions, theta_batch, noise=noise, error_kind=error_kind
                )
            else:
                prediction = model.rollout(states[:, 0], actions, theta_batch)
                loss = model.errors(prediction, states[:, 1:]).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, grad_clip_norm)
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
            if progress is not None and progress_every > 0 and update % progress_every == 0:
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
