# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect aligned world-model transitions without a simulator dependency."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np


def collect_world_model_data(
    step: Callable,
    write_step: Callable,
    *,
    physics_dt: float,
    control_dt: float,
    max_control_steps: int,
    num_envs: int,
    finished: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run an experimental bounded world-model data-generation loop.

    This callable and its callback packet contract are experimental. The adapter
    owns initialization, reset, policy evaluation, simulation and storage. Write
    the initial state before calling this function; each packet contains only
    the states *after* its physics steps. No trajectory arrays are accumulated.

    Args:
        step: Called as ``step(control_index, active)`` with a zero-based index
            and a Boolean environment mask. Return a mapping with NumPy arrays:
            ``states`` of shape ``(stride, num_envs, state_dim)``, ``actions``
            of shape ``(num_envs, action_dim)``, ``done`` of shape ``(num_envs,)``
            and optional Boolean ``failed`` of that same shape. The action is
            held for every physics step in the packet. Additional fields pass
            through to the writer. Arrays may be reused after the writer returns.
        write_step: Called as ``write_step(index, packet, active, terminal,
            finite_states)``. Masks describe the environments active before the
            step, those ending on this step (including the budget boundary),
            and the finite state/action prefix of shape ``(stride, num_envs)``.
            Persist a failed environment's finite prefix before finalizing it.
            Inactive slots may still be simulated but must not extend episodes.
        physics_dt: Physics and state-recording interval [s].
        control_dt: Held-action interval [s], an integer multiple of physics_dt.
        max_control_steps: Simulation control-step cap, independent of training
            updates and sampled training windows. A cap reached without ``done``
            produces a truncated, non-formal receipt. Mark failures in ``done``
            as well when they end the episode.
        num_envs: Number of simulated environment slots.
        finished: Optional Boolean mask of slots to exclude from collection,
            for example padding in the final vectorized batch. A nonfinite
            action invalidates every pair in its step.

    Returns:
        Timing, completed simulation counts, per-environment lengths/failures and
        explicit ``truncated``/``formal`` flags. Formal denotes completion of the
        supplied episode termination contract; it does not certify model quality.
    """
    for name, value in (("physics_dt", physics_dt), ("control_dt", control_dt)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    ratio = control_dt / physics_dt
    if not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9) or ratio < 1:
        raise ValueError("control_dt must be an integer multiple of physics_dt")
    for name, value in (("max_control_steps", max_control_steps), ("num_envs", num_envs)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < (1 if name == "num_envs" else 0):
            raise ValueError(f"{name} must be {'positive' if name == 'num_envs' else 'nonnegative'} integer")
    stride = round(ratio)
    if finished is None:
        active = np.ones(num_envs, dtype=bool)
    else:
        finished = np.asarray(finished)
        if finished.shape != (num_envs,) or finished.dtype.kind != "b":
            raise ValueError("finished must be a Boolean (num_envs,) mask")
        active = ~finished
    lengths, failures = np.zeros(num_envs, dtype=np.int64), np.zeros(num_envs, dtype=bool)
    physics_lengths = np.zeros(num_envs, dtype=np.int64)
    shapes, completed, started = None, 0, time.perf_counter()
    while completed < max_control_steps and active.any():
        packet = step(completed, active.copy())
        if not isinstance(packet, Mapping):
            raise ValueError("A collection step must return a mapping")
        states, actions = np.asarray(packet["states"]), np.asarray(packet["actions"])
        if states.ndim != 3 or states.shape[:2] != (stride, num_envs) or states.shape[2] < 1:
            raise ValueError("Fine states must have shape (control_stride, num_envs, state_dim)")
        if actions.ndim != 2 or actions.shape[0] != num_envs or actions.shape[1] < 1:
            raise ValueError("Held actions must have shape (num_envs, action_dim)")
        if any(array.dtype.kind not in "fiu" for array in (states, actions)):
            raise ValueError("Collection states and actions must be real numeric arrays")
        current_shapes = (states.shape, actions.shape)
        if shapes is not None and current_shapes != shapes:
            raise ValueError("Collection state/action dimensions changed between control steps")
        shapes = current_shapes
        done = np.asarray(packet["done"])
        failed = np.asarray(packet.get("failed", np.zeros(num_envs, dtype=bool)))
        if any(mask.shape != (num_envs,) or mask.dtype.kind != "b" for mask in (done, failed)):
            raise ValueError("Collection done/failed must be Boolean (num_envs,) arrays")
        finite = np.isfinite(states).all(axis=-1) & np.isfinite(actions).all(axis=-1)[None, :]
        finite = np.logical_and.accumulate(finite, axis=0)
        invalid = ~finite[-1]
        ending = done | invalid
        terminal = active & (ending | (completed + 1 == max_control_steps))
        write_step(completed, packet, active.copy(), terminal.copy(), finite)
        lengths += active
        physics_lengths += finite.sum(axis=0) * active
        failures |= active & (failed | invalid)
        active &= ~ending
        completed += 1
    truncated = bool(active.any())
    return {
        "physics_dt": float(physics_dt),
        "control_dt": float(control_dt),
        "control_stride": stride,
        "control_steps": completed,
        "physics_steps_per_env": completed * stride,
        "physics_callback_count": completed * stride,
        "length": lengths.tolist(),
        "physics_length": physics_lengths.tolist(),
        "failed": failures.tolist(),
        "finished": (~active).tolist(),
        "truncated": truncated,
        "formal": not truncated,
        "seconds": time.perf_counter() - started,
    }
