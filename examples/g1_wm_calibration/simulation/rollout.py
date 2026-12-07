# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop playback of whole clips with the policy, recording the physical states and actions."""

from __future__ import annotations

import math
import mmap
import time
from pathlib import Path

import numpy as np
import torch

from newton_calibration.world_model import collect_world_model_data

from .timing import PhysicsTiming


class PhysicsStepTrace:
    """Bounded evidence for every fine callback; retain only the first control-step dts."""

    def __init__(self, timing: PhysicsTiming):
        self.timing = timing
        self.total_callbacks = self.control_steps = self.current_callbacks = 0
        self.first_control_step_callback_dts = []

    def begin_control_step(self):
        self.current_callbacks = 0

    def observe(self, dt):
        value = float(dt)
        if not math.isclose(value, self.timing.physics_dt, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"scene.update dt={value} differs from requested physics_dt={self.timing.physics_dt}")
        self.current_callbacks += 1
        self.total_callbacks += 1
        if self.control_steps == 0:
            self.first_control_step_callback_dts.append(value)

    def end_control_step(self):
        if self.current_callbacks != self.timing.control_stride:
            raise RuntimeError(
                f"{self.current_callbacks} physics updates in a control step, expected {self.timing.control_stride}"
            )
        self.control_steps += 1

    def to_dict(self):
        return {
            "expected_physics_dt": self.timing.physics_dt,
            "expected_callbacks_per_control_step": self.timing.control_stride,
            "first_control_step_callback_dts": self.first_control_step_callback_dts,
            "total_callback_count": self.total_callbacks,
            "completed_control_steps": self.control_steps,
            "every_callback_dt_verified": True,
            "every_control_step_count_verified": True,
        }


@torch.no_grad()
def play(
    env,
    native_env,
    policy,
    offset: int = 0,
    max_steps: int | None = None,
    chunk: int = 256,
    settle: bool = True,
    log_every: int = 0,
):
    """Reset (evaluation mode: environment i plays clip ``(i + offset) % clips`` from its first frame) and step
    until every environment's episode has ended once, or ``max_steps``.

    Returns, on the CPU: ``states`` (T, E, S) before each step, ``actions`` (T, E, 29), ``last`` (E, S) the state
    after an environment's final step, ``length`` (E,) the steps until the episode ended, ``failed`` (E,) and
    ``clip`` (E,). The trajectory of environment e is ``states[:length[e], e]`` followed by ``last[e]``, driven by
    ``actions[:length[e], e]``.
    """
    command = native_env.command_manager.get_term("motion")
    capture = native_env.recorder_manager.get_term("transition")
    command.cfg.evaluation_clip_offset = offset
    E, device = native_env.num_envs, native_env.device
    obs, _ = env.reset()
    if settle:
        # Model changes (configs written at run time) are applied by the solver in the next step; take it now and
        # start the clips from a fresh reset.
        env.step(torch.zeros(E, 29, device=device))
        obs, _ = env.reset()
    S = capture.latest["s"].shape[1]
    clip = (torch.arange(E, device=device) + offset) % len(command.motion.names)
    # An episode lasts at most its clip's frames, plus a margin.
    T = int(command.motion.clip_len[clip].max().item()) + 2
    if max_steps is not None:
        T = min(T, max_steps)
    states = np.empty((T, E, S), dtype=np.float32)
    actions = np.empty((T, E, 29), dtype=np.float32)
    finished = torch.zeros(E, dtype=torch.bool, device=device)
    failed = torch.zeros_like(finished)
    length = torch.zeros(E, dtype=torch.long, device=device)
    last = torch.zeros(E, S, device=device)
    buf_s = torch.empty(chunk, E, S, device=device)
    buf_a = torch.empty(chunk, E, 29, device=device)
    t, started = 0, time.perf_counter()
    while not bool(finished.all()) and t < T:
        action = policy(obs["policy"], obs["goal"])
        obs, _, _, _, _ = env.step(action)
        tr = capture.latest
        buf_s[t % chunk] = tr["s"]
        buf_a[t % chunk] = tr["a"]
        alive = ~finished
        length += alive
        failed |= alive & tr["term"]
        ending = alive & tr["done"]
        last[ending] = tr["s1"][ending]
        finished |= tr["done"]
        t += 1
        if t % chunk == 0:
            states[t - chunk : t] = buf_s.cpu().numpy()
            actions[t - chunk : t] = buf_a.cpu().numpy()
        if log_every and t % log_every == 0:
            rate = t * E / (time.perf_counter() - started)
            print(f"[play] step {t}/{T}, {int(finished.sum())}/{E} finished, {rate:.0f} env-steps/s", flush=True)
    if t % chunk:
        n = t % chunk
        states[t - n : t] = buf_s[:n].cpu().numpy()
        actions[t - n : t] = buf_a[:n].cpu().numpy()
    open_ = ~finished
    last[open_] = capture.latest["s1"][open_]
    return {
        "states": states[:t],
        "actions": actions[:t],
        "last": last.cpu().numpy(),
        "length": length.cpu().numpy(),
        "failed": failed.cpu().numpy(),
        "clip": clip.cpu().numpy(),
        "seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def play_fine(
    env, native_env, policy, offset: int = 0, max_steps: int | None = None, log_every: int = 0, storage_dir=None
):
    """``play`` recording the state after every physics step (decimation > 1): ``states`` (T * k + 1, E, S) with
    row 0 the state after the reset, ``actions`` (T, E, 29) per control step, ``length`` (E,) in control steps. The
    trajectory of environment e has ``k * length[e] + 1`` states; its final rows are the state before the reset."""
    command = native_env.command_manager.get_term("motion")
    capture = native_env.recorder_manager.get_term("transition")
    command.cfg.evaluation_clip_offset = offset
    E, device, k = native_env.num_envs, native_env.device, native_env.cfg.decimation
    timing = PhysicsTiming(float(native_env.physics_dt), float(native_env.step_dt))
    trace = PhysicsStepTrace(timing)
    from .session import simulator_timing_evidence  # noqa: PLC0415

    actual_timing = simulator_timing_evidence(native_env, timing)
    robot = native_env.scene["robot"]

    def state():
        d = robot.data
        pose = d.root_link_pose_w.torch.clone()
        pose[:, :3] -= command.origins
        return torch.cat((pose, d.root_link_vel_w.torch, d.joint_pos.torch, d.joint_vel.torch), -1)

    obs, _ = env.reset()
    env.step(torch.zeros(E, 29, device=device))  # apply model changes, then start from a fresh reset
    obs, _ = env.reset()
    clip = (torch.arange(E, device=device) + offset) % len(command.motion.names)
    T = int(command.motion.clip_len[clip].max().item()) + 2
    if max_steps is not None:
        T = min(T, max_steps)
    S = capture.latest["s"].shape[1]
    if storage_dir is None:
        states = np.empty((T * k + 1, E, S), dtype=np.float32)
        actions = np.empty((T, E, 29), dtype=np.float32)
    else:
        storage_dir = Path(storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=False)
        states = np.lib.format.open_memmap(
            storage_dir / "states.npy", mode="w+", dtype=np.float32, shape=(T * k + 1, E, S)
        )
        actions = np.lib.format.open_memmap(storage_dir / "actions.npy", mode="w+", dtype=np.float32, shape=(T, E, 29))
    states[0] = state().cpu().numpy()
    sub = torch.empty(k, E, S, device=device)
    counter = {"i": 0}
    original = native_env.scene.update

    def update(dt):
        trace.observe(dt)
        original(dt)
        if counter["i"] < k:
            sub[counter["i"]] = state()
        counter["i"] += 1

    native_env.scene.update = update
    t, started = 0, time.perf_counter()

    def step(control, active):
        nonlocal obs
        action = policy(obs["policy"], obs["goal"])
        counter["i"] = 0
        trace.begin_control_step()
        obs, _, _, _, _ = env.step(action)
        trace.end_control_step()
        tr = capture.latest
        return {
            "states": sub.cpu().numpy(),
            "actions": action.float().cpu().numpy() if tr["a"] is None else tr["a"].cpu().numpy(),
            "done": tr["done"].cpu().numpy(),
            "failed": tr["term"].cpu().numpy(),
        }

    def write_step(control, packet, active, terminal, finite_states):
        states[control * k + 1 : (control + 1) * k + 1] = packet["states"]
        actions[control] = packet["actions"]
        completed = control + 1
        if storage_dir is not None and completed % 32 == 0:
            # Bound resident dirty pages without changing a simulation step or environment slot.
            for array in (states, actions):
                array.flush()
                if hasattr(array._mmap, "madvise"):
                    array._mmap.madvise(mmap.MADV_DONTNEED)
        if log_every and completed % log_every == 0:
            rate = completed * E / (time.perf_counter() - started)
            finished_count = int((~active | packet["done"]).sum())
            print(
                f"[play_fine] step {completed}/{T}, {finished_count}/{E} finished, {rate:.0f} env-steps/s", flush=True
            )

    try:
        collection_trace = collect_world_model_data(
            step,
            write_step,
            physics_dt=timing.physics_dt,
            control_dt=timing.control_dt,
            max_control_steps=T,
            num_envs=E,
        )
        t = collection_trace["control_steps"]
    finally:
        native_env.scene.update = original
    if storage_dir is not None:
        states.flush()
        actions.flush()
    return {
        "states": states[: t * k + 1],
        "actions": actions[:t],
        "length": np.asarray(collection_trace["length"], dtype=np.int64),
        "failed": np.asarray(collection_trace["failed"], dtype=bool),
        "clip": clip.cpu().numpy(),
        "substeps": k,
        "actual_timing": actual_timing,
        "physics_step_trace": trace.to_dict(),
        "collection_trace": collection_trace,
        "formal_collection_eligible": collection_trace["formal"],
        "seconds": time.perf_counter() - started,
    }
