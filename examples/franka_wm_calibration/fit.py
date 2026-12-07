# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep Franka fit, development and held-out episode state footprints disjoint."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _identity(data) -> dict:
    return {
        "corpus_sha256": data.corpus_sha256,
        "table_sha256": data.table_sha256,
        "episode_ids": [episode["episode_id"] for episode in data.episodes],
        "physics_dt": data.physics_dt,
        "control_dt": data.control_dt,
    }


def freeze_split(data, path, *, window=32, development_count=288, seed=0) -> dict:
    """Reserve whole development episodes before sampling any fit windows."""
    from .data import atomic_json  # noqa: PLC0415

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    counts = data.starts(window)
    heldout = [i for i, episode in enumerate(data.episodes) if episode["split"] == "heldout"]
    candidates = [i for i in range(len(counts)) if i not in heldout and counts[i] > 0]
    if not heldout or len(candidates) < 2:
        raise ValueError("Require held-out commands and distinct fit/development episodes")
    reserved = candidates[-min(4, max(1, len(candidates) // 4)) :]
    fitting = [i for i in candidates if i not in reserved]
    possible = np.asarray([(i, s) for i in reserved for s in range(0, int(counts[i]), window + 1)], dtype=np.int64)
    if development_count < 1 or len(possible) < development_count:
        raise ValueError("Insufficient disjoint windows in the development episodes")
    rng = np.random.default_rng(seed)
    development = possible[rng.choice(len(possible), development_count, replace=False)]
    development = development[np.lexsort((development[:, 1], development[:, 0]))]
    value = {
        "schema_version": 1,
        **_identity(data),
        "window": int(window),
        "seed": int(seed),
        "fit_episodes": fitting,
        "development_episodes": reserved,
        "heldout_episodes": heldout,
        "development_windows": development.tolist(),
        "development_count": int(development_count),
        "split_rule": "Entire episode state footprints are disjoint between fit, development and held-out sets",
        "frozen_before_identification": True,
    }
    atomic_json(path, value)
    return value


class FrozenSplit:
    """Map sampled fit ranks into complete, separately reserved source episodes."""

    def __init__(self, source, manifest, window):
        from .data import sha256_file  # noqa: PLC0415

        self.source, self.path = source, Path(manifest)
        self.sha256 = sha256_file(self.path)
        value = json.loads(self.path.read_text())
        if value.get("schema_version") != 1 or value.get("window") != window:
            raise ValueError("Wrong Franka split version/window")
        if any(value.get(key) != expected for key, expected in _identity(source).items()):
            raise ValueError("Frozen Franka split belongs to a different data view")
        self.window = window
        partitions = [value[key] for key in ("fit_episodes", "development_episodes", "heldout_episodes")]
        if any(
            not group or any(type(i) is not int or not 0 <= i < len(source.episodes) for i in group)
            for group in partitions
        ):
            raise ValueError("Invalid episode partition")
        if sum(map(len, partitions)) != len(set().union(*map(set, partitions))):
            raise ValueError("Franka fit/development/held-out episodes overlap")
        actual_heldout = [i for i, episode in enumerate(source.episodes) if episode["split"] == "heldout"]
        if partitions[2] != actual_heldout:
            raise ValueError("Frozen held-out commands differ from observed data")
        raw = np.asarray(value["development_windows"])
        if raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in "iu":
            raise ValueError("Development coordinates must be an integer (N,2) table")
        self.development = raw.astype(np.int64)
        counts = source.starts(window)
        if len(raw) != value["development_count"] or len(np.unique(raw, axis=0)) != len(raw):
            raise ValueError("Development coordinate count or uniqueness mismatch")
        if any(int(t) not in partitions[1] or not 0 <= s < counts[t] for t, s in raw):
            raise ValueError("Development coordinates escaped their reserved episodes")
        for t in partitions[1]:
            starts = np.sort(raw[raw[:, 0] == t, 1])
            if np.any(np.diff(starts) <= window):
                raise ValueError("Development state windows overlap")
        self.counts = np.where(np.isin(np.arange(len(counts)), partitions[0]), counts, 0)
        if self.counts.sum() <= 0:
            raise ValueError("No Franka fitting windows")

    def gather(self, trajectories, starts, window):
        """Load only windows from the reserved fitting episodes."""
        self.map_starts(trajectories, starts, window)
        return self.source.gather(trajectories, starts, window)

    def map_starts(self, trajectories, starts, window):
        """Validate source coordinates; whole-episode fit ranks need no remapping."""
        trajectories, starts = np.asarray(trajectories), np.asarray(starts)
        if (
            window != self.window
            or trajectories.shape != starts.shape
            or trajectories.dtype.kind not in "iu"
            or starts.dtype.kind not in "iu"
        ):
            raise ValueError("Invalid Franka fit coordinates/window")
        if np.any(trajectories < 0) or np.any(trajectories >= len(self.counts)):
            raise ValueError("Invalid Franka fit trajectory")
        if np.any(starts < 0) or np.any(starts >= self.counts[trajectories]):
            raise ValueError("A fit window overlaps development or held-out data")
        return starts

    def verify_unchanged(self):
        """Verify the source data and frozen split before publishing a fit."""
        from .data import sha256_file  # noqa: PLC0415

        self.source.verify_unchanged()
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Franka split changed during fitting")


def sample(fitting, batch, window, rng):
    """Draw uniformly over the complete reserved fit-window population."""
    if window != fitting.window or batch < 1:
        raise ValueError("Invalid Franka sample budget/window")
    cumulative = np.cumsum(fitting.counts)
    rank = rng.integers(int(cumulative[-1]), size=batch)
    trajectories = np.searchsorted(cumulative, rank, side="right")
    previous = np.r_[0, cumulative[:-1]][trajectories]
    return trajectories.astype(np.int64), (rank - previous).astype(np.int64)


def map_starts(fitting, trajectories, starts, window):
    """Forward the shared optimizer's source-coordinate validation hook."""
    return fitting.map_starts(trajectories, starts, window)


def dense_loss(model, data, trajectories, starts, theta, device, *, window=32, grad=False, chunk=512):
    """Sum normalized encoder position/velocity loss over time, then mean batch."""
    import torch  # noqa: PLC0415

    if not len(trajectories) or chunk < 1:
        raise ValueError("A nonempty Franka window batch is required")
    total = 0.0
    with torch.set_grad_enabled(grad):
        for first in range(0, len(trajectories), chunk):
            states, actions, _ = data.gather(trajectories[first : first + chunk], starts[first : first + chunk], window)
            states = torch.from_numpy(states).to(device)
            actions = torch.from_numpy(actions).to(device)
            prediction = model.rollout(states[:, 0], actions, theta.expand(len(states), -1))
            errors = model.sensor_errors(prediction, q_obs=states[:, 1:, :7], dq_obs=states[:, 1:, 7:]).sum(1)
            if grad:
                (errors.sum() / len(trajectories)).backward()
            total += float(errors.detach().sum())
    result = total / len(trajectories)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite Franka SysID loss")
    return result


def calibration_inputs(data, ideal, model, split_manifest, robot, device, settings, profile):
    """Prepare a fully encoder-observable case for the shared Tuning lifecycle."""
    from .data import Trajectories, sha256_file  # noqa: PLC0415
    from .params import DIM, Ideal  # noqa: PLC0415
    from .wm import load_world_model  # noqa: PLC0415

    observed = Trajectories(data, robot_ids=[str(robot)], load_theta=False, verify_files=True)
    if observed.manifest["kind"] != "target":
        raise ValueError("Franka identification requires blind target observations")
    if observed.manifest["protocol"].get("ideal_sha256") != sha256_file(ideal):
        raise ValueError("Franka Ideal differs from the target recording's frozen nominal plant")
    if not profile.get("adapter_options", {}).get("smoke", False):
        if observed.manifest.get("formal") is not True or len(observed.episodes) != 40:
            raise ValueError("Full Franka identification requires all 40 formal target episodes")
        if sum(episode["split"] == "heldout" for episode in observed.episodes) != 4:
            raise ValueError("Full Franka identification requires four held-out target commands")
    fitting = FrozenSplit(observed, split_manifest, settings["window"])
    if len(fitting.development) != profile["dataset"]["development_windows"]:
        raise ValueError("Franka development count differs from selected configuration")
    frozen = load_world_model(model, device, **profile["timing"])
    if frozen.theta_dim != DIM or frozen.out_norm.var.numel() != 14:
        raise ValueError("Franka requires theta77 and joint-state14 model outputs")
    if (observed.physics_dt, observed.control_dt) != (frozen.physics_dt, frozen.control_dt):
        raise ValueError("Franka recordings/model rates differ")
    if not np.isclose(frozen.floor_scale, profile["world_model"]["floor_scale"], rtol=0, atol=1e-12):
        raise ValueError("Franka model output floor differs from selected configuration")
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    return {
        "model": frozen.eval(),
        "data": observed,
        "fit": fitting,
        "windows": fitting.development,
        "initial": Ideal.load(ideal).theta().astype(np.float32),
        "paths": {
            "data_manifest": Path(data) / "manifest.json",
            "ideal": Path(ideal),
            "model": Path(model),
            "split_manifest": Path(split_manifest),
        },
        "dense_loss": dense_loss,
        "sample": sample,
        "map_starts": map_starts,
        "uses_privileged_window_initial_state": False,
        "sensor_observations_only": True,
        "reference_steps": list(range(1, settings["window"] + 1)),
        "data_identity": _identity(observed),
        "source_paths": sorted(Path(__file__).parent.glob("*.py")),
        "verify_unchanged": fitting.verify_unchanged,
    }
