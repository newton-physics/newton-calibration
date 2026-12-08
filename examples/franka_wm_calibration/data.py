# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fine-step, memory-mapped Franka trajectories with frozen file identities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

STATE_DIM, ACTION_DIM = 14, 7
PHYSICS_DT, CONTROL_DT, CONTROL_STRIDE = 0.002, 0.02, 10
SCHEMA_VERSION = 1


def sampling_timing(physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    """Validate positive physics/control periods [s] and return their stride."""
    physics_dt, control_dt = float(physics_dt), float(control_dt)
    if not np.isfinite([physics_dt, control_dt]).all() or min(physics_dt, control_dt) <= 0:
        raise ValueError("Physics/control timesteps must be finite and positive")
    ratio = control_dt / physics_dt
    stride = round(ratio)
    if stride < 1 or not np.isclose(ratio, stride, rtol=0, atol=1e-9):
        raise ValueError("Control timestep must be an integer multiple of physics timestep")
    return physics_dt, control_dt, stride


def timing_metadata(physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    """Describe the held target and recorded state/action timing [s]."""
    physics_dt, control_dt, stride = sampling_timing(physics_dt, control_dt)
    return {"physics_dt_s": physics_dt, "control_dt_s": control_dt, "action_stride": 1, "command_stride": stride}


def canonical_sha256(value):
    """Hash a JSON value using a deterministic finite-value encoding."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha256_file(path):
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for piece in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def atomic_json(path, value):
    """Write JSON atomically in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def source_identity(paths=None):
    """Record source file contents without machine-specific source paths."""
    paths = sorted(Path(__file__).parent.glob("*.py")) if paths is None else list(paths)
    return {Path(path).name: sha256_file(path) for path in paths}


def runtime_signature():
    """Record installed runtime versions without initializing a simulator."""
    result = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}
    for distribution in ("torch", "warp-lang", "newton", "newton-calibration"):
        try:
            result[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result[distribution] = None
    return result


def _inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Corpus file must remain within its directory")
    return path


def _timing(record, expected=None):
    timing = timing_metadata(record["physics_dt_s"], record["control_dt_s"])
    if any(record.get(key) != value for key, value in timing.items()):
        raise ValueError("Inconsistent corpus sampling metadata")
    if expected is not None and timing != expected:
        raise ValueError("Episode sampling metadata differs from corpus")
    return timing


class EpisodeWriter:
    """Stream a bounded episode to separate float32 NumPy files."""

    def __init__(self, root, episode_id, physics_steps, metadata):
        if not isinstance(physics_steps, int) or physics_steps < 1:
            raise ValueError("Episode capacity must be a positive integer")
        if not episode_id or Path(episode_id).name != episode_id:
            raise ValueError("Episode id must be a simple file name")
        self.root, self.episode_id, self.capacity = Path(root), episode_id, physics_steps
        self.metadata = dict(metadata)
        directory = self.root / "episodes"
        directory.mkdir(parents=True, exist_ok=True)
        self.paths = {name: directory / f"{episode_id}.{name}.npy" for name in ("states", "actions")}
        if any(path.exists() for path in self.paths.values()):
            raise FileExistsError(f"Episode already exists: {episode_id}")
        self.states = np.lib.format.open_memmap(
            self.paths["states"], mode="w+", dtype="float32", shape=(physics_steps + 1, STATE_DIM)
        )
        self.actions = np.lib.format.open_memmap(
            self.paths["actions"], mode="w+", dtype="float32", shape=(physics_steps, ACTION_DIM)
        )
        self.steps, self.started, self.finished = 0, False, False

    def start(self, state):
        """Record the initial encoder position [rad] and velocity [rad/s]."""
        state = np.asarray(state, dtype=np.float32)
        if self.started or state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("Initial state must be finite encoder q7,dq7 and written once")
        self.states[0], self.started = state, True

    def append(self, state, action):
        """Append one physics state and its held absolute encoder target [rad]."""
        state, action = np.asarray(state, dtype=np.float32), np.asarray(action, dtype=np.float32)
        if not self.started or self.finished or self.steps >= self.capacity:
            raise RuntimeError("Episode is not writable")
        if state.shape != (STATE_DIM,) or action.shape != (ACTION_DIM,):
            raise ValueError("Expected state14 and action7")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite simulation state/action")
        self.states[self.steps + 1], self.actions[self.steps] = state, action
        self.steps += 1

    def finish(self, *, failed=False, failure_reason=None):
        """Finalize the valid prefix, including an explicitly failed empty prefix."""
        if not self.started or self.finished or (self.steps == 0 and not failed):
            raise RuntimeError("Cannot finish an unstarted, finished or empty successful episode")
        for array in (self.states, self.actions):
            array.flush()
            array._mmap.close()
        self.finished = True
        record = {
            **self.metadata,
            "episode_id": self.episode_id,
            "steps": self.steps,
            "physics_steps": self.capacity,
            "failed": bool(failed),
            "failure_reason": failure_reason,
            **timing_metadata(),
            **{key: str(path.relative_to(self.root)) for key, path in self.paths.items()},
            "sha256": {key: sha256_file(path) for key, path in self.paths.items()},
        }
        atomic_json(self.root / "episodes" / f"{self.episode_id}.json", record)
        return record


class CorpusWriter:
    """Create a new corpus; target corpora cannot carry parameter supervision."""

    def __init__(self, root, *, kind, protocol, theta=None, config_ids=None):
        if kind not in ("wm", "target"):
            raise ValueError("Corpus kind must be wm or target")
        if kind == "target" and theta is not None:
            raise ValueError("Target corpus cannot expose hidden theta")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        if self.path.exists():
            raise FileExistsError("Collection requires a fresh corpus directory")
        self.manifest = {
            "version": SCHEMA_VERSION,
            "morphology": "franka",
            "kind": kind,
            "state_layout": "encoder_q7_dq7",
            "action_layout": "absolute_encoder_position_target7",
            **timing_metadata(),
            "protocol": protocol,
            "protocol_sha256": canonical_sha256(protocol),
            "episodes": [],
            "complete": False,
        }
        if theta is not None:
            theta = np.asarray(theta, dtype=np.float32)
            ids = list(range(len(theta))) if config_ids is None else list(map(int, config_ids))
            if theta.ndim != 2 or len(ids) != len(theta) or len(set(ids)) != len(ids):
                raise ValueError("WM theta needs a two-dimensional table and unique config ids")
            if not np.isfinite(theta).all() or np.any(np.abs(theta) > 1.000001):
                raise ValueError("WM theta must be finite normalized values")
            np.save(self.root / "theta_supervision.npy", theta, allow_pickle=False)
            self.manifest["parameter_supervision"] = {
                "path": "theta_supervision.npy",
                "config_ids": ids,
                "theta_dim": theta.shape[1],
                "sha256": sha256_file(self.root / "theta_supervision.npy"),
            }
        atomic_json(self.path, self.manifest)

    def add_episode(self, record):
        """Index a finalized episode and persist the incomplete manifest."""
        _timing(record, timing_metadata())
        if any(episode["episode_id"] == record["episode_id"] for episode in self.manifest["episodes"]):
            raise ValueError("Duplicate episode id")
        self.manifest["episodes"].append(record)
        self.manifest["episodes"].sort(key=lambda episode: episode["episode_id"])
        atomic_json(self.path, self.manifest)

    def finish(self, *, expected_episodes, formal=False):
        """Complete the index only when the declared episode count is present."""
        if not self.manifest["episodes"] or len(self.manifest["episodes"]) != expected_episodes:
            raise ValueError("Corpus episode count differs from its frozen plan")
        self.manifest.update(complete=True, formal=bool(formal))
        atomic_json(self.path, self.manifest)
        return {"manifest_sha256": sha256_file(self.path), "episodes": expected_episodes, "formal": bool(formal)}


class Trajectories:
    """Read selected fine-step episodes through a bounded memory-map cache."""

    def __init__(self, root, splits=None, *, robot_ids=None, load_theta=False, verify_files=False, preload=False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        manifest = self.manifest
        if manifest.get("version") != SCHEMA_VERSION or manifest.get("morphology") != "franka":
            raise ValueError("A versioned Franka corpus is required")
        if not manifest.get("complete"):
            raise ValueError("A completed Franka corpus is required")
        if manifest.get("protocol_sha256") != canonical_sha256(manifest["protocol"]):
            raise ValueError("Corpus protocol SHA mismatch")
        if manifest.get("state_layout") != "encoder_q7_dq7":
            raise ValueError("Franka state layout must be encoder_q7_dq7")
        if manifest.get("kind") not in ("wm", "target"):
            raise ValueError("Unknown corpus kind")
        if manifest["kind"] == "target" and "parameter_supervision" in manifest:
            raise ValueError("Target corpus must not expose true theta")
        self.timing = _timing(manifest)
        self.physics_dt, self.control_dt, self.control_stride = sampling_timing(
            self.timing["physics_dt_s"], self.timing["control_dt_s"]
        )
        self._verify_files = bool(verify_files)
        self.corpus_sha256 = sha256_file(self.root / "manifest.json")
        self.protocol_sha256 = manifest["protocol_sha256"]
        split_set = None if splits is None else {"dev" if s == "wm_dev" else s for s in splits}
        robot_set = None if robot_ids is None else set(map(int, robot_ids))
        self.episodes = []
        episode_ids = set()
        for record in manifest["episodes"]:
            _timing(record, self.timing)
            if record["episode_id"] in episode_ids:
                raise ValueError("Duplicate corpus episode id")
            episode_ids.add(record["episode_id"])
            if split_set is not None and record["split"] not in split_set:
                continue
            if robot_set is not None and int(record.get("robot_id", record["config_id"])) not in robot_set:
                continue
            if int(record["steps"]) < 0 or int(record["steps"]) > int(record["physics_steps"]):
                raise ValueError("Invalid episode valid prefix")
            self.episodes.append(record)
        self.config_ids = np.asarray([int(e["config_id"]) for e in self.episodes], dtype=np.int64)
        self.table = np.asarray(
            [(i, int(e["config_id"]), int(e["steps"])) for i, e in enumerate(self.episodes)], dtype=np.int64
        ).reshape(-1, 3)
        self.table_sha256 = hashlib.sha256(np.asarray(self.table, dtype="<i8").tobytes()).hexdigest()
        self.theta, self.theta_by_config = None, {}
        self._theta_path, self._theta_sha256 = None, None
        if load_theta:
            if manifest["kind"] != "wm" or "parameter_supervision" not in manifest:
                raise ValueError("Only WM corpora can load theta supervision")
            supervision = manifest["parameter_supervision"]
            self._theta_path = _inside(self.root, supervision["path"])
            self._theta_sha256 = supervision["sha256"]
            if sha256_file(self._theta_path) != self._theta_sha256:
                raise ValueError("WM theta supervision SHA mismatch")
            self.theta = np.array(np.load(self._theta_path, allow_pickle=False), dtype=np.float32)
            ids = supervision["config_ids"]
            if self.theta.ndim != 2 or self.theta.shape != (len(ids), int(supervision["theta_dim"])):
                raise ValueError("WM theta table dimensions differ from its manifest")
            if len(set(ids)) != len(ids) or not np.isfinite(self.theta).all() or np.any(np.abs(self.theta) > 1.000001):
                raise ValueError("Invalid WM theta supervision")
            self.theta_by_config = {int(config): row for row, config in enumerate(ids)}
            if any(int(config) not in self.theta_by_config for config in self.config_ids):
                raise ValueError("Episode configuration has no theta supervision")
        self.data_sha256 = canonical_sha256(
            {"manifest": self.corpus_sha256, "table": self.table_sha256, "theta": self._theta_sha256}
        )
        self._cache = OrderedDict()
        self._preloaded_states = None
        self._preloaded_actions = None
        self._preloaded_list = None
        if verify_files:
            self._verify_arrays()
        if preload and self.episodes:
            self._preload_arrays()

    def _verify_arrays(self):
        for episode in self.episodes:
            for name in ("states", "actions"):
                if sha256_file(_inside(self.root, episode[name])) != episode["sha256"][name]:
                    raise ValueError(f"Corpus array SHA mismatch: {episode['episode_id']} {name}")

    def _validate_episode_arrays(self, record, states, actions):
        if states.shape != (int(record["physics_steps"]) + 1, STATE_DIM):
            raise ValueError("Episode states must have allocated shape (physics_steps+1,14)")
        if actions.shape != (int(record["physics_steps"]), ACTION_DIM):
            raise ValueError("Episode actions must have allocated shape (physics_steps,7)")
        if states.dtype != np.float32 or actions.dtype != np.float32:
            raise ValueError("Corpus arrays must use float32")

    def _preload_arrays(self):
        """Load selected episode arrays into immutable memory for lock-free sampling."""
        capacities = {int(record["physics_steps"]) for record in self.episodes}
        if len(capacities) == 1:
            capacity = next(iter(capacities))
            all_states = np.empty((len(self.episodes), capacity + 1, STATE_DIM), dtype=np.float32)
            all_actions = np.empty((len(self.episodes), capacity, ACTION_DIM), dtype=np.float32)
            for index, record in enumerate(self.episodes):
                states = np.load(_inside(self.root, record["states"]), allow_pickle=False)
                actions = np.load(_inside(self.root, record["actions"]), allow_pickle=False)
                self._validate_episode_arrays(record, states, actions)
                all_states[index] = states
                all_actions[index] = actions
            all_states.setflags(write=False)
            all_actions.setflags(write=False)
            self._preloaded_states = all_states
            self._preloaded_actions = all_actions
            return
        loaded = []
        for record in self.episodes:
            states = np.load(_inside(self.root, record["states"]), allow_pickle=False)
            actions = np.load(_inside(self.root, record["actions"]), allow_pickle=False)
            self._validate_episode_arrays(record, states, actions)
            states.setflags(write=False)
            actions.setflags(write=False)
            loaded.append((states, actions))
        self._preloaded_list = loaded

    def _arrays(self, trajectory):
        trajectory = int(trajectory)
        if trajectory in self._cache:
            self._cache.move_to_end(trajectory)
            return self._cache[trajectory]
        record = self.episodes[trajectory]
        states, actions = (
            np.load(_inside(self.root, record[name]), mmap_mode="r", allow_pickle=False)
            for name in ("states", "actions")
        )
        self._validate_episode_arrays(record, states, actions)
        self._cache[trajectory] = states, actions
        if len(self._cache) > 32:
            self._cache.popitem(last=False)
        return states, actions

    def starts(self, W):
        """Return the number of legal fine-step windows in each selected episode."""
        if not isinstance(W, (int, np.integer)) or W < 1:
            raise ValueError("Positive integer rollout window required")
        return np.maximum(self.table[:, 2] - W + 1, 0)

    def gather(self, traj, start, W):
        """Gather contiguous states [B,W+1,14], actions [B,W,7] and config ids."""
        traj, start = np.asarray(traj, dtype=np.int64), np.asarray(start, dtype=np.int64)
        counts = self.starts(W)
        if traj.shape != start.shape or traj.ndim != 1 or np.any(traj < 0) or np.any(traj >= len(self.episodes)):
            raise ValueError("Invalid trajectory/start indices")
        if np.any(start < 0) or np.any(start >= counts[traj]):
            raise ValueError("Window start out of range")
        if self._preloaded_states is not None:
            states = np.ascontiguousarray(self._preloaded_states[traj[:, None], start[:, None] + np.arange(W + 1)])
            actions = np.ascontiguousarray(self._preloaded_actions[traj[:, None], start[:, None] + np.arange(W)])
            return states, actions, np.ascontiguousarray(self.config_ids[traj])
        states = np.empty((len(traj), W + 1, STATE_DIM), dtype=np.float32)
        actions = np.empty((len(traj), W, ACTION_DIM), dtype=np.float32)
        for trajectory in np.unique(traj):
            mask = traj == trajectory
            state, action = (
                self._preloaded_list[int(trajectory)] if self._preloaded_list is not None else self._arrays(trajectory)
            )
            rows = start[mask, None]
            states[mask] = state[rows + np.arange(W + 1)]
            actions[mask] = action[rows + np.arange(W)]
        return states, actions, np.ascontiguousarray(self.config_ids[traj])

    def sample(self, batch, W, rng):
        """Sample uniformly from all legal fine-step windows."""
        counts = self.starts(W)
        cumulative = np.cumsum(counts)
        if batch < 1 or not len(cumulative) or cumulative[-1] == 0:
            raise ValueError("No legal positive-size batch")
        rank = rng.integers(cumulative[-1], size=batch)
        traj = np.searchsorted(cumulative, rank, side="right")
        starts = rank - (cumulative[traj] - counts[traj])
        return self.gather(traj, starts, W)

    def windows(self, horizon, stride=None):
        """Enumerate trajectory/start rows without crossing episode boundaries."""
        stride = horizon if stride is None else stride
        if not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("Window stride must be a positive integer")
        return np.asarray(
            [(t, start) for t, count in enumerate(self.starts(horizon)) for start in range(0, int(count), stride)],
            dtype=np.int64,
        ).reshape(-1, 2)

    def theta_indices(self, config_ids):
        """Resolve configuration ids to rows of the WM supervision table."""
        if self.theta is None:
            raise ValueError("This dataset has no accessible parameter supervision")
        return np.asarray([self.theta_by_config[int(config)] for config in config_ids], dtype=np.int64)

    def load_batch(self, traj, start, *, W):
        """Return initial state, fine actions and aligned fine-step references."""
        states, actions, configs = self.gather(traj, start, W)
        return SimpleNamespace(
            state0=np.ascontiguousarray(states[:, 0]),
            fine_actions=actions,
            references=np.ascontiguousarray(states[:, 1:]),
            reference_steps=tuple(range(1, W + 1)),
            config_ids=configs,
        )

    def verify_unchanged(self):
        """Recheck the manifest and requested array/table content identities."""
        if sha256_file(self.root / "manifest.json") != self.corpus_sha256:
            raise ValueError("Corpus manifest changed during work")
        if self._theta_path is not None and sha256_file(self._theta_path) != self._theta_sha256:
            raise ValueError("WM theta supervision changed during work")
        if self._verify_files:
            self._verify_arrays()
