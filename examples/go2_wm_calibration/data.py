# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional scientific imports at execution boundaries.

"""Versioned mmap Go2 trajectories, bounded-memory writes and frozen identities.

``manifest.json`` is a small index; each episode has separate .npy arrays.
States/actions follow the manifest physics timestep, commands the control timestep. Unknown target theta is never
loaded by this module: only a corpus explicitly marked ``kind=wm`` may expose
the parameter-supervision table.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import mmap
import os
import platform
import re
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .params import NJ

ACTION_DIM, STATE_DIM = NJ, 13 + 2 * NJ

SCHEMA_VERSION = 1
PHYSICS_DT = 0.002
CONTROL_DT = 0.02
CONTROL_STRIDE = 10


def sampling_timing(physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    """Validate fine/control timing; 500 Hz recording and 50 Hz control defaults."""
    physics_dt, control_dt = float(physics_dt), float(control_dt)
    if not np.isfinite([physics_dt, control_dt]).all() or physics_dt <= 0 or control_dt <= 0:
        raise ValueError("Physics/control timesteps must be finite and positive")
    ratio = control_dt / physics_dt
    stride = int(round(ratio))
    if stride < 1 or not np.isclose(ratio, stride, rtol=0, atol=1e-9):
        raise ValueError("Control timestep must be an integer multiple of physics timestep")
    return physics_dt, control_dt, stride


def timing_metadata(physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
    physics_dt, control_dt, stride = sampling_timing(physics_dt, control_dt)
    return {"physics_dt_s": physics_dt, "control_dt_s": control_dt, "action_stride": 1, "command_stride": stride}


def validate_timing_metadata(record, expected=None):
    """Require a self-consistent fine-step corpus/episode sampling contract."""
    timing = timing_metadata(record["physics_dt_s"], record["control_dt_s"])
    if any(record.get(key) != value for key, value in timing.items()):
        raise ValueError("Inconsistent corpus/episode timestep or sample stride")
    if expected is not None and any(timing[key] != expected[key] for key in timing):
        raise ValueError("Episode timestep or sample stride differs from corpus")
    return timing


def canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for piece in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def source_identity(paths=None):
    paths = list(paths) if paths is not None else sorted(Path(__file__).parent.glob("*.py"))
    return {Path(p).name: sha256_file(p) for p in paths}


def runtime_signature():
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Corpus paths must remain inside corpus directory")
    return path


class EpisodeWriter:
    """One fixed-capacity episode; only one step/chunk need reside in RAM.

    Call ``start(flat37)``, then append at most ``physics_steps`` transitions.
    ``command`` is supplied only at control boundaries. Early terminal
    episodes retain their allocated disk capacity and record their valid prefix.
    """

    def __init__(self, root, episode_id, physics_steps, metadata, *, physics_dt=PHYSICS_DT, control_dt=CONTROL_DT):
        self.physics_dt, self.control_dt, self.control_stride = sampling_timing(physics_dt, control_dt)
        self.timing = timing_metadata(self.physics_dt, self.control_dt)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(episode_id)):
            raise ValueError("Episode id must be a simple unique filename stem")
        if physics_steps <= 0 or physics_steps % self.control_stride:
            raise ValueError("Episode physics_steps must be a positive multiple of control stride")
        self.root, self.episode_id = Path(root), str(episode_id)
        self.capacity, self.metadata = int(physics_steps), dict(metadata)
        if any(k in self.metadata for k in ("theta", "theta_true", "truth_theta", "theta_path")):
            raise ValueError("Keep true target parameters outside observable episode metadata")
        self.directory = self.root / "episodes"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.paths = {name: self.directory / f"{episode_id}.{name}.npy" for name in ("states", "actions", "commands")}
        if any(p.exists() for p in self.paths.values()):
            raise FileExistsError(f"Episode already exists: {episode_id}")
        self.states = np.lib.format.open_memmap(
            self.paths["states"], mode="w+", dtype="float32", shape=(physics_steps + 1, STATE_DIM)
        )
        self.actions = np.lib.format.open_memmap(
            self.paths["actions"], mode="w+", dtype="float32", shape=(physics_steps, ACTION_DIM)
        )
        self.commands = np.lib.format.open_memmap(
            self.paths["commands"], mode="w+", dtype="float32", shape=(physics_steps // self.control_stride, 3)
        )
        self.steps, self.started, self.finished = 0, False, False
        self.started_at = time.perf_counter()

    def start(self, state):
        if self.started:
            raise RuntimeError("Episode already started")
        value = np.asarray(state, dtype=np.float32)
        if value.shape != (STATE_DIM,) or not np.isfinite(value).all():
            raise ValueError("Initial state must be finite flat37")
        if abs(float(np.linalg.norm(value[3:7])) - 1) > 1e-3:
            raise ValueError("Initial quaternion must be normalized xyzw")
        self.states[0] = value
        self.started = True

    def append(self, next_state, action, command=None):
        if not self.started or self.finished or self.steps >= self.capacity:
            raise RuntimeError("Episode not started or capacity exceeded")
        state, action = np.asarray(next_state, dtype=np.float32), np.asarray(action, dtype=np.float32)
        if state.shape != (STATE_DIM,) or action.shape != (ACTION_DIM,):
            raise ValueError("Invalid state/action shapes")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite simulation output")
        if abs(float(np.linalg.norm(state[3:7])) - 1) > 1e-3:
            raise ValueError("State quaternion must be normalized xyzw")
        if self.steps % self.control_stride == 0:
            command = np.asarray(command, dtype=np.float32)
            if command.shape != (3,) or not np.isfinite(command).all():
                raise ValueError("A finite command3 is required at each control boundary")
            self.commands[self.steps // self.control_stride] = command
        elif command is not None:
            raise ValueError("Commands are stored only at control boundaries")
        self.states[self.steps + 1], self.actions[self.steps] = state, action
        self.steps += 1

    def finish(self, *, failed=False, failure_reason=None, timing=None):
        if not self.started or not self.steps or self.finished:
            raise RuntimeError("Cannot finish an empty episode")
        for array in (self.states, self.actions, self.commands):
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
            **self.timing,
            **{key: str(path.relative_to(self.root)) for key, path in self.paths.items()},
            "sha256": {key: sha256_file(path) for key, path in self.paths.items()},
            "timing": timing
            if timing is not None
            else {"write_and_sim_seconds": time.perf_counter() - self.started_at},
        }
        atomic_json(self.directory / f"{self.episode_id}.json", record)
        return record


class CorpusWriter:
    def __init__(
        self, root, *, kind, protocol, theta=None, config_ids=None, physics_dt=PHYSICS_DT, control_dt=CONTROL_DT
    ):
        self.timing = timing_metadata(physics_dt, control_dt)
        if kind not in ("wm", "target"):
            raise ValueError("Corpus kind must be wm or target")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path, self.lock_path = self.root / "manifest.json", self.root / ".manifest.lock"
        if kind == "target" and theta is not None:
            raise ValueError("Target corpus cannot include hidden parameter supervision")
        with self._lock():
            if self.path.exists():
                manifest = json.loads(self.path.read_text())
                if manifest["kind"] != kind or manifest["protocol_sha256"] != canonical_sha256(protocol):
                    raise ValueError("Existing corpus kind/protocol differs")
                validate_timing_metadata(manifest, self.timing)
            else:
                manifest = {
                    "version": SCHEMA_VERSION,
                    "morphology": "go2",
                    "kind": kind,
                    "state_layout": "p3_quat_xyzw4_world_link_v3_world_w3_encoder_q12_dq12",
                    **self.timing,
                    "protocol": protocol,
                    "protocol_sha256": canonical_sha256(protocol),
                    "episodes": [],
                }
                if theta is not None:
                    theta = np.asarray(theta, dtype=np.float32)
                    ids = list(range(len(theta))) if config_ids is None else list(config_ids)
                    if theta.ndim != 2 or len(ids) != len(theta) or len(set(ids)) != len(ids):
                        raise ValueError("WM theta requires unique matching config ids")
                    if not np.isfinite(theta).all() or np.any(np.abs(theta) > 1 + 1e-6):
                        raise ValueError("WM theta must be finite normalized values")
                    np.save(self.root / "theta_supervision.npy", theta, allow_pickle=False)
                    manifest["parameter_supervision"] = {
                        "path": "theta_supervision.npy",
                        "config_ids": ids,
                        "sha256": sha256_file(self.root / "theta_supervision.npy"),
                        "theta_dim": theta.shape[1],
                    }
                atomic_json(self.path, manifest)

    @contextmanager
    def _lock(self):
        with self.lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def add_episode(self, record):
        with self._lock():
            manifest = json.loads(self.path.read_text())
            validate_timing_metadata(record, self.timing)
            if any(e["episode_id"] == record["episode_id"] for e in manifest["episodes"]):
                raise ValueError("Duplicate episode id")
            manifest["episodes"].append(record)
            manifest["episodes"].sort(key=lambda e: e["episode_id"])
            manifest.pop("complete", None)
            atomic_json(self.path, manifest)

    def finish(self, *, expected_episodes=None):
        with self._lock():
            manifest = json.loads(self.path.read_text())
            if not manifest["episodes"]:
                raise ValueError("Cannot complete an empty corpus")
            if expected_episodes is not None and len(manifest["episodes"]) != expected_episodes:
                raise ValueError("Corpus episode count does not match collection plan")
            manifest["complete"] = True
            atomic_json(self.path, manifest)
        return {"manifest_sha256": sha256_file(self.path), "episodes": len(manifest["episodes"])}


def merge_corpora(root, shard_roots, *, verify_files=False):
    """Index completed child shards without copying any .npy data.

    All WM shards must reference the same global, identically ordered theta
    table. Each shard keeps its collection receipt/protocol; the master binds
    all shard manifest hashes and reuses the first shard's theta file. Sources
    must be descendants of the master root so relocation remains self-contained.
    """
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Merged manifest already exists")
    paths = sorted({Path(p).resolve() for p in shard_roots})
    if not paths or any(p == root or not p.is_relative_to(root) for p in paths):
        raise ValueError("Merge sources must be distinct child shard directories")
    manifests = []
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("version") != 1 or manifest.get("morphology") != "go2" or not manifest.get("complete"):
            raise ValueError("Only completed Go2 shards can be merged")
        if canonical_sha256(manifest["protocol"]) != manifest.get("protocol_sha256"):
            raise ValueError("Shard protocol SHA mismatch")
        manifests.append(manifest)
    first = manifests[0]
    for manifest in manifests[1:]:
        for key in ("kind", "state_layout", "physics_dt_s", "control_dt_s", "action_stride", "command_stride"):
            if manifest.get(key) != first.get(key):
                raise ValueError(f"Shard {key} differs")
        for key in (
            "experiment_protocol_sha256",
            "config_generation_sha256",
            "policy_sha256",
            "policy_contract",
            "source_identity",
            "runtime",
            "formal",
        ):
            if manifest["protocol"].get(key) != first["protocol"].get(key):
                raise ValueError(f"Shard collection {key} differs")
    master = {
        key: first[key]
        for key in (
            "version",
            "morphology",
            "kind",
            "state_layout",
            "physics_dt_s",
            "control_dt_s",
            "action_stride",
            "command_stride",
        )
    }
    protocol = {
        "type": "go2_mmap_shard_merge",
        "experiment": first["protocol"].get("experiment"),
        "experiment_protocol_sha256": first["protocol"].get("experiment_protocol_sha256"),
        "formal": first["protocol"].get("formal"),
        "shards": [
            {
                "path": str(path.relative_to(root)),
                "manifest_sha256": sha256_file(path / "manifest.json"),
                "protocol_sha256": manifest["protocol_sha256"],
            }
            for path, manifest in zip(paths, manifests, strict=False)
        ],
    }
    master.update(protocol=protocol, protocol_sha256=canonical_sha256(protocol), episodes=[])
    if first["kind"] == "wm":
        supervision = dict(first["parameter_supervision"])
        for manifest in manifests[1:]:
            other = manifest.get("parameter_supervision", {})
            if any(other.get(key) != supervision.get(key) for key in ("sha256", "config_ids", "theta_dim")):
                raise ValueError("WM shards must share one exact global theta table and config-id ordering")
        theta_path = _inside(paths[0], supervision["path"])
        if sha256_file(theta_path) != supervision["sha256"]:
            raise ValueError("WM supervision SHA mismatch while merging")
        supervision["path"] = str(theta_path.relative_to(root))
        master["parameter_supervision"] = supervision
    elif any("parameter_supervision" in manifest for manifest in manifests):
        raise ValueError("Target shards cannot expose parameter supervision")
    names = set()
    for path, manifest in zip(paths, manifests, strict=False):
        for original in manifest["episodes"]:
            record = dict(original)
            if record["episode_id"] in names:
                raise ValueError("Duplicate episode id across shards")
            names.add(record["episode_id"])
            for key in ("states", "actions", "commands"):
                file_path = _inside(path, record[key])
                if not file_path.is_file():
                    raise FileNotFoundError(file_path)
                if verify_files and sha256_file(file_path) != record["sha256"][key]:
                    raise ValueError("Episode SHA mismatch while merging")
                record[key] = str(file_path.relative_to(root))
            master["episodes"].append(record)
    if not names:
        raise ValueError("Cannot merge empty shards")
    master["episodes"].sort(key=lambda e: e["episode_id"])
    master["complete"] = True
    atomic_json(root / "manifest.json", master)
    receipt = {
        "status": "complete",
        "kind": first["kind"],
        "operation": "merge_without_array_copy",
        "manifest_sha256": sha256_file(root / "manifest.json"),
        "episodes": len(names),
        "protocol_sha256": master["protocol_sha256"],
        "shards": protocol["shards"],
    }
    atomic_json(root / "complete.json", receipt)
    return receipt


class Trajectories:
    def __init__(
        self,
        root,
        splits=None,
        *,
        robot_ids=None,
        command_ids=None,
        load_theta=False,
        verify_files=False,
        max_open_episodes=32,
    ):
        self.root = Path(root)
        self._verify_files = bool(verify_files)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        manifest = self.manifest
        if manifest.get("version") != 1 or manifest.get("morphology") != "go2" or not manifest.get("complete"):
            raise ValueError("A completed versioned Go2 corpus is required")
        if manifest.get("protocol_sha256") != canonical_sha256(manifest["protocol"]):
            raise ValueError("Corpus protocol SHA mismatch")
        self.timing = validate_timing_metadata(manifest)
        self.physics_dt, self.control_dt, self.control_stride = sampling_timing(
            self.timing["physics_dt_s"], self.timing["control_dt_s"]
        )
        if manifest["kind"] == "target" and "parameter_supervision" in manifest:
            raise ValueError("Target corpus must not expose true theta")
        self.corpus_sha256 = sha256_file(self.root / "manifest.json")
        self.protocol_sha256 = manifest["protocol_sha256"]
        self.config_keys = sorted({str(e.get("config_id", e.get("robot_id", 0))) for e in manifest["episodes"]})
        self.config_indices = {key: i for i, key in enumerate(self.config_keys)}
        self.theta, self.theta_by_config = None, {}
        if load_theta:
            if manifest["kind"] != "wm" or "parameter_supervision" not in manifest:
                raise ValueError("Only WM training corpus can load theta supervision")
            import torch

            supervision = manifest["parameter_supervision"]
            path = _inside(self.root, supervision["path"])
            if sha256_file(path) != supervision["sha256"]:
                raise ValueError("WM theta supervision SHA mismatch")
            self.theta = torch.from_numpy(np.array(np.load(path, allow_pickle=False), dtype=np.float32))
            self.theta_by_config = {
                self.config_indices[str(c)]: i
                for i, c in enumerate(supervision["config_ids"])
                if str(c) in self.config_indices
            }
        self.episodes, self.rows = [], []
        self.command_names = sorted({str(e.get("command_id", "0")) for e in manifest["episodes"]})
        self.command_indices = {name: i for i, name in enumerate(self.command_names)}
        for record in manifest["episodes"]:
            validate_timing_metadata(record, self.timing)
            if splits is not None and record.get("split") not in splits:
                continue
            if robot_ids is not None and str(record.get("robot_id")) not in set(map(str, robot_ids)):
                continue
            if command_ids is not None and str(record.get("command_id")) not in set(map(str, command_ids)):
                continue
            if verify_files:
                for name in ("states", "actions", "commands"):
                    if sha256_file(_inside(self.root, record[name])) != record["sha256"][name]:
                        raise ValueError(f"Corrupt {name} for {record['episode_id']}")
            config = self.config_indices[str(record.get("config_id", record.get("robot_id", 0)))]
            if load_theta and config not in self.theta_by_config:
                raise ValueError("Episode config missing WM supervision")
            self.episodes.append(record)
            self.rows.append(
                (
                    len(self.episodes) - 1,
                    config,
                    self.command_indices[str(record.get("command_id", "0"))],
                    0,
                    int(record["steps"]) + 1,
                    int(record.get("failed", False)),
                )
            )
        self.table = np.asarray(self.rows, dtype=np.int64).reshape(-1, 6)
        self.table_sha256 = hashlib.sha256(np.asarray(self.table, dtype="<i8").tobytes()).hexdigest()
        self._cache, self._cache_limit = OrderedDict(), int(max_open_episodes)
        if not self._cache_limit > 0:
            raise ValueError("max_open_episodes must be positive")

    def _arrays(self, trajectory):
        trajectory = int(trajectory)
        if trajectory in self._cache:
            self._cache.move_to_end(trajectory)
            return self._cache[trajectory]
        record = self.episodes[trajectory]
        arrays = tuple(
            np.load(_inside(self.root, record[name]), mmap_mode="r", allow_pickle=False)
            for name in ("states", "actions")
        )
        if arrays[0].shape[1:] != (37,) or arrays[1].shape[1:] != (12,):
            raise ValueError("Corpus state/action dimensions differ from flat37/action12")
        if any(array.dtype != np.float32 for array in arrays):
            raise ValueError("Corpus requires float32 state/action arrays")
        if len(arrays[0]) < record["steps"] + 1 or len(arrays[1]) < record["steps"]:
            raise ValueError("Episode valid prefix exceeds allocated arrays")
        for array in arrays:
            if hasattr(array._mmap, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                array._mmap.madvise(mmap.MADV_RANDOM)
        self._cache[trajectory] = arrays
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)
        return arrays

    def starts(self, W):
        if W < 1:
            raise ValueError("Positive rollout window required")
        return np.maximum(self.table[:, 4] - W, 0)

    def gather(self, traj, start, W):
        traj, start = np.asarray(traj, dtype=np.int64), np.asarray(start, dtype=np.int64)
        if traj.shape != start.shape or traj.ndim != 1 or np.any(traj < 0) or np.any(traj >= len(self.table)):
            raise ValueError("Invalid trajectory/start indices")
        if np.any(start < 0) or np.any(start >= self.starts(W)[traj]):
            raise ValueError("Window start out of range")
        states = np.empty((len(traj), W + 1, STATE_DIM), dtype=np.float32)
        actions = np.empty((len(traj), W, ACTION_DIM), dtype=np.float32)
        for t in np.unique(traj):
            mask = traj == t
            s, a = self._arrays(t)
            rows = start[mask, None]
            states[mask] = s[rows + np.arange(W + 1)]
            actions[mask] = a[rows + np.arange(W)]
        return states, actions, self.table[traj, 1]

    def theta_indices(self, config_ids):
        if self.theta is None:
            raise ValueError("This dataset has no accessible parameter supervision")
        return np.asarray([self.theta_by_config[int(c)] for c in config_ids], dtype=np.int64)

    def sample(self, B, W, rng):
        counts = self.starts(W)
        cumulative = np.cumsum(counts)
        if B <= 0 or not len(cumulative) or cumulative[-1] == 0:
            raise ValueError("No legal positive-size batch")
        rank = rng.integers(cumulative[-1], size=B)
        traj = np.searchsorted(cumulative, rank, side="right")
        start = rank - (cumulative[traj] - counts[traj])
        return self.gather(traj, start, W)

    def windows(self, W, stride=None):
        stride = W if stride is None else stride
        if stride < 1:
            raise ValueError("Window stride must be positive")
        return np.asarray(
            [(t, start) for t, n in enumerate(self.starts(W)) for start in range(0, int(n), stride)], dtype=np.int64
        ).reshape(-1, 2)

    def verify_unchanged(self):
        if sha256_file(self.root / "manifest.json") != self.corpus_sha256:
            raise ValueError("Corpus manifest changed during work")
        if self._verify_files:
            for record in self.episodes:
                for name in ("states", "actions", "commands"):
                    if sha256_file(_inside(self.root, record[name])) != record["sha256"][name]:
                        raise ValueError(f"Corpus array changed during work: {record['episode_id']} {name}")
