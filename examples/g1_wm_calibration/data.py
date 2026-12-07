# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native 500 Hz state/action shards and fixed, disjoint SysID sampling plans.

States retain the complete privileged simulator state71. Actions are stored at
500 Hz with ten identical rows for every 50 Hz command; the terminal row is
zero and has no outgoing transition. Imported arrays require an explicit timing
provenance record. A missing timestamp is never interpreted as 2 ms evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .artifacts import read_json, sha256_file, write_json
from .parameters import DIM

__all__ = [
    "DenseBatch",
    "DenseTiming",
    "DenseTrajectories",
    "FitCandidates",
    "development_windows",
    "import_legacy_dataset",
    "prepare_manifests",
    "stratified",
]

_COLLECTION_KIND = "g1_wm_dense500_collection"
_IMPORT_KIND = "g1_wm_dense500_legacy_import"


@dataclass(frozen=True)
class DenseTiming:
    """Fixed 2 ms recording/physics and 20 ms zero-order-held controls [s]."""

    physics_dt: float = 0.002
    recording_dt: float = 0.002
    control_dt: float = 0.02

    def __post_init__(self):
        for name, expected in (("physics_dt", 0.002), ("recording_dt", 0.002), ("control_dt", 0.02)):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Dense observations require 2 ms physics/recording and 20 ms controls")

    @property
    def observation_dt(self):
        return self.recording_dt

    @property
    def steps_per_control(self):
        return 10

    def required_action_intervals(self, integration_steps=32):
        if (
            isinstance(integration_steps, bool)
            or not isinstance(integration_steps, (int, np.integer))
            or integration_steps < 1
        ):
            raise ValueError("Window must be a positive integer")
        return int(integration_steps)

    def reference_steps(self, integration_steps=32):
        return tuple(range(1, self.required_action_intervals(integration_steps) + 1))

    def to_dict(self):
        return {
            "physics_dt": 0.002,
            "recording_dt": 0.002,
            "observation_dt": 0.002,
            "source_physics_dt": 0.002,
            "control_dt": 0.02,
            "physics_hz": 500,
            "recording_hz": 500,
            "control_hz": 50,
            "control_stride": 10,
            "solver_substeps": 1,
            "observation_interpolation": False,
        }


def _verify_timing(record):
    timing = record.get("timing", record)
    physics = timing.get("physics_dt", timing.get("simulation_dt", timing.get("source_physics_dt")))
    recording = timing.get("recording_dt", timing.get("observation_dt"))
    control = timing.get("control_dt")
    if any(value is None for value in (physics, recording, control)):
        raise ValueError("Explicit physics_dt, recording_dt, and control_dt provenance is required")
    DenseTiming(physics, recording, control)
    for key in ("simulation_dt", "observation_dt", "source_physics_dt"):
        if key in timing and (
            isinstance(timing[key], bool) or not math.isclose(timing[key], 0.002, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError(f"Unexpected {key}: native 2 ms data is required")
    for key in ("control_stride", "steps_per_control", "observations_per_control"):
        if key in timing and timing[key] != 10:
            raise ValueError("50 Hz commands must hold for exactly ten 500 Hz rows")
    if timing.get("observation_interpolation", False) is not False:
        raise ValueError("Interpolated observations are not accepted")
    if timing.get("solver_substeps", 1) != 1:
        raise ValueError("Expected a single solver step per recorded 2 ms transition")


@dataclass(frozen=True)
class DenseBatch:
    """Initial state71, fine action29 rows, and their endpoint state71 references."""

    state0: np.ndarray
    fine_actions: np.ndarray
    references: np.ndarray
    reference_steps: tuple[int, ...]
    config_ids: np.ndarray
    observation_start_phase: np.ndarray


def _validate_arrays(states, actions, index, config_count):
    if states.dtype != np.float32 or states.ndim != 2 or states.shape[1] != 71:
        raise ValueError("states.npy must be a flat float32 (N,71) array")
    if actions.dtype != np.float32 or actions.shape != (len(states), 29):
        raise ValueError("actions.npy must be a flat float32 (N,29) array")
    if index.ndim != 2 or index.shape[1] != 6 or not np.issubdtype(index.dtype, np.integer) or not len(index):
        raise ValueError("index.npy requires six integer columns and at least one trajectory")
    cursor = 0
    for config, clip, raw_first, raw_length, failed, _ in index:
        first, length = int(raw_first), int(raw_length)
        if config < 0 or config >= config_count or clip < 0 or failed not in (0, 1):
            raise ValueError("Invalid config, clip, or failure flag in trajectory index")
        if first != cursor or length < 11 or (length - 1) % 10 or first + length > len(states):
            raise ValueError("Trajectories must exactly cover arrays and end on complete control boundaries")
        if np.any(actions[first + length - 1] != 0):
            raise ValueError("The terminal action row must be zero")
        # Chunking bounds temporary memory for long training trajectories.
        for start in range(first, first + length - 1, 100_000):
            stop = min(start + 100_000, first + length - 1)
            held = np.asarray(actions[start:stop]).reshape(-1, 10, 29)
            if not np.isfinite(held).all() or np.any(held != held[:, :1]):
                raise ValueError("Actions must contain ten identical finite rows per 50 Hz command")
            if not np.isfinite(states[start:stop]).all():
                raise ValueError("Recorded simulator states must be finite")
        if not np.isfinite(states[first + length - 1]).all():
            raise ValueError("The terminal simulator state must be finite")
        cursor += length
    if cursor != len(states):
        raise ValueError("Trajectory index does not cover every state/action row")


class DenseTrajectories:
    """Memory-map receipt-bound shards, optionally filtering config splits/clips.

    Index rows contain ``[config, clip, first_row, nstates, failed, unused]``.
    Filtered table rows contain ``[shard, config, clip, first_row, nstates, failed]``.
    All sampling coordinates are local to this filtered table.
    Identification uses ``load_theta=False``: only split/count metadata and
    content fingerprints are read from configurations, with no target theta.
    """

    def __init__(self, real, configs=None, *, clips=None, splits=("real",), verify_hashes=True, load_theta=True):
        roots = list(real) if isinstance(real, (list, tuple)) else [real]
        self.shard_dirs = [Path(path).resolve() for path in sorted(roots)]
        if not self.shard_dirs:
            raise ValueError("At least one data shard is required")
        self.real = self.shard_dirs[0]
        self.configs = Path(configs).resolve() if configs is not None else self.real / "configs.npz"
        with np.load(self.configs, allow_pickle=False) as values:
            split = np.asarray(values["split"])
            self.theta = np.asarray(values["theta"], dtype=np.float32) if load_theta else None
        if split.ndim != 1 or not len(split):
            raise ValueError("configs.npz must declare a nonempty one-dimensional split")
        if self.theta is not None:
            if self.theta.shape != (len(split), DIM):
                raise ValueError("configs.npz must contain theta (N,326) and split (N,)")
            if not np.isfinite(self.theta).all() or np.any(np.abs(self.theta) > 1 + 1e-6):
                raise ValueError("Config parameters must be finite normalized values in [-1,1]")
        configs_sha = sha256_file(self.configs)
        self.timing, self.shards, self.receipts = DenseTiming(), [], []
        self.data_sha256 = {"configs": configs_sha, "shards": []}
        rows, raw_rows, raw_indices = [], [], []
        for number, root in enumerate(self.shard_dirs):
            receipt = read_json(root / "complete.json")
            if (
                receipt.get("schema_version") != 1
                or receipt.get("status") != "complete"
                or receipt.get("kind") not in (_COLLECTION_KIND, _IMPORT_KIND)
            ):
                raise ValueError("A completed collection or explicit legacy-import receipt is required")
            _verify_timing(receipt)
            expected = receipt.get("file_sha256", {})
            if expected.get("configs.npz") != configs_sha:
                raise ValueError("Configs differ from the data collection/import receipt")
            for name in ("states.npy", "actions.npy", "index.npy", "configs.npz"):
                if not isinstance(expected.get(name), str) or len(expected[name]) != 64:
                    raise ValueError(f"Missing SHA-256 for {name}")
                if verify_hashes and sha256_file(root / name) != expected[name]:
                    raise ValueError(f"Dataset bytes changed: {root / name}")
            states = np.load(root / "states.npy", mmap_mode="r", allow_pickle=False)
            actions = np.load(root / "actions.npy", mmap_mode="r", allow_pickle=False)
            index = np.load(root / "index.npy", allow_pickle=False)
            _validate_arrays(states, actions, index, len(split))
            for array in (states, actions):
                if hasattr(array._mmap, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                    array._mmap.madvise(mmap.MADV_RANDOM)
            keep = np.isin(split[index[:, 0]], splits)
            if clips is not None:
                keep &= np.isin(index[:, 1], list(clips))
            for raw in np.flatnonzero(keep):
                config, clip, first, length, failed, _ = index[raw]
                rows.append((number, config, clip, first, length, failed))
                raw_rows.append(raw)
            self.shards.append((states, actions))
            self.receipts.append(receipt)
            raw_indices.append(index)
            self.data_sha256["shards"].append({**expected, "receipt": sha256_file(root / "complete.json")})
        self.table = np.asarray(rows, dtype=np.int64).reshape(-1, 6)
        self.raw_rows = np.asarray(raw_rows, dtype=np.int64)
        self.raw_index = raw_indices[0] if len(raw_indices) == 1 else raw_indices
        if len(self.shards) == 1:
            self.states, self.actions = self.shards[0]
        self.index_sha256 = self.receipts[0]["file_sha256"]["index.npy"] if len(self.shards) == 1 else None
        self.identity = self.data_sha256
        if not len(self.table):
            raise ValueError("No trajectories match the requested clips and config splits")

    @staticmethod
    def dirs(root, pattern="train_o*"):
        return sorted(Path(root).glob(pattern))

    def starts(self, W=32):
        return np.maximum(self.table[:, 4] - self.timing.required_action_intervals(W), 0)

    def _coordinates(self, traj, start, W):
        traj, start = np.asarray(traj), np.asarray(start)
        if (
            traj.ndim != 1
            or start.shape != traj.shape
            or not np.issubdtype(traj.dtype, np.integer)
            or not np.issubdtype(start.dtype, np.integer)
        ):
            raise ValueError("Equal integer trajectory/start vectors are required")
        if np.any(traj < 0) or np.any(traj >= len(self.table)):
            raise IndexError("Trajectory index out of range")
        if np.any(start < 0) or np.any(start >= self.starts(W)[traj]):
            raise IndexError("Window crosses a trajectory endpoint")
        return traj, start

    def gather(self, traj, start, W=32):
        """Gather state (B,W+1,71), action (B,W,29), and config ID (B,) arrays."""
        traj, start = self._coordinates(traj, start, W)
        states = np.empty((len(traj), W + 1, 71), dtype=np.float32)
        actions = np.empty((len(traj), W, 29), dtype=np.float32)
        shards, first = self.table[traj, 0], self.table[traj, 3] + start
        for shard in np.unique(shards):
            mask = shards == shard
            source_states, source_actions = self.shards[shard]
            rows = first[mask, None]
            states[mask] = source_states[rows + np.arange(W + 1)]
            actions[mask] = source_actions[rows + np.arange(W)]
        return states, actions, self.table[traj, 1].copy()

    def load_batch(self, traj, start, W=32):
        """Gather every original 2 ms endpoint, including the final endpoint."""
        states, actions, configs = self.gather(traj, start, W)
        return DenseBatch(
            states[:, 0].copy(),
            actions,
            states[:, 1:].copy(),
            self.timing.reference_steps(W),
            configs,
            (np.asarray(start) % 10).astype(np.int64),
        )

    def sample(self, B, W, rng):
        counts = self.starts(W)
        cumulative = np.cumsum(counts)
        if B < 1 or cumulative[-1] < 1:
            raise ValueError("Positive batch size and legal windows are required")
        ranks = rng.integers(cumulative[-1], size=B)
        traj = np.searchsorted(cumulative, ranks, side="right")
        return self.gather(traj, ranks - (cumulative[traj] - counts[traj]), W)

    def windows(self, W=32, stride=None):
        stride = W if stride is None else stride
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("Window stride must be a positive integer")
        return np.asarray(
            [(t, s) for t, n in enumerate(self.starts(W)) for s in range(0, int(n), stride)], dtype=np.int64
        ).reshape(-1, 2)


def stratified(data, B, W, rng):
    """Preserve proportional integer allocation and original per-trajectory RNG order."""
    counts = data.starts(W)
    if B <= 0 or counts.sum() <= 0:
        raise ValueError("Positive batch size and at least one legal window are required")
    share = counts / counts.sum() * B
    allocation = np.floor(share).astype(int)
    allocation[np.argsort(-(share - allocation))[: B - allocation.sum()]] += 1
    traj, start = [], []
    for trajectory, (count, available) in enumerate(zip(allocation, counts, strict=True)):
        if count == 0:
            continue
        traj.append(np.full(count, trajectory))
        start.append(np.floor((rng.random() + np.arange(count)) * available / count).astype(np.int64))
    return np.concatenate(traj), np.concatenate(start)


def _table_sha(data):
    return hashlib.sha256(np.asarray(data.table, dtype="<i8").tobytes()).hexdigest()


def _manifest(data, path, W):
    manifest = dict(path) if isinstance(path, dict) else read_json(path)
    if manifest.get("version") != 1 or manifest.get("window") != W:
        raise ValueError("Sampling manifest requires version 1 and matching window")
    if manifest.get("table_sha256", _table_sha(data)) != _table_sha(data):
        raise ValueError("Sampling manifest data table fingerprint mismatch")
    if "real_index_sha256" in manifest and manifest["real_index_sha256"] != data.index_sha256:
        raise ValueError("Sampling manifest trajectory index fingerprint mismatch")
    if "data_sha256" in manifest and manifest["data_sha256"] != data.data_sha256:
        raise ValueError("Sampling manifest recording/configuration fingerprint mismatch")
    if "source_file_sha256" in manifest:
        receipt = data.receipts[0]["file_sha256"]
        for name, expected in manifest["source_file_sha256"].items():
            extension = "npz" if name == "configs" else "npy"
            if receipt.get(f"{name}.{extension}") != expected:
                raise ValueError("Fixed source sampling plan belongs to another recording/configuration")
    return manifest


def development_windows(data, W=32, manifest_path=None):
    """Read fixed integer coordinates without requiring historical hash headers."""
    if manifest_path is None:
        raise ValueError("An explicit fixed development manifest is required")
    manifest = _manifest(data, manifest_path, W)
    windows = np.asarray(manifest["windows"])
    if windows.ndim != 2 or windows.shape[1] != 2 or not len(windows) or not np.issubdtype(windows.dtype, np.integer):
        raise ValueError("Development windows require nonempty integer (N,2) coordinates")
    data._coordinates(windows[:, 0], windows[:, 1], W)
    if len(np.unique(windows, axis=0)) != len(windows):
        raise ValueError("Duplicate development windows")
    return windows.astype(np.int64), {
        **manifest,
        "table_sha256": _table_sha(data),
        "window_count": len(windows),
        "coordinate_system": "filtered_trajectory_and_500Hz_start_row",
    }


def _reserved(manifest, dev_windows, W):
    rows = manifest.get("reserved_development_footprints")
    if rows is None:
        rows = [[int(t), int(s), int(s) + W] for t, s in dev_windows]
    rows = [list(row) for row in rows]
    for row in manifest.get("windows_physics", []):
        if row.get("role") == "development":
            candidate = [
                int(row["p6_trajectory_row"]),
                int(row["start_row"]),
                int(row["start_row"]) + 10 * int(row["horizon_control_steps"]),
            ]
            if candidate not in rows:
                rows.append(candidate)
    raw = np.asarray(rows)
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Reserved footprints must be integer [trajectory,first_state,last_state] rows")
    return raw.astype(np.int64)


class FitCandidates:
    """Compressed legal-start ranks retaining all fixed development exclusions."""

    def __init__(self, data, W, manifest_path, dev_windows):
        self.source, self.W, self.table = data, W, data.table
        self.theta, self.timing = data.theta, data.timing
        manifest = _manifest(data, manifest_path, W)
        intervals = np.asarray(manifest["start_intervals"])
        if intervals.ndim != 2 or intervals.shape[1] != 3 or not np.issubdtype(intervals.dtype, np.integer):
            raise ValueError("Fit intervals must be integer [trajectory,first,exclusive_last] rows")
        reserved = _reserved(manifest, dev_windows, W)
        for rows in (intervals, reserved):
            if np.any(rows[:, 0] < 0) or np.any(rows[:, 0] >= len(data.table)):
                raise ValueError("Fit/reserved trajectory index out of range")
        if (
            np.any(reserved[:, 1] < 0)
            or np.any(reserved[:, 2] < reserved[:, 1])
            or np.any(reserved[:, 2] >= data.table[reserved[:, 0], 4])
        ):
            raise ValueError("Reserved state footprint crosses a trajectory endpoint")
        expected = {(int(t), int(s), int(s) + W) for t, s in dev_windows}
        if not expected.issubset({tuple(row) for row in reserved}):
            raise ValueError("Missing development state footprint")
        self.intervals, self.cumulative = [], []
        counts = data.starts(W)
        for trajectory in range(len(data.table)):
            local = intervals[intervals[:, 0] == trajectory, 1:]
            local = local[np.argsort(local[:, 0], kind="stable")]
            if (
                np.any(local[:, 0] < 0)
                or np.any(local[:, 1] > counts[trajectory])
                or np.any(local[:, 0] >= local[:, 1])
            ):
                raise ValueError("Illegal fit interval")
            if len(local) > 1 and np.any(local[1:, 0] < local[:-1, 1]):
                raise ValueError("Overlapping fit intervals")
            for _, lo, hi in reserved[reserved[:, 0] == trajectory]:
                if np.any((local[:, 0] <= hi) & (local[:, 1] - 1 + W >= lo)):
                    raise ValueError("Fit windows overlap reserved inclusive development state footprints")
            self.intervals.append(local)
            self.cumulative.append(np.cumsum(local[:, 1] - local[:, 0]))
        self.counts = np.asarray([int(row[-1]) if len(row) else 0 for row in self.cumulative], dtype=np.int64)
        if not self.counts.sum():
            raise ValueError("No legal fitting windows")
        self.manifest = {
            **manifest,
            "reserved_development_footprints": reserved.tolist(),
            "candidate_windows": int(self.counts.sum()),
            "fit_development_overlap": False,
        }

    def starts(self, W=32):
        if W != self.W:
            raise ValueError("Requested fit window differs from the fixed plan")
        return self.counts

    def map_starts(self, traj, start, W=32):
        self.starts(W)
        traj, start = np.asarray(traj), np.asarray(start)
        if (
            traj.ndim != 1
            or start.shape != traj.shape
            or not np.issubdtype(traj.dtype, np.integer)
            or not np.issubdtype(start.dtype, np.integer)
        ):
            raise ValueError("Equal integer fit trajectory/rank vectors are required")
        if (
            np.any(traj < 0)
            or np.any(traj >= len(self.table))
            or np.any(start < 0)
            or np.any(start >= self.counts[traj])
        ):
            raise IndexError("Fit trajectory or rank out of range")
        original = np.empty_like(start)
        for trajectory in np.unique(traj):
            mask = traj == trajectory
            ranks, cumulative = start[mask], self.cumulative[trajectory]
            interval = np.searchsorted(cumulative, ranks, side="right")
            previous = np.where(interval > 0, cumulative[np.maximum(interval - 1, 0)], 0)
            original[mask] = self.intervals[trajectory][interval, 0] + ranks - previous
        return original

    def load_batch(self, traj, start, W=32):
        return self.source.load_batch(traj, self.map_starts(traj, start, W), W)

    def gather(self, traj, start, W=32):
        return self.source.gather(traj, self.map_starts(traj, start, W), W)


def _intervals_excluding(length, reserved, window):
    forbidden = sorted((max(0, lo - window), min(length - window, hi + 1)) for lo, hi in reserved)
    cursor, allowed = 0, []
    for low, high in forbidden:
        if cursor < low:
            allowed.append((cursor, low))
        cursor = max(cursor, high)
    if cursor < length - window:
        allowed.append((cursor, length - window))
    return allowed


def prepare_manifests(data, out, *, W=32, development_manifest=None, fit_manifest=None, seed=20261204, robot=0):
    """Prepare 36 x 8 fixed grid windows or preserve explicitly imported plans.

    Imported numerical windows, start intervals, and every reserved footprint
    remain unchanged. Additional 100-fine-step exclusions in older plans remain
    reserved even though only the current W32 sensor objective is exposed.
    """
    if W != 32 or len(data.table) != 36:
        raise ValueError("The fixed identification plan requires W32 and 36 trajectories")
    out = Path(out)
    if any((out / name).exists() for name in ("development.json", "fit.json")):
        raise FileExistsError("Refusing to replace fixed sampling manifests")
    if (development_manifest is None) != (fit_manifest is None):
        raise ValueError("Import development and fit manifests together")
    windows, intervals, reserved = [], [], []
    source = None
    if development_manifest is not None:
        selected, old_dev = development_windows(data, W, development_manifest)
        old_fit = _manifest(data, fit_manifest, W)
        windows, intervals = selected.tolist(), old_fit["start_intervals"]
        reserved = _reserved(old_fit, selected, W).tolist()
        for footprint in _reserved(old_dev, selected, W).tolist():
            if footprint not in reserved:
                reserved.append(footprint)
        source = {"development": sha256_file(development_manifest), "fit": sha256_file(fit_manifest)}
    else:
        for trajectory, row in enumerate(data.table):
            clip, length = int(row[2]), int(row[4])
            rng = np.random.default_rng(seed + robot * 10000 + clip)
            grid = np.arange(0, length - max(W, 100) - 1, 200, dtype=np.int64)
            if len(grid) < 10:
                raise ValueError("Each trajectory needs at least ten 0.4 s grid candidates")
            selected = rng.permutation(grid)[:9]
            development = sorted(int(value) for value in selected[:8])
            local_reserved = [(start, start + W) for start in development] + [(development[0], development[0] + 100)]
            windows.extend([[trajectory, start] for start in development])
            reserved.extend([[trajectory, lo, hi] for lo, hi in local_reserved])
            intervals.extend([[trajectory, lo, hi] for lo, hi in _intervals_excluding(length, local_reserved, W)])
    selected = np.asarray(windows, dtype=np.int64)
    if (
        selected.shape != (288, 2)
        or np.any(selected[:, 1] % 200)
        or any(np.count_nonzero(selected[:, 0] == t) != 8 for t in range(36))
    ):
        raise ValueError("Expected exactly 288 development windows: eight per trajectory on a 200-row grid")
    common = {
        "version": 1,
        "window": W,
        "window_seconds": W * 0.002,
        "timing": data.timing.to_dict(),
        "table_sha256": _table_sha(data),
        "data_sha256": data.data_sha256,
        "identification_clips": sorted(int(value) for value in np.unique(data.table[:, 2])),
        "coordinate_system": "filtered_trajectory_and_500Hz_start_row",
        "source_manifest_sha256": source,
    }
    development = {
        **common,
        "windows": windows,
        "grid_observations": 200,
        "development_per_motion": 8,
        "development_role": "optimizer_selection_not_independent_test",
    }
    fit = {**common, "start_intervals": intervals, "reserved_development_footprints": reserved}
    # Validate before creating either output file.
    data._coordinates(selected[:, 0], selected[:, 1], W)
    candidates = FitCandidates(data, W, fit, selected)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "development.json", development)
    write_json(out / "fit.json", fit)
    return {
        "development_windows": len(selected),
        "fit_candidates": int(candidates.counts.sum()),
        "source_manifest_sha256": source,
        "development_sha256": sha256_file(out / "development.json"),
        "fit_sha256": sha256_file(out / "fit.json"),
    }


def import_legacy_dataset(source, out, *, configs=None, provenance=None, copy=False):
    """Bind unchanged raw legacy arrays to explicit native-rate provenance.

    Args:
        source: Directory containing raw states.npy, actions.npy and index.npy.
        out: New receipt-bound shard directory.
        configs: Source configs.npz; defaults to the source directory.
        provenance: Explicit JSON path or mapping declaring source timing.
        copy: Copy bytes rather than creating local hard links when possible.
    """
    source, out = Path(source).resolve(), Path(out).resolve()
    configs = Path(configs).resolve() if configs is not None else source / "configs.npz"
    if provenance is None:
        raise ValueError("Legacy import requires an explicit source-provenance JSON record")
    if isinstance(provenance, (str, Path)):
        provenance_record = read_json(provenance)
        provenance_sha = sha256_file(provenance)
    else:
        provenance_record = dict(provenance)
        provenance_sha = hashlib.sha256(
            json.dumps(provenance_record, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    _verify_timing(provenance_record)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Legacy import output must be empty")
    with np.load(configs, allow_pickle=False) as values:
        config_count = len(values["theta"])
    _validate_arrays(
        np.load(source / "states.npy", mmap_mode="r", allow_pickle=False),
        np.load(source / "actions.npy", mmap_mode="r", allow_pickle=False),
        np.load(source / "index.npy", allow_pickle=False),
        config_count,
    )
    expected = provenance_record.get("expected_sha256", provenance_record.get("source_file_sha256", {}))
    for name in ("states.npy", "actions.npy", "index.npy", "configs.npz"):
        src = configs if name == "configs.npz" else source / name
        declared = expected.get(name, expected.get(name.removesuffix(".npy").removesuffix(".npz")))
        if declared is not None and sha256_file(src) != declared:
            raise ValueError(f"Legacy source differs from explicit provenance: {name}")
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("states.npy", "actions.npy", "index.npy", "configs.npz"):
        src = configs if name == "configs.npz" else source / name
        hashes[name] = sha256_file(src)
        if not copy:
            try:
                os.link(src, out / name)
                continue
            except OSError:
                pass
        shutil.copy2(src, out / name)
    receipt = {
        "schema_version": 1,
        "kind": _IMPORT_KIND,
        "status": "complete",
        "timing": DenseTiming().to_dict(),
        "file_sha256": hashes,
        "source_provenance": {
            "record_sha256": provenance_sha,
            "source_file_sha256": hashes,
            "declared_timing": provenance_record.get("timing", provenance_record),
        },
        "source_modified": False,
        "new_collection": False,
    }
    write_json(out / "complete.json", receipt)
    return receipt
