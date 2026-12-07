# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen Go2 fit/development/test windows and leakage-free SysID sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import atomic_json, canonical_sha256, sha256_file, validate_timing_metadata


def stratified(data, B, W, rng):
    """Sample proportional trajectory counts with evenly spaced random offsets."""
    counts = data.starts(W)
    if B <= 0 or not len(counts) or counts.sum() <= 0:
        raise ValueError("Positive batch and at least one legal window required")
    share = counts / counts.sum() * B
    number = np.floor(share).astype(int)
    number[np.argsort(-(share - number), kind="stable")[: B - number.sum()]] += 1
    trajectories, starts = [], []
    for t, (k, c) in enumerate(zip(number, counts, strict=False)):
        if k:
            trajectories.append(np.full(k, t, dtype=np.int64))
            starts.append(np.floor((rng.random() + np.arange(k)) * c / k).astype(np.int64))
    return np.concatenate(trajectories), np.concatenate(starts)


def _identity(data):
    return {
        "corpus_sha256": data.corpus_sha256,
        "table_sha256": data.table_sha256,
        "episode_ids": [e["episode_id"] for e in data.episodes],
    }


def heldout_commands(data):
    """Resolve the complete excluded command set from the frozen corpus protocol."""
    protocol = data.manifest["protocol"]
    experiment = protocol.get("experiment", protocol)
    identification = experiment.get("identification", {})
    evaluation = experiment.get("evaluation", {})
    declared = identification.get("heldout_command_ids")
    evaluated = evaluation.get("heldout_trajectory_ids")
    observed = {str(row["command_id"]) for row in data.episodes if row.get("split") == "heldout"}
    if declared is not None and evaluated is not None and set(map(str, declared)) != set(map(str, evaluated)):
        raise ValueError("Identification and evaluation disagree on heldout commands")
    expected = declared if declared is not None else evaluated
    # Minimal synthetic corpora bind the heldout set directly in episode records.
    expected = sorted(observed) if expected is None else list(map(str, expected))
    if len(expected) != 4 or len(set(expected)) != 4 or observed != set(expected):
        raise ValueError("The corpus must contain every frozen heldout command and no substitute")
    return sorted(expected)


def _complement(count, banned):
    """Complement of half-open integer intervals in [0,count)."""
    cursor, result = 0, []
    for lower, upper in sorted(banned):
        first, last = max(0, lower), min(count, upper)
        if last <= cursor or first >= count:
            continue
        if first > cursor:
            result.append((cursor, first))
        cursor = max(cursor, last)
    if cursor < count:
        result.append((cursor, count))
    return result


def freeze_splits(data, path, *, heldout_command_ids, W=32, dev_count=288, seed=0, scope=None):
    """Write the complete fixed split before gradient-based identification.

    Data should already be filtered to one target robot/rotation. Four heldout
    commands are required; their complete episodes are excluded from fit/dev.
    Development windows are sampled without replacement from disjoint windows.
    Fit intervals exclude every state touched by a development window.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Frozen split already exists: {path}")
    heldout = sorted({str(c) for c in heldout_command_ids})
    if heldout != heldout_commands(data):
        raise ValueError("Split heldout commands differ from the frozen corpus protocol")
    if dev_count < 1 or W < 1:
        raise ValueError("Positive dev_count/window required")
    counts, candidates, heldout_episodes = data.starts(W), [], []
    for t, record in enumerate(data.episodes):
        if str(record["command_id"]) in heldout:
            heldout_episodes.append(t)
        else:
            candidates.extend((t, s) for s in range(0, int(counts[t]), W + 1))
    if len(candidates) < dev_count:
        raise ValueError(f"Only {len(candidates)} disjoint dev windows available; need {dev_count}")
    observed_heldout = {str(data.episodes[t]["command_id"]) for t in heldout_episodes}
    if observed_heldout != set(heldout):
        raise ValueError("Not all four heldout commands have recorded episodes")
    rng = np.random.default_rng(seed)
    selection = rng.choice(len(candidates), dev_count, replace=False)
    dev = np.asarray([candidates[i] for i in selection], dtype=np.int64)
    dev = dev[np.lexsort((dev[:, 1], dev[:, 0]))]
    intervals = []
    for t, count in enumerate(counts):
        if t in heldout_episodes:
            continue
        banned = [(int(s) - W, int(s) + W + 1) for s in dev[dev[:, 0] == t, 1]]
        intervals.extend((t, first, last) for first, last in _complement(int(count), banned))
    if not intervals:
        raise ValueError("Development windows consumed the entire fit pool")
    manifest = {
        "version": 1,
        "window": int(W),
        "seed": int(seed),
        "scope": scope or {},
        **_identity(data),
        **data.timing,
        "heldout_command_ids": heldout,
        "heldout_episode_indices": heldout_episodes,
        "development_windows": dev.tolist(),
        "development_count": len(dev),
        "fit_start_intervals": intervals,
        "fit_candidate_windows": int(sum(last - first for _, first, last in intervals)),
        "overlap_definition": "inclusive_state_windows_[start,start+W]",
        "frozen_before_identification": True,
    }
    manifest["content_sha256"] = canonical_sha256(manifest)
    atomic_json(path, manifest)
    return manifest


class FrozenSplit:
    def __init__(self, data, manifest_path, W=None):
        self.source, self.path = data, Path(manifest_path)
        self.sha256 = sha256_file(self.path)
        self.manifest = json.loads(self.path.read_text())
        manifest = self.manifest
        payload = {k: v for k, v in manifest.items() if k != "content_sha256"}
        if canonical_sha256(payload) != manifest.get("content_sha256"):
            raise ValueError("Frozen split content SHA mismatch")
        if manifest.get("version") != 1 or any(manifest.get(k) != v for k, v in _identity(data).items()):
            raise ValueError("Frozen split belongs to a different corpus or dataset view")
        # Historical frozen splits bind timing through the immutable corpus SHA.
        if any(key in manifest for key in data.timing):
            validate_timing_metadata(manifest, data.timing)
        self.timing = dict(data.timing)
        self.physics_dt, self.control_dt, self.control_stride = data.physics_dt, data.control_dt, data.control_stride
        self.W = int(manifest["window"])
        if W is not None and self.W != W:
            raise ValueError("Frozen split window mismatch")
        raw_dev = np.asarray(manifest["development_windows"])
        if raw_dev.ndim != 2 or raw_dev.shape[1] != 2 or not np.issubdtype(raw_dev.dtype, np.integer):
            raise ValueError("Development windows must be an integer (N,2) table")
        self.development = raw_dev.astype(np.int64)
        if len(self.development) != manifest["development_count"] or not len(self.development):
            raise ValueError("Frozen split has invalid development windows")
        if len(np.unique(self.development, axis=0)) != len(self.development):
            raise ValueError("Duplicate development windows")
        counts = data.starts(self.W)
        dt, ds = self.development.T
        if np.any(dt < 0) or np.any(dt >= len(counts)) or np.any(ds < 0) or np.any(ds >= counts[dt]):
            raise ValueError("Illegal frozen development window")
        heldout = set(manifest["heldout_command_ids"])
        if len(manifest["heldout_command_ids"]) != 4 or heldout != set(heldout_commands(data)):
            raise ValueError("Split heldout commands differ from the frozen corpus protocol")
        expected_indices = [i for i, row in enumerate(data.episodes) if str(row["command_id"]) in heldout]
        if manifest.get("heldout_episode_indices") != expected_indices:
            raise ValueError("Split heldout episode coverage differs from the frozen corpus protocol")
        if any(str(data.episodes[t]["command_id"]) in heldout for t in dt):
            raise ValueError("Development includes heldout commands")
        raw = np.asarray(manifest["fit_start_intervals"])
        if raw.ndim != 2 or raw.shape[1] != 3 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("Invalid fit interval table")
        if np.any(raw[:, 0] < 0) or np.any(raw[:, 0] >= len(counts)):
            raise ValueError("Illegal fit trajectory index")
        self.intervals, self.cumulative = [], []
        for t, count in enumerate(counts):
            local = raw[raw[:, 0] == t, 1:].astype(np.int64)
            local = local[np.argsort(local[:, 0], kind="stable")]
            if len(local):
                if str(data.episodes[t]["command_id"]) in heldout:
                    raise ValueError("Fit includes heldout command")
                if np.any(local[:, 0] < 0) or np.any(local[:, 1] > count) or np.any(local[:, 0] >= local[:, 1]):
                    raise ValueError("Illegal frozen fit interval")
                if np.any(local[1:, 0] < local[:-1, 1]):
                    raise ValueError("Overlapping frozen fit intervals")
                for dev_start in ds[dt == t]:
                    if np.any((local[:, 0] <= dev_start + self.W) & (local[:, 1] - 1 + self.W >= dev_start)):
                        raise ValueError("Fit/development state leakage")
            self.intervals.append(local)
            self.cumulative.append(np.cumsum(local[:, 1] - local[:, 0]))
        self.counts = np.asarray([int(c[-1]) if len(c) else 0 for c in self.cumulative], dtype=np.int64)
        if self.counts.sum() != manifest["fit_candidate_windows"] or self.counts.sum() <= 0:
            raise ValueError("Frozen fit candidate count mismatch")
        self.table = data.table

    def starts(self, W):
        if W != self.W:
            raise ValueError("Frozen fit window mismatch")
        return self.counts

    def map_starts(self, traj, start, W):
        self.starts(W)
        traj, start = np.asarray(traj), np.asarray(start)
        if (
            np.any(traj < 0)
            or np.any(traj >= len(self.table))
            or np.any(start < 0)
            or np.any(start >= self.counts[traj])
        ):
            raise ValueError("Illegal compressed fit rank")
        original = np.empty_like(start)
        for t in np.unique(traj):
            mask, cumulative = traj == t, self.cumulative[t]
            intervals = np.searchsorted(cumulative, start[mask], side="right")
            previous = np.where(intervals > 0, cumulative[np.maximum(intervals - 1, 0)], 0)
            original[mask] = self.intervals[t][intervals, 0] + start[mask] - previous
        return original

    def gather(self, traj, start, W):
        return self.source.gather(traj, self.map_starts(traj, start, W), W)

    def verify_unchanged(self):
        self.source.verify_unchanged()
        if sha256_file(self.path) != self.sha256:
            raise ValueError("Frozen split manifest changed during fitting")
