# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static-shape evidence from the processed motion-capture takes in ``data/static_shapes.json``.

One experiment per take; each take is its own acquisition group (the cable is re-clamped between
takes). Observation channels, at a single time 0:

1. tracked marker positions [m], motion-capture frame, clamp side first (scale 1.5 mm);
2. twist-bar directions, unit vectors normal to the measured tangent (scale 5 degrees);
3. the four normalized boundary priors of the take (reference 0, scale 1).

The weight of an experiment is its channel count, so the objective is the plain sum of squared
normalized residuals over all takes divided by the total channel count.

Derived from the training takes only:
- reference marker spacing per slot (median of the measured chords between neighbouring markers),
  which gives the arc length sigma of every slot and the chords across missing markers;
- the starting roll correction of each take: the angle of its bar nearest the clamp, relative to the
  parallel-transported vertical, minus the nominal roll and minus that slot's mean over the training
  takes (``bar_mounts``, also the baseline of the fitted mounting angles).

Nominal gap of a take: free length minus the arc of its first tracked marker minus the tip extension,
at least 1 mm (at 0.30 m the tracked arc nearly reaches the clamp face).
"""

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from newton_calibration import Experiment

from .model import UP

# Weighting scales, not measured uncertainties. Markers sit on the cable surface, off the centreline;
# their window positions scatter by less than 0.5 mm, and per-take fits reach about 2 mm RMS. Bar
# angles of one condition repeat to a few degrees.
POSITION_SCALE_M = 1.5e-3
BAR_SCALE_DEG = 5.0
MIN_GAP_M = 0.001  # nominal gap floor: at 0.30 m the tracked arc nearly reaches the clamp face
DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "static_shapes.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path=DEFAULT_DATASET):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != "cable-static-shapes/1":
        raise ValueError(f"{path}: unknown dataset schema {data.get('schema')!r}")
    return data


def experiment_id(record):
    """``EXP-01/0.30m_roll0/take1``: the take's directory in the delivery."""
    return record["file"].rsplit("/", 1)[0]


def _dot(a, b):
    """Dot product of two 3-vectors by scalar arithmetic.

    ``a @ b`` and the 1-D ``np.linalg.norm`` call BLAS, whose result depends on the processor's
    instruction set in the last bit; the evidence would then have another identity on another machine.
    """
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _norm(v):
    return math.sqrt(_dot(v, v))


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _transport(vector, t0, t1):
    """Parallel-transport ``vector`` (normal to t0) to be normal to t1 by the minimal rotation."""
    axis = np.cross(t0, t1)
    s = _norm(axis)
    if s < 1e-12:
        return vector
    axis /= s
    angle = math.atan2(s, _dot(t0, t1))
    return (
        vector * math.cos(angle)
        + np.cross(axis, vector) * math.sin(angle)
        + axis * _dot(axis, vector) * (1 - math.cos(angle))
    )


def markers_m(record):
    return np.asarray(record["markers"]["position_mm"], dtype=np.float64) / 1000.0


def measured_bars(record):
    """Bars of a take: slot, index of their marker, measured direction and angle [rad].

    The direction is the bar (second end minus first end) projected normal to the measured tangent at
    its marker. The angle is measured from the vertical parallel-transported along the measured chain
    from the clamp side, positive from +Y toward +Z for a cable along -X.
    """
    points = markers_m(record)
    slots = list(record["markers"]["slot"])
    chords = _unit(np.diff(points, axis=0))
    q = [_unit(UP - _dot(UP, chords[0]) * chords[0])]
    for i in range(1, len(chords)):
        q.append(_unit(_transport(q[-1], chords[i - 1], chords[i])))
    out = []
    for bar in record["bars"]:
        i = slots.index(bar["slot"])
        tangent = chords[0] if i == 0 else chords[-1] if i >= len(chords) else _unit(chords[i - 1] + chords[i])
        e = max(0, min(i - 1, len(chords) - 1))
        reference = _transport(q[e], chords[e], tangent)
        reference = _unit(reference - _dot(reference, tangent) * tangent)
        normal = np.cross(-tangent, reference)
        ends = np.asarray(bar["ends_mm"], dtype=np.float64) / 1000.0
        direction = ends[1] - ends[0]
        direction = _unit(direction - _dot(direction, tangent) * tangent)
        angle = math.atan2(_dot(direction, normal), _dot(direction, reference))
        out.append({"slot": int(bar["slot"]), "marker": i, "direction": direction, "angle": angle})
    return out


def reference_spacing(records):
    """Median measured spacing [m] between slot i and i + 1, for i = 0 ... max slot - 1."""
    chords = {}
    for r in records:
        points, slots = markers_m(r), r["markers"]["slot"]
        for i in range(1, len(slots)):
            if slots[i - 1] - slots[i] == 1:
                chords.setdefault(slots[i], []).append(_norm(points[i] - points[i - 1]))
    top = max(max(r["markers"]["slot"]) for r in records)
    missing = [i for i in range(top) if i not in chords]
    if missing:
        raise ValueError(f"no measured spacing for slots {missing}")
    return [float(np.median(chords[i])) for i in range(top)]


def bar_mounts(records):
    """Bar mounting angle per slot [rad]: circular mean of (bar angle - nominal roll)."""
    sums = {}
    for r in records:
        roll = math.radians(r["roll_deg"])
        for bar in measured_bars(r):
            sums.setdefault(bar["slot"], []).append(bar["angle"] - roll)
    return {s: math.atan2(np.mean(np.sin(v)), np.mean(np.cos(v))) for s, v in sums.items()}


def experiments(data, *, tip_extension, splits=("training", "validation")):
    """Experiments and their settings.

    Returns:
        Training experiments, validation experiments and the settings by experiment id.
    """
    records = [r for r in data["records"] if r["split"] in splits]
    training = [r for r in data["records"] if r["split"] == "training"]
    spacing = reference_spacing(training)
    mounts = bar_mounts(training)
    sigma = np.r_[0.0, np.cumsum(spacing)]
    train, validation, settings = [], [], {}
    for seed, r in enumerate(records):
        eid = experiment_id(r)
        bars = measured_bars(r)
        unknown = sorted({b["slot"] for b in bars} - set(mounts))
        if unknown:
            raise ValueError(f"{eid}: no training bar at slots {unknown}")
        slots = [int(s) for s in r["markers"]["slot"]]
        if slots[-1] < 0 or slots[0] > len(spacing) or any(a <= b for a, b in itertools.pairwise(slots)):
            raise ValueError(f"{eid}: marker slots must decrease from the clamp side to the tip")
        gap = float(r["free_length_m"]) - float(sigma[slots[0]]) - float(tip_extension)
        if gap < -MIN_GAP_M:
            raise ValueError(f"{eid}: tracked markers are longer than the free length")
        gap = max(gap, MIN_GAP_M)
        root = max(bars, key=lambda b: b["slot"]) if bars else None
        start = math.degrees(_wrap(root["angle"] - math.radians(r["roll_deg"]) - mounts[root["slot"]])) if root else 0.0
        settings[eid] = {
            "seed": seed,
            "take": r["take"],
            "file": r["file"],
            "card": r["card"],
            "free_length_m": float(r["free_length_m"]),
            "roll_deg": int(r["roll_deg"]),
            "repeat": int(r["repeat"]),
            "split": r["split"],
            "boundary": "profile" if r["split"] == "training" else "bars",
            "markers_m": markers_m(r).tolist(),
            "marker_slots": slots,
            "reference_spacing_m": spacing,
            "bars": [{"slot": b["slot"], "marker": b["marker"], "direction": b["direction"].tolist()} for b in bars],
            "gap_nominal_m": gap,
            "roll_correction_start_deg": start,
            "position_scale_m": POSITION_SCALE_M,
            "bar_scale_rad": math.radians(BAR_SCALE_DEG),
        }
        positions = markers_m(r).ravel()
        directions = np.ravel([b["direction"] for b in bars])
        reference = np.concatenate([positions, directions, np.zeros(4)])
        scale = np.concatenate(
            [
                np.full(positions.size, POSITION_SCALE_M),
                np.full(directions.size, math.radians(BAR_SCALE_DEG)),
                np.ones(4),
            ]
        )
        experiment = Experiment(
            id=eid,
            group=eid,
            reference=reference[None],
            times=np.array([0.0]),
            scale=scale[None],
            weight=float(reference.size),
        )
        (train if r["split"] == "training" else validation).append(experiment)
    return train, validation, settings


def channel_counts(settings):
    """Numbers of position, bar and prior channels of a take."""
    return 3 * len(settings["markers_m"]), 3 * len(settings["bars"]), 4
