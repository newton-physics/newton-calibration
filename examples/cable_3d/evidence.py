# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static-shape evidence from processed motion-capture cantilever takes.

Input is a processed dataset JSON (schema below) produced outside this repository. Each record holds
the ordered tape-band points of one pre-lift static window (mm, mocap frame, Y up, clamp side first).
Only records of the requested card and free lengths are used. Each take is its own acquisition group
(the card re-clamps between repeats).

Observation: band positions relative to the first tracked band, metres, 3 channels per band after
the first. The first band's distance from the clamp face is a fitted mapping parameter per length.
"""

import json
from pathlib import Path

import numpy as np

from newton_calibration import Experiment

SCALE_M = 1.0e-3  # ~marker-to-centreline scatter per coordinate (processing report, section 3.8)


def length_key(length_m):
    return f"{int(round(length_m * 100)):03d}"


def condition_key(length_m, roll_deg):
    return f"{length_key(length_m)}_{int(roll_deg)}"


def load_records(path, *, card, lengths):
    data = json.loads(Path(path).read_text())
    out = []
    for r in data["records"]:
        if r.get("card") != card or r.get("exclude") or r.get("free_length_m") not in lengths:
            continue
        out.append(r)
    if not out:
        raise ValueError(f"no {card} records for free lengths {lengths} in {path}")
    return data, out


def experiments(records, *, split, seed0=0):
    """Experiments and their settings. Returns (experiments, settings by experiment id)."""
    exps, settings = [], {}
    for i, r in enumerate(sorted(records, key=lambda x: (x["free_length_m"], x["roll_deg"], x["repeat"]))):
        pts = np.asarray(r["pre"]["shape_mm"], float) / 1000.0
        if len(pts) < 3:
            raise ValueError(f"{r['condition']}/{r['repeat']}: fewer than 3 tracked bands")
        arcs = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        rel = pts - pts[0]
        eid = f"{r['condition']}/{r['repeat']}"
        exps.append(
            Experiment(id=eid, group=eid, reference=rel[1:].reshape(1, -1), times=np.array([0.0]), scale=SCALE_M)
        )
        settings[eid] = {
            "seed": seed0 + i,
            "split": split,
            "free_length_m": float(r["free_length_m"]),
            "length_key": length_key(r["free_length_m"]),
            "roll_deg": int(r["roll_deg"]),
            "condition": condition_key(r["free_length_m"], r["roll_deg"]),
            # each take was re-clamped (card), so each has its own clamp roll correction
            "roll_key": f"{condition_key(r['free_length_m'], r['roll_deg'])}_{r['repeat']}",
            "band_arcs_m": arcs.tolist(),
            "initial_bands_m": rel.tolist(),
            "source_file": r["file"],
        }
    return exps, settings
