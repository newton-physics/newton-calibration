# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Gravity-free shapes of a calibrated static cable (CLI).

    python -m examples.cable_3d_static.gravity_free [--candidate CANDIDATE.json] [--output SHAPES.json] \
        [--workers N]

The candidate defaults to the archived one. Two results:

- ``natural_shapes``: the gravity-free shape for each free length in the clamp frame (clamp point at
  the origin, clamp axis along -X, d1 at the clamp along +Y, no tilt), from the clamp to the tip
  marker every 5 mm. Without gravity the cable takes its rest shape, so this is the rest curvature
  integrated from the clamp. ``roll_correction_mean_deg`` is the mean fitted roll correction of the
  takes of each free length: with the clamp at a nominal roll of 0, d1 sat on average that far from
  +Y toward +Z, so rotate a natural shape by it about the clamp axis to compare it with those takes.
- ``takes``: for every take, the boundary profiled on that take (also for the validation takes, whose
  Tuning validation predicts them instead), the equilibrium under gravity and the gravity-free shape at
  the same clamp, at every marker slot from the first tracked marker to the tip (tracked or not), in
  the motion-capture frame.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .asset import DEFAULT_CONFIG, StaticCableAsset, plain, run_episode, worker_pool
from .evidence import DEFAULT_DATASET, experiments, load
from .model import natural_shape
from .run import DISCRETIZATION, FIXED, NUMERIC

CASE = Path(__file__).resolve().parent
FREE_LENGTHS_M = (0.10, 0.15, 0.30, 0.40, 0.50)
SCHEMA = "cable-gravity-free/1"


def load_candidate(path):
    """Search parameters and asset configuration of an exported candidate asset."""
    data = json.loads(Path(path).read_text())
    asset_type = f"{StaticCableAsset.__module__}.{StaticCableAsset.__qualname__}"
    if data.get("schema") != "newton-calibration-asset/1" or data.get("asset_type") != asset_type:
        raise ValueError(f"{path} is not an exported {asset_type}")
    return dict(data["parameters"]), dict(data["config"])


def _map(jobs, workers):
    if workers <= 1:
        return [run_episode(job) for job in jobs]
    return list(worker_pool(workers).map(run_episode, jobs))


def take_jobs(params, config, settings, ids, *, boundary="profile"):
    """Episode jobs for the takes ``ids`` with the given boundary mode and the branch check."""
    jobs = []
    for eid in ids:
        s = dict(plain(settings[eid]), boundary=boundary)
        jobs.append(
            (s, dict(params, **FIXED), plain(config), dict(NUMERIC), dict(DISCRETIZATION), {"check_branch": True})
        )
    return jobs


def take_record(settings, out):
    """Marker-slot positions of one take: measured (tracked slots), under gravity and gravity-free."""
    tracked = dict(zip(settings["marker_slots"], settings["markers_m"], strict=True))
    slots = [int(s) for s in out["slots"]]
    index = np.asarray(out["slot_points"])
    return {
        "take": settings["take"],
        "split": settings["split"],
        "free_length_m": settings["free_length_m"],
        "roll_deg": settings["roll_deg"],
        "repeat": settings["repeat"],
        "boundary": out["boundary"],
        "rest_branch_deviation_m": out["rest_branch_deviation_m"],
        "slots": slots,
        "measured_m": [tracked.get(s) for s in slots],
        "gravity_m": np.asarray(out["points"])[index].tolist(),
        "gravity_free_m": np.asarray(out["gravity_free_points"])[index].tolist(),
    }


def compute(params, config=DEFAULT_CONFIG, *, dataset=DEFAULT_DATASET, workers=1, ids=None):
    """Natural shapes and per-take shapes of a candidate; see the module docstring."""
    full = dict(params, **FIXED)
    _, _, settings = experiments(load(dataset), tip_extension=FIXED["tip_extension"])
    ids = list(settings) if ids is None else list(ids)
    outs = _map(take_jobs(params, config, settings, ids), workers)
    takes = {}
    for eid, out in zip(ids, outs, strict=True):
        if "error" in out:
            raise RuntimeError(f"{eid}: {out['error']}")
        takes[eid] = take_record(settings[eid], out)
    natural = {}
    for length in FREE_LENGTHS_M:
        sigma, points = natural_shape(full, config, length)
        natural[f"{length:.2f}"] = {"sigma_m": sigma.tolist(), "points_m": points.tolist()}
    corrections = {}
    for record in takes.values():
        corrections.setdefault(f"{record['free_length_m']:.2f}", []).append(record["boundary"]["roll_correction_deg"])
    return {
        "schema": SCHEMA,
        "units": "m",
        "frames": {
            "natural_shapes": "clamp frame: clamp point at the origin, clamp axis -X, d1 = +Y at the clamp (roll 0), no tilt",
            "takes": "motion-capture frame: Y up, gravity -Y",
        },
        "parameters": dict(params),
        "natural_shapes": natural,
        "roll_correction_mean_deg": {k: float(np.mean(v)) for k, v in sorted(corrections.items())},
        "takes": takes,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", default=str(CASE / "archive" / "candidate_asset.json"))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--output", required=True, help="output JSON; an existing file is not overwritten")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} exists; choose another output")
    params, config = load_candidate(args.candidate)
    result = compute(params, config, dataset=args.dataset, workers=args.workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n")
    tip = np.asarray(result["natural_shapes"]["0.50"]["points_m"])[-1]
    print(
        f"wrote {output}: {len(result['takes'])} takes; 0.50 m gravity-free tip in the clamp frame {np.round(tip * 1000, 1)} mm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
