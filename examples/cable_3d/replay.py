# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Re-simulate archived results with the reference rods (CPU, float64, a few minutes).

    python -m examples.cable_3d.replay [--threads N]

1. S2 validation: solves the 12 static 0.40 m shapes at the archived S2 parameters and the roll
   corrections recorded by the validation, then requires the recorded per-take point RMS and
   maximum point error within ``S2_METRIC_ATOL_M`` and recomputes every gate of the validation.
2. S3 release: simulates the lift, hold and release of ``S3_TAKE`` at the archived S3 parameters
   and requires the archived prediction within ``S3_TRAJECTORY_ATOL_M`` at every sample.

Tolerances were set when this check was added: 1 um and 10 um, far below the 1 mm numerical gate
and the 1 mm measurement scale, and far above the differences measured on the reference machine
(1e-16 m for S2; 3e-8 m for S3, whose code reuses the step Jacobian since the run). A failure means
the forward models or the bundled inputs changed. ``verify.py`` checks the archive without
simulation.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from newton_calibration import Template

from . import s3
from .evidence import experiments, length_key, load_records
from .validate_holdout import evaluate, point_rms

CASE = Path(__file__).resolve().parent
DATA = CASE / "data"
CONFIGS = CASE / "configs"
ARCHIVE = CASE / "archive"
S2_METRIC_ATOL_M = 1.0e-6
S3_TRAJECTORY_ATOL_M = 1.0e-5
S3_TAKE = "0.30m_roll0/take2"
VALIDATION_LENGTH_M = 0.40


def load_json(path):
    return json.loads(Path(path).read_text())


def replay_s2_validation(threads):
    """Static 0.40 m shapes at the recorded roll corrections; returns the largest metric difference."""
    resolved = load_json(ARCHIVE / "s2" / "resolved.json")
    candidate = load_json(ARCHIVE / "s2" / "candidate_asset.json")["parameters"]
    report = load_json(ARCHIVE / "s2" / "holdout.json")
    limits = load_json(CONFIGS / "s2-thresholds.json")
    _, records = load_records(DATA / "static_shapes.json", card="EXP-01", lengths=(VALIDATION_LENGTH_M,))
    exps, settings = experiments(records, split="holdout", seed0=1000)
    snap = resolved["template"]
    params = {**snap["fixed_parameters"], **candidate}
    d0 = f"d0_{length_key(VALIDATION_LENGTH_M)}"
    params[d0] = VALIDATION_LENGTH_M - max(s["band_arcs_m"][-1] for s in settings.values())
    if params[d0] != report["d0_m"]:
        raise AssertionError(f"clamp distance {params[d0]} differs from the recorded {report['d0_m']}")
    template = Template(
        numeric_settings=snap["numeric_settings"],
        discretization=snap["discretization"],
        fixed_parameters={},
        experiment_settings=settings,
    ).freeze()
    takes = [(e, settings[e.id]) for e in exps]
    rolls = {e.id: [float(report["takes"][e.id]["roll_correction_deg"])] for e in exps}
    errors = evaluate(template, params, takes, rolls, threads=threads)
    largest, by_condition = 0.0, {}
    for e, s in takes:
        recorded = report["takes"][e.id]
        d = errors[(e.id, rolls[e.id][0])]
        if d is None:
            raise AssertionError(f"{e.id}: the static reference rod did not converge")
        dist = np.linalg.norm(d, axis=1)
        rms, worst = point_rms(d), float(dist.max())
        largest = max(largest, abs(rms - recorded["point_rms_m"]), abs(worst - recorded["max_point_error_m"]))
        if not (rms <= limits["take_point_rms_m"] and worst <= limits["take_max_point_error_m"]):
            raise AssertionError(f"{e.id}: replayed shape fails the validation gate")
        by_condition.setdefault(s["condition"], []).append(d)
    for condition, ds in by_condition.items():
        n = min(len(d) for d in ds)
        score = point_rms(np.mean([d[:n] for d in ds], axis=0))
        largest = max(largest, abs(score - report["conditions"][condition]["mean_shape_point_rms_m"]))
        if score > limits["condition_point_rms_m"]:
            raise AssertionError(f"{condition}: replayed mean shape fails the validation gate")
    if largest > S2_METRIC_ATOL_M:
        raise AssertionError(f"S2 validation metrics differ from the record by {largest:.3g} m")
    return {"takes": len(takes), "max_metric_difference_m": largest}


def replay_s3_release(take=S3_TAKE):
    """One lift-hold-release at the S3 parameters; returns the largest difference from the archive."""
    resolved = load_json(ARCHIVE / "s3" / "resolved.json")
    candidate = load_json(ARCHIVE / "s3" / "candidate_asset.json")["parameters"]
    _, settings = s3.build_evidence(DATA / "static_shapes.json", DATA / "release.npz", DATA / "release.json")
    params = {**resolved["template"]["fixed_parameters"], **candidate}
    with np.load(ARCHIVE / "predictions.npz", allow_pickle=False) as saved:
        archived = saved[f"s3|{take}"]
    pool = s3.worker_pool(1)
    try:
        out = pool.submit(
            s3._simulate,
            resolved["template"]["numeric_settings"],
            resolved["template"]["discretization"],
            s3._picklable(settings[take]),
            params,
        ).result()
    finally:
        pool.shutdown()
    if "error" in out:
        raise AssertionError(f"{take}: {out['error']}")
    difference = float(np.abs(np.asarray(out["values"]) - archived).max())
    if difference > S3_TRAJECTORY_ATOL_M:
        raise AssertionError(f"{take}: replayed trajectory differs from the archive by {difference:.3g} m")
    return {"take": take, "max_trajectory_difference_m": difference}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="parallel static solves")
    args = ap.parse_args()
    start = time.perf_counter()
    r2 = replay_s2_validation(args.threads)
    print(
        f"s2 validation: {r2['takes']} static 0.40 m takes replayed, largest metric difference "
        f"{r2['max_metric_difference_m']:.2g} m (tolerance {S2_METRIC_ATOL_M:g} m), "
        f"{time.perf_counter() - start:.0f} s"
    )
    start = time.perf_counter()
    r3 = replay_s3_release()
    print(
        f"s3 release {r3['take']}: largest trajectory difference {r3['max_trajectory_difference_m']:.2g} m "
        f"(tolerance {S3_TRAJECTORY_ATOL_M:g} m), {time.perf_counter() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
