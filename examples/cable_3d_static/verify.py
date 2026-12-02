# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the archived result without a calibration search (CLI; CI runs it).

    python -m examples.cable_3d_static.verify [--workers N] [--takes N]

1. The bundled dataset has the SHA-256 recorded in ``archive/summary.json``.
2. Rebuilding the Tuning from the bundled files gives the template, evidence, evaluation and baseline
   asset identities that the run recorded.
3. The candidate lies inside the parameter space and uses the default asset configuration.
4. Re-simulating the takes at the candidate reproduces the archived shapes under gravity and without
   it and the per-take errors of the training retest and of the validation (each to 1e-6 m), and their
   pass/fail against the recorded limits; the natural shapes reproduce to 1e-9 m; every fitted
   equilibrium is the one reached by ramping gravity from the rest shape.
5. The recorded Newton deployment check (``archive/newton_check.json``, CUDA) belongs to the candidate
   and its takes, its model readback is within limits and its gravity-free shapes match. It is not
   re-run here.

``--takes N`` checks only the first N takes of each split (the identities and natural shapes are
always checked).
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .asset import DEFAULT_CONFIG, plain
from .evidence import DEFAULT_DATASET, experiments, load, sha256
from .gravity_free import _map, compute, load_candidate, take_jobs
from .run import FIXED, build_tuning

ARCHIVE = Path(__file__).resolve().parent / "archive"
POSITION_TOLERANCE_M = 1e-6
NATURAL_TOLERANCE_M = 1e-9


def _errors(measured, predicted):
    d = np.linalg.norm(np.asarray(predicted) - np.asarray(measured), axis=1)
    return float(np.sqrt(np.mean(d**2))), float(d.max())


def check(archive=ARCHIVE, *, workers=1, takes=None, summary=None, shapes=None):
    """Return the list of failed checks (empty when the archive verifies)."""
    archive = Path(archive)
    summary = summary if summary is not None else json.loads((archive / "summary.json").read_text())
    shapes = shapes if shapes is not None else json.loads((archive / "gravity_free.json").read_text())
    failures = []

    def require(condition, message):
        if not condition:
            failures.append(message)

    require(sha256(DEFAULT_DATASET) == summary["dataset"]["sha256"], "bundled dataset differs from the archived run")

    tuning = build_tuning()
    tuning.evidence.prepare()
    rebuilt = {
        "template": tuning.template.resolve().template_id,
        "evidence": tuning.evidence.evidence_id,
        "evaluation": tuning.evaluator.evaluation_id,
        "asset": tuning.asset.asset_id,
    }
    for key, value in rebuilt.items():
        require(
            summary["identity"][key] == value,
            f"{key} identity {value} differs from the run's {summary['identity'][key]}",
        )

    params, config = load_candidate(archive / "candidate_asset.json")
    space = tuning.parameters
    require(
        params == summary["parameters"] == shapes["parameters"], "candidate parameters differ between archive files"
    )
    require(set(params) == set(space.names), "candidate parameter names differ from the parameter space")
    require(
        bool(space.check_bounds(np.array([params[n] for n in space.names]))), "candidate outside the parameter bounds"
    )
    require(config == plain(DEFAULT_CONFIG), "candidate asset configuration differs from the default")

    fresh = compute(params, config, ids=[])
    for length, archived in shapes["natural_shapes"].items():
        deviation = np.abs(np.asarray(fresh["natural_shapes"][length]["points_m"]) - archived["points_m"]).max()
        require(deviation <= NATURAL_TOLERANCE_M, f"natural shape {length} m differs by {deviation:.3g} m")

    _, _, settings = experiments(load(), tip_extension=FIXED["tip_extension"])
    by_split = {}
    for eid in shapes["takes"]:
        by_split.setdefault(settings[eid]["split"], []).append(eid)
    ids = [eid for group in by_split.values() for eid in (group if takes is None else group[:takes])]
    again = compute(params, config, workers=workers, ids=ids)
    recomputed = again["takes"]
    if takes is None:
        for length, mean in shapes["roll_correction_mean_deg"].items():
            change = abs(again["roll_correction_mean_deg"][length] - mean)
            require(change <= 1e-6, f"mean roll correction at {length} m differs by {change:.3g} degrees")
    for eid in ids:
        old, new = shapes["takes"][eid], recomputed[eid]
        for key in ("gravity_m", "gravity_free_m"):
            deviation = np.abs(np.asarray(new[key]) - np.asarray(old[key])).max()
            require(deviation <= POSITION_TOLERANCE_M, f"{eid}: {key} differs by {deviation:.3g} m")
        require(
            new["rest_branch_deviation_m"] <= POSITION_TOLERANCE_M,
            f"{eid}: fitted equilibrium is not the one reached from the rest shape ({new['rest_branch_deviation_m']:.3g} m)",
        )

    limits = summary["validation"]["limits"]
    recorded = {
        r["experiment"]: r for r in summary["training_retest"]["experiments"] + summary["validation"]["experiments"]
    }
    validation_ids = [eid for eid in ids if settings[eid]["split"] == "validation"]
    predicted = dict(
        zip(
            validation_ids,
            _map(take_jobs(params, config, settings, validation_ids, boundary="bars"), workers),
            strict=True,
        )
    )
    for eid in ids:
        s = settings[eid]
        if s["split"] == "training":
            new = recomputed[eid]
            tracked = [i for i, m in enumerate(new["measured_m"]) if m is not None]
            rms, worst = _errors([new["measured_m"][i] for i in tracked], [new["gravity_m"][i] for i in tracked])
        else:
            out = predicted[eid]
            if "error" in out:
                failures.append(f"{eid}: {out['error']}")
                continue
            n = 3 * len(s["markers_m"])
            rms, worst = _errors(s["markers_m"], np.asarray(out["values"][:n]).reshape(-1, 3))
        r = recorded[eid]
        require(
            abs(rms - r["point_rms_m"]) <= POSITION_TOLERANCE_M,
            f"{eid}: point RMS {rms:.9f} m, recorded {r['point_rms_m']:.9f} m",
        )
        require(
            abs(worst - r["max_point_error_m"]) <= POSITION_TOLERANCE_M,
            f"{eid}: maximum point error {worst:.9f} m, recorded {r['max_point_error_m']:.9f} m",
        )
        lim = limits[s["split"]]
        passed = rms <= lim["take_point_rms_m"] and worst <= lim["take_max_point_error_m"]
        require(passed == r["passed"], f"{eid}: recorded pass/fail {r['passed']} does not follow from the limits")
    require(
        summary["training_retest"]["passed"] == all(r["passed"] for r in summary["training_retest"]["experiments"]),
        "training retest outcome does not follow from its experiments",
    )
    require(summary["numerical_qualification"]["passed"], "numerical qualification did not pass")
    require(math.isfinite(summary["objective"]), "nonfinite archived objective")

    newton = archive / "newton_check.json"
    if newton.exists():  # recorded on CUDA; only its consistency with the archive is checked here
        report = json.loads(newton.read_text())
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        require(report["candidate_sha256"] == digest, "Newton check belongs to another candidate")
        require(set(report["takes"]) == set(shapes["takes"]), "Newton check covers other takes")
        limits = report["readback"]["limits"]
        require(
            all(v <= limits[k] for k, v in report["readback"]["worst"].items()), "Newton readback beyond its limits"
        )
        require(
            all(t["gravity_free_newton_vs_reference"]["max_point_error_m"] <= 1e-6 for t in report["takes"].values()),
            "Newton gravity-free shapes differ from the reference",
        )
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--takes", type=int, default=None, help="check only the first N takes of each split")
    args = ap.parse_args()
    began = time.monotonic()
    failures = check(workers=args.workers, takes=args.takes)
    for message in failures:
        print("FAILED:", message)
    summary = json.loads((ARCHIVE / "summary.json").read_text())
    print(
        f"{'verified' if not failures else 'not verified'} in {time.monotonic() - began:.0f} s; "
        f"recorded outcome {summary['acceptance']} ({summary['termination_reason']})"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
