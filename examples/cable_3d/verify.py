# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the archived S2 and S3 results against the bundled evidence; no simulation, no optimizer.

    python -m examples.cable_3d.verify

1. Rebuilds both stages from ``data/`` and ``configs/`` (construction only) and requires the
   template and evidence identities recorded by the original runs: the bundled data are the data
   the runs used, down to every experiment setting.
2. Re-scores the archived incumbent predictions with the runs' evaluator and requires the recorded
   objectives and maximum errors.
3. Recomputes the per-take point errors of the training retest from the archived predictions.
4. Checks the recorded outcomes: numerical qualification, identifiability, training and numerical
   retests, the S2 validation on the 0.40 m shapes, and that neither run claims acceptance by
   itself (``unvalidated``: validation is external to the runs).

Needs the ``rod`` extra (JAX, Python 3.12 or later) because the stage factories import the
reference rod. ``replay.py`` re-simulates selected takes.
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from newton_calibration import Episode, Evaluator, Evidence, Trace

CASE = Path(__file__).resolve().parent
DATA = CASE / "data"
CONFIGS = CASE / "configs"
ARCHIVE = CASE / "archive"
OBJECTIVE_RTOL = 1.0e-12
POINT_ATOL_M = 1.0e-9


def load_json(path):
    return json.loads(Path(path).read_text())


def build_stages(workspace):
    """S2 and S3 Tunings from the bundled files (construction only)."""
    from . import run as s2  # noqa: PLC0415  (imports the reference rod: needs the rod extra)
    from . import s3  # noqa: PLC0415

    stage2 = s2.build_tuning(
        dataset=DATA / "static_shapes.json",
        baseline=CONFIGS / "s2-baseline.json",
        thresholds=CONFIGS / "s2-thresholds.json",
        workspace=Path(workspace) / "s2",
    )
    stage3 = s3.build_tuning(
        dataset=DATA / "static_shapes.json",
        release_npz=DATA / "release.npz",
        release_summary=DATA / "release.json",
        s2_run=ARCHIVE / "s2",
        baseline=CONFIGS / "s3-baseline.json",
        thresholds=CONFIGS / "s3-thresholds.json",
        workspace=Path(workspace) / "s3",
    )
    return {"s2": stage2, "s3": stage3}


def check_identity(stage, tuning):
    resolved = load_json(ARCHIVE / stage / "resolved.json")
    identity = resolved["identity"]
    if tuning.template.template_id != identity["template"]:
        raise AssertionError(f"{stage}: rebuilt template differs from run {resolved['run_id']}")
    # The run recorded its input file names (dataset.json, the run directory name); data/README.md
    # maps them to the bundled files. The experiments themselves must be identical.
    evidence = Evidence(
        tuning.evidence.train_data, tuning.evidence.validation_data, sources=resolved["evidence_sources"]
    )
    evidence.prepare()
    if evidence.fingerprint() != identity["evidence"]:
        raise AssertionError(f"{stage}: rebuilt evidence differs from run {resolved['run_id']}")
    if tuning.evaluator.evaluation_id != identity["evaluation"]:
        raise AssertionError(f"{stage}: evaluator differs from run {resolved['run_id']}")
    candidate = load_json(ARCHIVE / stage / "candidate_asset.json")["parameters"]
    summary = load_json(ARCHIVE / stage / "summary.json")
    if candidate != summary["best_candidate"]["parameters"]:
        raise AssertionError(f"{stage}: candidate asset and best candidate differ")
    return evidence.train_data


def rescore(stage, experiments, predictions):
    summary = load_json(ARCHIVE / stage / "summary.json")
    best = summary["best_candidate"]
    episodes = []
    for e in experiments:
        values = predictions[f"{stage}|{e.id}"]
        if values.shape != e.reference.shape or not np.isfinite(values).all():
            raise AssertionError(f"{stage}: invalid archived prediction for {e.id}")
        episodes.append(Episode("archived", e.id, 0, "completed", Trace(e.times, values)))
    if len(predictions_for(stage, predictions)) != len(experiments):
        raise AssertionError(f"{stage}: archived predictions and experiments differ")
    objectives, metrics, _, valid, _ = Evaluator(loss="squared_error").score_batch(episodes, ("archived",), experiments)
    if not bool(valid[0]):
        raise AssertionError(f"{stage}: evaluator rejected the archived predictions")
    np.testing.assert_allclose(objectives[0], best["objective"], rtol=OBJECTIVE_RTOL, atol=0)
    np.testing.assert_allclose(metrics[0, 1], best["max_error"], rtol=OBJECTIVE_RTOL, atol=0)
    return float(objectives[0])


def predictions_for(stage, predictions):
    return [k for k in predictions if k.startswith(f"{stage}|")]


def check_training_retest(stage, experiments, predictions, limits):
    report = load_json(ARCHIVE / stage / "summary.json")["training_retest"]
    if report["passed"] is not True or len(report["experiments"]) != len(experiments):
        raise AssertionError(f"{stage}: training retest did not pass on every take")
    by_id = {e.id: e for e in experiments}
    worst = 0.0
    for entry in report["experiments"]:
        e = by_id[entry["experiment"]]
        d = (predictions[f"{stage}|{e.id}"] - e.reference)[e.mask].reshape(-1, 3)
        err = np.linalg.norm(d, axis=1)
        rms = float(np.sqrt(np.mean(err**2)))
        np.testing.assert_allclose(rms, entry["point_rms_m"], rtol=0, atol=POINT_ATOL_M)
        if stage == "s2":
            np.testing.assert_allclose(err.max(), entry["max_point_error_m"], rtol=0, atol=POINT_ATOL_M)
            ok = rms <= limits["take_point_rms_m"] and err.max() <= limits["take_max_point_error_m"]
        else:
            ok = rms <= entry["limit_m"]
        if not (ok and entry["passed"]):
            raise AssertionError(f"{stage}: training retest of {e.id} does not pass its recorded gate")
        worst = max(worst, rms)
    return worst


def check_outcome(stage):
    summary = load_json(ARCHIVE / stage / "summary.json")
    ident = summary["identifiability"]
    checks = {
        "numerical qualification passed": summary["numerical_qualification"]["passed"] is True,
        "identifiability conclusive at full rank": ident["conclusive"] is True
        and ident["rank"] == ident["raw_dimension"],
        "numerical retest passed": bool(summary["numerical_retest"])
        and all(c["passed"] for c in summary["numerical_retest"]),
        "acceptance unvalidated": summary["acceptance"] == "unvalidated"
        and summary["validation_status"] == "unvalidated",
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"{stage}: recorded outcome differs: {failed}")
    return summary


def check_s2_validation(limits):
    report = load_json(ARCHIVE / "s2" / "holdout.json")
    if report["run_directory"] != load_json(ARCHIVE / "s2" / "resolved.json")["run_id"]:
        raise AssertionError("S2 validation report belongs to another run")
    for key in ("take_point_rms_m", "take_max_point_error_m", "condition_point_rms_m"):
        if report["limits"][key] != limits[key]:
            raise AssertionError(f"S2 validation used another {key}")
    shapes = load_json(DATA / "static_shapes.json")["records"]
    takes = {f"{r['condition']}/{r['repeat']}" for r in shapes if r["split"] == "s2_validation"}
    if set(report["takes"]) != takes:
        raise AssertionError("S2 validation takes differ from the bundled 0.40 m shapes")
    for take, entry in report["takes"].items():
        ok = (
            entry["point_rms_m"] <= limits["take_point_rms_m"]
            and entry["max_point_error_m"] <= limits["take_max_point_error_m"]
        )
        if ok != entry["passed"] or not ok:
            raise AssertionError(f"S2 validation take {take} does not pass its recorded gate")
    for condition, entry in report["conditions"].items():
        if not (entry["passed"] and entry["mean_shape_point_rms_m"] <= limits["condition_point_rms_m"]):
            raise AssertionError(f"S2 validation condition {condition} does not pass")
    if report["passed"] is not True:
        raise AssertionError("S2 validation did not pass")
    return {
        "takes": len(report["takes"]),
        "worst_point_rms_m": max(t["point_rms_m"] for t in report["takes"].values()),
        "worst_max_point_error_m": max(t["max_point_error_m"] for t in report["takes"].values()),
    }


def verify():
    limits = {s: load_json(CONFIGS / f"{s}-thresholds.json") for s in ("s2", "s3")}
    with np.load(ARCHIVE / "predictions.npz", allow_pickle=False) as saved:
        predictions = {k: saved[k] for k in saved.files}
    with tempfile.TemporaryDirectory() as workspace:
        stages = build_stages(workspace)
    result = {"simulation_executed": False}
    for stage, tuning in stages.items():
        experiments = check_identity(stage, tuning)
        summary = check_outcome(stage)
        result[stage] = {
            "run_id": summary["run_id"],
            "experiments": len(experiments),
            "objective": rescore(stage, experiments, predictions),
            "worst_training_point_rms_m": check_training_retest(stage, experiments, predictions, limits[stage]),
            "acceptance": summary["acceptance"],
            "parameters": summary["best_candidate"]["parameters"],
        }
    result["s2"]["validation_0_40_m"] = check_s2_validation(limits["s2"])
    return result


def main():
    result = verify()
    for stage in ("s2", "s3"):
        r = result[stage]
        print(
            f"{stage}: run {r['run_id']}, {r['experiments']} takes, objective {r['objective']:.6g}, "
            f"worst training point RMS {r['worst_training_point_rms_m'] * 1e3:.2f} mm, acceptance {r['acceptance']}"
        )
    v = result["s2"]["validation_0_40_m"]
    print(
        f"s2 validation on {v['takes']} static 0.40 m takes: passed, worst point RMS "
        f"{v['worst_point_rms_m'] * 1e3:.1f} mm, worst point error {v['worst_max_point_error_m'] * 1e3:.1f} mm"
    )
    print("verified without simulation")


if __name__ == "__main__":
    main()
