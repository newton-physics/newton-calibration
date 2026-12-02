# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record a finished run in ``archive/`` (CLI).

    python -m examples.cable_3d_static.archive --run-dir RUNS/<run> [--output-dir DIR] [--workers N]

Writes ``candidate_asset.json`` (the exported candidate, unchanged), ``summary.json`` (outcome,
identities, numerical qualification, identifiability, per-take retest and validation errors, without
machine paths) and ``gravity_free.json`` (``gravity_free.compute`` at the candidate). Refuses to
overwrite an existing file.
"""

import argparse
import json
import shutil
from pathlib import Path

from .evidence import DEFAULT_DATASET, sha256
from .gravity_free import compute, load_candidate

CASE = Path(__file__).resolve().parent


def _experiments(report):
    keys = ("experiment", "split", "valid", "point_rms_m", "max_point_error_m", "passed")
    return [{k: r[k] for k in keys} for r in (report or {}).get("experiments", [])]


def summarize(run_dir, dataset=DEFAULT_DATASET):
    run_dir = Path(run_dir)
    state = json.loads((run_dir / "run_state.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    resolved = json.loads((run_dir / "resolved.json").read_text())
    reports = state["analysis_reports"]
    numerical = reports["numerical"]
    identifiability = reports["identifiability"]
    validation = state["validation_report"] or {}
    usage = state["budget_usage"]
    return {
        "run_id": state["run_id"],
        "identity": state["identity"],
        "acceptance": result["acceptance"],
        "termination_reason": result["termination_reason"],
        "elapsed_s": state["elapsed_s"],
        "versions": {k: resolved["versions"][k] for k in ("python", "numpy") if k in resolved["versions"]},
        "dataset": {"file": "data/static_shapes.json", "sha256": sha256(dataset)},
        "parameters": result["parameters"],
        "baseline_objective": next(b["objectives"][0] for b in state["batch_history"] if b["purpose"] == "baseline"),
        "objective": state["best_candidate"]["objective"],
        "max_error": state["best_candidate"]["max_error"],
        "numerical_qualification": {
            "passed": numerical["passed"],
            "tolerance": numerical["tolerance"],
            "feature_difference_max": [p["feature_difference_max"] for p in numerical["probes"]],
        },
        "identifiability": {
            k: identifiability[k] for k in ("rank", "raw_dimension", "conclusive", "singular_values", "threshold")
        },
        "optimizer": state["optimizer_snapshot"]["diagnostics"],
        "rollouts": {k: v["rollouts"] for k, v in usage.items()},
        "training_retest": {
            "passed": reports.get("training_retest", {}).get("passed"),
            "experiments": _experiments(reports.get("training_retest")),
        },
        "validation": {
            "passed": validation.get("passed"),
            "status": validation.get("status"),
            "experiments": _experiments(validation),
            "numerical_retest": validation.get("numerical_retest"),
            "limits": validation.get("limits"),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--output-dir", default=str(CASE / "archive"))
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    run_dir, out = Path(args.run_dir), Path(args.output_dir)
    files = [out / n for n in ("candidate_asset.json", "summary.json", "gravity_free.json")]
    existing = [str(f) for f in files if f.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing}")
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(run_dir)
    params, config = load_candidate(run_dir / "candidate_asset.json")
    shapes = compute(params, config, workers=args.workers)
    shutil.copyfile(run_dir / "candidate_asset.json", files[0])
    files[1].write_text(json.dumps(summary, indent=1) + "\n")
    files[2].write_text(json.dumps(shapes, indent=1) + "\n")
    print(summary["acceptance"], summary["termination_reason"], "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
