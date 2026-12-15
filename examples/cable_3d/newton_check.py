# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deployment check: Newton SolverVBD against the reference rod at a fitted S2 candidate.

    python -m examples.cable_3d.newton_check --run-dir RUN --dataset DEV.json --device cuda:0 \
        [--holdout HOLDOUT.json --holdout-report REPORT.json --length 0.40] [--output CHECK.json]

The material and rest-shape parameters, the clamp distances and the per-take roll corrections come
unchanged from RUN (candidate_asset.json and resolved.json). Every development take is solved with
the reference rod (the run's numerics) and with SolverVBD at the case's Newton numerics
(``run.BASE_NUMERIC``, 10 mm segments). With a holdout report, the holdout takes are added with the
roll corrections and clamp distance that report fitted; nothing is refitted here.

Reported per take: Newton - reference, Newton - measurement and reference - measurement (point RMS
and maximum over the tracked bands). This is a recorded diagnostic (user decision 2026-11-18), not a
gate; it never changes the calibration result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from newton_calibration import SimulationError, Template

from .evidence import experiments, length_key, load_records
from .run import BASE_NUMERIC, DEV_LENGTHS, DISCRETIZATION
from .validate_holdout import _shapes


def band_errors(result, params, settings, reference):
    """Band positions relative to the first band and their errors to ``reference`` (metres)."""
    nodes, h, _ = result
    arc = np.arange(len(nodes)) * h
    pos = float(params[f"d0_{settings['length_key']}"]) + np.asarray(settings["band_arcs_m"])
    if pos[-1] > arc[-1] + 1e-9:
        raise ValueError(f"observed arc {pos[-1]:.4f} m beyond the free length {arc[-1]:.4f} m")
    pts = np.column_stack([np.interp(pos, arc, nodes[:, c]) for c in range(3)])
    rel = (pts - pts[0])[1:]
    return rel, rel - np.asarray(reference).reshape(-1, 3)


def summary(d):
    dist = np.linalg.norm(d, axis=1)
    return {"point_rms_m": float(np.sqrt(np.mean(dist**2))), "max_point_error_m": float(dist.max())}


def _fmt(row, key):
    v = row.get(key)
    return f"{1000 * v['point_rms_m']:5.2f}/{1000 * v['max_point_error_m']:5.2f}" if v else "  failed  "


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--holdout")
    ap.add_argument("--holdout-report")
    ap.add_argument("--length", type=float, default=0.40, help="holdout free length (m)")
    ap.add_argument("--output")
    args = ap.parse_args()
    if bool(args.holdout) != bool(args.holdout_report):
        raise SystemExit("--holdout and --holdout-report go together")
    if args.output and Path(args.output).exists():
        raise SystemExit(f"{args.output} exists; check reports are never overwritten")
    run = Path(args.run_dir)
    snap = json.loads((run / "resolved.json").read_text())["template"]
    candidate = json.loads((run / "candidate_asset.json").read_text())["parameters"]
    base = {**snap["fixed_parameters"], **candidate}

    _, recs = load_records(args.dataset, card="EXP-01", lengths=DEV_LENGTHS)
    exps, settings = experiments(recs, split="development")
    cases = [(e, settings[e.id], base, "development") for e in exps]
    if args.holdout:
        report = json.loads(Path(args.holdout_report).read_text())
        length = args.length
        _, hrecs = load_records(args.holdout, card="EXP-01", lengths=(length,))
        hexps, hset = experiments(hrecs, split="holdout", seed0=1000)
        settings = {**settings, **hset}
        for e in hexps:
            if e.id not in report["takes"]:
                raise SystemExit(f"holdout report has no roll correction for take {e.id}")
            s = hset[e.id]
            p = {
                **base,
                f"d0_{length_key(length)}": float(report["d0_m"]),
                f"roll_{s['roll_key']}": float(report["takes"][e.id]["roll_correction_deg"]),
            }
            cases.append((e, s, p, "holdout"))
    for e, s, p, _ in cases:
        missing = [k for k in (f"roll_{s['roll_key']}", f"d0_{s['length_key']}") if k not in p]
        if missing:
            raise SystemExit(f"take {e.id}: candidate lacks {missing}")

    def template(numeric, discretization):
        return Template(
            numeric_settings=numeric,
            discretization=discretization,
            fixed_parameters={},
            experiment_settings=settings,
        ).freeze()

    specs = [(s, p) for _, s, p, _ in cases]
    reference = _shapes(template(snap["numeric_settings"], snap["discretization"]), specs)
    newton_numeric = dict(BASE_NUMERIC, device=args.device)
    newton = _shapes(template(newton_numeric, DISCRETIZATION), specs)

    out = {
        "run_directory": str(run),
        "reference_numerics": snap["numeric_settings"],
        "reference_discretization": snap["discretization"],
        "newton_numerics": newton_numeric,
        "newton_discretization": DISCRETIZATION,
        "takes": {},
    }
    groups = {}
    for (e, s, p, split), ref, new in zip(cases, reference, newton, strict=True):
        row = {"split": split, "roll_correction_deg": float(p[f"roll_{s['roll_key']}"])}
        if isinstance(ref, SimulationError):
            row["reference_error"] = str(ref)
        else:
            ref_rel, ref_err = band_errors(ref, p, s, e.reference)
            row["reference_vs_measurement"] = summary(ref_err)
        if isinstance(new, SimulationError):
            row["newton_error"] = str(new)
        else:
            new_rel, new_err = band_errors(new, p, s, e.reference)
            row["newton_vs_measurement"] = summary(new_err)
            if "reference_vs_measurement" in row:
                row["newton_vs_reference"] = summary(new_rel - ref_rel)
        out["takes"][e.id] = row
        groups.setdefault(split, []).append(row)
        print(
            f"{e.id:<22} {split:<11} N-R {_fmt(row, 'newton_vs_reference')}"
            f"  N-M {_fmt(row, 'newton_vs_measurement')}  R-M {_fmt(row, 'reference_vs_measurement')}  (RMS/max mm)",
            flush=True,
        )
    out["summary"] = {}
    for split, rows in groups.items():
        entry = {"takes": len(rows), "failed": sum("newton_error" in r or "reference_error" in r for r in rows)}
        for key in ("newton_vs_reference", "newton_vs_measurement", "reference_vs_measurement"):
            vals = [r[key] for r in rows if key in r]
            if vals:
                entry[key] = {
                    "worst_point_rms_m": max(v["point_rms_m"] for v in vals),
                    "worst_max_point_error_m": max(v["max_point_error_m"] for v in vals),
                }
        out["summary"][split] = entry
        print(split, json.dumps(entry))
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
