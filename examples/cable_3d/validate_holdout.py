# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""External validation of an S2 candidate on sealed holdout shapes.

    python -m examples.cable_3d.validate_holdout --run-dir RUN --holdout HOLDOUT.json \
        --thresholds THRESHOLDS.json --length 0.40 [--output REPORT.json]

Declared protocol (frozen with the thresholds before any holdout result is seen):
1. All material and rest-shape parameters come unchanged from RUN/candidate_asset.json; numerics,
   discretization and fixed parameters from RUN/resolved.json. The forward model is the one the run
   used (reference rod or Newton SolverVBD, from the recorded numeric settings).
2. The clamp distance of the holdout length follows the tip-band rule: free length minus the
   largest tracked band arc at that length.
3. Only the clamp roll correction of each take is fitted (the cable is re-clamped between repeats
   and the clamp does not hold roll exactly), by a coarse then fine grid over +/-25 deg minimizing
   that take's point RMS. Revised from one roll per condition on 2026-11-19 (user decision), before
   any holdout result was computed.
4. Gates per take (point RMS, max point error) and per condition (mean-shape point RMS).
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from newton_calibration import SimulationError, Template

from .evidence import experiments, length_key, load_records


def _shapes(template, specs, threads=16):
    """Equilibrium nodes, segment length and free length per (settings, parameters) spec.

    Reference-rod solves are independent and start cold from the rest shape, so they run on
    ``threads`` CPU threads (as the Tuning's rollout does) and the results do not depend on order.
    """
    if template.numeric_settings.get("solver") == "reference_rod_float64":
        from .refrod_asset import ReferenceCable  # noqa: PLC0415

        solver = ReferenceCable(
            template.discretization["segment_length_m"], template.numeric_settings["solver_tolerance"]
        )
        with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
            return list(pool.map(lambda spec: solver.solve(*spec), specs))
    from .rod import CableModel  # noqa: PLC0415  (Newton and Warp only for this solver)

    model = CableModel(template, specs)
    nodes = model.solve(deadline=None)
    return [
        b if isinstance(b, SimulationError) else (b, rod["h"], rod["length"])
        for rod, b in zip(model.rods, nodes, strict=True)
    ]


def evaluate(template, params, takes, rolls_by_take, threads=16):
    """Solve every take x every candidate roll. Returns point errors per (take id, roll)."""
    specs, index = [], []
    for exp, s in takes:
        for r in rolls_by_take[exp.id]:
            specs.append((s, {**params, f"roll_{s['roll_key']}": float(r)}))
            index.append((exp, s, float(r)))
    out = {}
    for (exp, s, r), result in zip(index, _shapes(template, specs, threads), strict=True):
        if isinstance(result, SimulationError):
            out[(exp.id, r)] = None
            continue
        b, h, _ = result
        arc = np.arange(len(b)) * h
        pos = float(params[f"d0_{s['length_key']}"]) + np.asarray(s["band_arcs_m"])
        pts = np.column_stack([np.interp(pos, arc, b[:, c]) for c in range(3)])
        out[(exp.id, r)] = ((pts - pts[0])[1:].reshape(1, -1) - exp.reference).reshape(-1, 3)
    return out


def point_rms(d):
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))


def best_roll(res, take_id, rolls):
    scored = [(point_rms(res[(take_id, r)]), r) for r in rolls if res[(take_id, r)] is not None]
    if not scored:
        raise SystemExit(f"{take_id}: no converged equilibrium on the roll grid")
    return min(scored)[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--length", type=float, default=0.40)
    ap.add_argument("--output")
    args = ap.parse_args()
    limits = json.loads(Path(args.thresholds).read_text())
    if limits.get("approved_by_user") is not True:
        raise SystemExit("thresholds file must record approved_by_user: true")
    run = Path(args.run_dir)
    resolved = json.loads((run / "resolved.json").read_text())
    candidate = json.loads((run / "candidate_asset.json").read_text())["parameters"]
    snap = resolved["template"]
    _, recs = load_records(args.holdout, card="EXP-01", lengths=(args.length,))
    exps, settings = experiments(recs, split="holdout", seed0=1000)
    lk = length_key(args.length)
    params = {**snap["fixed_parameters"], **candidate}
    params[f"d0_{lk}"] = args.length - max(s["band_arcs_m"][-1] for s in settings.values())
    template = Template(
        numeric_settings=snap["numeric_settings"],
        discretization=snap["discretization"],
        fixed_parameters={},
        experiment_settings=settings,
    ).freeze()
    takes = [(e, settings[e.id]) for e in exps]
    coarse = {e.id: np.arange(-25.0, 25.01, 2.5) for e, _ in takes}
    res = evaluate(template, params, takes, coarse)
    fine = {}
    for e, _ in takes:
        fine[e.id] = np.clip(best_roll(res, e.id, coarse[e.id]) + np.arange(-2.5, 2.51, 0.5), -25.0, 25.0)
    res = evaluate(template, params, takes, fine)
    report = {
        "protocol": __doc__.split("Declared protocol")[1].strip(),
        "limits": limits,
        "run_directory": str(run),
        "d0_m": params[f"d0_{lk}"],
        "conditions": {},
        "takes": {},
    }
    passed = True
    by_condition = {}
    for e, s in takes:
        roll = best_roll(res, e.id, fine[e.id])
        if abs(roll) >= 25.0:
            print(f"warning: {e.id} roll correction at the grid limit ({roll} deg)")
        d = res[(e.id, roll)]
        dist = np.linalg.norm(d, axis=1)
        rms, worst = float(np.sqrt(np.mean(dist**2))), float(dist.max())
        ok = rms <= limits["take_point_rms_m"] and worst <= limits["take_max_point_error_m"]
        report["takes"][e.id] = {
            "roll_correction_deg": roll,
            "point_rms_m": rms,
            "max_point_error_m": worst,
            "passed": ok,
        }
        passed &= ok
        by_condition.setdefault(s["condition"], []).append(d)
        print(
            f"{e.id:<20} roll {roll:+5.1f} deg  point RMS {1000 * rms:5.1f} mm  max {1000 * worst:5.1f} mm  {'pass' if ok else 'FAIL'}"
        )
    for c, ds in sorted(by_condition.items()):
        n = min(len(d) for d in ds)
        score = point_rms(np.mean([d[:n] for d in ds], axis=0))
        ok_c = score <= limits["condition_point_rms_m"]
        report["conditions"][c] = {"mean_shape_point_rms_m": score, "passed": ok_c}
        passed &= ok_c
        print(f"{c:<20} mean-shape point RMS {1000 * score:5.1f} mm  {'pass' if ok_c else 'FAIL'}")
    report["passed"] = bool(passed)
    print("holdout validation:", "PASSED" if passed else "FAILED")
    if args.output:
        out = Path(args.output)
        if out.exists():
            raise SystemExit(f"{out} exists; validation reports are never overwritten")
        out.write_text(json.dumps(report, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
