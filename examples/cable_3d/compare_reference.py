# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare Newton static equilibria with an independent reference-rod prediction.

    python -m examples.cable_3d.compare_reference DATASET REFERENCE --device cuda:0 \
        --numeric dt=0.001,iterations=320 --numeric dt=0.004,iterations=320

REFERENCE is a JSON with "parameters" (this case's names) and "predictions" (take id -> flattened
band positions relative to the first band, metres). One take per condition is simulated. This is a
qualification diagnostic; it does not start a calibration.
"""

import argparse
import json
import time

import numpy as np

from newton_calibration import Template

from .evidence import experiments, load_records
from .rod import StaticCableAsset
from .run import BASE_NUMERIC, DISCRETIZATION, FIXED


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("reference")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--numeric", action="append", default=[], help="comma list of numeric overrides")
    ap.add_argument("--segment", type=float, default=DISCRETIZATION["segment_length_m"])
    ap.add_argument("--all-takes", action="store_true")
    ap.add_argument("--only", action="append", default=[], help="take id(s) to simulate")
    args = ap.parse_args()
    ref = json.loads(open(args.reference).read())
    _, recs = load_records(args.dataset, card="EXP-01", lengths=(0.30, 0.50))
    exps, settings = experiments(recs, split="development")
    chosen, seen = [], set()
    for e in exps:
        cond = settings[e.id]["condition"]
        if args.only and e.id not in args.only:
            continue
        if args.all_takes or args.only or cond not in seen:
            chosen.append(e)
            seen.add(cond)
    params = {**FIXED, **ref["parameters"]}
    for spec in args.numeric or [""]:
        numeric = dict(BASE_NUMERIC, device=args.device)
        for item in filter(None, spec.split(",")):
            k, v = item.split("=")
            numeric[k] = type(BASE_NUMERIC[k])(float(v)) if k in BASE_NUMERIC else float(v)
        template = Template(
            numeric_settings=numeric,
            discretization={"segment_length_m": args.segment},
            fixed_parameters={},
            experiment_settings=settings,
        ).freeze()
        diffs, t0 = [], time.time()
        asset = StaticCableAsset(params)
        for e in chosen:
            env = asset.create_batch_environment(template, [params], settings[e.id])
            tr = env.run(np.array([0.0]), seed=0, deadline=None)[0]
            if not hasattr(tr, "values"):
                print(f"  {e.id:<20} {tr}")
                continue
            d = (tr.values[0] - np.asarray(ref["predictions"][e.id])).reshape(-1, 3)
            dist = np.linalg.norm(d, axis=1)
            diffs.append(dist)
            print(
                f"  {e.id:<20} Newton - reference: RMS {1000 * np.sqrt(np.mean(dist**2)):.2f} mm, max {1000 * dist.max():.2f} mm",
                flush=True,
            )
        allp = np.concatenate(diffs) if diffs else np.array([np.nan])
        rms, worst = 1000 * np.sqrt(np.mean(allp**2)), 1000 * np.max(allp)
        print(
            f"{spec or 'base'} seg={args.segment:.3f}: overall RMS {rms:.2f} mm, max {worst:.2f} mm, "
            f"{time.time() - t0:.0f} s for {len(diffs)} takes",
            flush=True,
        )


if __name__ == "__main__":
    main()
