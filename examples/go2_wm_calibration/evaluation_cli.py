# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the Go2 Ideal, WM-only, and Truth Newton comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import run_evaluation


def main(argv=None):
    """Forward command-line artifact paths to the reusable evaluation backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "corpus", "ideal", "private-configs", "fits", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--robot-profile", type=Path, help="Saved effective_profile.json for identification overrides")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--robot-ids", nargs="+")
    parser.add_argument("--rotations", nargs="+")
    parser.add_argument("--window-control-steps", type=int, default=256)
    parser.add_argument("--score-control-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--mode", choices=("both", "open", "closed"), default="both")
    args = parser.parse_args(argv)
    options = vars(args).copy()
    if args.robot_profile is not None:
        options["robot_profile"] = json.loads(args.robot_profile.read_text())
    report = run_evaluation(**options)
    print(
        json.dumps(
            {"complete": report["complete"], "output": str(args.out.resolve()), "timings_s": report["timings_s"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
