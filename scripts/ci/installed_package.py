# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise an installed wheel that has only the declared core dependencies (CLI).

    <environment>/bin/python scripts/ci/installed_package.py --legacy-asset FIXTURE --workspace DIR

Run it with the interpreter of an environment that holds the wheel and nothing else, from a
directory outside the source checkout. It fails when the package is imported from a checkout,
when an optional dependency is importable (the check would then not cover the core install),
or when the public imports, the GridSearch demo, asset migration and reload, or the
missing-dependency message do not work.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

OPTIONAL = ("cma", "scipy", "newton", "warp", "pxr", "pyglet")


def demo(case: str, optimizer: str, workspace: Path) -> tuple[int, dict]:
    command = [sys.executable, "-m", "newton_calibration", "demo", "--case", case, "--optimizer", optimizer]
    done = subprocess.run([*command, "--workspace", str(workspace)], capture_output=True, text=True, check=False)
    print(done.stdout, done.stderr, sep="\n")
    return done.returncode, json.loads(done.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy-asset", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()

    import newton_calibration  # noqa: PLC0415
    from newton_calibration import Template, Tuning  # noqa: F401, PLC0415
    from newton_calibration.examples import SlidingAsset  # noqa: PLC0415
    from newton_calibration.migrate_asset import main as migrate  # noqa: F401, PLC0415

    location = Path(newton_calibration.__file__).resolve()
    if "site-packages" not in location.parts:
        raise SystemExit(f"newton_calibration was imported from {location}, not from an installed wheel")
    present = [name for name in OPTIONAL if importlib.util.find_spec(name) is not None]
    if present:
        raise SystemExit(f"optional dependencies are installed, so the core install is not checked: {present}")
    if importlib.util.find_spec("newton_calibration.tests") is not None:
        raise SystemExit("the wheel ships the test package")

    code, result = demo("sliding", "grid", args.workspace / "sliding")
    if code != 0 or result["acceptance"] != "accepted":
        raise SystemExit(f"GridSearch demo: exit {code}, {result['acceptance']} ({result['termination_reason']})")
    released = SlidingAsset({}).reload(result["asset_path"])
    if dict(released.baseline_parameters) != result["parameters"]:
        raise SystemExit(f"released asset reloads as {dict(released.baseline_parameters)}, not {result['parameters']}")

    migrated = args.workspace / "migrated.json"
    command = [sys.executable, "-m", "newton_calibration.migrate_asset", str(args.legacy_asset), str(migrated)]
    subprocess.run(command, check=True)
    friction = SlidingAsset({}).reload(migrated).baseline_parameters["friction"]
    if friction != 0.35:
        raise SystemExit(f"migrated legacy asset has friction {friction}, expected 0.35")

    # CMA-ES needs the cma extra: the run must fail and say which extra to install.
    code, result = demo("oscillator", "cma_es", args.workspace / "oscillator")
    state = json.loads((Path(result["run_directory"]) / "run_state.json").read_text())
    if code == 0 or result["acceptance"] != "run_failed" or "newton-calibration[cma]" not in str(state["errors"]):
        raise SystemExit(f"CMA-ES without cma: exit {code}, {result['acceptance']}, errors {state['errors']}")
    print("installed wheel: public imports, GridSearch demo, asset reload, migration and optional boundary passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
