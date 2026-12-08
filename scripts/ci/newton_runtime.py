# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Report the Newton runtime a job imports and fail when it is not the intended one (CLI).

    python scripts/ci/newton_runtime.py --expect-pinned [--output runtime.json]
    python scripts/ci/newton_runtime.py --expect-revision SHA [--output runtime.json]

``--expect-pinned`` requires the Newton revision and the Warp version of the ``newton`` extra in
``pyproject.toml``. ``--expect-revision`` requires that Newton commit and accepts the Warp version
that came with it. The revision is the commit that the installer recorded for the installed
package, so an environment that fell back to another Newton fails here before any test runs.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pinned_runtime(pyproject: str) -> dict[str, str]:
    """Return the Newton commit and Warp version declared by the ``newton`` extra."""
    requirements = tomllib.loads(pyproject)["project"]["optional-dependencies"]["newton"]
    newton = [m[1] for r in requirements if (m := re.fullmatch(r"newton @ git\+https://\S+@([0-9a-f]{40})", r))]
    warp = [m[1] for r in requirements if (m := re.fullmatch(r"warp-lang==(\S+)", r))]
    if len(newton) != 1 or len(warp) != 1:
        raise ValueError(f"the newton extra must pin one Newton commit and one Warp version: {requirements}")
    return {"newton_revision": newton[0], "warp": warp[0]}


def installed_revision(distribution: str) -> str:
    """Return the Git commit recorded for an installed distribution."""
    record = importlib.metadata.distribution(distribution).read_text("direct_url.json")
    commit = json.loads(record).get("vcs_info", {}).get("commit_id") if record else None
    if not commit:
        raise ValueError(f"{distribution} was not installed from a Git revision; its source cannot be verified")
    return commit


def mismatches(runtime: dict[str, str], expected: dict[str, str]) -> list[str]:
    """Name every expected field that the runtime does not match."""
    return [
        f"{field}: expected {value}, found {runtime.get(field)}"
        for field, value in expected.items()
        if runtime.get(field) != value
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--expect-pinned", action="store_true")
    group.add_argument("--expect-revision", metavar="SHA")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import newton
    import numpy as np  # noqa: PLC0415
    import warp as wp

    expected = (
        pinned_runtime((ROOT / "pyproject.toml").read_text())
        if args.expect_pinned
        else {"newton_revision": args.expect_revision}
    )
    runtime = {
        "newton_revision": installed_revision("newton"),
        "newton": newton.__version__,
        "newton_path": str(Path(newton.__file__).resolve().parent),
        "warp": importlib.metadata.version("warp-lang"),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "devices": [device.alias for device in wp.get_devices()],
        "calibration_revision": os.environ.get("GITHUB_SHA"),
    }
    report = {"expected": expected, "runtime": runtime, "mismatches": mismatches(runtime, expected)}
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    for problem in report["mismatches"]:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if report["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
