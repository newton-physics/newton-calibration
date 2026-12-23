# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Report the Newton runtime a job imports and fail when it is not the intended one (CLI).

    python scripts/ci/newton_runtime.py --expect-pinned [--output runtime.json]
    python scripts/ci/newton_runtime.py --expect-revision SHA [--output runtime.json]

``--expect-pinned`` checks the exact Newton and Warp releases declared by the
``newton`` extra. The locked install supplies the PyPI artifact hashes.
``--expect-revision`` checks the Git commit recorded by the installer for the
scheduled compatibility job, which uses the Warp version required by that commit.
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


def pinned_runtime(pyproject: str) -> dict[str, str | None]:
    """Read the exact Newton and Warp release pins for the index installation."""
    requirements = tomllib.loads(pyproject)["project"]["optional-dependencies"]["newton"]
    newton = [m[1] for r in requirements if (m := re.fullmatch(r"newton==(\d+\.\d+\.\d+)", r))]
    warp = [m[1] for r in requirements if (m := re.fullmatch(r"warp-lang==(\d+\.\d+\.\d+)", r))]
    if len(newton) != 1 or len(warp) != 1:
        raise ValueError(f"the newton extra must pin exact Newton and Warp releases: {requirements}")
    return {"newton": newton[0], "warp": warp[0], "newton_revision": None}


def installed_revision(distribution: str) -> str | None:
    """Return the Git revision or None for a package installed from an index."""
    record = importlib.metadata.distribution(distribution).read_text("direct_url.json")
    if record is None:
        return None
    vcs = json.loads(record).get("vcs_info", {})
    if vcs.get("vcs") != "git" or not vcs.get("commit_id"):
        raise ValueError(f"{distribution} must come from an index or a Git revision")
    return vcs["commit_id"]


def mismatches(runtime: dict[str, object], expected: dict[str, str | None]) -> list[str]:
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
