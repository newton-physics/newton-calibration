# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Extract nominal USD inertial values and probed actuator values into ideal.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..artifacts import write_json
from ..parameters import BODIES
from ._artifacts import require_empty


def mass_specs(layer) -> dict:
    """Find USD prims carrying explicitly authored mass properties."""
    from pxr import Sdf  # noqa: PLC0415

    specs = {}

    def visit(path):
        spec = layer.GetPrimAtPath(path)
        if spec is not None and "physics:mass" in spec.attributes:
            specs[spec.name] = spec

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return specs


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None):
    args = create_parser().parse_args(argv)
    require_empty([args.out])
    from pxr import Sdf  # noqa: PLC0415

    probe = json.loads(args.probe.read_text())
    layer = Sdf.Layer.FindOrOpen(str(args.usd.parent / "payloads" / "Physics" / "physics.usda"))
    if layer is None:
        raise FileNotFoundError("The nominal asset must contain payloads/Physics/physics.usda")
    specs = mass_specs(layer)
    missing = [body for body in BODIES if body not in specs]
    if missing:
        raise ValueError(f"Bodies without MassAPI values: {missing}")

    def value(body, key):
        return specs[body].attributes[key].default

    out = {
        "bodies": list(BODIES),
        "mass": [float(value(body, "physics:mass")) for body in BODIES],
        "com": [list(map(float, value(body, "physics:centerOfMass"))) for body in BODIES],
        "diag": [list(map(float, value(body, "physics:diagonalInertia"))) for body in BODIES],
        "quat": [
            [float(quat.GetReal()), *map(float, quat.GetImaginary())]
            for quat in (value(body, "physics:principalAxes") for body in BODIES)
        ],
        "joints": probe["joint_names"],
        "armature": probe["joint_armature"],
        "effort": probe["joint_effort_limits"],
        "kd": probe["joint_damping"],
    }
    index = [probe["body_names"].index(body) for body in BODIES]
    for slot, body in zip(index, BODIES, strict=True):
        if abs(probe["body_mass"][slot] - out["mass"][BODIES.index(body)]) > 1e-5:
            raise ValueError(f"{body}: scene mass differs from the nominal USD")
    out["scene_body_index"] = index
    write_json(args.out, out)
    print("IDEAL_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
