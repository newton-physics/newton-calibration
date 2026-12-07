# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Author a synthetic target's physical values in a separate copy of the G1 USD."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..parameters import BODIES


def _specs(layer, names) -> dict:
    from pxr import Sdf  # noqa: PLC0415

    found = {}

    def visit(path):
        spec = layer.GetPrimAtPath(path)
        if spec is not None and path.IsPrimPath() and spec.name in names:
            found.setdefault(spec.name, []).append(spec)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def write_target_asset(usd: Path, destination: Path, configs, target: int, joints: list[str]) -> Path:
    """Copy the nominal asset, replacing only the target's retained physical fields."""
    from pxr import Gf, Sdf  # noqa: PLC0415

    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(usd.parent, destination)
    target_usd = destination / "g1_29dof_target.usda"
    (destination / usd.name).rename(target_usd)
    physics = Sdf.Layer.FindOrOpen(str(destination / "payloads" / "Physics" / "physics.usda"))
    if physics is None:
        raise FileNotFoundError("The G1 asset must contain payloads/Physics/physics.usda")
    bodies = _specs(physics, set(BODIES))
    for i, body in enumerate(BODIES):
        (spec,) = [item for item in bodies[body] if "physics:mass" in item.attributes]
        spec.attributes["physics:mass"].default = float(configs["mass"][target, i])
        spec.attributes["physics:centerOfMass"].default = Gf.Vec3f(*map(float, configs["com"][target, i]))
        spec.attributes["physics:diagonalInertia"].default = Gf.Vec3f(*map(float, configs["diag"][target, i]))
    physics.Save()
    mujoco = Sdf.Layer.FindOrOpen(str(destination / "payloads" / "Physics" / "mujoco.usda"))
    if mujoco is None:
        raise FileNotFoundError("The G1 asset must contain payloads/Physics/mujoco.usda")
    found = _specs(mujoco, set(joints))
    for i, joint in enumerate(joints):
        (spec,) = found[joint]
        for attribute, key in (
            ("mjc:armature", "armature"),
            ("mjc:frictionloss", "friction"),
            ("mjc:damping", "damping"),
        ):
            attr = spec.attributes.get(attribute)
            if attr is None:
                attr = Sdf.AttributeSpec(spec, attribute, Sdf.ValueTypeNames.Double, Sdf.VariabilityUniform)
            attr.default = float(configs[key][target, i])
    mujoco.Save()
    return target_usd
