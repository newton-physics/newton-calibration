# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drive models of the actuator example: their quantities and where Newton stores them.

A joint group names its drive model. The model declares which quantities the
configuration provides for every joint of the group, whether each can be calibrated
or only fixed, and which Newton model array holds it. Configuration validation,
case construction, the Newton population and the USD export all read this table.

Only ``joint_pd`` exists: the joint position-target PD drive that ``SolverMuJoCo``
simulates as a MuJoCo actuator. Adding a drive model means adding its entry here, its
parameter model in :mod:`.schema`, and its support in the population and USD export.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DriveQuantity:
    """One quantity of a drive model."""

    model_array: str
    """Per-DOF :class:`newton.Model` array that holds the quantity."""
    unit: str
    """Unit for a revolute joint."""
    calibratable: bool = True
    """Whether the configuration may give a search range; otherwise only a fixed value."""


DRIVE_JOINT_PD = {
    "stiffness": DriveQuantity("joint_target_ke", "N m/rad"),
    "damping": DriveQuantity("joint_target_kd", "N m s/rad"),
    "dry_friction": DriveQuantity("joint_friction", "N m"),
    "viscous_friction": DriveQuantity("joint_damping", "N m s/rad"),
    "armature": DriveQuantity("joint_armature", "kg m^2"),
    "effort_limit": DriveQuantity("joint_effort_limit", "N m", calibratable=False),
    # Written and read back like the others; SolverMuJoCo does not enforce it.
    "velocity_limit": DriveQuantity("joint_velocity_limit", "rad/s", calibratable=False),
}
"""Joint position-target PD drive simulated by ``SolverMuJoCo``."""

DRIVES = {"joint_pd": DRIVE_JOINT_PD}
"""Drive models by the name a joint group uses."""


def calibratable_quantities(drive: str) -> tuple[str, ...]:
    """Quantities of ``drive`` that a configuration gives as a search range."""
    return tuple(name for name, quantity in DRIVES[drive].items() if quantity.calibratable)


def fixed_quantities(drive: str) -> tuple[str, ...]:
    """Quantities of ``drive`` that a configuration gives as a fixed value."""
    return tuple(name for name, quantity in DRIVES[drive].items() if not quantity.calibratable)
