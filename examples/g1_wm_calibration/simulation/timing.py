# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The retained 500 Hz physics and 50 Hz controller timing contract."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicsTiming:
    """Keep every 2 ms physics state and hold each controller action for 20 ms."""

    physics_dt: float = 0.002
    control_dt: float = 0.02

    def __post_init__(self):
        for name, expected in (("physics_dt", 0.002), ("control_dt", 0.02)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-10)
            ):
                raise ValueError(f"The G1 WM recipe requires {name}={expected}, received {value}")

    @property
    def control_stride(self) -> int:
        return 10

    def to_dict(self) -> dict:
        return {
            "physics_dt": self.physics_dt,
            "control_dt": self.control_dt,
            "recording_dt": self.physics_dt,
            "observation_dt": self.physics_dt,
            "source_physics_dt": self.physics_dt,
            "physics_hz": 500,
            "recording_hz": 500,
            "control_hz": 50,
            "control_stride": self.control_stride,
            "solver_substeps": 1,
            "observation_interpolation": False,
        }
