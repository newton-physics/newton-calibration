# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Physical shape gates on band positions (metres), from saved traces.

Limits (all required, from an approved thresholds file):
- take_point_rms_m: RMS over bands of the 3D point error, per take
- take_max_point_error_m: largest 3D point error, per take
The training gate of the core lifecycle uses the same limits through max_objective/max_error in the
Evaluator's normalized units (scale per coordinate).
"""

import numpy as np

from newton_calibration import Validator

from .evidence import SCALE_M


class ShapeValidator(Validator):
    def __init__(self, limits):
        for key in ("take_point_rms_m", "take_max_point_error_m"):
            if not (isinstance(limits.get(key), (int, float)) and limits[key] > 0):
                raise ValueError(f"thresholds must define a positive {key}")
        self.limits = dict(limits)
        # coordinate mean square = point mean square / 3; worst coordinate <= worst point error
        super().__init__(
            max_objective=(limits["take_point_rms_m"] / SCALE_M) ** 2 / 3.0,
            max_error=limits["take_max_point_error_m"] / SCALE_M,
        )

    @staticmethod
    def point_errors(result, experiment):
        episode = result.episode_records[0]
        if episode.status != "completed" or episode.trace is None:
            return None
        d = (np.asarray(episode.trace.values) - experiment.reference)[experiment.mask].reshape(-1, 3)
        return np.linalg.norm(d, axis=1)

    def validate(self, candidate_asset, validation_data, evaluate):
        if not validation_data:
            return {"passed": False, "status": "unvalidated", "experiments": []}
        reports = []
        for experiment in validation_data:
            result = evaluate(candidate_asset, (experiment,))
            err = self.point_errors(result, experiment)
            ok = err is not None and bool(result.valid_mask[0])
            rms = float(np.sqrt(np.mean(err**2))) if ok else float("inf")
            worst = float(err.max()) if ok else float("inf")
            reports.append(
                {
                    "experiment": experiment.id,
                    "valid": ok,
                    "point_rms_m": rms,
                    "max_point_error_m": worst,
                    "passed": ok
                    and rms <= self.limits["take_point_rms_m"]
                    and worst <= self.limits["take_max_point_error_m"],
                    "objective": float(result.objectives[0]),
                    "max_error": float(result.metrics[0, 1]),
                }
            )
        return {
            "passed": all(r["passed"] for r in reports),
            "status": "evaluated",
            "experiments": reports,
            "limits": self.limits,
        }
