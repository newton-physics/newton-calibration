# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-take shape gates on the tracked marker positions, from the approved thresholds file.

Required keys: ``training`` and ``validation``, each with ``take_point_rms_m`` (RMS over the tracked
markers of the 3D point error) and ``take_max_point_error_m``. The training retest uses the training
limits; held-out takes use the validation limits. The training gate of the core lifecycle
(``max_objective``, ``max_error``) is the training RMS limit expressed in normalized units over all
channels, and a bound on any single normalized channel.
"""

import math

import numpy as np

from newton_calibration import Validator

from .evidence import POSITION_SCALE_M, channel_counts

MAX_NORMALIZED_CHANNEL = 20.0  # 30 mm per coordinate, 100 degrees of bar angle or 20 prior widths


class ShapeValidator(Validator):
    def __init__(self, limits, settings):
        for split in ("training", "validation"):
            for key in ("take_point_rms_m", "take_max_point_error_m"):
                value = (limits.get(split) or {}).get(key)
                if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                    raise ValueError(f"thresholds must define a positive {split}.{key}")
        self.limits = {k: dict(limits[k]) for k in ("training", "validation")}
        self.settings = settings
        rms = limits["training"]["take_point_rms_m"] / POSITION_SCALE_M
        super().__init__(max_objective=rms**2 / 3.0, max_error=MAX_NORMALIZED_CHANNEL)

    def point_errors(self, result, experiment):
        """3D point errors [m] of the tracked markers, or None for a failed episode."""
        episode = result.episode_records[0]
        if episode.status != "completed" or episode.trace is None:
            return None
        n = channel_counts(self.settings[experiment.id])[0]
        values = np.asarray(episode.trace.values, dtype=np.float64)[0, :n]
        return np.linalg.norm((values - experiment.reference[0, :n]).reshape(-1, 3), axis=1)

    def validate(self, candidate_asset, validation_data, evaluate):
        if not validation_data:
            return {"passed": False, "status": "unvalidated", "experiments": []}
        reports = []
        for experiment in validation_data:
            split = self.settings[experiment.id]["split"]
            limits = self.limits[split]
            result = evaluate(candidate_asset, (experiment,))
            errors = self.point_errors(result, experiment)
            ok = errors is not None and bool(result.valid_mask[0])
            rms = float(np.sqrt(np.mean(errors**2))) if ok else math.inf
            worst = float(errors.max()) if ok else math.inf
            reports.append(
                {
                    "experiment": experiment.id,
                    "split": split,
                    "valid": ok,
                    "point_rms_m": rms,
                    "max_point_error_m": worst,
                    "passed": ok and rms <= limits["take_point_rms_m"] and worst <= limits["take_max_point_error_m"],
                    "objective": float(result.objectives[0]),
                }
            )
        return {
            "passed": all(r["passed"] for r in reports),
            "status": "evaluated",
            "experiments": reports,
            "limits": self.limits,
        }
