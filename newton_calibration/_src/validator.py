# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent per-experiment validation through a restricted evaluation callback."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .asset import Asset
from .data import BatchResult
from .evidence import Experiment


class Validator:
    """``Validator`` checks acceptance for each experiment. ``Tuning`` exports and reloads the
    selected asset, then retests it on training experiments and evaluates it on held-out
    validation experiments. Both checks call ``validate()`` and produce separate reports.

    Retesting each experiment separately checks even those given low weight during search.

    ``Tuning`` supplies the ``evaluate`` callback, locks candidate identity, and performs
    budgeting, simulation, and scoring. Custom validators can add condition grouping or
    historical-evidence restrictions while preserving report fields and candidate identity.

    Each experiment report also lists the RMSE and maximum absolute error of every
    observation channel in reference units. These diagnostics show a channel that a pooled
    objective hides; they do not affect acceptance.

    ``Tuning`` writes the validator class and its instance attributes to ``resolved.json``
    and includes them in the run ID. Keep the attributes of a custom validator
    JSON-serializable. A callable attribute is recorded by its qualified name.
    """

    def __init__(
        self,
        max_objective: float = 0.01,
        max_error: float = 1.0,
        *,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        """Initialize the validator.

        Args:
            max_objective: Finite nonnegative objective limit, default ``0.01``. With default
                squared error, ``max_objective=0.01`` requires normalized RMSE of at most 0.1
                for that evaluation. The maximum-error condition must also pass.
            max_error: Finite nonnegative limit on ``metrics[:,1]``, default ``1.0``.
            channel_names: Labels of the ``D`` observation channels in the per-channel
                diagnostics, in reference column order. Defaults to ``None``, which labels
                channels by column index.
        """
        if any(not math.isfinite(x) or x < 0 for x in (max_objective, max_error)):
            raise ValueError("invalid validation thresholds")
        if channel_names is not None and (not all(channel_names) or len(set(channel_names)) != len(channel_names)):
            raise ValueError("channel names must be nonempty and unique")
        self.max_objective = max_objective
        self.max_error = max_error
        self.channel_names = None if channel_names is None else tuple(channel_names)

    def channel_errors(self, result: BatchResult, experiment: Experiment) -> list[dict[str, Any]]:
        """RMSE and maximum absolute error of each channel of the first candidate in
        ``result``, pooled over repeats and restricted to the scoring mask, in reference
        units. Both are ``None`` for a channel without scored samples or when an episode
        has no completed trace."""
        reference = np.asarray(experiment.reference, dtype=np.float64)
        mask = np.ones(reference.shape, dtype=bool) if experiment.mask is None else np.asarray(experiment.mask)
        names = self.channel_names or tuple(str(d) for d in range(reference.shape[1]))
        if len(names) != reference.shape[1]:
            raise ValueError(f"{len(names)} channel names for {reference.shape[1]} observation channels")
        episodes = [
            e for e in result.episode_records if e.trial_id == result.trial_ids[0] and e.experiment_id == experiment.id
        ]
        residuals = []
        for episode in episodes:
            values = None if episode.trace is None else np.asarray(episode.trace.values, dtype=np.float64)
            if episode.status != "completed" or values is None or values.shape != reference.shape:
                residuals = []
                break
            residuals.append(values - reference)
        reports = []
        for d, name in enumerate(names):
            samples = np.concatenate([r[mask[:, d], d] for r in residuals]) if residuals else np.empty(0)
            ok = samples.size > 0 and bool(np.isfinite(samples).all())
            reports.append(
                {
                    "channel": name,
                    "rmse": float(np.sqrt(np.mean(np.square(samples)))) if ok else None,
                    "max_abs_error": float(np.abs(samples).max()) if ok else None,
                }
            )
        return reports

    def accepts(self, result: BatchResult) -> bool:
        """True when every candidate is feasible and within objective and maximum-error limits."""
        return bool(
            result.feasible.all()
            and (result.objectives <= self.max_objective).all()
            and (result.metrics[:, 1] <= self.max_error).all()
        )

    def validate(
        self,
        candidate_asset: Asset,
        validation_data: Sequence[Experiment],
        evaluate: Callable[[Asset, tuple[Experiment, ...]], BatchResult],
    ) -> dict[str, Any]:
        """Call ``evaluate(candidate_asset, (experiment,))`` for each experiment and return a
        dictionary with ``passed``, ``status``, and ``experiments``. Each experiment entry holds
        ``passed``, ``objective``, ``max_error``, ``valid``, and the ``channels`` diagnostics
        from :meth:`channel_errors`.

        The default validator returns ``status="unvalidated"`` for empty validation data.
        ``Tuning`` organizes numerical rechecks separately and includes them in the final report.
        """
        if not validation_data:
            return {"passed": False, "status": "unvalidated", "experiments": []}
        reports = []
        for experiment in validation_data:
            result = evaluate(candidate_asset, (experiment,))
            reports.append(
                {
                    "experiment": experiment.id,
                    "passed": self.accepts(result),
                    "objective": float(result.objectives[0]),
                    "max_error": float(result.metrics[0, 1]),
                    "valid": bool(result.valid_mask[0]),
                    "channels": self.channel_errors(result, experiment),
                }
            )
        return {
            "passed": all(x["passed"] for x in reports),
            "status": "evaluated",
            "experiments": reports,
        }
