# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Schedule candidate batches and collect ordered episodes."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence

from .asset import Asset, BatchEnvironment, SimulationError
from .data import Episode, Trace
from .evidence import Experiment
from .template import Template


class Rollout:
    """Run the episodes of a trial batch and return one Episode per (trial, experiment, repeat).

    Each experiment, repeat and chunk gets a fresh ``BatchEnvironment``. Rollout
    checks parameter readback and collects results. The environment controls
    parallelism within the chunk.

    For example, 8 candidates, 2 training experiments, and ``repeats=3`` produce 48
    episodes. The rollout budget counts all 48 even when the backend simulates candidates
    together.
    """

    def __init__(
        self,
        *,
        worlds: int | None = None,
        parameter_rtol: float = 1e-10,
        parameter_atol: float = 1e-12,
    ) -> None:
        """Initialize the rollout.

        Args:
            worlds: Positive limit on candidates per batch environment.
                ``None`` puts the current batch's valid candidates in one environment.
                Defaults to ``None``.
            parameter_rtol: Readback relative tolerance, default ``1e-10``.
            parameter_atol: Readback absolute tolerance, default ``1e-12``.
        """
        if worlds is not None and (isinstance(worlds, bool) or not isinstance(worlds, int) or worlds < 1):
            raise ValueError("worlds must be None or a positive integer")
        if any(not math.isfinite(x) or x < 0 for x in (parameter_rtol, parameter_atol)):
            raise ValueError("parameter readback tolerances must be finite and nonnegative")
        self.parameter_rtol, self.parameter_atol = parameter_rtol, parameter_atol
        self.worlds = worlds

    def execute_batch(
        self,
        template: Template,
        asset: Asset,
        trials: Iterable[tuple[str, Mapping[str, float] | None]],
        experiments: Iterable[Experiment],
        *,
        deadline: float | None = None,
    ) -> tuple[Episode, ...]:
        """For direct ``execute_batch()`` calls, supply ``trials`` as
        ``(trial_id, physical_parameter_dict)`` pairs, prepared ``experiments``, and a frozen
        ``template``. In a complete run, ``Tuning`` decodes candidates and calls the method.
        It returns an ``Episode`` tuple in candidate, experiment, and repeat order."""
        trials, experiments = tuple(trials), tuple(experiments)
        by_key: dict[tuple[str, str, int], Episode] = {}
        for exp in experiments:
            for repeat in range(exp.repeats):
                live: list[tuple[Episode, Mapping[str, float]]] = []
                for trial_id, values in trials:
                    episode = Episode(trial_id, exp.id, repeat, "completed")
                    by_key[episode.key] = episode
                    if values is None:
                        episode.status = "invalid_parameters"
                    else:
                        live.append((episode, values))
                size = self.worlds or max(len(live), 1)
                for start in range(0, len(live), size):
                    self._run_chunk(template, asset, exp, repeat, live[start : start + size], deadline)
        return tuple(
            by_key[trial_id, exp.id, repeat]
            for trial_id, _ in trials
            for exp in experiments
            for repeat in range(exp.repeats)
        )

    def _readback_atol(self, name: str) -> float:
        """Allow adapters to account for parameter-specific readback precision."""
        return self.parameter_atol

    def _check_readback(self, template: Template, values: Mapping[str, float], applied: Mapping[str, float]) -> None:
        expected = {**dict(template.fixed_parameters), **values}
        if expected.keys() != applied.keys() or any(
            not math.isclose(
                float(v),
                float(applied[k]),
                rel_tol=self.parameter_rtol,
                abs_tol=self._readback_atol(k),
            )
            for k, v in expected.items()
        ):
            raise RuntimeError("parameter readback does not match requested values")

    def _run_chunk(
        self,
        template: Template,
        asset: Asset,
        exp: Experiment,
        repeat: int,
        chunk: Sequence[tuple[Episode, Mapping[str, float]]],
        deadline: float | None,
    ) -> None:
        environment: BatchEnvironment | None = None
        try:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("rollout deadline reached")
            environment = template.instantiate_batch(asset, [values for _, values in chunk], exp)
            applied = list(environment.applied_parameters)
            if len(applied) != len(chunk):
                raise RuntimeError("batch environment did not report one parameter mapping per member")
            for (episode, values), reported in zip(chunk, applied, strict=True):
                actual = dict(reported)
                self._check_readback(template, values, actual)
                episode.applied_parameters = actual
            seed = int(template.experiment_settings[exp.id]["seed"]) + repeat
            results = list(environment.run(exp.times.copy(), seed=seed, deadline=deadline))
            if len(results) != len(chunk):
                raise RuntimeError("batch environment did not return one result per member")
            for (episode, _), result in zip(chunk, results, strict=True):
                if isinstance(result, SimulationError):
                    episode.status, episode.error = "numerical_failure", str(result)
                elif isinstance(result, Trace):
                    episode.trace = result
                else:
                    raise TypeError("batch member must return a Trace or SimulationError")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("rollout exceeded cooperative deadline")
        except TimeoutError as error:
            for episode, _ in chunk:
                episode.status, episode.error, episode.trace = "timeout", str(error), None
        except SimulationError as error:
            for episode, _ in chunk:
                episode.status, episode.error, episode.trace = "numerical_failure", str(error), None
        except Exception as error:
            for episode, _ in chunk:
                episode.status, episode.trace = "execution_error", None
                episode.error = f"{type(error).__name__}: {error}"
        finally:
            if environment is not None:
                try:
                    environment.close()
                except Exception as error:
                    for episode, _ in chunk:
                        episode.status, episode.error = "execution_error", f"close: {error}"

    def close(self) -> None:
        """Release resources owned by a custom rollout at the end of tuning."""
