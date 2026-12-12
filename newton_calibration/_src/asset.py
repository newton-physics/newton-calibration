# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Assets own physical bindings; a reloaded candidate constructs fresh environments."""

from __future__ import annotations

import copy
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .data import Trace, identity, immutable, plain, write_json

if TYPE_CHECKING:
    from .template import Template


class SimulationError(RuntimeError):
    """Expected physical failure, as distinct from an implementation/infrastructure error."""


class BatchEnvironment(ABC):
    """Simulate one or more candidates for one experiment and repeat.

    Each batch owns fresh mutable state. Read back the effective fixed and search
    parameters from the model in candidate order before running the simulation.
    """

    applied_parameters: Sequence[dict[str, float]]
    """One mapping per member with exactly the fixed and search parameter keys."""

    @abstractmethod
    def run(self, times: np.ndarray, *, seed: int, deadline: float | None) -> Sequence[Trace | SimulationError]:
        """Return one trace or physical failure per member, in candidate order.

        Sample at the requested times [s] using the repeat's seed. Check the absolute
        ``time.monotonic()`` deadline at interruptible points and raise ``TimeoutError``
        when reached. Return a ``SimulationError`` in a failed member's slot to keep
        other traces. Raising an exception fails the entire chunk.
        """

    def close(self) -> None:  # noqa: B027
        """Release resources after execution, including on failure. Rollout calls this."""


class Asset(ABC):
    """``Asset`` holds construction settings, baseline parameters, and parameter-binding
    logic. When adding a robot or material model, implement model construction, parameter
    application, initial-state reset, and observation readout in these classes.

    Implement ``create_batch_environment()`` for batches of any size, including one.
    """

    def __init__(self, baseline_parameters: Mapping[str, float], *, config: Mapping[str, Any] | None = None) -> None:
        """Initialize the asset.

        Args:
            baseline_parameters: The asset's ``baseline_parameters`` must exactly match
                ``parameters.as_dict(parameters.baseline)``. Fixed physical values belong to
                the template.
            config: ``config`` stores construction settings such as asset locations and model
                options, and is retained by default JSON export. Defaults to ``None``.
        """
        self.baseline_parameters = immutable(dict(baseline_parameters))
        self.config = immutable(dict(config or {}))

    def load_or_create(self) -> Asset:
        """Return the asset to calibrate. ``Tuning`` calls it at the start of a run. The
        default returns this asset."""
        return self

    def snapshot(self) -> dict[str, Any]:
        """Return the asset type, baseline parameters, and ``config`` as a record."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "baseline_parameters": self.baseline_parameters,
            "config": self.config,
        }

    @property
    def asset_id(self) -> str:
        """Identity of ``snapshot()``."""
        return identity(self.snapshot())

    @abstractmethod
    def create_batch_environment(
        self,
        template: Template,
        parameter_values: Sequence[Mapping[str, float]],
        experiment_settings: Mapping[str, Any],
    ) -> BatchEnvironment:
        """Build a fresh batch for one experiment and repeat.

        Each mapping in ``parameter_values`` combines fixed and candidate parameters.
        Apply the experiment's boundaries and initial conditions to every member.
        """

    def export(self, parameter_values: Mapping[str, float], path: str | os.PathLike[str]) -> Path:
        """Default export writes ``newton-calibration-asset/1`` JSON with the asset type,
        candidate parameters, and construction configuration."""
        path = Path(path)
        write_json(
            path,
            {
                "schema": "newton-calibration-asset/1",
                "asset_type": self.snapshot()["type"],
                "parameters": parameter_values,
                "config": self.config,
            },
        )
        return path

    def reload(self, path: str | os.PathLike[str]) -> Self:
        """Calling ``reload(path)`` on the original asset returns an instance of the same type
        with the candidate baseline. Its ``create_batch_environment()`` must still construct
        fresh mutable state. Subclasses that cache mutable models must handle rebuilding
        and isolation."""
        data = json.loads(Path(path).read_text())
        if (
            data["schema"] != "newton-calibration-asset/1"
            or data["asset_type"] != self.snapshot()["type"]
            or data["config"] != plain(self.config)
        ):
            raise ValueError("asset type or construction settings changed during export")
        loaded = copy.copy(self)
        loaded.baseline_parameters = immutable(data["parameters"])
        return loaded
