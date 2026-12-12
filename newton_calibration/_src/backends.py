# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional execution backends for independent candidate simulations."""

from __future__ import annotations

import time
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .asset import BatchEnvironment, SimulationError
from .data import Trace


class ThreadedBatchEnvironment(BatchEnvironment):
    """Run independent CPU simulations in a batch with an optional worker pool.

    Set ``applied_parameters`` from the constructed models and implement
    ``run_member``. Each member must own its mutable state. Use multiple workers
    only when the simulator supports concurrent calls.
    """

    def __init__(self, *, workers: int = 1) -> None:
        """Set the maximum number of workers within this batch.

        Args:
            workers: Positive worker limit. A single worker runs on the calling thread.
        """
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = workers

    @abstractmethod
    def run_member(self, index: int, times: np.ndarray, *, seed: int, deadline: float | None) -> Trace:
        """Simulate member ``index`` at the requested times [s] or raise SimulationError."""

    def run(self, times: np.ndarray, *, seed: int, deadline: float | None) -> list[Trace | SimulationError]:
        """Collect results in member order and join all workers before returning."""

        def simulate(index: int) -> Trace | SimulationError:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("batch deadline reached")
            try:
                return self.run_member(index, times.copy(), seed=seed, deadline=deadline)
            except SimulationError as error:
                return error

        members = range(len(self.applied_parameters))
        if self.workers == 1 or len(members) <= 1:
            return [simulate(i) for i in members]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(members))) as pool:
            return list(pool.map(simulate, members))
