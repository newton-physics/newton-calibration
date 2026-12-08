# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static cable ``Asset`` on the NumPy reference rod (``model``, ``rod``).

Each episode fits its take's clamp boundary and solves the equilibrium (``model.simulate``). Episodes
are independent CPU work of 0.05-1 s in pure NumPy, which holds the GIL; with ``workers > 1`` the
environments therefore hand them to a pool of spawned processes, and the ``Rollout`` threads only wait
for the results. The applied parameters reported back are the values the rod was built from.
"""

import atexit
import os
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from multiprocessing import get_context

import numpy as np

from newton_calibration import Asset, Environment, SimulationError, Trace

from .model import BAR_SLOTS, CURVATURE_KNOTS_MM, BoundaryError, simulate
from .rod import EquilibriumError

DEFAULT_CONFIG = {
    "curvature_knots_mm": list(CURVATURE_KNOTS_MM),
    "bar_slots": list(BAR_SLOTS),
    # Gaussian priors of the per-take boundary: roll correction, gap about its nominal value, exit tilts
    "boundary_prior": {"roll_deg": 20.0, "gap_m": 0.005, "tilt_deg": 3.0},
}

_POOLS = {}
_POOL_LOCK = threading.Lock()


def plain(value):
    """Mutable built-in copy of frozen template data (mapping proxies and tuples), for pickling."""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def run_episode(job):
    """One take: worker entry point; returns plain arrays or the failure message.

    ``job`` is (settings, parameters, config, numeric settings, discretization[, keyword arguments of
    ``model.simulate``]).
    """
    settings, params, config, numeric, discretization, *options = job
    try:
        out = simulate(settings, params, config, numeric, discretization, **(options[0] if options else {}))
    except (BoundaryError, EquilibriumError, np.linalg.LinAlgError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    return out


def worker_pool(workers):
    """Shared pool of ``workers`` spawned processes (one per worker count, closed at exit)."""
    with _POOL_LOCK:
        if workers not in _POOLS:
            # one BLAS thread per worker: the matrices are small and the workers run side by side
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(key, "1")
            _POOLS[workers] = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        return _POOLS[workers]


@atexit.register
def _shutdown():
    for pool in _POOLS.values():
        pool.shutdown(wait=False, cancel_futures=True)


def to_display(points):
    """Motion-capture frame (Y up) to the Z-up display frame of ``Play`` USDA output."""
    points = np.asarray(points)
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


class StaticCableEnvironment(Environment):
    def __init__(self, job, workers):
        self.job, self.workers = job, workers
        self.applied_parameters = dict(job[1])

    def run(self, times, *, seed, deadline):
        if len(times) != 1 or float(times[0]) != 0.0:
            raise ValueError("static experiments are observed at the single time 0")
        if self.workers > 1:
            future = worker_pool(self.workers).submit(run_episode, self.job)
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                out = future.result(timeout=timeout)
            except FutureTimeout as error:
                future.cancel()
                raise TimeoutError("static cable episode exceeded the run deadline") from error
        else:
            out = run_episode(self.job)
        if "error" in out:
            raise SimulationError(f"{self.job[0]['take']}: {out['error']}")
        return Trace(np.array([0.0]), np.asarray(out["values"])[None], to_display(out["points"])[None])


class StaticCableAsset(Asset):
    """Clamped cable with a rest-curvature field and twist bars; see ``model`` for the parameters.

    Args:
        baseline_parameters: Search parameters at their baseline.
        config: Knots of the rest curvature, bar slots and boundary priors; defaults to ``DEFAULT_CONFIG``.
        workers: Worker processes for the episodes; 1 runs them in the calling thread. Not part of
            the asset identity.
    """

    def __init__(self, baseline_parameters, *, config=None, workers=1):
        super().__init__(baseline_parameters, config=config or DEFAULT_CONFIG)
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = int(workers)

    def create_environment(self, template, parameter_values, experiment_settings):
        job = (
            plain(experiment_settings),
            {k: float(v) for k, v in parameter_values.items()},
            plain(self.config),
            plain(template.numeric_settings),
            plain(template.discretization),
        )
        return StaticCableEnvironment(job, self.workers)
