# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Ask/tell strategies. No optimizer is permitted to stop the Tuning loop."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .data import BatchResult, TrialBatch
from .parameters import Parameters


class Optimizer(ABC):
    """``Optimizer`` uses an ask/tell protocol. After parameter analysis, ``Tuning`` calls
    ``initialize(parameters)``. Once the budget allows a batch, it calls ``ask(batch_size)``
    and returns scores through ``tell(result)``. The optimizer must receive feedback for the
    pending batch before proposing another.

    To implement another algorithm, subclass ``Optimizer`` and implement ``ask()``. Extend
    ``initialize()``, ``tell()``, ``diagnostics()``, and ``state_dict()`` as needed, and
    optionally provide ``checkpoint()`` as CMA-ES does. Shared stopping and budget decisions
    remain in ``Decision.next_action()``.
    """

    full_batch = False

    def __init__(self, batch_size: int = 8, seed: int = 42) -> None:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        self.batch_size = batch_size
        self.seed = seed
        self._generation = 0
        self._pending: TrialBatch | None = None

    def initialize(self, parameters: Parameters) -> None:
        """Store the search dimension and the encoded baseline of ``parameters``."""
        self.dimension = parameters.dimension
        self.initial = parameters.encode(parameters.baseline)
        self._generation = 0
        self._pending = None

    def _batch(self, rows: ArrayLike) -> TrialBatch:
        if self._pending is not None:
            raise RuntimeError("tell the pending batch before asking again")
        rows = np.array(rows, dtype=np.float64).reshape(-1, self.dimension)
        if not len(rows) or not np.isfinite(rows).all() or ((rows < 0) | (rows > 1)).any():
            raise ValueError("optimizer produced invalid normalized proposals")
        ids = tuple(f"trial-{self._generation:05d}-{i:05d}" for i in range(len(rows)))
        self._pending = TrialBatch(ids, rows.copy())
        return TrialBatch(ids, rows.copy())

    def _accept(self, result: BatchResult) -> None:
        if (
            self._pending is None
            or result.trial_ids != self._pending.trial_ids
            or not np.array_equal(result.search_values, self._pending.search_values)
            or result.purpose != "train"
        ):
            raise ValueError("optimizer feedback does not match pending training batch")
        if not np.isfinite(result.feedback).all():
            raise ValueError("optimizer feedback must be finite")
        self._pending = None
        self._generation += 1

    @abstractmethod
    def ask(self, batch_size: int) -> TrialBatch:
        """``ask()`` returns ``TrialBatch(trial_ids, search_values)`` with ``[B,Q]`` values in
        ``[0,1]``, where ``Q`` is search dimension."""

    def tell(self, result: BatchResult) -> None:
        """``tell()`` receives the corresponding ``BatchResult``, whose candidate IDs, search
        values, and ``purpose="train"`` must match."""
        self._accept(result)

    def diagnostics(self) -> dict[str, Any]:
        """``diagnostics()["exhausted"]`` informs ``Decision`` about search-space exhaustion."""
        return {"generation": self._generation, "exhausted": False}

    def state_dict(self) -> dict[str, Any]:
        """Return the search state for the run records."""
        return {
            "kind": type(self).__name__,
            "generation": self._generation,
            "seed": self.seed,
            "dimension": self.dimension,
        }


class GridSearch(Optimizer):
    """Use ``GridSearch`` to explore a few parameters and inspect responses across their
    ranges. It generates a grid in the current search coordinates and maps it to physical
    values with ``Parameters.decode()``."""

    def __init__(self, levels: int = 11, batch_size: int = 16) -> None:
        """Initialize the grid search.

        Args:
            levels: Equally spaced points per search dimension, at least 2, with
                ``levels ** parameters.dimension`` total points. Defaults to ``11``.
            batch_size: Requested candidates per batch. Remaining budget and grid points can
                reduce the last batch. Defaults to ``16``.
        """
        super().__init__(batch_size)
        if levels < 2:
            raise ValueError("grid needs at least two levels")
        self.levels = levels

    def initialize(self, parameters: Parameters) -> None:
        """Prepare the grid for the search dimension of ``parameters``."""
        super().initialize(parameters)
        self._iterator = itertools.product(np.linspace(0, 1, self.levels), repeat=self.dimension)
        self._remaining = self.levels**self.dimension

    def ask(self, batch_size: int) -> TrialBatch:
        """Return the next grid points, at most ``batch_size``."""
        rows = list(itertools.islice(self._iterator, min(batch_size, self._remaining)))
        self._remaining -= len(rows)
        return self._batch(rows)

    def diagnostics(self) -> dict[str, Any]:
        """Add the number of ``remaining`` grid points. ``exhausted`` is true after the last point."""
        return {
            **super().diagnostics(),
            "exhausted": self._remaining == 0,
            "remaining": self._remaining,
        }

    def state_dict(self) -> dict[str, Any]:
        """Add the ``remaining`` grid points and ``levels`` to the search state."""
        return {**super().state_dict(), "remaining": self._remaining, "levels": self.levels}


class CMAES(Optimizer):
    """``CMAES`` requires the ``cma`` extra and at least two search dimensions. If rank
    reduction is enabled, choose the optimizer for the reduced ``parameters.dimension``."""

    full_batch = True

    def __init__(self, batch_size: int = 8, sigma: float = 0.2, seed: int = 42) -> None:
        """Initialize the CMA-ES search.

        Args:
            batch_size: Population per generation, at least 4. ``full_batch=True`` requires
                complete-generation evaluation. Defaults to ``8``.
            sigma: Initial step size in the current normalized search coordinates, with
                ``0 < sigma < 1``. Defaults to ``0.2``.
            seed: Sampling seed, default 42, configured separately from experimental
                simulation seeds.
        """
        super().__init__(batch_size, seed)
        if batch_size < 4 or not 0 < sigma < 1:
            raise ValueError("CMA-ES needs population >= 4 and 0 < sigma < 1")
        self.sigma = sigma

    def initialize(self, parameters: Parameters) -> None:
        """Create the ``cma`` strategy, started at the encoded baseline."""
        super().initialize(parameters)
        if self.dimension < 2:
            raise ValueError("CMA-ES needs at least two parameters; use GridSearch")
        try:
            import cma
        except ImportError as error:
            raise ImportError("install newton-calibration[cma] to use CMAES") from error
        self._rng = np.random.RandomState(self.seed)
        self._strategy = cma.CMAEvolutionStrategy(
            self.initial,
            self.sigma,
            {
                "popsize": self.batch_size,
                "bounds": [0, 1],
                "randn": self._rng.randn,
                "seed": self.seed,
                "verbose": -9,
                "verb_log": 0,
            },
        )
        self._last_rows = None

    def ask(self, batch_size: int) -> TrialBatch:
        """Return one complete generation. ``batch_size`` must equal the population size."""
        if batch_size != self.batch_size:
            raise ValueError("CMA-ES requires a complete generation")
        self._last_rows = self._strategy.ask()
        return self._batch(self._last_rows)

    def tell(self, result: BatchResult) -> None:
        """Pass ``result.feedback`` of the pending generation to the ``cma`` strategy."""
        self._accept(result)
        self._strategy.tell(self._last_rows, result.feedback.tolist())

    def diagnostics(self) -> dict[str, Any]:
        """Add the step size ``sigma`` and the ``condition_number`` of the covariance."""
        return {
            **super().diagnostics(),
            "sigma": float(self._strategy.sigma),
            "condition_number": float(self._strategy.condition_number),
        }

    def state_dict(self) -> dict[str, Any]:
        """Add the mean, step size, covariance, and random state to the search state."""
        return {
            **super().state_dict(),
            "mean": self._strategy.mean.tolist(),
            "sigma": float(self._strategy.sigma),
            "covariance": self._strategy.C.tolist(),
            "rng": self._rng.get_state()[1].tolist(),
        }

    def checkpoint(self) -> bytes:
        """Return the pickled ``cma`` strategy. ``Tuning`` saves it after each batch."""
        return self._strategy.pickle_dumps()


_BOUND_MARGIN = 1.0e-13  # physical units; Parameters.check_bounds allows 1e-12 of round-off


class LevenbergMarquardt(Optimizer):
    """``LevenbergMarquardt`` is a bounded least-squares search for smooth, deterministic
    problems. It minimizes ``|f(x)|^2`` over the search box, where ``f`` are the evaluator's
    ``features``; this requires the ``squared_error`` loss, whose objective is the sum of squared
    features, and ``tell()`` raises otherwise. Constraints do not steer the search.

    Each iteration uses two complete batches:

    1. Jacobian batch: the current point and one forward-difference probe per search coordinate,
       or a backward one where the forward probe would leave the parameter bounds. If both leave
       them, the probe is shortened; a coordinate with no feasible probe is blocked for that
       iteration and does not move. With a ``jacobian`` callable, only the current point
       is scored in this phase.
    2. Step batch: Marquardt steps ``(J^T J + lambda diag(J^T J)) d = -J^T f`` for a geometric
       grid of ``num_damping_candidates`` damping values (default: ``dimension + 1``).
       A physical parameter or search coordinate on one of its bounds that a
       step would push outward is held exactly on that bound (an active set), and the step is
       solved in the remaining directions; without this, one parameter on a bound would cut every
       step to zero length. Steps are then shortened by bisection until they decode inside the
       physical bounds, keeping a margin of 1e-13 inside them.

    The best step replaces the current point if it lowers the objective by at least
    ``min_relative_decrease``; otherwise ``diagnostics()["exhausted"]`` becomes true and
    ``Decision`` stops the search. A failed evaluation of the current point or of a probe raises,
    because the Jacobian would be incomplete. If only timeouts interrupted this batch, the
    optimizer leaves the current point unchanged for the next budget decision. Failed step
    candidates are skipped. The search draws
    no random numbers. It finds a local minimum near the baseline; use ``CMAES`` or ``GridSearch``
    when the start is far from the solution or the objective has several minima.
    """

    full_batch = True

    def __init__(
        self,
        *,
        jacobian: Literal["finite-difference"] | Callable[[BatchResult], np.ndarray] = "finite-difference",
        step: float = 1.0e-3,
        lambda_range: tuple[float, float] = (1.0e-6, 1.0e3),
        min_relative_decrease: float = 1.0e-6,
        num_damping_candidates: int | None = None,
    ) -> None:
        """Initialize the Levenberg-Marquardt search.

        Args:
            jacobian: Use ``"finite-difference"`` (default) for batched probes, or supply a
                function of the scored, single-candidate ``BatchResult``. Return a finite
                matrix with rows in the order, masks and weights of ``result.features[0]``
                and columns in the physical units and order of ``result.parameter_values[0]``.
                LM maps it into the active search coordinates.
            step: Finite-difference probe length in normalized search coordinates,
                ``0 < step < 0.5``. Defaults to ``1e-3``.
            lambda_range: Smallest and largest relative damping of the step batch,
                ``0 < low < high``; the batch spans them geometrically. Defaults to
                ``(1e-6, 1e3)``.
            min_relative_decrease: Relative objective decrease that a step must reach to be
                accepted, ``0 <= value < 1``. Defaults to ``1e-6``.
            num_damping_candidates: Number of damping values per step batch. Defaults to
                ``dimension + 1``. A single candidate uses the lower end of ``lambda_range``.
        """
        super().__init__(batch_size=2, seed=0)
        if not callable(jacobian) and not (isinstance(jacobian, str) and jacobian == "finite-difference"):
            raise ValueError("jacobian must be 'finite-difference' or a callable")
        self._jacobian_source = jacobian
        low, high = lambda_range
        if not 0 < step < 0.5:
            raise ValueError("Levenberg-Marquardt step must satisfy 0 < step < 0.5")
        if not 0 < low < high:
            raise ValueError("Levenberg-Marquardt lambda_range must satisfy 0 < low < high")
        if not 0 <= min_relative_decrease < 1:
            raise ValueError("Levenberg-Marquardt min_relative_decrease must satisfy 0 <= value < 1")
        if num_damping_candidates is not None and (
            isinstance(num_damping_candidates, bool)
            or not isinstance(num_damping_candidates, int)
            or num_damping_candidates < 1
        ):
            raise ValueError("num_damping_candidates must be a positive integer")
        self.step = float(step)
        self.lambda_range = (float(low), float(high))
        self.min_relative_decrease = float(min_relative_decrease)
        self.num_damping_candidates = num_damping_candidates

    def initialize(self, parameters: Parameters) -> None:
        """Start at the encoded baseline and set the batch sizes for both phases."""
        super().initialize(parameters)
        self._jacobian_batch_size = 1 if callable(self._jacobian_source) else self.dimension + 1
        self.batch_size = self._jacobian_batch_size
        self.lambdas = np.geomspace(*self.lambda_range, self.num_damping_candidates or (self.dimension + 1))
        self.x = np.clip(np.asarray(self.initial, dtype=np.float64), 0.0, 1.0)
        self.f = None
        self.jacobian = None
        self.phase = "jacobian"
        self.exhausted = False
        self.iterations = 0
        self.last = {}
        self._rows = None
        self._space = parameters
        if not self._feasible(self.x[None])[0]:
            raise ValueError("the initial point decodes outside the parameter bounds")
        # Normalized physical coordinates are affine in the search coordinates: u = origin + x @ map.
        self._origin = self._normalized(np.zeros(self.dimension))
        self._map = self._normalized(np.eye(self.dimension)) - self._origin
        if not np.allclose(self._normalized(self.x), self._origin + self.x @ self._map, atol=1e-9, rtol=0.0):
            raise ValueError("normalized physical parameters are not affine in the search coordinates")

    def _feasible(self, rows: np.ndarray) -> np.ndarray:
        values = np.asarray(self._space.decode(np.asarray(rows)), dtype=np.float64)
        bounds = np.asarray(self._space.bounds, dtype=np.float64)
        inside = (values >= bounds[:, 0] - _BOUND_MARGIN).all(axis=-1) & (values <= bounds[:, 1] + _BOUND_MARGIN).all(
            axis=-1
        )
        return np.asarray(self._space.check_bounds(values), dtype=bool) & inside

    def _normalized(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self._space.to_normalized(self._space.decode(np.asarray(rows))), dtype=np.float64)

    def _active_step(
        self, jtj: np.ndarray, grad: np.ndarray, damping: np.ndarray, tol: float = 1.0e-9
    ) -> tuple[np.ndarray, list[int]]:
        """Marquardt step with the bounds it would cross from the current point held.

        A physical parameter or search coordinate within ``tol`` of a bound, in normalized
        units, joins the active set when the step moves it outward. Each active row is an
        equality that puts that coordinate exactly on its bound; the step is the minimum-norm
        solution of those equalities plus the Marquardt step in their null space. Returns the
        step and the indices of the held physical parameters.
        """
        n = self.dimension
        u = self._normalized(self.x[None])[0]
        rows, rhs, held, held_box = [], [], set(), set()
        a = jtj + damping
        for _ in range(n + len(u) + 1):
            if rows:
                c, r = np.array(rows), np.array(rhs)
                _, sv, vt = np.linalg.svd(c)
                rank = int(np.sum(sv > 1e-12 * max(1.0, sv[0])))
                basis = vt[rank:].T
                particular = np.linalg.lstsq(c, r, rcond=None)[0]
            else:
                basis, particular = np.eye(n), np.zeros(n)
            delta = particular
            if basis.shape[1]:
                reduced = basis.T @ a @ basis
                delta = particular + basis @ np.linalg.solve(reduced, -(basis.T @ (grad + a @ particular)))
            du = delta @ self._map
            new_p = [j for j in np.flatnonzero(((u <= tol) & (du < 0)) | ((u >= 1 - tol) & (du > 0))) if j not in held]
            new_x = [
                i
                for i in np.flatnonzero(((self.x <= tol) & (delta < 0)) | ((self.x >= 1 - tol) & (delta > 0)))
                if i not in held_box
            ]
            if not new_p and not new_x:
                return delta, sorted(held)
            for j in new_p:
                held.add(int(j))
                rows.append(self._map[:, j])
                rhs.append((0.0 if du[j] < 0 else 1.0) - u[j])
            for i in new_x:
                held_box.add(int(i))
                rows.append(np.eye(n)[i])
                rhs.append((0.0 if delta[i] < 0 else 1.0) - self.x[i])
        raise RuntimeError("the active-set step did not settle within the coordinate count")

    def _probe(self, i: int, min_step: float = 1.0e-8) -> float:
        """Signed probe length along search coordinate ``i`` that stays inside the bounds.

        Forward first, then backward; if neither fits, the length is halved down to
        ``min_step``. Returns 0 if no length fits: the bounds block that coordinate.
        """
        h = self.step
        while h >= min_step:
            for signed in (h, -h):
                probe = self.x.copy()
                probe[i] += signed
                if 0.0 <= probe[i] <= 1.0 and self._feasible(probe[None])[0]:
                    return signed
            h *= 0.5
        return 0.0

    def _inside(self, delta: np.ndarray, iterations: int = 40) -> np.ndarray:
        """``x + t delta`` with the largest ``t`` in ``[0, 1]`` that decodes inside the bounds."""
        candidate = np.clip(self.x + delta, 0.0, 1.0)
        if self._feasible(candidate[None])[0]:
            return candidate
        low, high = 0.0, 1.0
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            if self._feasible(np.clip(self.x + mid * delta, 0.0, 1.0)[None])[0]:
                low = mid
            else:
                high = mid
        return np.clip(self.x + low * delta, 0.0, 1.0)

    def ask(self, batch_size: int) -> TrialBatch:
        """Return the complete batch for the current phase."""
        if batch_size != self.batch_size:
            raise ValueError(f"Levenberg-Marquardt requires a complete batch of {self.batch_size} candidates")
        if self.exhausted:
            raise RuntimeError("Levenberg-Marquardt found no further decrease; Decision should have stopped")
        if self.phase == "jacobian":
            if callable(self._jacobian_source):
                rows = self.x[None]
            else:
                self._steps = np.array([self._probe(i) for i in range(self.dimension)])
                rows = np.vstack([self.x, self.x + np.diag(self._steps)])
        else:
            jtj = self.jacobian.T @ self.jacobian
            grad = self.jacobian.T @ self.f
            scale = np.maximum(np.diag(jtj), 1e-12 * max(1.0, float(np.max(np.diag(jtj)))))
            rows, self._held = [], []
            for lam in self.lambdas:
                delta, held = self._active_step(jtj, grad, lam * np.diag(scale))
                rows.append(self._inside(delta))
                self._held.append(held)
            rows = np.array(rows)
        self._rows = rows
        return self._batch(rows)

    def tell(self, result: BatchResult) -> None:
        """Build the Jacobian from a Jacobian batch, or accept the best step of a step batch."""
        self._accept(result)
        features = np.asarray(result.features, dtype=np.float64)
        valid = np.asarray(result.valid_mask, dtype=bool) & np.isfinite(features).all(axis=1)
        squares = np.sum(features[valid] ** 2, axis=1)
        if not np.allclose(np.asarray(result.objectives)[valid], squares, rtol=1e-9, atol=1e-12):
            raise ValueError(
                "Levenberg-Marquardt needs objectives equal to the sum of squared features; "
                "use Evaluator(loss='squared_error')"
            )
        if self.phase == "jacobian":
            if not valid.all():
                # A candidate may have several experiments or repeats. Each invalid candidate
                # must have timed out, and none may also have a physical or execution failure.
                invalid = np.flatnonzero(~valid)
                failures: dict[str, set[str]] = {result.trial_ids[i]: set() for i in invalid}
                for episode in result.episode_records:
                    if episode.trial_id in failures and episode.status != "completed":
                        failures[episode.trial_id].add(episode.status)
                failed = [int(i) for i in invalid if failures[result.trial_ids[i]] != {"timeout"}]
                if 0 in failed:
                    raise RuntimeError("the current point failed to evaluate; it was valid when accepted")
                if failed:
                    raise RuntimeError(
                        f"finite-difference probes failed for search coordinates {[i - 1 for i in failed]}"
                    )
                return
            self.f = features[0]
            if callable(self._jacobian_source):
                physical = np.asarray(self._jacobian_source(result), dtype=np.float64)
                if physical.shape != (self.f.size, result.parameter_values.shape[1]) or not np.isfinite(physical).all():
                    raise ValueError("jacobian callable must return a finite [features, physical parameters] matrix")
                self.jacobian = physical @ self._space.decode_jacobian(self.x)
                blocked_coordinates = []
            else:
                blocked = self._steps == 0.0
                steps = np.where(blocked, 1.0, self._steps)
                self.jacobian = np.where(blocked[None], 0.0, (features[1:] - self.f).T / steps)
                blocked_coordinates = np.flatnonzero(blocked).tolist()
            self.phase = "step"
            self.batch_size = len(self.lambdas)
            self.last = {
                "objective": float(self.f @ self.f),
                "gradient_norm": float(np.linalg.norm(self.jacobian.T @ self.f)),
                "blocked_coordinates": blocked_coordinates,
            }
            return
        objectives = np.full(len(features), np.inf)
        objectives[valid] = squares
        best = int(np.argmin(objectives))
        current = float(self.f @ self.f)
        improved = bool(objectives[best] < current * (1.0 - self.min_relative_decrease))
        self.last.update(
            step_objective=float(objectives[best]),
            step_lambda=float(self.lambdas[best]),
            step_length=float(np.linalg.norm(self._rows[best] - self.x)),
            valid_steps=int(valid.sum()),
            improved=improved,
            held_parameters=[self._name(j) for j in self._held[best]],
        )
        if improved:
            self.x = self._rows[best].copy()
            self.iterations += 1
            self.phase = "jacobian"
            self.batch_size = self._jacobian_batch_size
        else:
            self.exhausted = True

    def _name(self, j: int) -> str | int:
        names = getattr(self._space, "names", None)
        return names[j] if names is not None else int(j)

    def diagnostics(self) -> dict[str, Any]:
        """Add the phase, accepted ``iterations`` and the last objective, gradient norm and step.

        ``exhausted`` is true once a step batch brings no sufficient decrease.
        """
        return {
            **super().diagnostics(),
            "exhausted": self.exhausted,
            "phase": self.phase,
            "iterations": self.iterations,
            **self.last,
        }

    def state_dict(self) -> dict[str, Any]:
        """Add the current point, phase, iteration count, probe length and damping grid."""
        return {
            **super().state_dict(),
            "x": self.x.tolist(),
            "phase": self.phase,
            "iterations": self.iterations,
            "exhausted": self.exhausted,
            "step": self.step,
            "lambdas": self.lambdas.tolist(),
            "jacobian_source": "provided" if callable(self._jacobian_source) else "finite_difference",
        }
