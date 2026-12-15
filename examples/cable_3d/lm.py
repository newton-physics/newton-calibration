# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded Levenberg-Marquardt as an ask/tell Optimizer member for least-squares features.

The Evaluator's features are scaled residuals whose squared sum is the objective, so the problem is
min_x |f(x)|^2 over the unit search box. Each iteration uses two batches of ``dimension + 1``
candidates through the unchanged ``Tuning.run()`` loop:

1. Jacobian batch: the current point and one forward difference per search coordinate, or a
   backward difference where the forward probe would leave the parameter bounds; if both leave
   them, the probe is shortened until one fits. A coordinate with no feasible probe at any length is
   blocked by the bounds for that iteration: its Jacobian column is zero and the step does not use it.
2. Step batch: Marquardt steps (J^T J + lambda diag(J^T J)) d = -J^T f for a geometric grid of lambda,
   on the active set: a physical parameter that sits on one of its bounds and that the step would
   push outward is placed exactly on that bound and held there (a linear equality on d, since
   normalized physical coordinates are affine in the search coordinates), and the step is re-solved
   in the remaining subspace until it pushes no held bound outward; search-box faces are treated the
   same way. Without this, one parameter on its bound truncates every step to zero length and the
   search stops while the other directions are unconverged. The step is then clipped to the search
   box and shortened by bisection until it decodes inside the physical bounds (bounds it reaches part
   way become active at the next iteration). The best candidate replaces the current point if it
   lowers the objective; otherwise the optimizer reports ``exhausted`` and the Decision stops the
   search.

Feasibility uses the ``decode``, ``check_bounds`` and ``bounds`` of the Parameters passed to
``initialize``. ``check_bounds`` allows 1e-12 of round-off, and the Tuning decodes a whole batch
with round-off different from a single row here; a candidate that bisection left at the edge of that
tolerance was rejected by the Tuning. Candidates therefore also stay within ``BOUND_MARGIN`` of the
bounds, a tenth of that tolerance. The active set uses ``to_normalized`` (bounds at 0 and 1).

The optimizer never stops the loop itself and keeps no state outside ``state_dict``. It is
deterministic: no random numbers are drawn.
"""

import numpy as np

from newton_calibration import Optimizer

BOUND_MARGIN = 1.0e-13  # physical units; Parameters.check_bounds allows 1e-12


class LevenbergMarquardt(Optimizer):
    full_batch = True

    def __init__(self, *, step=1.0e-3, lambda_range=(1.0e-6, 1.0e3), min_relative_decrease=1.0e-6):
        super().__init__(batch_size=2, seed=0)
        lo, hi = lambda_range
        if not 0 < step < 0.5 or not 0 < lo < hi or not 0 <= min_relative_decrease < 1:
            raise ValueError("invalid Levenberg-Marquardt settings")
        self.step = float(step)
        self.lambda_range = (float(lo), float(hi))
        self.min_relative_decrease = float(min_relative_decrease)

    def initialize(self, parameters):
        super().initialize(parameters)
        if self.dimension < 1:
            raise ValueError("Levenberg-Marquardt needs at least one search coordinate")
        self.batch_size = self.dimension + 1
        self.lambdas = np.geomspace(*self.lambda_range, self.batch_size)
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
        # normalized physical coordinates u = origin + x @ map (affine in the search coordinates)
        self._origin = self._normalized(np.zeros(self.dimension))
        self._map = self._normalized(np.eye(self.dimension)) - self._origin
        if not np.allclose(self._normalized(self.x), self._origin + self.x @ self._map, atol=1e-9, rtol=0.0):
            raise ValueError("normalized physical parameters are not affine in the search coordinates")

    def _feasible(self, rows):
        values = np.asarray(self._space.decode(np.asarray(rows)), dtype=np.float64)
        bounds = np.asarray(self._space.bounds, dtype=np.float64)
        inside = (values >= bounds[:, 0] - BOUND_MARGIN).all(axis=-1) & (values <= bounds[:, 1] + BOUND_MARGIN).all(
            axis=-1
        )
        return np.asarray(self._space.check_bounds(values), dtype=bool) & inside

    def _normalized(self, rows):
        return np.asarray(self._space.to_normalized(self._space.decode(np.asarray(rows))), dtype=np.float64)

    def _active_step(self, jtj, grad, damping, tol=1.0e-9):
        """Marquardt step with the bounds it would cross from the current point held.

        Returns the step and the indices of the held physical parameters. A physical parameter (or
        search coordinate) within ``tol`` of a bound, in normalized units, joins the active set when
        the step moves it outward. Each active row is an equality that puts that coordinate exactly
        on its bound; the step is the minimum-norm solution of those equalities plus the Marquardt
        step in their null space.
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
        raise RuntimeError("active-set step did not settle; this should not happen")

    def _probe(self, i, min_step=1.0e-8):
        """Signed finite-difference step along search coordinate i that stays inside the bounds.

        Forward first, then backward; if neither fits, the length is halved down to min_step. A
        current point on a physical bound whose search axis mixes several parameters can leave the
        bounds in both directions at the nominal length. Returns 0 if no length fits: the bounds
        block that coordinate at the current point (active set), and it does not move this iteration.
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

    def _inside(self, delta, iterations=40):
        """x + t delta with the largest t in [0, 1] (bisection) that decodes inside the bounds."""
        candidate = np.clip(self.x + delta, 0.0, 1.0)
        if self._feasible(candidate[None])[0]:
            return candidate
        lo, hi = 0.0, 1.0
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            if self._feasible(np.clip(self.x + mid * delta, 0.0, 1.0)[None])[0]:
                lo = mid
            else:
                hi = mid
        return np.clip(self.x + lo * delta, 0.0, 1.0)

    def ask(self, batch_size):
        if batch_size != self.batch_size:
            raise ValueError("Levenberg-Marquardt requires a complete batch of dimension + 1 candidates")
        if self.exhausted:
            raise RuntimeError("no further improvement; the Decision should have stopped the search")
        if self.phase == "jacobian":
            steps = np.array([self._probe(i) for i in range(self.dimension)])
            rows = np.vstack([self.x, self.x + np.diag(steps)])
            self._steps = steps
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

    def tell(self, result):
        self._accept(result)
        features = np.asarray(result.features, dtype=np.float64)
        valid = np.asarray(result.valid_mask, dtype=bool) & np.isfinite(features).all(axis=1)
        if self.phase == "jacobian":
            if not valid[0]:
                raise RuntimeError("the current point failed to evaluate; it was valid when accepted")
            if not valid[1:].all():
                bad = np.flatnonzero(~valid[1:]).tolist()
                raise RuntimeError(f"finite-difference probes failed for search coordinates {bad}")
            self.f = features[0]
            blocked = self._steps == 0.0
            steps = np.where(blocked, 1.0, self._steps)
            self.jacobian = np.where(blocked[None], 0.0, (features[1:] - self.f).T / steps)
            self.phase = "step"
            self.last = {
                "objective": float(self.f @ self.f),
                "gradient_norm": float(np.linalg.norm(self.jacobian.T @ self.f)),
                "blocked_coordinates": np.flatnonzero(blocked).tolist(),
            }
            return
        objectives = np.where(valid, np.sum(features**2, axis=1), np.inf)
        best = int(np.argmin(objectives))
        current = float(self.f @ self.f)
        improved = objectives[best] < current * (1.0 - self.min_relative_decrease)
        self.last.update(
            step_objective=float(objectives[best]),
            step_lambda=float(self.lambdas[best]),
            step_length=float(np.linalg.norm(self._rows[best] - self.x)),
            valid_steps=int(valid.sum()),
            improved=bool(improved),
            held_parameters=[self._name(j) for j in self._held[best]],
        )
        if improved:
            self.x = self._rows[best].copy()
            self.iterations += 1
            self.phase = "jacobian"
        else:
            self.exhausted = True

    def _name(self, j):
        names = getattr(self._space, "names", None)
        return names[j] if names is not None else int(j)

    def diagnostics(self):
        return {
            **super().diagnostics(),
            "exhausted": self.exhausted,
            "phase": self.phase,
            "iterations": self.iterations,
            **self.last,
        }

    def state_dict(self):
        return {
            **super().state_dict(),
            "x": self.x.tolist(),
            "phase": self.phase,
            "iterations": self.iterations,
            "exhausted": self.exhausted,
            "step": self.step,
            "lambdas": self.lambdas.tolist(),
        }
