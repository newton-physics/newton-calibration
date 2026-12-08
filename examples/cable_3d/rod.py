# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static equilibrium of clamped 3D cables with Newton SolverVBD.

The rest shape is the construction pose: SolverVBD caches rest bend/twist invariants from
``model.body_q`` when the solver is created. After that, every free segment is moved to an initial
guess near the measured shape, and the cables relax under gravity until the configured settle time,
with numerical bend/twist damping and, if enabled, kinetic damping (all body velocities zeroed after
each block of steps; SolverVBD re-baselines its previous pose from the incoming state every step).
Equilibrium does not depend on either; the drift check (node motion across the last block)
rejects cables that have not settled.

Repeats of one (free length, roll) condition share the simulated shape, and the cables do not
interact. One Newton model therefore holds one cable per (condition, candidate) for every condition
of the requested data split; the Environment of each experiment reads its condition from that
shared, deterministic solve and interpolates its own tracked band positions.
"""

import math
import time
from collections import OrderedDict

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from newton_calibration import Asset, BatchEnvironment, Environment, SimulationError, Trace

from .geometry import KNOTS, chain, clamp_frame, initial_curve, knot_names, rest_strains


def _quat(rotation):
    return wp.quat(*rotation.as_quat())


def _kb_local(q_parent, q_child):
    """DER curvature binormal 2 t0 x t1 / (1 + t0 . t1) in the parent frame (as cached by SolverVBD)."""
    t0, t1 = q_parent.apply([0.0, 0.0, 1.0]), q_child.apply([0.0, 0.0, 1.0])
    return q_parent.inv().apply(2.0 * np.cross(t0, t1) / (1.0 + t0 @ t1))


class CableModel:
    """One Newton model with one cable per (condition settings, parameter mapping) spec."""

    def __init__(self, template, specs):
        numeric, disc = template.numeric_settings, template.discretization
        if numeric["dtype"] != "float32":
            raise ValueError("this adapter runs the float32 SolverVBD path only")
        self.device = wp.get_device(numeric["device"])
        self.segment = float(disc["segment_length_m"])
        self.dt, self.block = float(numeric["dt"]), int(numeric["block_steps"])
        self.graph_steps = int(numeric["graph_steps"])  # steps per captured CUDA graph (kept small)
        self.settle = float(numeric["settle_time_s"])
        self.drift_tol = float(numeric["drift_tolerance_m"])
        self.velocity_reset = bool(numeric["velocity_reset"])
        if (
            self.graph_steps % 2
            or self.block % self.graph_steps
            or self.dt <= 0
            or self.settle < 2 * self.dt * self.block
        ):
            raise ValueError(
                "graph_steps must be even and divide block_steps; dt positive; settle_time_s >= two blocks"
            )
        gravity = {float(p["gravity"]) for _, p in specs}
        if len(gravity) != 1:
            raise ValueError("cables of one model must share gravity")
        relax = float(numeric["relaxation_damping"])
        self.rods, self.result = [], None
        with wp.ScopedDevice(self.device):
            b = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -gravity.pop(), 0.0))
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
            for settings, p in specs:
                self.rods.append(self._add(b, cfg, dict(settings), dict(p), relax))
            b.color()
            self.model = b.finalize(device=self.device)
            self.solver = newton.solvers.SolverVBD(
                self.model,
                iterations=int(numeric["iterations"]),
                particle_enable_self_contact=False,
                rigid_compliant_alm=True,
                rigid_avbd_joint_alpha=None,
                rigid_avbd_gamma=float(numeric["avbd_gamma"]),
                rigid_joint_linear_ke=float(numeric["attachment_linear_ke"]),
                rigid_joint_angular_ke=float(numeric["attachment_angular_ke"]),
                rigid_joint_linear_kd=0.0,
                rigid_joint_angular_kd=0.0,
            )
            self.applied = self._readback()
            self.state_0, self.state_1, self.control = self.model.state(), self.model.state(), self.model.control()
            self._set_initial_guess()
            self.graph = None
            if self.device.is_cuda:
                start_q = self.state_0.body_q.numpy().copy()
                with wp.ScopedCapture(device=self.device) as capture:
                    self._steps(self.graph_steps)
                self.graph = capture.graph
                for s in (self.state_0, self.state_1):
                    s.body_q.assign(start_q)
                    s.body_qd.zero_()

    def _add(self, b, cfg, settings, p, relax):
        length = float(settings["free_length_m"])
        n = max(8, int(round(length / self.segment)))
        h = length / n
        clamp = clamp_frame(settings, p)
        strains = rest_strains(length, n, KNOTS, [p[k] for k in knot_names("k1")], [p[k] for k in knot_names("k2")])
        rots, nodes = chain(clamp, strains, h)
        t0 = clamp.apply([0.0, 0.0, 1.0])
        EI = float(p["bending_rigidity"])
        GJ = EI * float(p["twist_ratio"])
        bodies, joints = b.add_rod(
            positions=[wp.vec3(*x) for x in np.vstack([nodes[0] - h * t0, nodes])],
            quaternions=[_quat(clamp)] + [_quat(r) for r in rots],
            radius=float(p["radius"]),
            cfg=cfg,
            body_frame_origin="com",
            stretch_stiffness=float(p["stretch_stiffness"]),
            shear_stiffness=float(p["stretch_stiffness"]),
            stretch_damping=0.0,
            shear_damping=0.0,
            bend_stiffness=EI / h,
            bend_damping=relax / h,
            twist_stiffness=GJ / h,
            twist_damping=relax / h,
            wrap_in_articulation=False,
            label="cable",
        )
        first = b.joint_qd_start[joints[0]]
        for dof in (first + 2, first + 3):  # clamp joint: dual length h/2
            b.joint_target_ke[dof] *= 2.0
            b.joint_target_kd[dof] *= 2.0
        m = float(p["linear_density"]) * h
        r = float(p["radius"])
        it, ia = m * (3 * r * r + h * h) / 12, m * r * r / 2
        for idx in bodies:
            fixed = idx == bodies[0]
            if fixed:
                b.body_flags[idx] = int(newton.BodyFlags.KINEMATIC)
            b.body_mass[idx] = 0.0 if fixed else m
            b.body_inv_mass[idx] = 0.0 if fixed else 1.0 / m
            b.body_inertia[idx] = wp.mat33(np.zeros((3, 3)) if fixed else np.diag([it, it, ia]))
            b.body_inv_inertia[idx] = wp.mat33(np.zeros((3, 3)) if fixed else np.diag([1 / it, 1 / it, 1 / ia]))
        b.add_articulation(joints)
        return {
            "bodies": np.asarray(bodies),
            "joints": np.asarray(joints),
            "clamp": clamp,
            "rots": rots,
            "nodes": nodes,
            "n": n,
            "h": h,
            "length": length,
            "settings": settings,
            "params": p,
        }

    def _readback(self):
        """Applied values per cable from the finalized model and the solver's cached rest invariants."""
        start = self.model.joint_qd_start.numpy()
        ke = self.model.joint_target_ke.numpy()
        q = self.model.body_q.numpy()
        mass, inertia = self.model.body_mass.numpy(), self.model.body_inertia.numpy()
        kb_cache = self.solver.joint_rod_rest_kb_local.numpy()
        gravity = np.asarray(self.model.gravity.numpy()).reshape(-1, 3)[0]
        out = []
        for rod in self.rods:
            p, joints, bodies, h = rod["params"], rod["joints"], rod["bodies"], rod["h"]
            dual = np.full(len(joints), h)
            dual[0] = h / 2
            EI, GJ = ke[start[joints] + 2] * dual, ke[start[joints] + 3] * dual
            if np.ptp(EI) > 1e-5 * EI.mean() or np.ptp(GJ) > 1e-5 * GJ.mean():
                raise RuntimeError("rod joint stiffness is not uniform along the cable")
            if (Rotation.from_quat(q[bodies[0], 3:7]).inv() * rod["clamp"]).magnitude() > 1e-5:
                raise RuntimeError("clamp frame in the model differs from the requested roll")
            parents = [rod["clamp"]] + [rod["rots"][i] for i in range(rod["n"] - 1)]
            expected = np.array([_kb_local(parents[i], rod["rots"][i]) for i in range(rod["n"])])
            if np.abs(kb_cache[joints] - expected).max() > 2e-5:
                raise RuntimeError("SolverVBD rest curvature cache differs from the requested rest shape")
            applied = dict(p)
            applied.update(
                bending_rigidity=float(EI.mean()),
                twist_ratio=float(GJ.mean() / EI.mean()),
                linear_density=float((mass[bodies[1:]] / h).mean()),
                radius=math.sqrt(2.0 * inertia[bodies[1], 2, 2] / mass[bodies[1]]),
                gravity=float(-gravity[1]),
            )
            out.append(applied)
        return out

    def _set_initial_guess(self):
        q = self.state_0.body_q.numpy()
        for rod in self.rods:
            s, p = rod["settings"], rod["params"]
            nodes, rots = initial_curve(
                np.asarray(s["initial_bands_m"], float),
                float(p[f"d0_{s['length_key']}"]),
                rod["length"],
                rod["n"],
                rod["clamp"],
            )
            free = rod["bodies"][1:]
            q[free, :3] = (nodes[:-1] + nodes[1:]) / 2
            q[free, 3:7] = rots.as_quat()
        for s in (self.state_0, self.state_1):
            s.body_q.assign(q)
            s.body_qd.zero_()

    def _steps(self, count):
        for _ in range(count):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, self.dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _advance(self, duration, deadline):
        for _ in range(int(round(duration / (self.dt * self.block)))):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Newton cable deadline")
            if self.graph is not None:
                for _ in range(self.block // self.graph_steps):
                    wp.capture_launch(self.graph)
            else:
                self._steps(self.block)
            if self.velocity_reset:
                self.state_0.body_qd.zero_()
                self.state_1.body_qd.zero_()

    def _nodes(self):
        q = self.state_0.body_q.numpy()
        out = []
        for rod in self.rods:
            b = q[rod["bodies"][1:]]
            t = Rotation.from_quat(b[:, 3:7]).apply([0.0, 0.0, 1.0])
            left, right = b[:, :3] - t * rod["h"] / 2, b[:, :3] + t * rod["h"] / 2
            out.append(np.vstack([left[0], (right[:-1] + left[1:]) / 2, right[-1]]))
        return out

    def solve(self, deadline):
        """Settle once; returns, per cable, the node array or a SimulationError."""
        if self.result is None:
            block_time = self.dt * self.block
            with wp.ScopedDevice(self.device):
                self._advance(self.settle - block_time, deadline)
                before = self._nodes()
                self._advance(block_time, deadline)
                after = self._nodes()
            self.result = []
            for rod, a, b in zip(self.rods, before, after, strict=True):
                if not np.isfinite(b).all() or np.abs(b).max() > 10 * rod["length"]:
                    self.result.append(SimulationError("nonfinite or diverged cable"))
                    continue
                drift = float(np.abs(b - a).max())
                if drift > self.drift_tol:
                    self.result.append(
                        SimulationError(f"static drift {drift:.3g} m over the last block exceeds {self.drift_tol:g} m")
                    )
                else:
                    self.result.append(b)
            self.graph = None
        return self.result


class ExperimentView(BatchEnvironment):
    """Observation of one experiment from a shared CableModel."""

    def __init__(self, model, indices, settings):
        self.model, self.indices, self.settings = model, list(indices), dict(settings)
        self.applied_parameters = [model.applied[i] for i in self.indices]

    def run(self, times, *, seed, deadline):
        if len(times) != 1 or times[0] != 0.0:
            raise ValueError("static experiments are observed at a single time 0")
        nodes = self.model.solve(deadline)
        arcs = np.asarray(self.settings["band_arcs_m"], float)
        traces = []
        for i in self.indices:
            rod, b = self.model.rods[i], nodes[i]
            if isinstance(b, SimulationError):
                traces.append(b)
                continue
            s = float(rod["params"][f"d0_{self.settings['length_key']}"]) + arcs
            if s[-1] > rod["length"] + 1e-9:
                traces.append(SimulationError("observed arc beyond the free length (clamp distance too large)"))
                continue
            arc = np.arange(rod["n"] + 1) * rod["h"]
            pts = np.column_stack([np.interp(s, arc, b[:, c]) for c in range(3)])
            traces.append(Trace(np.array([0.0]), (pts - pts[0])[1:].reshape(1, -1), pts[None]))
        return traces


class SingleView(Environment):
    def __init__(self, view):
        self.view = view
        self.applied_parameters = view.applied_parameters[0]

    def run(self, times, *, seed, deadline):
        result = self.view.run(times, seed=seed, deadline=deadline)[0]
        if isinstance(result, SimulationError):
            raise result
        return result


class StaticCableAsset(Asset):
    """Shares one CableModel per (template, data split, candidate set); keeps the latest two."""

    def __init__(self, baseline_parameters, *, config=None):
        super().__init__(baseline_parameters, config=config)
        self._models = OrderedDict()

    def _view(self, template, members, settings):
        members = [dict(m) for m in members]
        key = (
            template.template_id,
            settings["split"],
            tuple(tuple(sorted((k, float(v)) for k, v in m.items())) for m in members),
        )
        if key not in self._models:
            reps = {}
            for s in template.experiment_settings.values():
                if s["split"] == settings["split"]:
                    reps.setdefault(s["roll_key"], s)  # one cable per take: each take has its own roll
            conditions = sorted(reps)
            specs = [(reps[c], m) for c in conditions for m in members]
            self._models[key] = (CableModel(template, specs), conditions)
            while len(self._models) > 2:
                self._models.popitem(last=False)
        model, conditions = self._models[key]
        base = conditions.index(settings["roll_key"]) * len(members)
        return ExperimentView(model, range(base, base + len(members)), settings)

    def create_environment(self, template, parameter_values, experiment_settings):
        return SingleView(self._view(template, [parameter_values], experiment_settings))

    def create_batch_environment(self, template, parameter_values, experiment_settings):
        return self._view(template, parameter_values, experiment_settings)
