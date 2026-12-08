# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""3D static cable case: geometry, evidence, shared-model rollout and readback (CPU)."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from examples.cable_3d.evidence import experiments, load_records
from examples.cable_3d.geometry import (
    KNOTS,
    chain,
    clamp_frame,
    clamp_rotation,
    equal_chords,
    knot_names,
    rest_strains,
)
from examples.cable_3d.lm import LevenbergMarquardt
from examples.cable_3d.run import clamp_distances, parameter_space, reference_roll_key
from examples.cable_3d.validation import ShapeValidator
from newton_calibration import BatchResult, SimulationError, Template

HAS_NEWTON = importlib.util.find_spec("newton") is not None and importlib.util.find_spec("warp") is not None
HAS_JAX = importlib.util.find_spec("jax") is not None
if HAS_JAX:
    import jax.numpy as jnp

    from examples.cable_3d.refrod import Rod, from_scipy, solve_static
    from examples.cable_3d.refrod_asset import ReferenceCable, ReferenceCableAsset
    from examples.cable_3d.refrod_dyn import Material, Simulator, modes
if HAS_NEWTON:
    from examples.cable_3d.rod import CableModel, StaticCableAsset
    from examples.cable_3d.run import BASE_NUMERIC, FIXED


def _record(length, roll, repeat, pts_mm):
    return {
        "card": "EXP-01",
        "condition": f"{length:.2f}m_roll{roll}",
        "repeat": repeat,
        "free_length_m": length,
        "roll_deg": roll,
        "file": "synthetic",
        "pre": {"shape_mm": pts_mm},
    }


_NO_TILT = {"clamp_yaw_deg": 0.0, "clamp_pitch_deg": 0.0}


class Geometry(unittest.TestCase):
    def test_constant_curvature_is_a_circular_arc(self):
        k, length, n = 5.0, 0.3, 300
        clamp = clamp_rotation([-1.0, 0.0, 0.0], 0.0)
        strains = rest_strains(length, n, [0.0, 1.0], [k, k], [0.0, 0.0])
        _, nodes = chain(clamp, strains, length / n)
        # first joint carries half a segment: the arc starts h/2 after the clamp face
        h = length / n
        phi = k * (np.arange(n + 1) * h - h / 2).clip(min=0)
        dist = np.linalg.norm(nodes - nodes[-1], axis=1)
        chord = 2 / k * np.abs(np.sin((phi[-1] - phi) / 2))
        self.assertLess(np.abs(dist[1:] - chord[1:]).max(), 2e-4)
        self.assertLess(abs(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum() - length), 1e-12)

    def test_varying_rest_curvature_converges_at_second_order(self):
        # rest curvature varying linearly along the cable: the discrete rest shape must converge at
        # second order in the segment length (sampling the curvature away from the joint gives first order)
        length, knots = 0.5, [0.0, 0.5]
        clamp = clamp_rotation([-1.0, 0.0, 0.0], 30.0)
        nodes = {}
        for n in (25, 50, 100):
            strains = rest_strains(length, n, knots, [2.0, 12.0], [1.0, -3.0])
            nodes[n] = chain(clamp, strains, length / n)[1]
        coarse = np.abs(nodes[25] - nodes[50][::2]).max()
        fine = np.abs(nodes[50] - nodes[100][::2]).max()
        self.assertGreater(coarse / fine, 3.5)

    def test_roll_turns_the_bending_plane(self):
        tips = []
        for roll in (0.0, 90.0):
            clamp = clamp_rotation([-1.0, 0.0, 0.0], roll)
            _, nodes = chain(clamp, rest_strains(0.1, 50, [0.0, 1.0], [3.0, 3.0], [0.0, 0.0]), 0.002)
            tips.append(nodes[-1][1:])
        a, b = tips
        self.assertAlmostEqual(float(np.dot(a, b)), 0.0, places=8)
        self.assertAlmostEqual(np.linalg.norm(a), np.linalg.norm(b), places=10)

    def test_clamp_tilt_turns_the_clamp_axis(self):
        settings = {"roll_deg": 90, "roll_key": "050_90_take1"}
        p = {"roll_050_90_take1": 0.0, "roll_reference_deg": -41.7, "clamp_yaw_deg": -2.0, "clamp_pitch_deg": 3.0}
        axis = clamp_frame(settings, p).apply([0.0, 0.0, 1.0])
        c, s = np.cos(np.deg2rad(3.0)), np.sin(np.deg2rad(3.0))
        cy, sy = np.cos(np.deg2rad(-2.0)), np.sin(np.deg2rad(-2.0))
        np.testing.assert_allclose(axis, [-c * cy, -s, c * sy], atol=1e-12)
        untilted = clamp_frame(settings, {**p, "clamp_yaw_deg": 0.0, "clamp_pitch_deg": 0.0})
        np.testing.assert_allclose(untilted.as_matrix(), clamp_rotation([-1.0, 0.0, 0.0], -90 - 41.7).as_matrix())
        with self.assertRaises(KeyError):
            clamp_frame(settings, {"roll_050_90_take1": 0.0, "roll_reference_deg": -41.7})

    def test_degenerate_clamp_direction_raises(self):
        with self.assertRaises(ValueError):
            clamp_rotation([0.0, 1.0, 0.0], 0.0)

    def test_equal_chords(self):
        s = np.linspace(0, 1, 50)
        pts, _ = equal_chords(np.c_[s, np.sin(3 * s), 0 * s], 20)
        chords = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.assertLess(np.ptp(chords), 1e-9 * chords.mean())


class EvidenceTests(unittest.TestCase):
    def test_experiments_from_records(self):
        recs = [
            _record(0.3, 0, "take1", [[0, 0, 0], [-30, -1, 0], [-60, -3, 0]]),
            _record(0.3, 90, "take1", [[0, 0, 0], [-30, 0, -1], [-60, 0, -3]]),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.json"
            path.write_text(json.dumps({"records": [*recs, dict(recs[0], exclude=True, repeat="dup")]}))
            _, kept = load_records(path, card="EXP-01", lengths=(0.3,))
        self.assertEqual(len(kept), 2)
        exps, settings = experiments(kept, split="development")
        self.assertEqual({e.group for e in exps}, {e.id for e in exps})
        e = exps[0]
        np.testing.assert_allclose(e.reference, [[-0.030, -0.001, 0.0, -0.060, -0.003, 0.0]])
        s = settings[e.id]
        self.assertEqual((s["split"], s["condition"], s["length_key"]), ("development", "030_0", "030"))
        self.assertEqual(s["roll_key"], "030_0_take1")
        self.assertAlmostEqual(s["band_arcs_m"][-1], np.hypot(0.030, 0.001) + np.hypot(0.030, 0.002), delta=1e-9)


@unittest.skipUnless(HAS_NEWTON, "Newton not installed")
class NewtonCable(unittest.TestCase):
    def setUp(self):
        self.params = dict(FIXED, bending_rigidity=3e-3, twist_ratio=0.63, roll_080_0_take1=0.0, d0_080=0.0, **_NO_TILT)
        for i, name in enumerate(knot_names("k1")):
            self.params[name] = 4.0
            self.params[knot_names("k2")[i]] = 0.0
        self.assertEqual(len(KNOTS), len(knot_names("k1")))
        bands = [[0, 0, 0], [-0.03, 0, 0], [-0.06, 0, 0]]
        base = {
            "seed": 0,
            "split": "development",
            "free_length_m": 0.08,
            "length_key": "080",
            "roll_deg": 0,
            "condition": "080_0",
            "roll_key": "080_0_take1",
            "band_arcs_m": [0.0, 0.03, 0.06],
            "initial_bands_m": bands,
        }
        self.settings = {"a": dict(base), "b": dict(base, seed=1, band_arcs_m=[0.0, 0.02, 0.05])}
        numeric = dict(
            BASE_NUMERIC, device="cpu", settle_time_s=0.3, block_steps=40, graph_steps=20, drift_tolerance_m=1.0
        )
        self.template = Template(
            numeric_settings=numeric,
            discretization={"segment_length_m": 0.01},
            fixed_parameters={},
            experiment_settings=self.settings,
        ).freeze()

    def test_rest_shape_without_gravity_and_readback(self):
        p = dict(self.params, gravity=0.0)
        numeric = dict(self.template.numeric_settings, settle_time_s=1.0)
        template = Template(
            numeric_settings=numeric,
            discretization={"segment_length_m": 0.01},
            fixed_parameters={},
            experiment_settings=self.settings,
        ).freeze()
        # starts from a straight guess; the rest shape deflects ~13 mm at the tip
        model = CableModel(template, [(self.settings["a"], p)])
        applied = model.applied[0]
        for key in ("bending_rigidity", "twist_ratio", "linear_density", "radius", "gravity"):
            self.assertAlmostEqual(applied[key], p[key], delta=2e-5 * max(1.0, abs(p[key])))
        rest = model.rods[0]["nodes"]
        nodes = model.solve(deadline=None)[0]
        self.assertLess(np.abs(nodes - rest).max(), 2e-5)

    def test_conditions_share_one_model(self):
        asset = StaticCableAsset(self.params)
        env_a = asset.create_batch_environment(self.template, [self.params], self.settings["a"])
        env_b = asset.create_batch_environment(self.template, [self.params], self.settings["b"])
        self.assertIs(env_a.model, env_b.model)
        tr_a = env_a.run(np.array([0.0]), seed=0, deadline=None)[0]
        tr_b = env_b.run(np.array([0.0]), seed=1, deadline=None)[0]
        self.assertEqual(tr_a.values.shape, (1, 6))
        # same simulated cable: observed at different arcs, consistent first band
        np.testing.assert_allclose(tr_a.positions[0, 0], tr_b.positions[0, 0], atol=1e-12)


def _straight(rod, roll=0.0):
    clamp = clamp_rotation([-1.0, 0.0, 0.0], roll)
    rots, _ = chain(clamp, np.zeros((rod.n, 3)), rod.h)
    return jnp.asarray(from_scipy(clamp)[0]), jnp.asarray(from_scipy(rots))


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ReferenceRod(unittest.TestCase):
    def test_linear_cantilever_sag(self):
        # tip deflection w L^4 / (8 EI) for a small load; second-order convergence in the segment length
        EI, L, rho, g = 1e-2, 0.3, 0.03, 0.02
        errors = []
        for n in (15, 30, 60):
            rod = Rod(n, L, rho, 0.0027, g)
            qc, q0 = _straight(rod)
            q = solve_static(rod, q0, qc, jnp.zeros((n, 3)), EI, EI, steps=1)
            tip = float(rod.nodes(q)[-1, 1])
            errors.append(abs(-tip / (rho * g * L**4 / (8 * EI)) - 1))
        self.assertLess(errors[-1], 2e-3)
        self.assertGreater(errors[0] / errors[1], 3.0)

    def test_zero_gravity_keeps_rest_shape_and_roll_is_rigid(self):
        L, n, EI = 0.2, 40, 3e-3
        strains = rest_strains(L, n, [0.0, 0.2], [4.0, 9.0], [1.0, -2.0])
        tips = []
        for roll in (0.0, 90.0):
            clamp = clamp_rotation([-1.0, 0.0, 0.0], roll)
            rots, nodes = chain(clamp, strains, L / n)
            rod = Rod(n, L, 0.03, 0.0027, 0.0)
            q = solve_static(
                rod,
                jnp.asarray(from_scipy(rots)),
                jnp.asarray(from_scipy(clamp)[0]),
                jnp.asarray(strains),
                EI,
                0.7 * EI,
                steps=1,
            )
            np.testing.assert_allclose(np.asarray(rod.nodes(q)), nodes, atol=1e-12)
            tips.append(nodes[-1, 1:])
        self.assertAlmostEqual(float(np.linalg.norm(tips[0])), float(np.linalg.norm(tips[1])), places=12)
        self.assertAlmostEqual(float(tips[0] @ tips[1]), 0.0, places=10)

    def test_asset_shares_repeats_and_reports_parameters(self):
        p = {
            "bending_rigidity": 3e-3,
            "twist_ratio": 0.64,
            "linear_density": 0.0298,
            "radius": 0.0027,
            "gravity": 9.81,
            "roll_reference_deg": -41.7,
            "roll_030_0_take1": 0.0,
            "d0_030": 0.002,
            **_NO_TILT,
        }
        for n1, n2 in zip(knot_names("k1"), knot_names("k2"), strict=True):
            p[n1], p[n2] = 3.0, 0.0
        base = {
            "seed": 0,
            "split": "development",
            "free_length_m": 0.30,
            "length_key": "030",
            "roll_deg": 0,
            "condition": "030_0",
            "roll_key": "030_0_take1",
            "band_arcs_m": [0.0, 0.1, 0.2],
            "initial_bands_m": [[0, 0, 0]] * 3,
        }
        settings = {"a": dict(base), "b": dict(base, seed=1, band_arcs_m=[0.0, 0.05, 0.25])}
        template = Template(
            numeric_settings={"solver": "reference_rod_float64", "solver_tolerance": 1e-9},
            discretization={"segment_length_m": 0.01},
            fixed_parameters={},
            experiment_settings=settings,
        ).freeze()
        asset = ReferenceCableAsset(p)
        self.assertFalse(asset.supports_batch)  # threaded rollout parallelizes independent solves
        env_a = asset.create_environment(template, p, settings["a"])
        env_b = asset.create_environment(template, p, settings["b"])
        self.assertEqual(env_a.applied_parameters, p)
        tr_a = env_a.run(np.array([0.0]), seed=0, deadline=None)
        tr_b = env_b.run(np.array([0.0]), seed=1, deadline=None)
        self.assertEqual(len(asset._solvers[(0.01, 1e-9)].cache), 1)  # one solve for both repeats
        np.testing.assert_allclose(tr_a.positions[0, 0], tr_b.positions[0, 0], atol=1e-15)
        self.assertLess(tr_a.values[0, -2], -0.05)  # sags under gravity
        far = dict(p, d0_030=0.2)
        with self.assertRaises(SimulationError):
            asset.create_environment(template, far, settings["a"]).run(np.array([0.0]), seed=0, deadline=None)


# A 0.50 m, roll-90 point from the S2 qualification: two stable equilibria about 0.2 m apart.
# It was found with a six-knot field that included a tip knot at 0 m; the test keeps that field.
_SIX_KNOTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
_BISTABLE = {
    "bending_rigidity": 0.001778,
    "twist_ratio": 0.234035,
    "roll_050_90_take1": -12.5,
    "k1_000": -0.060911,
    "k1_100": 0.34176,
    "k1_200": 1.180547,
    "k1_300": 3.782701,
    "k1_400": 0.313591,
    "k1_500": 3.818889,
    "k2_000": -8.776246,
    "k2_100": 1.097431,
    "k2_200": -3.550033,
    "k2_300": -4.794149,
    "k2_400": -2.931436,
    "k2_500": -5.089305,
}
_NEAR_OPTIMUM = {
    "bending_rigidity": 0.002997,
    "twist_ratio": 0.638755,
    "roll_050_90_take1": -20.0,
    "k1_000": 1.939089,
    "k1_100": 2.34176,
    "k1_200": 3.180547,
    "k1_300": 5.782701,
    "k1_400": 2.313591,
    "k1_500": 5.818889,
    "k2_000": -6.776246,
    "k2_100": 3.097431,
    "k2_200": -1.550033,
    "k2_300": -2.794149,
    "k2_400": -0.931436,
    "k2_500": -3.089305,
}


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ReferenceDeterminism(unittest.TestCase):
    def test_equilibrium_does_not_depend_on_solve_order(self):
        common = {
            "linear_density": 0.04182 / 1.405,
            "radius": 0.0027,
            "gravity": 9.81,
            "roll_reference_deg": -41.7,
            **_NO_TILT,
        }
        settings = {"free_length_m": 0.5, "roll_deg": 90, "condition": "050_90", "roll_key": "050_90_take1"}
        alone = ReferenceCable(0.01, 1e-9, knots=_SIX_KNOTS).solve(settings, {**common, **_BISTABLE})[0]
        after = ReferenceCable(0.01, 1e-9, knots=_SIX_KNOTS)
        after.solve(settings, {**common, **_NEAR_OPTIMUM})
        np.testing.assert_allclose(after.solve(settings, {**common, **_BISTABLE})[0], alone, atol=1e-9)


# A qualification point of the clamp-tilt S2 run: Newton reaches |grad| ~ 2e-11 at gravity stage 4,
# where the energy decrease of a step is below the energy's round-off and the line search stalled.
_ROUND_OFF_CASE = {
    "bending_rigidity": 0.0017782794100389236,
    "twist_ratio": 0.2340347319320716,
    "k1_100": 0.2133180631780789,
    "k1_200": 1.277654466065532,
    "k1_300": 3.7856847662917215,
    "k1_400": 0.5136126419861267,
    "k1_500": 3.6840692248332916,
    "k2_100": -1.1795775270452347,
    "k2_200": -2.048856402578454,
    "k2_300": -5.724540008813307,
    "k2_400": -1.564729449739648,
    "k2_500": -6.099093873927631,
    "clamp_yaw_deg": -2.5,
    "clamp_pitch_deg": -2.5,
    "roll_050_270_take1": -12.5,
}


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ReferenceRoundOff(unittest.TestCase):
    def test_converges_where_the_energy_test_is_below_round_off(self):
        p = {
            **_ROUND_OFF_CASE,
            "linear_density": 0.04182 / 1.405,
            "radius": 0.0027,
            "gravity": 9.81,
            "roll_reference_deg": -41.7,
        }
        settings = {"free_length_m": 0.5, "roll_deg": 270, "condition": "050_270", "roll_key": "050_270_take1"}
        out = ReferenceCable(0.01, 1e-10).solve(settings, p)
        self.assertNotIsInstance(out, SimulationError)
        coarse = ReferenceCable(0.01, 1e-9).solve(settings, p)
        self.assertLess(float(np.abs(out[0] - coarse[0]).max()), 1e-6)


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ReferenceDynamics(unittest.TestCase):
    """Short 0.10 m rod (10 segments): the variational integrator against linear modes and energy."""

    def setUp(self):
        self.rod = Rod(10, 0.1, 0.03, 0.0027)
        clamp = clamp_rotation([-1.0, 0.0, 0.0], 30.0)
        self.u0 = rest_strains(0.1, 10, [0.0, 0.1], [3.0, 3.0], [1.0, 1.0])
        self.qc = jnp.asarray(from_scipy(clamp)[0])
        rots, _ = chain(clamp, self.u0, self.rod.h)
        self.c = np.array([3e-3, 3e-3, 2e-3])
        self.q_eq = solve_static(
            self.rod, jnp.asarray(from_scipy(rots)), self.qc, jnp.asarray(self.u0), 3e-3, 2e-3, tol=1e-11
        )
        self.f = modes(self.rod, self.q_eq, self.qc, self.u0, self.c, count=2)

    def _release(self, sim, eps, dt, steps):
        tip = sim.points(self.q_eq, 0.1)[0]
        q, _ = sim.quasi_static(self.q_eq, eps, 1.0, 50.0, tip + np.array([0.0, 2e-3, 0.0]), 0.1)
        q_prev, ys, energy = q, [], []
        for _ in range(steps):
            q_next, eps = sim.dynamic(q_prev, q, eps, dt)
            q_prev, q = q, q_next
            ys.append(sim.points(q, 0.1)[0, 1] - tip[1])
            energy.append(sim.energy(q_prev, q, eps, dt))
        return np.array(ys), np.array(energy)

    def test_elastic_oscillation_keeps_energy_and_frequency(self):
        sim = Simulator(self.rod, self.qc, self.u0, Material(self.c, np.zeros((0, 3)), np.zeros(0)), tol=1e-11)
        dt = 2e-4
        y, energy = self._release(sim, np.zeros((0, 10, 3)), dt, 1500)
        spec = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)), n=1 << 16))
        peak = np.fft.rfftfreq(1 << 16, dt)[np.argmax(spec[1:]) + 1]
        self.assertLess(min(abs(peak - self.f)), 0.03 * self.f[0])
        # no numerical damping: the energy drifts by less than 1 % of the oscillation energy
        third = len(energy) // 3
        self.assertLess(abs(energy[-third:].mean() - energy[:third].mean()), 1e-2 * (energy.max() - energy.min()))

    def test_friction_branch_dissipates_and_keeps_a_set(self):
        # a pure friction branch (tau = inf) slips above its yield strain: it damps the swing and
        # leaves the strain offset that the hold imposed
        mat = Material(self.c, np.array([[3e-3, 3e-3, 2e-3]]), np.array([np.inf]), np.array([0.1]))
        sim = Simulator(self.rod, self.qc, self.u0, mat, tol=1e-11)
        eps0 = sim.relaxed_state(self.q_eq)
        y, _ = self._release(sim, eps0, 2e-4, 1500)
        self.assertLess(np.abs(y[-300:] - y[-300:].mean()).max(), 0.5 * np.abs(y[:300] - y[:300].mean()).max())
        _, eps = sim.quasi_static(self.q_eq, eps0, 1.0, 50.0, sim.points(self.q_eq, 0.1)[0] + [0.0, 5e-3, 0.0], 0.1)
        self.assertGreater(np.abs(eps - eps0).max(), 1e-6)

    def test_drag_dissipates_and_zero_drag_is_unchanged(self):
        none = Material(self.c, np.zeros((0, 3)), np.zeros(0))
        y0, _ = self._release(Simulator(self.rod, self.qc, self.u0, none, tol=1e-11), np.zeros((0, 10, 3)), 2e-4, 400)
        y_zero, _ = self._release(
            Simulator(self.rod, self.qc, self.u0, none, tol=1e-11, drag=0.0), np.zeros((0, 10, 3)), 2e-4, 400
        )
        np.testing.assert_array_equal(y0, y_zero)
        _, e_drag = self._release(
            Simulator(self.rod, self.qc, self.u0, none, tol=1e-11, drag=50.0), np.zeros((0, 10, 3)), 2e-4, 1500
        )
        self.assertLess(e_drag[-100:].mean(), e_drag[:100].mean() - 0.05 * (e_drag.max() - e_drag.min()))

    def test_maxwell_branch_dissipates(self):
        mat = Material(self.c, np.array([[3e-3, 3e-3, 2e-3]]), np.array([0.02]))
        sim = Simulator(self.rod, self.qc, self.u0, mat, tol=1e-11)
        eps = sim.relaxed_state(self.q_eq)
        y, _ = self._release(sim, eps, 2e-4, 1500)
        self.assertLess(np.abs(y[-300:]).max(), 0.5 * np.abs(y[:300]).max())


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ReleaseWorkerTests(unittest.TestCase):
    def test_frozen_template_settings_reach_the_worker_pool(self):
        # Template.freeze makes the settings read-only mappings, which cannot be pickled; the S3
        # environment must hand plain copies to its worker processes
        from examples.cable_3d import s3  # noqa: PLC0415

        settings = {"x": {"seed": 0, "nested": {"a": [1, 2]}, "path_mm": [[0.0, 0.0, 0.0]]}}
        template = Template(
            numeric_settings=dict(s3.NUMERIC),
            discretization=dict(s3.DISCRETIZATION),
            fixed_parameters={},
            experiment_settings=settings,
        ).freeze()
        env = s3.ReleaseEnvironment(None, template, {"fast_tau_s": 0.2}, template.experiment_settings["x"])
        import pickle  # noqa: PLC0415

        payload = pickle.dumps((env.settings, env.applied_parameters))
        self.assertEqual(pickle.loads(payload)[0], {"seed": 0, "nested": {"a": [1, 2]}, "path_mm": [[0.0, 0.0, 0.0]]})


class FactoryTests(unittest.TestCase):
    def test_clamp_distance_rule_admits_every_take(self):
        # arcs whose difference to the free length is not representable in a few decimals
        settings = {
            f"t{i}": {"length_key": "050", "free_length_m": 0.5, "band_arcs_m": [0.0, 0.2, arc]}
            for i, arc in enumerate((0.479311489123, 0.4790166, 0.47856))
        }
        d0 = clamp_distances(settings)["d0_050"]
        for s in settings.values():
            self.assertLessEqual(d0 + s["band_arcs_m"][-1], s["free_length_m"])
        self.assertEqual(d0 + 0.479311489123, 0.5)
        with self.assertRaises(ValueError):
            clamp_distances({"x": {"length_key": "010", "free_length_m": 0.1, "band_arcs_m": [0.0, 0.12]}})

    def test_parameter_space_has_one_roll_per_take(self):
        settings = {
            f"{L}_{r}/{rep}": {"roll_key": f"{L}_{r}_{rep}"}
            for L in ("030", "050")
            for r in (0, 90, 180, 270)
            for rep in ("take1", "take2", "take3")
        }
        baseline = {"parameters": {"bending_rigidity": 3e-3, "twist_ratio": 0.6, **_NO_TILT}}
        for p in ("k1", "k2"):
            for name in knot_names(p):
                baseline["parameters"][name] = 0.0
        for s in settings.values():
            baseline["parameters"][f"roll_{s['roll_key']}"] = 0.0
        names = parameter_space(baseline, settings).names
        self.assertEqual(reference_roll_key(settings), "030_0_take1")
        self.assertEqual(len(names), 12 + 2 + 23)
        self.assertIn("clamp_yaw_deg", names)
        self.assertNotIn("roll_030_0_take1", names)
        self.assertIn("roll_050_90_take1", names)
        self.assertFalse(any(n.startswith("d0_") for n in names))
        self.assertEqual(knot_names("k1"), ["k1_100", "k1_200", "k1_300", "k1_400", "k1_500"])


class _UnitBox:
    """Parameter-space stub: rotated search coordinates and a physical box.

    The physical parameters are the search coordinates rotated by ``rotation``; they lie in
    [LOWER, upper], as the physical bounds limit a Tuning's orthogonalized search box. The lower
    bound is far enough away that it never binds. Like ``Parameters.check_bounds``, the bound test
    allows 1e-12 of round-off.
    """

    LOWER = -10.0

    def __init__(self, start, rotation=None, upper=10.0):
        self.baseline = np.asarray(start, dtype=float)
        self.dimension = len(self.baseline)
        self.rotation = np.eye(self.dimension) if rotation is None else np.asarray(rotation, dtype=float)
        self.upper = upper

    def encode(self, values):
        return np.asarray(values, dtype=float)

    def decode(self, rows):
        return np.asarray(rows, dtype=float) @ self.rotation.T

    def to_normalized(self, values):
        return (np.asarray(values, dtype=float) - self.LOWER) / (self.upper - self.LOWER)

    @property
    def bounds(self):
        return np.tile([self.LOWER, self.upper], (self.dimension, 1))

    def check_bounds(self, values):
        values = np.atleast_2d(values)
        return (
            np.isfinite(values).all(axis=1)
            & (values <= self.upper + 1e-12).all(axis=1)
            & (values >= self.LOWER - 1e-12).all(axis=1)
        )


def _drive(optimizer, residual, start, *, batches=80, invalid=lambda row: False, space=None, rounding=0.0, log=None):
    """Minimal stand-in for the Tuning loop: ask, evaluate, tell, stop when exhausted.

    Like Tuning, rows that decode outside the physical bounds become invalid candidates. ``rounding``
    models the Tuning decoding a batch with different round-off than the optimizer decodes single
    rows: a row is rejected unless it passes the bound test with every decoded value shifted by
    +/- rounding. Rejected bound checks are appended to ``log``.
    """
    space = space or _UnitBox(start)
    optimizer.initialize(space)
    for _ in range(batches):
        if optimizer.diagnostics()["exhausted"]:
            break
        trials = optimizer.ask(optimizer.batch_size)
        rows = trials.search_values
        decoded = space.decode(rows)
        outside = ~(space.check_bounds(decoded + rounding) & space.check_bounds(decoded - rounding))
        if log is not None:
            log.extend(rows[outside].tolist())
        bad = np.array([invalid(r) for r in rows]) | outside
        features = np.array([residual(r) for r in rows], dtype=float)
        features[bad] = np.nan
        objectives = np.where(bad, np.inf, np.sum(np.nan_to_num(features) ** 2, axis=1))
        b = len(rows)
        optimizer.tell(
            BatchResult(
                trials.trial_ids,
                rows,
                rows,
                objectives,
                np.zeros((b, 2)),
                np.zeros((b, 0)),
                ~bad,
                features,
                (),
                {},
                "train",
            )
        )
    return optimizer


class LevenbergMarquardtTests(unittest.TestCase):
    def test_converges_on_a_curved_valley_inside_the_box(self):
        residual = lambda u: np.array([10.0 * (u[1] - u[0] ** 2), 0.6 - u[0]])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.2, 0.8])
        self.assertTrue(lm.diagnostics()["exhausted"])
        np.testing.assert_allclose(lm.x, [0.6, 0.36], atol=1e-4)

    def test_respects_the_box_and_skips_invalid_steps(self):
        # unconstrained minimum at u0 = 1.3 lies outside; steps beyond u1 > 0.7 are invalid
        residual = lambda u: np.array([u[0] - 1.3, 2.0 * (u[1] - 0.5)])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.1, 0.9], invalid=lambda r: r[1] > 0.95)
        self.assertAlmostEqual(lm.x[0], 1.0, places=9)
        self.assertAlmostEqual(lm.x[1], 0.5, places=4)

    def test_stays_inside_physical_bounds_of_a_rotated_space(self):
        # physical parameter p0 = (u0 + u1) / sqrt(2) is capped at 0.6 and the optimum presses on it;
        # forward probes and full steps along most search axes would leave the physical box
        c = np.sqrt(0.5)
        space = _UnitBox([0.3, 0.3], rotation=[[c, c], [-c, c]], upper=0.6)
        residual = lambda u: np.array([(u[0] + u[1]) * c - 0.9, 3.0 * (u[0] - u[1])])  # noqa: E731
        lm = _drive(LevenbergMarquardt(), residual, [0.3, 0.3], space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        self.assertAlmostEqual(float((lm.x[0] + lm.x[1]) * c), 0.6, places=4)
        self.assertAlmostEqual(float(lm.x[0] - lm.x[1]), 0.0, places=4)

    def test_probes_shrink_when_both_directions_leave_the_bounds(self):
        # both physical parameters start 1e-4 below their 0.6 cap; search axis 0 is their difference,
        # so a full-length probe along it leaves the bounds in both directions
        c = np.sqrt(0.5)

        class Corner(_UnitBox):
            def decode(self, rows):
                rows = np.asarray(rows, dtype=float)
                return 0.6 - 1e-4 + (rows - 0.5) @ np.array([[c, c], [-c, c]]).T

        space = Corner([0.5, 0.5], upper=0.6)

        def residual(u):
            return space.decode(u[None])[0] - 0.9  # optimum beyond the cap: the fit stays on the corner

        lm = _drive(LevenbergMarquardt(), residual, [0.5, 0.5], space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        np.testing.assert_allclose(space.decode(lm.x[None])[0], [0.6, 0.6], atol=1e-4)

    def test_slides_along_an_active_physical_bound(self):
        # p0 = (u0 + u1) / sqrt(2) starts 1e-4 below its 0.6 cap and its optimum (0.9) lies beyond it;
        # the free direction p1 = (u1 - u0) / sqrt(2) starts far from its optimum 0. The scaled problem
        # is isotropic, so every Marquardt step raises p0 by 0.3 / (1 + lambda'): without an active
        # set each step is cut at the cap and the search stops with p1 unconverged.
        c = np.sqrt(0.5)
        rotation = np.array([[c, c], [-c, c]])
        start = np.linalg.solve(rotation, [0.6 - 1e-4, 0.3])
        space = _UnitBox(start, rotation=rotation, upper=0.6)

        def residual(u):
            p = space.decode(u[None])[0]
            return np.array([p[0] - 0.9, 2.0 * p[1]])

        lm = _drive(LevenbergMarquardt(), residual, start, space=space)
        self.assertTrue(lm.diagnostics()["exhausted"])
        p = space.decode(lm.x[None])[0]
        self.assertAlmostEqual(float(p[0]), 0.6, places=6)
        self.assertAlmostEqual(float(p[1]), 0.0, places=4)

    def test_proposals_keep_clear_of_the_bound_tolerance(self):
        # the S2 run's bisection placed a held roll at the bound plus almost all of the 1e-12
        # tolerance, and the Tuning's batch decode, with different round-off, rejected 3 of 36 step
        # candidates. Held parameters must land on the bound itself and every proposal must pass
        # the bound test with margin to spare.
        c = np.sqrt(0.5)
        rotation = np.array([[c, c], [-c, c]])
        start = np.linalg.solve(rotation, [0.6 - 1e-4, 0.3])
        space = _UnitBox(start, rotation=rotation, upper=0.6)

        def residual(u):
            p = space.decode(u[None])[0]
            return np.array([p[0] - 0.9, 2.0 * p[1]])

        rejected = []
        lm = _drive(LevenbergMarquardt(), residual, start, space=space, rounding=5e-13, log=rejected)
        self.assertEqual(rejected, [])
        self.assertTrue(lm.diagnostics()["exhausted"])
        p = space.decode(lm.x[None])[0]
        self.assertLessEqual(abs(float(p[0]) - 0.6), 1e-14)
        self.assertAlmostEqual(float(p[1]), 0.0, places=4)

    def test_failed_probe_and_asking_after_exhaustion_raise(self):
        residual = lambda u: np.array([u[0] - 0.5, u[1] - 0.5])  # noqa: E731
        with self.assertRaises(RuntimeError):
            _drive(LevenbergMarquardt(), residual, [0.2, 0.2], invalid=lambda r: abs(r[0] - 0.201) < 1e-9)
        lm = _drive(LevenbergMarquardt(), residual, [0.2, 0.2])
        self.assertTrue(lm.diagnostics()["exhausted"])
        with self.assertRaises(RuntimeError):
            lm.ask(lm.batch_size)


class ValidatorTests(unittest.TestCase):
    def test_validator_requires_positive_limits(self):
        with self.assertRaises(ValueError):
            ShapeValidator({"take_point_rms_m": 0.01})
        v = ShapeValidator({"take_point_rms_m": 0.017, "take_max_point_error_m": 0.032})
        self.assertAlmostEqual(v.max_error, 32.0)


@unittest.skipUnless(HAS_JAX, "jax not installed (examples.cable_3d needs the rod extra)")
class ArchivedResults(unittest.TestCase):
    """The bundled evidence reproduces the archived S2/S3 runs without simulation."""

    def setUp(self):
        from examples.cable_3d import verify  # noqa: PLC0415

        self.verify = verify
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        for name in ("data", "configs", "archive"):
            shutil.copytree(verify.CASE / name, self.tmp / name)

    def _verify_copy(self):
        with (
            mock.patch.object(self.verify, "DATA", self.tmp / "data"),
            mock.patch.object(self.verify, "CONFIGS", self.tmp / "configs"),
            mock.patch.object(self.verify, "ARCHIVE", self.tmp / "archive"),
        ):
            return self.verify.verify()

    def test_archive_verifies(self):
        result = self.verify.verify()
        self.assertIs(result["simulation_executed"], False)
        self.assertEqual((result["s2"]["experiments"], result["s3"]["experiments"]), (24, 19))
        self.assertEqual((result["s2"]["acceptance"], result["s3"]["acceptance"]), ("unvalidated", "unvalidated"))
        self.assertEqual(result["s2"]["validation_0_40_m"]["takes"], 12)

    def test_changed_observation_is_detected(self):
        path = self.tmp / "data" / "static_shapes.json"
        data = json.loads(path.read_text())
        record = next(r for r in data["records"] if r["split"] == "development")
        record["pre"]["shape_mm"][-1][1] += 1.0  # one band of one take, 1 mm
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(AssertionError, "differs from run"):
            self._verify_copy()

    def test_changed_prediction_is_detected(self):
        path = self.tmp / "archive" / "predictions.npz"
        with np.load(path) as saved:
            predictions = {k: saved[k].copy() for k in saved.files}
        key = next(k for k in predictions if k.startswith("s3|"))
        predictions[key][-1, -1] += 1.0e-6  # one coordinate of one sample, 1 um
        np.savez_compressed(path, **predictions)
        with self.assertRaises(AssertionError):
            self._verify_copy()


if __name__ == "__main__":
    unittest.main()
