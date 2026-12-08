# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the static 3D cable example and its gravity-free shapes."""

import copy
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HAS_NEWTON = all(importlib.util.find_spec(m) is not None for m in ("newton", "warp", "scipy"))


def _case(name):
    return importlib.import_module(f"examples.cable_3d_static.{name}")


class TestCable3DStaticRod(unittest.TestCase):
    def test_rod_matches_small_deflection_cantilever(self):
        """Match the Euler-Bernoulli tip deflection w L^4 / (8 B) of a straight cantilever."""
        rod_module = _case("rod")
        model = _case("model")
        length, count, stiffness, weight = 0.4, 80, 0.5, 0.03 * 9.81
        lengths = np.r_[0.0, np.full(count, length / count)]
        rod = rod_module.Rod(
            np.zeros(3),
            model.clamp_frame(0.0, 0.0, 0.0),
            lengths,
            np.zeros((count, 3)),
            np.array([1.0, 1.0, 1.0]) / stiffness,
            weight * -model.UP,
            0.0,
        )
        omega = rod.equilibrium(tolerance=1e-12)
        points = rod.points(omega)[0]
        expected = weight * length**4 / (8 * stiffness)
        self.assertAlmostEqual(-points[-1, 1] / expected, 1.0, delta=0.01)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points[1:], axis=0), axis=1), length / count, rtol=1e-12)

    def test_gravity_free_shape_is_the_rest_shape(self):
        """Return a straight clamp-axis line without rest curvature and a circle with constant curvature."""
        model = _case("model")
        config = _case("asset").DEFAULT_CONFIG
        k1, k2 = model.field_names(config)
        params = {**dict.fromkeys([*k1, *k2], 0.0), "tip_extension": 0.002}
        sigma, points = model.natural_shape(params, config, 0.30)
        np.testing.assert_allclose(points[:, 1:], 0.0, atol=1e-15)
        np.testing.assert_allclose(points[:, 0], -(0.298 - sigma), atol=1e-12)
        # Darboux k2 = 2 1/m turns the tangent toward d1 = +Y around a circle of radius 0.5 m
        params.update(dict.fromkeys(k2, 2.0))
        _, points = model.natural_shape(params, config, 0.30, segment=0.001)
        centre = np.array([0.0, 0.5, 0.0])
        np.testing.assert_allclose(np.linalg.norm(points - centre, axis=1), 0.5, atol=1e-6)

    def test_boundary_fit_recovers_a_synthetic_clamp(self):
        """Recover roll correction, gap and tilts from noise-free synthetic markers and bars."""
        model, evidence, run = _case("model"), _case("evidence"), _case("run")
        config = copy.deepcopy(_case("asset").DEFAULT_CONFIG)
        config["boundary_prior"] = {"roll_deg": 1e6, "gap_m": 1e6, "tilt_deg": 1e6}  # no prior pull
        baseline = json.loads((evidence.DEFAULT_DATASET.parents[1] / "configs" / "baseline.json").read_text())
        params = dict(baseline["parameters"], **run.FIXED)
        _, _, settings = evidence.experiments(evidence.load(), tip_extension=run.FIXED["tip_extension"])
        s = copy.deepcopy(settings["EXP-01/0.50m_roll90/take1"])
        take = model.Take(s, 1)
        truth = np.array([math.radians(4.0), take.gap_nominal + 0.003, math.radians(1.5), math.radians(-2.0)])
        rod = model.build_rod(take, params, config, truth)
        omega = rod.equilibrium(tolerance=1e-12)
        points, nodes = rod.points(omega)
        s["markers_m"] = points[take.marker_points].tolist()
        for bar, k in zip(s["bars"], take.bar_nodes, strict=True):
            mount = math.radians(params[model.mount_name(bar["slot"])])
            bar["direction"] = model.bar_direction(nodes[k - 1], mount).tolist()
        numeric = dict(run.NUMERIC, equilibrium_tolerance=1e-12, boundary_tolerance=1e-10)
        boundary, _, _ = model.fit_boundary(model.Take(s, 1), params, config, numeric)
        np.testing.assert_allclose(boundary, truth, atol=1e-7)


class TestCable3DStaticArchive(unittest.TestCase):
    def test_archive_verifies_on_a_subset(self):
        """Reproduce the archived identities, shapes and per-take errors for two takes per split."""
        verify = _case("verify")
        self.assertEqual(verify.check(takes=2), [])

    def test_archive_check_detects_a_changed_shape(self):
        """Report a 1 mm change of one archived gravity-free marker position."""
        verify = _case("verify")
        shapes = json.loads((verify.ARCHIVE / "gravity_free.json").read_text())
        first = next(iter(shapes["takes"]))
        shapes["takes"][first]["gravity_free_m"][-1][1] += 1e-3
        failures = verify.check(takes=1, shapes=shapes)
        self.assertTrue(any(first in f and "gravity_free_m" in f for f in failures), failures)


class TestCable3DStaticIdentity(unittest.TestCase):
    def test_identities_do_not_depend_on_the_blas_kernel(self):
        """Rebuild the template and evidence identities with OpenBLAS forced to its SSE3 kernels.

        BLAS dot products differ in the last bit between instruction sets, and the identities hash
        the evidence exactly. Where NumPy does not use OpenBLAS the variable has no effect.
        """
        code = (
            "from examples.cable_3d_static.run import build_tuning\n"
            "t = build_tuning(); t.evidence.prepare()\n"
            "print(t.template.resolve().template_id, t.evidence.evidence_id)\n"
        )
        identities = set()
        for kernel in (None, "Prescott"):
            env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"}
            if kernel:
                env["OPENBLAS_CORETYPE"] = kernel
            done = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env, cwd=ROOT
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            identities.add(done.stdout.strip())
        self.assertEqual(len(identities), 1, identities)


@unittest.skipUnless(HAS_NEWTON, "Newton not installed")
class TestCable3DStaticNewton(unittest.TestCase):
    def test_newton_rod_holds_the_reference_shapes(self):
        """Match a 0.10 m take on a Newton rod: rest shape, readback and the settled shape under gravity.

        Runs SolverVBD on the CPU with a short settling time; the archived check runs every take on CUDA.
        """
        newton_check, verify = _case("newton_check"), _case("verify")
        params, config = _case("gravity_free").load_candidate(verify.ARCHIVE / "candidate_asset.json")
        shapes = json.loads((verify.ARCHIVE / "gravity_free.json").read_text())
        take = "EXP-03B/0.10m_roll0/take1"
        shapes["takes"] = {take: shapes["takes"][take]}
        report = newton_check.check(params, config, shapes, device="cpu", settle_time=0.5, variants=("base",))
        row = report["takes"][take]
        self.assertLess(row["gravity_free_newton_vs_reference"]["max_point_error_m"], 1e-6)
        self.assertLess(row["variants"]["base"]["newton_vs_reference"]["max_point_error_m"], 1e-3)
        self.assertTrue(row["variants"]["base"]["settled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
