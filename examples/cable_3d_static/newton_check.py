# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deployment check: Newton SolverVBD against the reference rod at the archived candidate (CLI).

    python -m examples.cable_3d_static.newton_check [--candidate CANDIDATE.json] [--shapes SHAPES.json] \
        [--device cuda:0] [--settle-time S] [--variants base dt/2] [--output CHECK.json]

Every take is built twice at the candidate and at the clamp boundary fitted to it (from the
gravity-free shapes file, ``archive/gravity_free.json`` by default): as the reference rod of this
case, solved by Newton's method, and as a Newton rod (``ModelBuilder.add_rod``, SolverVBD, float32)
with the same segments, rest shape, stiffness and weight. Both use 3 segments per marker interval
(about 10 mm; the calibration uses 2). All takes share one
Newton model; the cables do not interact, and each is built with its clamp point at the world origin
and moved back for the comparison. Built at their motion-capture positions (clamp about 0.54 m from
the origin), the float32 rods settled up to 70 mm away from the reference at 0.30 m.

The Newton rod is built in the gravity-free shape, which SolverVBD caches as its rest shape; the
readback requires that cache, the joint stiffnesses, masses and the clamp frames to match what was
requested. Without gravity this construction pose is the Newton equilibrium, so the gravity-free
shapes of the two rods agree by construction. The free segments are then moved to the reference
equilibrium under gravity and relax with the numerics in ``BASE_NUMERIC``; starting there selects the
reference branch, and the drift
over the last block shows whether Newton holds an equilibrium nearby. The ``dt/2`` variant repeats the
relaxation with half the time step (same block duration): a Newton - reference gap that shrinks with
the step is unconverged Newton statics, not a difference between the rod models.

Reported per take, over every marker slot from the first tracked marker to the tip: Newton -
reference (point RMS and maximum), and over the tracked markers Newton - measurement and reference -
measurement. A recorded diagnostic, not a gate: it never changes the calibration result.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from pathlib import Path

import numpy as np

from .evidence import DEFAULT_DATASET, experiments, load
from .gravity_free import load_candidate
from .model import Take, build_rod
from .run import DISCRETIZATION, FIXED, NUMERIC

CASE = Path(__file__).resolve().parent
INERTIA_RADIUS_M = 0.0027  # cable radius (diameter 5.4 mm) for the segment inertia; statics do not depend on it
STRETCH_STIFFNESS = 1.0e5  # N/m per joint; axial strain under self-weight ~1e-6
VARIANTS = ("base", "dt/2")  # BASE_NUMERIC, and the same with half the time step
SUBDIVISIONS = 3  # segments per marker interval, about 10 mm
# SolverVBD statics: relax to rest in blocks, zeroing the velocities after each block.
BASE_NUMERIC = {
    "device": "cuda:0",
    "dtype": "float32",
    "dt": 0.00025,
    "iterations": 80,
    "block_steps": 1000,  # 250 ms; kinetic-damping interval and drift window
    "graph_steps": 50,  # steps per captured CUDA graph
    "settle_time_s": 9.0,
    "drift_tolerance_m": 5.0e-4,  # per block
    "velocity_reset": True,
    "relaxation_damping": 2.0e-4,  # N m^2 s/rad (per joint: / h); numerical, statics only
    "avbd_gamma": 0.999,
    "attachment_linear_ke": 1.0e7,
    "attachment_angular_ke": 1.0e5,
}


def _summary(d):
    dist = np.linalg.norm(np.asarray(d), axis=1)
    return {"point_rms_m": float(np.sqrt(np.mean(dist**2))), "max_point_error_m": float(dist.max())}


def reference_takes(params, config, shapes, settings, subdivisions):
    """Reference rod, its gravity-free and loaded Darboux vectors, for each take of ``shapes``."""
    out = {}
    for eid, record in shapes["takes"].items():
        s = settings[eid]
        b = record["boundary"]
        boundary = np.array(
            [
                math.radians(b["roll_correction_deg"]),
                b["gap_m"],
                math.radians(b["tilt1_deg"]),
                math.radians(b["tilt2_deg"]),
            ]
        )
        take = Take(s, subdivisions)
        rod = build_rod(take, params, config, boundary)
        omega = rod.equilibrium(tolerance=NUMERIC["equilibrium_tolerance"])
        out[eid] = {"take": take, "rod": rod, "omega": omega}
    return out


def _kb_local(parent, child):
    """DER curvature binormal 2 t0 x t1 / (1 + t0 . t1) in the parent frame (SolverVBD's rest cache)."""
    t0, t1 = parent[:, 2], child[:, 2]
    return parent.T @ (2.0 * np.cross(t0, t1) / (1.0 + t0 @ t1))


class NewtonCables:
    """One Newton model with one cable per take; see the module docstring."""

    def __init__(self, references, params, numeric):
        import newton  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415
        from scipy.spatial.transform import Rotation  # noqa: PLC0415

        self.wp, self.Rotation = wp, Rotation
        if numeric["dtype"] != "float32":
            raise ValueError("the SolverVBD path runs in float32")
        self.numeric = dict(numeric)
        self.device = wp.get_device(numeric["device"])
        self.dt, self.block = float(numeric["dt"]), int(numeric["block_steps"])
        self.graph_steps = int(numeric["graph_steps"])
        relax = float(numeric["relaxation_damping"])
        self.extension = float(params["tip_extension"])
        stiffness = float(params["bending_rigidity"])
        twisting = stiffness * float(params["twist_ratio"])
        density, extension = float(params["linear_density"]), float(params["tip_extension"])
        self.cables = []
        with wp.ScopedDevice(self.device):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -float(params["gravity"]), 0.0))
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
            for eid, ref in references.items():
                rod = ref["rod"]
                frames, points, _ = rod.shape(rod.rest[None])
                frames, points = frames[0], points[0]
                lengths = rod.lengths.copy()  # [0, l1, ..., ln]; segment 0 is the clamp frame
                lengths[-1] += extension  # the unobserved tip length continues the last segment
                tip = points[-1] + extension * frames[-1][:, 2]
                # each cable is built with its clamp point at the world origin: float32 positions of
                # the order of the 0.5 m clamp height bias the static equilibrium (see the README)
                origin = points[1].copy()
                nodes = np.vstack([-lengths[1] * frames[0][:, 2], np.zeros(3), points[2:-1] - origin, tip - origin])
                bodies, joints = builder.add_rod(
                    positions=[wp.vec3(*x) for x in nodes],
                    quaternions=[wp.quat(*Rotation.from_matrix(f).as_quat()) for f in frames],
                    radius=INERTIA_RADIUS_M,
                    cfg=cfg,
                    body_frame_origin="com",
                    stretch_stiffness=STRETCH_STIFFNESS,
                    shear_stiffness=STRETCH_STIFFNESS,
                    stretch_damping=0.0,
                    shear_damping=0.0,
                    bend_stiffness=1.0,
                    bend_damping=0.0,
                    twist_stiffness=1.0,
                    twist_damping=0.0,
                    wrap_in_articulation=False,
                    label="cable",
                )
                # joint j (bodies j, j + 1) is node j + 1 of the reference rod, over its Voronoi length
                for joint, ell in zip(joints, rod.ell, strict=True):
                    first = builder.joint_qd_start[joint]
                    builder.joint_target_ke[first + 2] = stiffness / ell
                    builder.joint_target_ke[first + 3] = twisting / ell
                    builder.joint_target_kd[first + 2] = relax / ell
                    builder.joint_target_kd[first + 3] = relax / ell
                for k, body in enumerate(bodies):
                    if k == 0:
                        builder.body_flags[body] = int(newton.BodyFlags.KINEMATIC)
                        mass, inertia = 0.0, np.zeros(3)
                    else:
                        mass = density * lengths[k]
                        it = mass * (3 * INERTIA_RADIUS_M**2 + lengths[k] ** 2) / 12
                        inertia = np.array([it, it, mass * INERTIA_RADIUS_M**2 / 2])
                    builder.body_mass[body] = mass
                    builder.body_inv_mass[body] = 1.0 / mass if mass else 0.0
                    builder.body_inertia[body] = wp.mat33(np.diag(inertia))
                    builder.body_inv_inertia[body] = wp.mat33(np.diag(1.0 / inertia) if mass else np.zeros((3, 3)))
                builder.add_articulation(joints)
                self.cables.append(
                    {
                        "id": eid,
                        "bodies": np.asarray(bodies),
                        "joints": np.asarray(joints),
                        "frames": frames,
                        "lengths": lengths,
                        "origin": origin,
                    }
                )
            builder.color()
            self.model = builder.finalize(device=self.device)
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
            self.readback = self._readback(references, stiffness, twisting, density)
            self.state_0, self.state_1, self.control = self.model.state(), self.model.state(), self.model.control()
            self.construction = self.points()  # the Newton rest shape: its equilibrium without gravity
            self._start_at(references)

    def _readback(self, references, stiffness, twisting, density):
        """Largest relative deviations of the finalized model from the requested rod (raises beyond 1e-5)."""
        start = self.model.joint_qd_start.numpy()
        ke = self.model.joint_target_ke.numpy()
        q = self.model.body_q.numpy()
        mass = self.model.body_mass.numpy()
        cache = self.solver.joint_rod_rest_kb_local.numpy()
        worst = dict.fromkeys(("bending_rigidity", "twisting_rigidity", "line_density", "rest_kb", "clamp_frame"), 0.0)
        for cable in self.cables:
            ell = references[cable["id"]]["rod"].ell
            j, frames = cable["joints"], cable["frames"]
            worst["bending_rigidity"] = max(
                worst["bending_rigidity"], float(np.abs(ke[start[j] + 2] * ell / stiffness - 1).max())
            )
            worst["twisting_rigidity"] = max(
                worst["twisting_rigidity"], float(np.abs(ke[start[j] + 3] * ell / twisting - 1).max())
            )
            per_length = mass[cable["bodies"][1:]] / cable["lengths"][1:]
            worst["line_density"] = max(worst["line_density"], float(np.abs(per_length / density - 1).max()))
            kb = np.array([_kb_local(frames[i], frames[i + 1]) for i in range(len(j))])
            worst["rest_kb"] = max(worst["rest_kb"], float(np.abs(cache[j] - kb).max()))
            clamp = self.Rotation.from_quat(q[cable["bodies"][0], 3:7]).as_matrix()
            worst["clamp_frame"] = max(worst["clamp_frame"], float(np.abs(clamp - frames[0]).max()))
        # relative stiffness and density; rest curvature binormal and clamp rotation entries absolute
        limits = {
            "bending_rigidity": 1e-5,
            "twisting_rigidity": 1e-5,
            "line_density": 1e-5,
            "rest_kb": 2e-5,
            "clamp_frame": 1e-5,
        }
        bad = {k: v for k, v in worst.items() if v > limits[k]}
        if bad:
            raise RuntimeError(f"Newton model differs from the requested rods: {bad}")
        return {"worst": worst, "limits": limits}

    def _start_at(self, references):
        q = self.state_0.body_q.numpy()
        for cable in self.cables:
            ref = references[cable["id"]]
            frames, points, _ = ref["rod"].shape(ref["omega"][None])
            frames, points = frames[0], points[0]
            free = cable["bodies"][1:]
            q[free, :3] = points[1:-1] - cable["origin"] + 0.5 * cable["lengths"][1:, None] * frames[1:, :, 2]
            q[free, 3:7] = self.Rotation.from_matrix(frames[1:]).as_quat()
        for s in (self.state_0, self.state_1):
            s.body_q.assign(q)
            s.body_qd.zero_()

    def _steps(self, count):
        for _ in range(count):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, self.dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _advance(self, duration, graph):
        wp = self.wp
        for _ in range(round(duration / (self.dt * self.block))):
            if graph is not None:
                for _ in range(self.block // self.graph_steps):
                    wp.capture_launch(graph)
            else:
                self._steps(self.block)
            if self.numeric["velocity_reset"]:
                self.state_0.body_qd.zero_()
                self.state_1.body_qd.zero_()

    def points(self):
        """Per cable: points [n + 2, 3] in the layout of the reference rod (clamp point twice, tip marker last)."""
        q = self.state_0.body_q.numpy()
        out = {}
        for cable in self.cables:
            body = q[cable["bodies"][1:]]
            t = self.Rotation.from_quat(body[:, 3:7]).apply([0.0, 0.0, 1.0])
            half = 0.5 * cable["lengths"][1:, None]
            left, right = body[:, :3] - t * half, body[:, :3] + t * half
            tip = left[-1] + t[-1] * (cable["lengths"][-1] - self.extension)
            out[cable["id"]] = cable["origin"] + np.vstack([left[0], left[0], 0.5 * (right[:-1] + left[1:]), tip])
        return out

    def settle(self, settle_time):
        """Relax under gravity; returns the points before and after the last block."""
        wp = self.wp
        with wp.ScopedDevice(self.device):
            graph = None
            if self.device.is_cuda:
                start = self.state_0.body_q.numpy().copy()
                with wp.ScopedCapture(device=self.device) as capture:
                    self._steps(self.graph_steps)
                graph = capture.graph
                for s in (self.state_0, self.state_1):
                    s.body_q.assign(start)
                    s.body_qd.zero_()
            block_time = self.dt * self.block
            self._advance(settle_time - block_time, graph)
            before = self.points()
            self._advance(block_time, graph)
            return before, self.points()


def _numeric(base, variant):
    """Newton numerics of a variant: ``base``, or ``dt/2`` (half the step, the same block duration)."""
    if variant == "base":
        return dict(base)
    if variant == "dt/2":
        return dict(base, dt=base["dt"] / 2, block_steps=2 * base["block_steps"])
    raise ValueError(f"unknown variant {variant!r}")


def check(
    params,
    config,
    shapes,
    *,
    device="cuda:0",
    settle_time=None,
    variants=VARIANTS,
    subdivisions=SUBDIVISIONS,
    dataset=DEFAULT_DATASET,
):
    """Run the check; returns the report (see the module docstring)."""
    base = dict(BASE_NUMERIC, device=device)
    if settle_time is not None:
        base["settle_time_s"] = float(settle_time)
    full = dict(params, **FIXED)
    _, _, settings = experiments(load(dataset), tip_extension=FIXED["tip_extension"])
    references = reference_takes(full, config, shapes, settings, subdivisions)
    takes = {}
    for eid, ref in references.items():
        take, rod = ref["take"], ref["rod"]
        takes[eid] = {
            "split": settings[eid]["split"],
            "free_length_m": settings[eid]["free_length_m"],
            "reference_vs_measurement": _summary(rod.points(ref["omega"])[0][take.marker_points] - take.markers),
            "variants": {},
        }
    report = {
        "candidate_sha256": hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest(),
        "versions": {k: importlib.metadata.version(n) for k, n in (("newton", "newton"), ("warp", "warp-lang"))},
        "discretization": {"subdivisions": subdivisions, "calibration_subdivisions": DISCRETIZATION["subdivisions"]},
        "reference": {"equilibrium_tolerance": NUMERIC["equilibrium_tolerance"]},
        "newton_settings": {"stretch_stiffness": STRETCH_STIFFNESS, "inertia_radius_m": INERTIA_RADIUS_M},
        "variants": {},
        "takes": takes,
    }
    for variant in variants:
        numeric = _numeric(base, variant)
        began = time.monotonic()
        cables = NewtonCables(references, full, numeric)
        before, after = cables.settle(numeric["settle_time_s"])
        wall = time.monotonic() - began
        if "readback" not in report:
            report["device"] = cables.wp.get_device(device).name
            report["readback"] = cables.readback
            for eid, ref in references.items():
                slots = ref["take"].slot_points
                gap = cables.construction[eid][slots] - ref["rod"].points(ref["rod"].rest)[0][slots]
                takes[eid]["gravity_free_newton_vs_reference"] = _summary(gap)
        groups = {}
        for eid, ref in references.items():
            take, rod = ref["take"], ref["rod"]
            reference, newton_points = rod.points(ref["omega"])[0], after[eid]
            drift = float(np.abs(after[eid] - before[eid]).max())
            row = {
                "drift_m": drift,
                "settled": bool(np.isfinite(newton_points).all() and drift <= numeric["drift_tolerance_m"]),
                "newton_vs_reference": _summary(newton_points[take.slot_points] - reference[take.slot_points]),
                "newton_vs_measurement": _summary(newton_points[take.marker_points] - take.markers),
            }
            takes[eid]["variants"][variant] = row
            groups.setdefault(f"{takes[eid]['split']} {takes[eid]['free_length_m']:.2f} m", []).append(row)
        summary = {}
        for group, rows in sorted(groups.items()):
            entry = {"takes": len(rows), "settled": sum(r["settled"] for r in rows)}
            for key in ("newton_vs_reference", "newton_vs_measurement"):
                rms = [r[key]["point_rms_m"] for r in rows]
                entry[key] = {
                    "point_rms_m": [min(rms), max(rms)],
                    "worst_max_point_error_m": max(r[key]["max_point_error_m"] for r in rows),
                }
            summary[group] = entry
        report["variants"][variant] = {"numerics": numeric, "wall_s": wall, "summary": summary}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", default=str(CASE / "archive" / "candidate_asset.json"))
    ap.add_argument("--shapes", default=str(CASE / "archive" / "gravity_free.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--settle-time", type=float, default=None, help="seconds; default from BASE_NUMERIC")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--subdivisions", type=int, default=SUBDIVISIONS, help="segments per marker interval")
    ap.add_argument("--output", help="report JSON; an existing file is not overwritten")
    args = ap.parse_args()
    if args.output and Path(args.output).exists():
        raise SystemExit(f"{args.output} exists; check reports are never overwritten")
    params, config = load_candidate(args.candidate)
    shapes = json.loads(Path(args.shapes).read_text())
    if shapes["parameters"] != params:
        raise SystemExit("the shapes file belongs to another candidate")
    report = check(
        params,
        config,
        shapes,
        device=args.device,
        settle_time=args.settle_time,
        variants=args.variants,
        subdivisions=args.subdivisions,
    )
    for eid, take in report["takes"].items():
        cells = "  ".join(
            f"{v}: N-R {1000 * r['newton_vs_reference']['point_rms_m']:5.2f}/{1000 * r['newton_vs_reference']['max_point_error_m']:5.2f}"
            f" drift {1000 * r['drift_m']:.3f}"
            for v, r in take["variants"].items()
        )
        print(f"{eid:<28} R-M {1000 * take['reference_vs_measurement']['point_rms_m']:5.2f}  {cells}  (mm)")
    for variant, entry in report["variants"].items():
        print(variant, f"{entry['wall_s']:.0f} s", json.dumps(entry["summary"], indent=1))
    print(f"Newton {report['versions']['newton']}, Warp {report['versions']['warp']}, {report['device']}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
