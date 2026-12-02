# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static cable takes on the reference rod: geometry, clamp boundary, observations and the gravity-free shape.

Material coordinate: sigma is the arc length from the marker nearest the free tip (slot 0) toward the
clamp. Markers are fixed on the cable, so sigma means the same material point in every take.

Rest Darboux vector omega0(sigma) = (k1, k2, 0): the Darboux components of the rest curvature,
piecewise linear between knots (constant beyond the end knots), and no rest twist. B is the bending
rigidity and C = twist_ratio * B the twisting rigidity.

Twist bars and rest twist. A paper bar at slot s points along cos(m_s) d1 - sin(m_s) d2 of the material
frame, with a mounting angle m_s (``bar_<s>_deg``) per bar slot. Bending is isotropic, so a rest twist
only relates the material frame to the bars: describing the rod in a material frame turned by phi(sigma)
about the tangent turns the curvature and rest-curvature components alike and shifts the twist and the
rest twist by the same phi', which leaves the energy unchanged. In these data a rest twist is therefore indistinguishable from the mounting angles and, where the
clamp holds different material points (each free length), from the roll corrections. The model sets
it to zero; the mounting angles and roll corrections carry it. The fitted twisting rigidity comes from
the twist that the load adds, which differs between rolls.

Clamp of one take, in the motion-capture frame (Y up, gravity -Y):
- clamp point (``clamp_x``, ``clamp_y``, ``clamp_z``) and axis: -X turned by ``clamp_yaw_deg`` about +Y,
  then by ``clamp_pitch_deg`` about the horizontal normal; common to all takes;
- roll: d1 at the clamp is the upward vertical projected normal to the axis, turned about the axis by
  the nominal roll plus a roll correction (positive from +Y toward +Z for the nominal axis);
- the per-take boundary b = (roll correction, gap, tilt1, tilt2): the gap is the arc from the
  effective clamp point to the first tracked marker, and the tilts turn the exit direction about d1
  and d2. The cable is re-clamped between takes, so b belongs to the take, not to the cable.

Boundary modes (``settings["boundary"]``):
- ``profile``: b minimizes the take's normalized squared residuals plus the Gaussian priors of b
  (training takes). The joint minimum over material parameters and all b is the minimum of this
  profiled objective.
- ``bars``: only the roll correction is fitted, to the twist-bar directions and its prior; the gap is
  nominal and the tilts are zero (validation takes: the marker positions are predicted).
"""

import math

import numpy as np

from .rod import EquilibriumError, Rod, rotation

UP = np.array([0.0, 1.0, 0.0])
NOMINAL_AXIS = np.array([-1.0, 0.0, 0.0])
CURVATURE_KNOTS_MM = (0, 60, 120, 180, 240, 300, 360, 420, 480)
BAR_SLOTS = (1, 4, 7, 10, 13, 16)
BOUNDARY_NAMES = ("roll_correction_deg", "gap_m", "tilt1_deg", "tilt2_deg")
BOUNDARY_BOUNDS = (
    (-math.pi / 2, math.pi / 2),
    (0.0002, 0.060),
    (-0.3, 0.3),
    (-0.3, 0.3),
)
# numerical scales of the boundary values: finite-difference steps are 1e-5 of them, and the boundary
# fit converges when no value moves by more than ``boundary_tolerance`` of its scale
BOUNDARY_STEP_SCALES = (math.radians(20.0), 0.005, math.radians(3.0), math.radians(3.0))


class BoundaryError(RuntimeError):
    """The per-take boundary fit did not converge, or an equilibrium was not found."""


def knot_names(prefix, knots_mm):
    """Parameter names of a field at its knots, by arc length from the tip in mm (``k1_060``)."""
    return [f"{prefix}_{int(k):03d}" for k in knots_mm]


def field_names(config):
    """Names of the rest-curvature components at the knots: (k1 names, k2 names)."""
    return knot_names("k1", config["curvature_knots_mm"]), knot_names("k2", config["curvature_knots_mm"])


def mount_name(slot):
    """Parameter name of the mounting angle of the bar at a slot (``bar_07_deg``)."""
    return f"bar_{int(slot):02d}_deg"


def rest_darboux(params, config, sigma):
    """Rest Darboux vectors [len(sigma), 3] at arc lengths sigma [m] from the tip marker."""
    k1, k2 = field_names(config)
    knots = np.asarray(config["curvature_knots_mm"], dtype=np.float64) / 1000.0
    return np.column_stack(
        [
            np.interp(sigma, knots, [params[k] for k in k1]),
            np.interp(sigma, knots, [params[k] for k in k2]),
            np.zeros(len(sigma)),
        ]
    )


def clamp_axis(yaw_deg, pitch_deg):
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    a = rotation(UP * yaw) @ NOMINAL_AXIS
    normal = np.cross(a, UP)
    a = rotation(normal / np.linalg.norm(normal) * pitch) @ a
    return a / np.linalg.norm(a)


def clamp_frame(yaw_deg, pitch_deg, roll, tilt1=0.0, tilt2=0.0):
    """Clamp frame (columns d1, d2, d3) for a roll [rad] and exit tilts [rad] about d1 and d2."""
    a = clamp_axis(yaw_deg, pitch_deg)
    q = UP - (UP @ a) * a
    q /= np.linalg.norm(q)
    w = np.cross(-a, q)
    d1 = math.cos(roll) * q + math.sin(roll) * w
    frame = np.column_stack([d1, np.cross(a, d1), a])
    if tilt1 or tilt2:
        frame = frame @ rotation(np.array([tilt1, tilt2, 0.0]))
    return frame


def bar_direction(node_frame, mount):
    """Bar direction cos(mount) d1 - sin(mount) d2 of a node frame; ``mount`` is in radians."""
    return math.cos(mount) * node_frame[:, 0] - math.sin(mount) * node_frame[:, 1]


class Take:
    """Fixed geometry of one take: the chain of segments from the clamp to the tip marker.

    The first segment spans the gap from the clamp to the first tracked marker. Between neighbouring
    tracked markers the segment length is the measured chord; across one missing marker the chord is
    split in the ratio of the reference spacing. Missing markers beyond the last tracked one, toward the
    tip, are added with the reference spacing. Each segment is divided into ``subdivisions`` equal
    parts; nodes take sigma linearly along their segment.
    """

    def __init__(self, settings, subdivisions):
        self.settings = settings
        self.subdivisions = int(subdivisions)
        if self.subdivisions < 1:
            raise ValueError("subdivisions must be positive")
        markers = np.asarray(settings["markers_m"], dtype=np.float64)
        slots = [int(s) for s in settings["marker_slots"]]
        spacing = np.asarray(settings["reference_spacing_m"], dtype=np.float64)
        sigma = np.r_[0.0, np.cumsum(spacing)]
        self.markers, self.slots, self.sigma_root = markers, slots, float(sigma[slots[0]])
        segments, marker_segment = [], [0]
        for i in range(1, len(slots)):
            gap, chord = slots[i - 1] - slots[i], float(np.linalg.norm(markers[i] - markers[i - 1]))
            s = slots[i - 1]
            if gap == 1:
                segments.append((chord, sigma[s], sigma[s - 1]))
            elif gap == 2:
                a, b = spacing[s - 1], spacing[s - 2]
                segments.append((chord * a / (a + b), sigma[s], sigma[s - 1]))
                segments.append((chord * b / (a + b), sigma[s - 1], sigma[s - 2]))
            else:
                raise ValueError(f"{settings['take']}: more than one missing marker between slots {s} and {slots[i]}")
            marker_segment.append(len(segments))
        for s in range(slots[-1] - 1, -1, -1):
            segments.append((spacing[s], sigma[s + 1], sigma[s]))
        self.segments = segments
        n = self.subdivisions
        # real segment j (the gap is 0, then self.segments) ends at slot slots[0] - j, at point 1 + n (j + 1)
        if len(segments) != slots[0]:
            raise ValueError(f"{settings['take']}: segment chain does not reach slot 0")
        self.all_slots = np.arange(slots[0], -1, -1)
        self.slot_points = 1 + n * (np.arange(slots[0] + 1) + 1)
        self.marker_points = np.array([1 + n * (j + 1) for j in marker_segment])
        self.bar_nodes = np.array([int(self.marker_points[b["marker"]]) for b in settings["bars"]], dtype=int)
        self.bar_slots = [int(b["slot"]) for b in settings["bars"]]
        self.bar_measured = np.asarray([b["direction"] for b in settings["bars"]], dtype=np.float64).reshape(-1, 3)
        self.position_scale = float(settings["position_scale_m"])
        self.bar_scale = float(settings["bar_scale_rad"])
        self.gap_nominal = float(settings["gap_nominal_m"])
        self.roll_start = math.radians(float(settings["roll_correction_start_deg"]))

    def layout(self, gap):
        """Segment lengths [n + 1] (first 0) and node arc lengths sigma [n] for a gap [m]."""
        n = self.subdivisions
        lengths, nodes = [0.0], []
        for length, s0, s1 in [(gap, self.sigma_root + gap, self.sigma_root), *self.segments]:
            for j in range(n):
                lengths.append(length / n)
                nodes.append(s0 + (s1 - s0) * j / n)
        return np.asarray(lengths), np.asarray(nodes)


def build_rod(take, params, config, boundary, *, gravity=True):
    roll = math.radians(float(take.settings["roll_deg"])) + boundary[0]
    frame = clamp_frame(params["clamp_yaw_deg"], params["clamp_pitch_deg"], roll, boundary[2], boundary[3])
    lengths, sigma = take.layout(boundary[1])
    stiffness = float(params["bending_rigidity"])
    compliance = np.array([1.0 / stiffness, 1.0 / stiffness, 1.0 / (stiffness * float(params["twist_ratio"]))])
    weight = (float(params["linear_density"]) * float(params["gravity"]) if gravity else 0.0) * -UP
    origin = np.array([params["clamp_x"], params["clamp_y"], params["clamp_z"]], dtype=np.float64)
    return Rod(
        origin,
        frame,
        lengths,
        rest_darboux(params, config, sigma),
        compliance,
        weight,
        float(params["tip_extension"]),
    )


def prior_scales(config):
    p = config["boundary_prior"]
    return np.array([math.radians(p["roll_deg"]), p["gap_m"], math.radians(p["tilt_deg"]), math.radians(p["tilt_deg"])])


def prior_mean(take):
    return np.array([0.0, take.gap_nominal, 0.0, 0.0])


def observation(take, rod, omega, boundary, config, params):
    """Observation channels: tracked marker positions [m], bar directions, normalized boundary priors.

    Returns:
        The values in the channel order of the take's experiment and all rod points [n + 2, 3].
    """
    points, nodes = rod.points(omega)
    mounts = [math.radians(float(params[mount_name(s)])) for s in take.bar_slots]
    bars = [bar_direction(nodes[k - 1], m) for k, m in zip(take.bar_nodes, mounts, strict=True)]
    prior = (np.asarray(boundary) - prior_mean(take)) / prior_scales(config)
    values = np.concatenate([points[take.marker_points].ravel(), np.ravel(bars), prior])
    return values, points


def _normalized_residual(take, values, mode):
    """Residuals of the channels that the boundary fit of ``mode`` uses, in units of their scales."""
    n_pos, n_bar = 3 * len(take.markers), 3 * len(take.bar_measured)
    position = (values[:n_pos] - take.markers.ravel()) / take.position_scale
    bars = (values[n_pos : n_pos + n_bar] - take.bar_measured.ravel()) / take.bar_scale
    prior = values[n_pos + n_bar :]
    if mode == "profile":
        return np.concatenate([position, bars, prior])
    if mode == "bars":
        return np.concatenate([bars, prior[:1]])
    raise ValueError(f"unknown boundary mode {mode!r}")


def _bounded_step(hessian, gradient, damping, x, lower, upper):
    """Damped Gauss-Newton step that holds a coordinate on its bound when the step pushes it outward."""
    held = np.zeros(len(x), dtype=bool)
    matrix = hessian + damping * np.diag(np.diag(hessian)) + 1e-14 * np.eye(len(x))
    while True:
        step = np.zeros(len(x))
        free = ~held
        if free.any():
            step[free] = np.linalg.solve(matrix[np.ix_(free, free)], -gradient[free])
        outward = free & (((x <= lower) & (step < 0)) | ((x >= upper) & (step > 0)))
        if not outward.any():
            return step
        held |= outward


def fit_boundary(take, params, config, numeric):
    """Boundary of one take and its equilibrium; see the module docstring for the modes.

    Levenberg-Marquardt on finite differences, holding a boundary value on its bound when the step
    pushes it outward. The first equilibrium, at the starting boundary (bar roll, nominal gap, no
    tilt), is solved by ramping gravity from the rest shape, the loading path of the experiment. Every
    later solve starts from the current equilibrium, so the fit follows one equilibrium branch: for
    some rest shapes the 0.50 m cable has several, and solving each trial from the rest shape would
    let the objective jump between them. ``simulate(..., check_branch=True)`` reports whether the
    final equilibrium is the one reached from the rest shape.

    Returns:
        boundary [4] (roll correction and tilts in rad, gap in m), rod and Darboux vectors.
    """
    mode = take.settings["boundary"]
    free = [0, 1, 2, 3] if mode == "profile" else [0]
    tolerance = float(numeric["equilibrium_tolerance"])
    scales = np.asarray(BOUNDARY_STEP_SCALES)
    lower = np.array([b[0] for b in BOUNDARY_BOUNDS])
    upper = np.array([b[1] for b in BOUNDARY_BOUNDS])
    boundary = np.array([take.roll_start, take.gap_nominal, 0.0, 0.0])

    def solve(b, start=None, jacobian=None):
        rod = build_rod(take, params, config, b)
        omega = rod.equilibrium(tolerance=tolerance, start=start, jacobian=jacobian)
        return rod, omega, _normalized_residual(take, observation(take, rod, omega, b, config, params)[0], mode)

    rod, omega, r = solve(boundary)
    matrix = rod.jacobian(omega)
    damping = 1e-3
    for _ in range(int(numeric["boundary_max_iterations"])):
        columns = []
        for i in free:
            h = 1e-5 * scales[i]
            probe = boundary.copy()
            probe[i] += h
            columns.append((solve(probe, omega, matrix)[2] - r) / h)
        a = np.column_stack(columns)
        hessian, gradient = a.T @ a, a.T @ r
        accepted = None
        while damping < 1e8:
            step = _bounded_step(hessian, gradient, damping, boundary[free], lower[free], upper[free])
            trial = boundary.copy()
            trial[free] = np.clip(trial[free] + step, lower[free], upper[free])
            try:
                result = solve(trial, omega, matrix)
            except EquilibriumError:
                damping *= 10.0
                continue
            if result[2] @ result[2] < r @ r:
                accepted = trial, result
                damping = max(damping / 10.0, 1e-9)
                break
            damping *= 10.0
        if accepted is None:
            break  # no step lowers the objective: a minimum to numerical precision
        moved = np.abs(accepted[0] - boundary)[free] / scales[free]
        boundary, (rod, omega, r) = accepted
        matrix = rod.jacobian(omega)
        if moved.max() < float(numeric["boundary_tolerance"]):
            break
    else:
        raise BoundaryError(f"{take.settings['take']}: boundary fit did not converge")
    return boundary, rod, omega


def simulate(settings, params, config, numeric, discretization, *, check_branch=False):
    """Fit the boundary of one take and return its observation, rod points and gravity-free points.

    Returns:
        A dict with ``values`` (observation channels), ``points`` and ``gravity_free_points`` (all
        rod points [m], clamp first), ``slots`` (every marker slot from the first tracked one to the
        tip, tracked or not), ``slot_points`` (their indices in the points) and ``boundary`` (named
        values in degrees and metres). With ``check_branch`` also ``rest_branch_deviation_m``: the
        largest point distance between the fitted equilibrium and the one reached by ramping gravity
        from the rest shape at the fitted boundary (0 when they are the same branch).
    """
    take = Take(settings, discretization["subdivisions"])
    try:
        boundary, rod, omega = fit_boundary(take, params, config, numeric)
        values, points = observation(take, rod, omega, boundary, config, params)
        out = {}
        if check_branch:
            ramped = rod.equilibrium(tolerance=float(numeric["equilibrium_tolerance"]))
            out["rest_branch_deviation_m"] = float(np.abs(rod.points(ramped)[0] - points).max())
    except EquilibriumError as error:
        raise BoundaryError(f"{settings['take']}: {error}") from error
    named = dict(zip(BOUNDARY_NAMES, [math.degrees(boundary[0]), boundary[1], *np.degrees(boundary[2:])], strict=True))
    return {
        "values": values,
        "points": points,
        "gravity_free_points": rod.points(rod.rest)[0],
        "slots": take.all_slots,
        "slot_points": take.slot_points,
        "boundary": {k: float(v) for k, v in named.items()},
        **out,
    }


def natural_shape(params, config, free_length, *, segment=0.005):
    """Gravity-free shape in the clamp frame: clamp at the origin, axis -X, d1 = +Y (roll 0, no tilt).

    The rod spans sigma from ``free_length - tip_extension`` at the clamp to 0 at the tip marker.

    Returns:
        Arc lengths sigma [m] and points [m] from the clamp to the tip marker.
    """
    clamp_sigma = float(free_length) - float(params["tip_extension"])
    count = max(2, round(clamp_sigma / segment))
    lengths = np.r_[0.0, np.full(count, clamp_sigma / count)]
    sigma = clamp_sigma - np.arange(count) * clamp_sigma / count
    rod = Rod(
        np.zeros(3),
        clamp_frame(0.0, 0.0, 0.0),
        lengths,
        rest_darboux(params, config, sigma),
        np.ones(3),
        np.zeros(3),
        0.0,
    )
    points = rod.points(rod.rest)[0][1:]
    return np.r_[sigma, 0.0], points
