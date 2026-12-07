# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Portions derived from SuperMimic (MIT), Copyright (c) 2026 ETH Zurich, Chong Zhang.
# See docs/licenses/dependencies/supermimic-license.txt.

"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from isaaclab_tasks.contrib.g1_tracking.kinematics import mat_to_6d, so3_exp, so3_log, yaw_mat
from isaaclab_tasks.contrib.g1_tracking.tracking import NUM_J, OBJECT_OBS_DIM, XI_DIM, object_features

INV_DIM = 1 + 6 + 3 + 3 + 29 + 29
CRITIC_EXTRA = 29 + 14 * 3 + 3 + 6 + XI_DIM
OBJECT_INC = 3 + 3 + 3 + 3
"""Frame-local increment channels of the object: position, rotation vector, linear and angular velocity."""
OBJECT_CRITIC_EXTRA = 3 + 6
"""Critic channels for the object: position error and relative rotation against the anchored reference."""


def inv_dim(with_object: bool) -> int:
    return INV_DIM + OBJECT_OBS_DIM * bool(with_object)


def critic_extra(with_object: bool, height_map: int = 0) -> int:
    """``height_map``: samples of the terrain's height map, zero on flat ground."""
    return CRITIC_EXTRA + OBJECT_CRITIC_EXTRA * bool(with_object) + height_map


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints, object."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    features = torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )
    return torch.cat((features, object_features(S)), -1) if len(S) > 6 else features


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05, (xi[..., 33:36] - 0.3) / 0.1), -1
    )


SCAN_SCALE = 0.02
"""Height [m] of one unit of the physical model's predicted height-map increment, and of its error."""


def context_clip(xi_n: torch.Tensor):
    """On terrain the context's channel 33 carries the clip (see ``MotionCommand``): the clip index and the
    normalized context with that channel and its neighbours blanked, which is what a network may read."""
    clip = (xi_n[..., 33] * 0.1 + 0.3).round().long()
    return clip, torch.cat((xi_n[..., :33], torch.zeros_like(xi_n[..., 33:])), -1)


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


WM_IN = INV_DIM + NUM_J + XI_DIM
WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J


def wm_in(with_object: bool) -> int:
    return inv_dim(with_object) + NUM_J + XI_DIM


def wm_out(with_object: bool) -> int:
    return WM_OUT + OBJECT_INC * bool(with_object)


def run_network(net: nn.Module, x: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    if dtype is None:
        return net(x)
    with torch.autocast("cuda", dtype=dtype):
        return net(x).float()


def state_difference(S, S1):
    """Frame-local increments from S to S1 (the regression targets)."""
    p, R, v, w, q, qd = S[:6]
    p1, R1, v1, w1, q1, qd1 = S1[:6]
    H = yaw_mat(R)
    Ht = H.transpose(-1, -2)
    Rt = R.transpose(-1, -2)
    parts = [
        (Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1),
        so3_log(Rt @ R1),
        (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
        (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
        q1 - q,
        qd1 - qd,
    ]
    if len(S) > 6:
        parts.append(object_difference(R, S[6:10], S1[6:10]))
    return torch.cat(parts, -1)


def object_difference(R, O, O1):
    """Increments of the object ``(op, oR, ov, ow)`` from ``O`` to ``O1``: position and velocities in the heading
    frame of the robot rotation ``R``, the rotation increment in the object's own frame."""
    Ht = yaw_mat(R).transpose(-1, -2)
    op, oR, ov, ow = O
    op1, oR1, ov1, ow1 = O1
    return torch.cat(
        (
            (Ht @ (op1 - op).unsqueeze(-1)).squeeze(-1),
            so3_log(oR.transpose(-1, -2) @ oR1),
            (Ht @ (ov1 - ov).unsqueeze(-1)).squeeze(-1),
            (Ht @ (ow1 - ow).unsqueeze(-1)).squeeze(-1),
        ),
        -1,
    )


def apply_object_difference(R, O, d):
    """Inverse of :func:`object_difference`: integrate the increments ``d`` onto the object ``O``."""
    H = yaw_mat(R)
    op, oR, ov, ow = O
    dop, doth, dov, dow = d.split(3, -1)
    return (
        op + (H @ dop.unsqueeze(-1)).squeeze(-1),
        oR @ so3_exp(doth),
        ov + (H @ dov.unsqueeze(-1)).squeeze(-1),
        ow + (H @ dow.unsqueeze(-1)).squeeze(-1),
    )


def apply_difference(S, d):
    """Inverse of :func:`state_difference`: integrate frame-local increments ``d`` onto ``S``."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    sizes = (3, 3, 3, 3, NUM_J, NUM_J) + ((3, 3, 3, 3) if len(S) > 6 else ())
    dp, dth, dv, dw, dq, dqd, *dobj = d.split(sizes, -1)
    p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
    R1 = R @ so3_exp(dth)
    v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
    w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
    S1 = (p1, R1, v1, w1, q + dq, qd + dqd)
    if not dobj:
        return S1
    return (*S1, *apply_object_difference(R, S[6:10], torch.cat(dobj, -1)))


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments."""

    def __init__(
        self, hidden=(2048, 2048, 2048), amp_dtype=None, network: nn.Module | None = None, with_object: bool = False,
        terrain=None, height_map: bool = False, scan_mode: str = "lookup",
    ):  # fmt: skip
        super().__init__()
        self.amp_dtype = amp_dtype
        # On terrain the model may read the height map around the root, at whatever pose it is asked about.
        self.terrain, self.height_map = terrain, terrain is not None and height_map
        # ``scan_mode``: ``lookup`` reads the true height map at every step. ``auxiliary`` also predicts the next
        # step's height map, as a second task. ``carry`` predicts it and feeds its own prediction back, reading the
        # true map only at a rollout's first step (:meth:`begin`), the way the model carries an object.
        if scan_mode not in ("lookup", "auxiliary", "carry") or (scan_mode != "lookup" and not self.height_map):
            raise ValueError("scan_mode is lookup, auxiliary or carry, the last two with the height map.")
        self.scan_mode = scan_mode
        self.state_outputs = wm_out(with_object)
        self._scan, self.scans = None, []
        inputs = wm_in(with_object) + (terrain.dim if self.height_map else 0)
        outputs = self.state_outputs + (terrain.dim if scan_mode != "lookup" else 0)
        self.net = network if network is not None else mlp(inputs, list(hidden), outputs, act=nn.SiLU, layer_norm=True)
        if network is None:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(inputs)
        self.out_norm = RunningNorm(self.state_outputs, eps=1e-4)

    def begin(self):
        """Start a rollout: forget the carried height map and the predicted ones."""
        self._scan, self.scans = None, []

    def inputs(self, S, a, xi_n, scan=None):
        features = invariant_features(S)
        if self.terrain is not None:
            clip, xi_n = context_clip(xi_n)
            if self.height_map:
                # The root's height above the ground under it replaces its absolute height. A given ``scan`` is
                # used as the height map; its centre sample is the ground under the root minus the root's height.
                if scan is None:
                    scan, under = self.terrain.height_map(S[0], S[1], clip)
                    above = S[0][..., 2:3] - under.unsqueeze(-1)
                else:
                    above = -scan[..., scan.shape[-1] // 2 : scan.shape[-1] // 2 + 1]
                features = torch.cat((above, features[..., 1:], scan), -1)
        return torch.cat((features, a, xi_n), -1)

    def step(self, S, a, xi_n):
        if self.scan_mode == "lookup":
            tokens = self.in_norm(self.inputs(S, a, xi_n)).unsqueeze(-2)
            y = run_network(self.net, tokens, self.amp_dtype).squeeze(-2)
            return apply_difference(S, y * self.out_norm.std() + self.out_norm.mean)
        if self.scan_mode == "carry" and self._scan is not None:
            scan = self._scan
        else:
            scan = self.terrain.height_map(S[0], S[1], context_clip(xi_n)[0])[0]
        tokens = self.in_norm(self.inputs(S, a, xi_n, scan)).unsqueeze(-2)
        y = run_network(self.net, tokens, self.amp_dtype).squeeze(-2)
        predicted = scan + SCAN_SCALE * y[..., self.state_outputs :]
        self._scan = predicted
        self.scans.append(predicted)
        return apply_difference(S, y[..., : self.state_outputs] * self.out_norm.std() + self.out_norm.mean)


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh."""

    def __init__(self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32, amp_dtype=None):
        super().__init__()
        self.hist = hist
        self.amp_dtype = amp_dtype
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        z = torch.tanh(run_network(self.enc, self.goal_norm(goal), self.amp_dtype))
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_network(self.dec, torch.cat((z, o), -1), self.amp_dtype)


class Critic(nn.Module):
    def __init__(self, in_dim: int, amp_dtype=None):
        super().__init__()
        self.amp_dtype = amp_dtype
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_network(self.net, self.norm(x), self.amp_dtype).squeeze(-1)


def critic_features(mdp, S, f, xi) -> torch.Tensor:
    """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
    m = mdp.motion
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Ht = H.transpose(-1, -2)
    rp, rR = m.root_p[f], m.root_R[f]
    bp = mdp.kin.forward(p, R, v, w, q, qd)[0]
    dR = yaw_mat(R @ rR.transpose(-1, -2))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
    e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
    e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
    rel = mat_to_6d(R.transpose(-1, -2) @ rR)
    terrain = getattr(mdp, "terrain", None)
    if terrain is not None:
        xi = context_clip(xi)[1]
    features = [invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi]
    if terrain is not None:
        features.append(terrain.height_map(p, R, m.clip_id[f])[0])
    if len(S) > 6:
        op, oR = S[6], S[7]
        ref_op = anchor + (dR @ (m.obj_p[f] - rp).unsqueeze(-1)).squeeze(-1)
        features += [(Ht @ (ref_op - op).unsqueeze(-1)).squeeze(-1), mat_to_6d(oR.transpose(-1, -2) @ dR @ m.obj_R[f])]
    return torch.cat(features, -1)
