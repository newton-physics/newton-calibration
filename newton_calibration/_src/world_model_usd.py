# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional USD / SciPy / IsaacLab imports at execution boundaries.

"""Generic USD physical-parameter reading, perturbation, sampling, and export.

Works with any articulated robot USD (floating-base or fixed-base) authored with
``UsdPhysics.MassAPI`` and MuJoCo/physics joint attributes. Each exported USD is
a self-contained flattened ``.usd`` file with authored mass, CoM, principal
inertia, armature, Coulomb friction, viscous damping, and ``sysid:jointOffset``.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np


def _quat_wxyz_matrix(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions ``[..., 4]`` to rotation matrices ``[..., 3, 3]``."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
            np.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
            np.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1),
        ),
        -2,
    )


def triangle_ok(diag: np.ndarray, margin: float = 1e-9) -> np.ndarray:
    """Check positive principal inertias and triangle inequalities per configuration."""
    d = np.asarray(diag, dtype=np.float64)
    return ((d > 0).all(axis=-1) & (2.0 * d.max(axis=-1) + margin <= d.sum(axis=-1))).all(axis=-1)


def resolve_usd_path(spec: str | Path, *, relative_to: Path | None = None) -> Path:
    """Resolve a local path, URL, or ``isaaclab_assets`` symbol ``module:ATTR`` to a local USD file.

    Experimental: this callable may change without a deprecation period.
    """
    text = str(spec)
    if ":" in text and not text.startswith(("http://", "https://", "omniverse://")) and not Path(text).exists():
        module_name, attr_name = text.split(":", 1)
        module = importlib.import_module(module_name)
        obj = getattr(module, attr_name)
        usd_ref = obj.spawn.usd_path if hasattr(obj, "spawn") else str(obj)
        text = str(usd_ref)
    if text.startswith(("http://", "https://", "omniverse://")):
        from isaaclab.utils.assets import retrieve_file_path

        return Path(retrieve_file_path(text)).resolve()
    path = Path(text).expanduser()
    if not path.is_absolute() and relative_to is not None:
        path = relative_to / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Base USD file not found: {path}")
    return path


@dataclass
class USDParameterSpec:
    """Nominal USD inertial/joint values and normalized error bounds for any robot.

    Experimental: this dataclass may change without a deprecation period.
    Normalized vector ``theta`` in ``[-1, 1]^dim`` packs 7 blocks:
    ``mass (NB)``, ``com (3*NB)``, ``inertia (3*NB)``, ``offset (NJ)``,
    ``armature (NJ)``, ``friction (NJ)``, ``damping (NJ)``.
    """

    bodies: list[str]
    body_paths: list[str]
    joints: list[str]
    joint_paths: list[str]
    mass: np.ndarray
    com: np.ndarray
    diag: np.ndarray
    quat: np.ndarray  # principal axes in wxyz
    armature: np.ndarray
    effort: np.ndarray
    kd: np.ndarray
    r_mass: np.ndarray
    r_com: np.ndarray
    r_inertia: float
    r_offset: float
    r_armature: float
    friction_fraction: float
    damping_fraction: float

    def __post_init__(self) -> None:
        nb, nj = len(self.bodies), len(self.joints)
        if nb < 1 or nj < 1 or len(self.body_paths) != nb or len(self.joint_paths) != nj:
            raise ValueError("USDParameterSpec requires nonempty matching body and joint lists")
        for name, shape in (
            ("mass", (nb,)),
            ("com", (nb, 3)),
            ("diag", (nb, 3)),
            ("quat", (nb, 4)),
            ("armature", (nj,)),
            ("effort", (nj,)),
            ("kd", (nj,)),
            ("r_mass", (nb,)),
            ("r_com", (nb,)),
        ):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"USDParameterSpec.{name} must be finite with shape {shape}")
            setattr(self, name, arr)
        self.r_inertia = float(self.r_inertia)
        self.r_offset = float(self.r_offset)
        self.r_armature = float(self.r_armature)
        self.friction_fraction = float(self.friction_fraction)
        self.damping_fraction = float(self.damping_fraction)

    @property
    def num_bodies(self) -> int:
        return len(self.bodies)

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def dim(self) -> int:
        return 7 * self.num_bodies + 4 * self.num_joints

    @property
    def blocks(self) -> dict[str, tuple[int, int]]:
        nb, nj = self.num_bodies, self.num_joints
        return {
            "mass": (0, nb),
            "com": (nb, 3 * nb),
            "inertia": (4 * nb, 3 * nb),
            "offset": (7 * nb, nj),
            "armature": (7 * nb + nj, nj),
            "friction": (7 * nb + 2 * nj, nj),
            "damping": (7 * nb + 3 * nj, nj),
        }

    def block(self, theta: np.ndarray, name: str) -> np.ndarray:
        start, size = self.blocks[name]
        return theta[..., start : start + size]

    def nominal_theta(self) -> np.ndarray:
        """Return the normalized vector corresponding to the nominal USD (friction=damping=0)."""
        theta = np.zeros(self.dim, dtype=np.float64)
        self.block(theta, "friction")[:] = -1.0
        self.block(theta, "damping")[:] = -1.0
        return theta

    def physical(self, theta: np.ndarray, *, theta_tol: float = 1e-6) -> dict[str, np.ndarray]:
        """Map normalized parameters ``(..., dim)`` in ``[-1, 1]`` to SI physical values."""
        t = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if t.shape[-1] != self.dim or not np.isfinite(t).all() or np.any(np.abs(t) > 1.0 + theta_tol):
            raise ValueError(f"theta must be finite (..., {self.dim}) within [-1, 1]")
        nb = self.num_bodies
        shape = (*t.shape[:-1], nb, 3)
        diag = self.diag * (1.0 + self.r_inertia * self.block(t, "inertia").reshape(shape))
        rot = _quat_wxyz_matrix(self.quat)
        return {
            "mass": self.mass * (1.0 + self.r_mass * self.block(t, "mass")),
            "com": self.com + self.r_com[:, None] * self.block(t, "com").reshape(shape),
            "diag": diag,
            "inertia": np.einsum("bij,...bj,bkj->...bik", rot, diag, rot),
            "offset": self.r_offset * self.block(t, "offset"),
            "armature": self.armature * (1.0 + self.r_armature * self.block(t, "armature")),
            "friction": 0.5 * self.friction_fraction * self.effort * (1.0 + self.block(t, "friction")),
            "damping": 0.5 * self.damping_fraction * self.kd * (1.0 + self.block(t, "damping")),
        }

    def normalize(self, physical: Mapping[str, np.ndarray]) -> np.ndarray:
        """Invert :meth:`physical` to recover normalized ``theta`` in ``[-1, 1]``."""
        theta = np.zeros(self.dim, dtype=np.float64)
        mass = np.asarray(physical["mass"], dtype=np.float64).reshape(self.num_bodies)
        com = np.asarray(physical["com"], dtype=np.float64).reshape(self.num_bodies, 3)
        diag = np.asarray(physical["diag"], dtype=np.float64).reshape(self.num_bodies, 3)
        offset = np.asarray(physical["offset"], dtype=np.float64).reshape(self.num_joints)
        armature = np.asarray(physical["armature"], dtype=np.float64).reshape(self.num_joints)
        friction = np.asarray(physical["friction"], dtype=np.float64).reshape(self.num_joints)
        damping = np.asarray(physical["damping"], dtype=np.float64).reshape(self.num_joints)

        def safe_div(num, den):
            return np.where(np.abs(den) > 0, num / np.where(np.abs(den) > 0, den, 1.0), 0.0)

        self.block(theta, "mass")[:] = safe_div(mass / self.mass - 1.0, self.r_mass)
        self.block(theta, "com")[:] = safe_div(com - self.com, self.r_com[:, None]).reshape(-1)
        self.block(theta, "inertia")[:] = safe_div(diag / self.diag - 1.0, self.r_inertia).reshape(-1)
        self.block(theta, "offset")[:] = safe_div(offset, self.r_offset)
        self.block(theta, "armature")[:] = safe_div(armature / self.armature - 1.0, self.r_armature)
        self.block(theta, "friction")[:] = safe_div(2.0 * friction, self.friction_fraction * self.effort) - 1.0
        self.block(theta, "damping")[:] = safe_div(2.0 * damping, self.damping_fraction * self.kd) - 1.0
        return np.clip(theta, -1.0, 1.0)

    def project_valid(
        self,
        theta: np.ndarray,
        *,
        triangle_margin: float = 1e-9,
        max_iters: int = 16,
    ) -> np.ndarray:
        """Project normalized ``theta`` onto ``[-1, 1]`` and realizable principal inertias.

        Already-valid configurations are returned unchanged (after box clamping).
        """
        out = np.clip(np.asarray(theta, dtype=np.float64), -1.0, 1.0).copy()
        single = out.ndim == 1
        rows = np.atleast_2d(out)
        if self.r_inertia <= 0.0:
            return rows[0] if single else rows
        start, size = self.blocks["inertia"]
        in_block = rows[:, start : start + size].reshape(-1, self.num_bodies, 3)
        for row_idx in range(len(rows)):
            for b in range(self.num_bodies):
                d0 = self.diag[b]
                th = in_block[row_idx, b]
                d = d0 * (1.0 + self.r_inertia * th)
                if (d > 0).all() and (2.0 * d.max() + triangle_margin <= d.sum()):
                    continue
                for _ in range(max_iters):
                    c = int(np.argmax(d))
                    excess = 2.0 * d[c] - d.sum() + triangle_margin
                    if (d > 0).all() and excess <= 0.0:
                        break
                    step = max(excess, 0.0) / 3.0
                    d = d.copy()
                    for k in range(3):
                        d[k] = d[k] - step if k == c else d[k] + step
                    th = np.clip((d / d0 - 1.0) / self.r_inertia, -1.0, 1.0)
                    d = d0 * (1.0 + self.r_inertia * th)
                # Final guaranteed feasibility fallback along ray toward nominal d0 (strictly feasible).
                if not ((d > 0).all() and (2.0 * d.max() + triangle_margin <= d.sum())):
                    lo_a, hi_a = 0.0, 1.0
                    for _ in range(32):
                        mid = 0.5 * (lo_a + hi_a)
                        cand = d0 * (1.0 + self.r_inertia * (mid * th))
                        if (cand > 0).all() and (2.0 * cand.max() + triangle_margin <= cand.sum()):
                            lo_a = mid
                        else:
                            hi_a = mid
                    th = lo_a * th
                in_block[row_idx, b] = th
        rows[:, start : start + size] = in_block.reshape(-1, size)
        return rows[0] if single else rows

    def sample_valid(
        self,
        count: int,
        *,
        method: str = "uniform",
        seed: int = 0,
        triangle_margin: float = 1e-9,
        sobol_batch_size: int = 1024,
        max_rejection_draws: int = 1_000_000,
    ) -> np.ndarray:
        """Draw ``count`` normalized parameter rows with realizable principal inertias."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        if method == "sobol":
            from scipy.stats import qmc

            sampler = qmc.Sobol(d=self.dim, scramble=True, seed=seed)
            kept = []
            while sum(len(part) for part in kept) < count:
                draws = 2.0 * sampler.random(int(sobol_batch_size)) - 1.0
                kept.append(draws[triangle_ok(self.physical(draws)["diag"], margin=triangle_margin)])
            return np.concatenate(kept, axis=0)[:count]
        if method != "uniform":
            raise ValueError(f"Unknown sampling method: {method}")
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-1.0, 1.0, size=(count, self.dim))
        inertia_block = self.block(theta, "inertia").reshape(count, self.num_bodies, 3)
        draws = 0
        while True:
            diag = self.diag * (1.0 + self.r_inertia * inertia_block)
            invalid = (2.0 * diag.max(axis=-1) + triangle_margin > diag.sum(axis=-1)) | (diag <= 0).any(axis=-1)
            bad = int(invalid.sum())
            if bad == 0:
                return theta
            draws += bad
            if draws > max_rejection_draws:
                raise RuntimeError(f"Principal inertia rejection sampling exceeded {max_rejection_draws} draws")
            inertia_block[invalid] = rng.uniform(-1.0, 1.0, size=(bad, 3))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bodies": list(self.bodies),
            "body_paths": list(self.body_paths),
            "joints": list(self.joints),
            "joint_paths": list(self.joint_paths),
            "dim": self.dim,
            "blocks": {k: list(v) for k, v in self.blocks.items()},
            "mass": self.mass.tolist(),
            "com": self.com.tolist(),
            "diag": self.diag.tolist(),
            "quat": self.quat.tolist(),
            "armature": self.armature.tolist(),
            "effort": self.effort.tolist(),
            "kd": self.kd.tolist(),
            "r_mass": self.r_mass.tolist(),
            "r_com": self.r_com.tolist(),
            "r_inertia": self.r_inertia,
            "r_offset": self.r_offset,
            "r_armature": self.r_armature,
            "friction_fraction": self.friction_fraction,
            "damping_fraction": self.damping_fraction,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @staticmethod
    def load(path: str | Path) -> USDParameterSpec:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return USDParameterSpec(
            bodies=data["bodies"],
            body_paths=data["body_paths"],
            joints=data["joints"],
            joint_paths=data["joint_paths"],
            mass=np.asarray(data["mass"], dtype=np.float64),
            com=np.asarray(data["com"], dtype=np.float64),
            diag=np.asarray(data["diag"], dtype=np.float64),
            quat=np.asarray(data["quat"], dtype=np.float64),
            armature=np.asarray(data["armature"], dtype=np.float64),
            effort=np.asarray(data["effort"], dtype=np.float64),
            kd=np.asarray(data["kd"], dtype=np.float64),
            r_mass=np.asarray(data["r_mass"], dtype=np.float64),
            r_com=np.asarray(data["r_com"], dtype=np.float64),
            r_inertia=float(data["r_inertia"]),
            r_offset=float(data["r_offset"]),
            r_armature=float(data["r_armature"]),
            friction_fraction=float(data["friction_fraction"]),
            damping_fraction=float(data["damping_fraction"]),
        )


def _open_stage_with_variants(usd_path: Path, variants: Mapping[str, str] | None = None):
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")
    dp = stage.GetDefaultPrim()
    if dp and variants:
        vsets = dp.GetVariantSets()
        for set_name, choice in variants.items():
            if vsets.HasVariantSet(set_name) and choice in vsets.GetVariantSet(set_name).GetVariantNames():
                vsets.GetVariantSet(set_name).SetVariantSelection(choice)
    return stage


def flatten_base_usd(usd_path: str | Path, *, variants: Mapping[str, str] | None = None):
    """Open a base USD with requested variants and flatten into a reusable ``Sdf.Layer``.

    Experimental: this callable may change without a deprecation period.
    """
    stage = _open_stage_with_variants(Path(usd_path), variants)
    return stage.Flatten()


def extract_usd_spec(
    usd_path: str | Path,
    error_cfg: Mapping[str, Any],
    *,
    variants: Mapping[str, str] | None = None,
    joint_armature: Mapping[str, float] | None = None,
    joint_effort: Mapping[str, float] | None = None,
    joint_kd: Mapping[str, float] | None = None,
    default_armature: float = 0.01,
    default_effort: float = 50.0,
    default_kd: float = 4.0,
) -> USDParameterSpec:
    """Extract nominal body/joint properties from any USD and bind ``error.yaml`` bounds.

    Experimental: this callable may change without a deprecation period.
    """
    from pxr import UsdPhysics

    stage = _open_stage_with_variants(Path(usd_path), variants)
    body_prims = {}
    joint_prims = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_val = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if mass_val is not None and float(mass_val) > 0:
                body_prims.setdefault(prim.GetName(), prim)
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            joint_prims.setdefault(prim.GetName(), prim)

    bodies = list(error_cfg.get("bodies") or body_prims.keys())
    joints = list(error_cfg.get("joints") or [k for k, p in joint_prims.items() if p.IsA(UsdPhysics.RevoluteJoint)])
    missing_bodies = [b for b in bodies if b not in body_prims]
    missing_joints = [j for j in joints if j not in joint_prims]
    if missing_bodies:
        raise ValueError(f"Bodies missing MassAPI in {usd_path}: {missing_bodies}")
    if missing_joints:
        raise ValueError(f"Joints missing in {usd_path}: {missing_joints}")

    body_paths, mass, com, diag, quat = [], [], [], [], []
    for name in bodies:
        prim = body_prims[name]
        ma = UsdPhysics.MassAPI(prim)
        body_paths.append(str(prim.GetPath()))
        mass.append(float(ma.GetMassAttr().Get()))
        c = ma.GetCenterOfMassAttr().Get()
        com.append([float(c[0]), float(c[1]), float(c[2])] if c is not None else [0.0, 0.0, 0.0])
        d = ma.GetDiagonalInertiaAttr().Get()
        if d is None:
            raise ValueError(f"Body {name} has no physics:diagonalInertia in {usd_path}")
        diag.append([float(d[0]), float(d[1]), float(d[2])])
        q = ma.GetPrincipalAxesAttr().Get()
        if q is None:
            quat.append([1.0, 0.0, 0.0, 0.0])
        else:
            imag = q.GetImaginary()
            quat.append([float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])])

    joint_paths, armature, effort, kd = [], [], [], []
    armature_map = dict(joint_armature or {})
    effort_map = dict(joint_effort or {})
    kd_map = dict(joint_kd or {})
    for name in joints:
        prim = joint_prims[name]
        joint_paths.append(str(prim.GetPath()))
        # Armature: explicit config > mjc:armature > default_armature
        if name in armature_map:
            arm_val = float(armature_map[name])
        else:
            attr = prim.GetAttribute("mjc:armature")
            arm_val = (
                float(attr.Get()) if (attr and attr.Get() is not None and float(attr.Get()) > 0) else default_armature
            )
        armature.append(arm_val)
        # Effort: explicit config > mjc:actuatorfrcrange:max > drive:angular:physics:maxForce > default_effort
        if name in effort_map:
            eff_val = float(effort_map[name])
        else:
            eff_val = None
            for aname in ("mjc:actuatorfrcrange:max", "drive:angular:physics:maxForce"):
                attr = prim.GetAttribute(aname)
                if attr and attr.Get() is not None and float(attr.Get()) > 0:
                    eff_val = float(attr.Get())
                    break
            eff_val = default_effort if eff_val is None else eff_val
        effort.append(eff_val)
        # Kd (controller damping scale): explicit config > drive damping > default_kd
        if name in kd_map:
            kd_val = float(kd_map[name])
        else:
            attr = prim.GetAttribute("drive:angular:physics:damping")
            kd_val = float(attr.Get()) if (attr and attr.Get() is not None and float(attr.Get()) > 0) else default_kd
        kd.append(kd_val)

    default_mass_rel = float(error_cfg.get("mass_rel", 0.10))
    default_com_m = float(error_cfg.get("com_m", 0.010))
    overrides = error_cfg.get("body_overrides", {})

    def _resolve_body_override(body_name: str, field: str, default: float) -> float:
        if body_name in overrides and field in overrides[body_name]:
            return float(overrides[body_name][field])
        for pattern, values in overrides.items():
            if fnmatchcase(body_name, str(pattern)) and field in values:
                return float(values[field])
        return default

    r_mass = np.array([_resolve_body_override(b, "mass_rel", default_mass_rel) for b in bodies])
    r_com = np.array([_resolve_body_override(b, "com_m", default_com_m) for b in bodies])

    return USDParameterSpec(
        bodies=bodies,
        body_paths=body_paths,
        joints=joints,
        joint_paths=joint_paths,
        mass=np.asarray(mass, dtype=np.float64),
        com=np.asarray(com, dtype=np.float64),
        diag=np.asarray(diag, dtype=np.float64),
        quat=np.asarray(quat, dtype=np.float64),
        armature=np.asarray(armature, dtype=np.float64),
        effort=np.asarray(effort, dtype=np.float64),
        kd=np.asarray(kd, dtype=np.float64),
        r_mass=r_mass,
        r_com=r_com,
        r_inertia=float(error_cfg.get("inertia_rel", 0.20)),
        r_offset=float(error_cfg.get("offset_rad", 0.01)),
        r_armature=float(error_cfg.get("armature_rel", 0.20)),
        friction_fraction=float(error_cfg.get("friction_effort_frac", 0.01)),
        damping_fraction=float(error_cfg.get("damping_kd_frac", 0.10)),
    )


def _set_attr(spec, name: str, value: Any, value_type) -> None:
    from pxr import Sdf

    attr = spec.attributes.get(name)
    if attr is None:
        attr = Sdf.AttributeSpec(spec, name, value_type, Sdf.VariabilityUniform)
    attr.default = value


def export_perturbed_usd(
    flat_layer,
    spec: USDParameterSpec,
    theta: np.ndarray,
    out_path: str | Path,
    *,
    store_theta: bool = False,
) -> Path:
    """Author physical parameters onto a flattened USD layer and export a standalone ``.usd``.

    Experimental: this callable may change without a deprecation period.
    """
    from pxr import Gf, Sdf

    phys = {k: v[0] for k, v in spec.physical(theta).items()}
    for i, prim_path in enumerate(spec.body_paths):
        prim_spec = flat_layer.GetPrimAtPath(prim_path)
        if prim_spec is None:
            raise KeyError(f"Body prim not found in flattened USD: {prim_path}")
        _set_attr(prim_spec, "physics:mass", float(phys["mass"][i]), Sdf.ValueTypeNames.Float)
        _set_attr(
            prim_spec,
            "physics:centerOfMass",
            Gf.Vec3f(*map(float, phys["com"][i])),
            Sdf.ValueTypeNames.Point3f,
        )
        _set_attr(
            prim_spec,
            "physics:diagonalInertia",
            Gf.Vec3f(*map(float, phys["diag"][i])),
            Sdf.ValueTypeNames.Float3,
        )
    for i, prim_path in enumerate(spec.joint_paths):
        prim_spec = flat_layer.GetPrimAtPath(prim_path)
        if prim_spec is None:
            raise KeyError(f"Joint prim not found in flattened USD: {prim_path}")
        _set_attr(prim_spec, "mjc:armature", float(phys["armature"][i]), Sdf.ValueTypeNames.Double)
        _set_attr(prim_spec, "mjc:frictionloss", float(phys["friction"][i]), Sdf.ValueTypeNames.Double)
        _set_attr(prim_spec, "mjc:damping", float(phys["damping"][i]), Sdf.ValueTypeNames.Double)
        _set_attr(prim_spec, "sysid:jointOffset", float(phys["offset"][i]), Sdf.ValueTypeNames.Double)
    if store_theta:
        default_prim = flat_layer.defaultPrim
        if default_prim:
            root_spec = flat_layer.GetPrimAtPath(f"/{default_prim}")
            if root_spec is not None:
                from pxr import Vt

                _set_attr(
                    root_spec,
                    "sysid:theta",
                    Vt.FloatArray([float(v) for v in np.asarray(theta).reshape(-1)]),
                    Sdf.ValueTypeNames.FloatArray,
                )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not flat_layer.Export(str(target)):
        raise RuntimeError(f"Failed to export USD to {target}")
    return target


def read_usd_physical(usd_path: str | Path, spec: USDParameterSpec) -> dict[str, np.ndarray]:
    """Read physical parameters and ``sysid:jointOffset`` back from any exported USD.

    Experimental: this callable may change without a deprecation period.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD: {usd_path}")
    nb, nj = spec.num_bodies, spec.num_joints
    mass = np.empty(nb, dtype=np.float64)
    com = np.empty((nb, 3), dtype=np.float64)
    diag = np.empty((nb, 3), dtype=np.float64)
    for i, prim_path in enumerate(spec.body_paths):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise KeyError(f"Body prim missing in {usd_path}: {prim_path}")
        ma = UsdPhysics.MassAPI(prim)
        mass[i] = float(ma.GetMassAttr().Get())
        c = ma.GetCenterOfMassAttr().Get()
        com[i] = [float(c[0]), float(c[1]), float(c[2])]
        d = ma.GetDiagonalInertiaAttr().Get()
        diag[i] = [float(d[0]), float(d[1]), float(d[2])]
    rot = _quat_wxyz_matrix(spec.quat)
    inertia = np.einsum("bij,bj,bkj->bik", rot, diag, rot)

    offset = np.zeros(nj, dtype=np.float64)
    armature = np.empty(nj, dtype=np.float64)
    friction = np.zeros(nj, dtype=np.float64)
    damping = np.zeros(nj, dtype=np.float64)
    for i, prim_path in enumerate(spec.joint_paths):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise KeyError(f"Joint prim missing in {usd_path}: {prim_path}")
        a_off = prim.GetAttribute("sysid:jointOffset")
        offset[i] = float(a_off.Get()) if (a_off and a_off.Get() is not None) else 0.0
        a_arm = prim.GetAttribute("mjc:armature")
        armature[i] = float(a_arm.Get()) if (a_arm and a_arm.Get() is not None) else spec.armature[i]
        a_fri = prim.GetAttribute("mjc:frictionloss")
        friction[i] = float(a_fri.Get()) if (a_fri and a_fri.Get() is not None) else 0.0
        a_dmp = prim.GetAttribute("mjc:damping")
        damping[i] = float(a_dmp.Get()) if (a_dmp and a_dmp.Get() is not None) else 0.0

    return {
        "mass": mass,
        "com": com,
        "diag": diag,
        "inertia": inertia,
        "offset": offset,
        "armature": armature,
        "friction": friction,
        "damping": damping,
    }
