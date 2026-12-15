# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Step 1: Generate randomized standalone USDs for WM training and SysID targets.

Reads a base ``.usd`` (directly from Isaac Lab's asset library or a local path),
``cfgs/sim_cfgs.yaml``, and the shared ``examples/wm_calibration/error.yaml``,
then writes self-contained full-copy USDs:
  - ``cfgs/robot/ideal.usd`` & ``ideal.json``
  - ``cfgs/robot/real_cfgs/<name>_0..4.usd`` (5 targets for SysID)
  - ``cfgs/robot/rand_cfgs/<name>_0..1087.usd`` (1024 train + 64 val for WM)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from newton_calibration.world_model import (
    export_perturbed_usd,
    extract_usd_spec,
    flatten_base_usd,
    resolve_usd_path,
)

from .common import case_paths, load_yaml, resolve_actuator_maps, resolve_error_config, write_json


def generate_configs(
    sim_cfg_path: str | Path,
    *,
    error_cfg_path: str | Path | None = None,
    base_usd: str | Path | None = None,
    num_real: int | None = None,
    num_rand: int | None = None,
    num_val: int | None = None,
    seed: int | None = None,
    real_seed: int | None = None,
    real_sampling: str | None = None,
    rand_sampling: str | None = None,
    overwrite: bool = False,
) -> dict:
    """Generate nominal, real target, and randomized WM standalone USD files."""
    paths = case_paths(sim_cfg_path)
    sim_cfg = load_yaml(paths["sim_cfg"])
    error_file = Path(error_cfg_path).resolve() if error_cfg_path else paths["error_cfg"]
    error_cfg = resolve_error_config(sim_cfg, load_yaml(error_file))

    system = sim_cfg["system"]
    name = str(system["name"])
    usd_spec_str = base_usd or system["base_usd"]
    variants = system.get("usd_variants")
    usd_path = resolve_usd_path(usd_spec_str, relative_to=paths["sim_cfg"].parent)

    n_real = int(error_cfg["num_real"] if num_real is None else num_real)
    n_rand = int(error_cfg["num_rand"] if num_rand is None else num_rand)
    n_val = int(error_cfg["num_val"] if num_val is None else num_val)
    rng_seed = int(error_cfg["seed"] if seed is None else seed)
    target_seed = int(error_cfg["real_seed"] if real_seed is None else real_seed)
    real_method = str(error_cfg["real_sampling"] if real_sampling is None else real_sampling)
    rand_method = str(error_cfg["rand_sampling"] if rand_sampling is None else rand_sampling)
    tri_margin = float(error_cfg["inertia_triangle_margin"])
    sobol_batch = int(error_cfg["sobol_batch_size"])
    max_draws = int(error_cfg["max_rejection_draws"])

    for folder in (paths["real_cfgs"], paths["rand_cfgs"]):
        if folder.exists() and any(folder.glob("*.usd")) and not overwrite:
            raise FileExistsError(f"{folder} already contains generated USDs; pass --overwrite to regenerate")
        folder.mkdir(parents=True, exist_ok=True)

    # Extract nominal physical values from the base USD and bind error.yaml bounds.
    joints_hint = list(error_cfg.get("joints", []))
    arm_map, eff_map, kd_map = resolve_actuator_maps(sim_cfg, joints_hint)
    spec = extract_usd_spec(
        usd_path,
        error_cfg,
        variants=variants,
        joint_armature=arm_map,
        joint_effort=eff_map,
        joint_kd=kd_map,
    )
    # Re-resolve actuator maps if joints were auto-discovered from the USD.
    if not joints_hint:
        arm_map, eff_map, kd_map = resolve_actuator_maps(sim_cfg, spec.joints)
        if arm_map or eff_map or kd_map:
            spec = extract_usd_spec(
                usd_path,
                error_cfg,
                variants=variants,
                joint_armature=arm_map,
                joint_effort=eff_map,
                joint_kd=kd_map,
            )

    spec.save(paths["ideal_json"])
    flat_layer = flatten_base_usd(usd_path, variants=variants)

    # Export nominal ideal USD.
    export_perturbed_usd(flat_layer, spec, spec.nominal_theta(), paths["ideal_usd"], store_theta=True)

    # Export real target USDs (no ground-truth theta written into USD root).
    real_theta = spec.sample_valid(
        n_real,
        method=real_method,
        seed=target_seed,
        triangle_margin=tri_margin,
        sobol_batch_size=sobol_batch,
        max_rejection_draws=max_draws,
    )
    real_entries = []
    for i in range(n_real):
        fname = f"{name}_{i}.usd"
        export_perturbed_usd(flat_layer, spec, real_theta[i], paths["real_cfgs"] / fname, store_theta=False)
        real_entries.append({"index": i, "split": "real", "usd": fname})
    np.savez(
        paths["real_cfgs"] / "configs.npz",
        theta=real_theta.astype(np.float64),
        split=np.array(["real"] * n_real),
        **{k: v.astype(np.float64) for k, v in spec.physical(real_theta).items()},
    )
    write_json(
        paths["real_cfgs"] / "manifest.json",
        {
            "system": name,
            "base_usd": str(usd_spec_str),
            "resolved_base_usd": str(usd_path),
            "ideal_json": str(paths["ideal_json"]),
            "count": n_real,
            "seed": target_seed,
            "sampling": real_method,
            "configs": real_entries,
        },
    )

    # Export randomized WM USDs (train + val).
    total_rand = n_rand + n_val
    rand_theta = spec.sample_valid(
        total_rand,
        method=rand_method,
        seed=rng_seed,
        triangle_margin=tri_margin,
        sobol_batch_size=sobol_batch,
        max_rejection_draws=max_draws,
    )
    rand_splits = ["train"] * n_rand + ["val"] * n_val
    rand_entries = []
    for i in range(total_rand):
        fname = f"{name}_{i}.usd"
        export_perturbed_usd(flat_layer, spec, rand_theta[i], paths["rand_cfgs"] / fname, store_theta=True)
        rand_entries.append({"index": i, "split": rand_splits[i], "usd": fname})
    np.savez(
        paths["rand_cfgs"] / "configs.npz",
        theta=rand_theta.astype(np.float64),
        split=np.array(rand_splits),
        **{k: v.astype(np.float64) for k, v in spec.physical(rand_theta).items()},
    )
    write_json(
        paths["rand_cfgs"] / "manifest.json",
        {
            "system": name,
            "base_usd": str(usd_spec_str),
            "resolved_base_usd": str(usd_path),
            "ideal_json": str(paths["ideal_json"]),
            "num_train": n_rand,
            "num_val": n_val,
            "count": total_rand,
            "seed": rng_seed,
            "sampling": rand_method,
            "configs": rand_entries,
        },
    )
    return {
        "system": name,
        "parameter_dim": spec.dim,
        "num_bodies": spec.num_bodies,
        "num_joints": spec.num_joints,
        "ideal_usd": str(paths["ideal_usd"]),
        "real_cfgs_dir": str(paths["real_cfgs"]),
        "real_count": n_real,
        "rand_cfgs_dir": str(paths["rand_cfgs"]),
        "rand_train_count": n_rand,
        "rand_val_count": n_val,
    }


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to examples/wm_calibration/<robot>/cfgs/sim_cfgs.yaml"
    )
    parser.add_argument("--error-yaml", type=Path, help="Optional override path to error.yaml")
    parser.add_argument("--base-usd", type=str, help="Optional override base USD path or isaaclab_assets module:ATTR")
    parser.add_argument("--num-real", type=int, help="Number of real target USDs (default from error.yaml)")
    parser.add_argument("--num-rand", type=int, help="Number of WM training USDs (default from error.yaml)")
    parser.add_argument("--num-val", type=int, help="Number of WM validation USDs (default from error.yaml)")
    parser.add_argument("--seed", type=int, help="Sampling seed override for rand_cfgs")
    parser.add_argument("--real-seed", type=int, help="Sampling seed override for real_cfgs")
    parser.add_argument("--real-sampling", choices=("uniform", "sobol"), help="Sampling method override for real_cfgs")
    parser.add_argument("--rand-sampling", choices=("uniform", "sobol"), help="Sampling method override for rand_cfgs")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated USD files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    result = generate_configs(
        args.config,
        error_cfg_path=args.error_yaml,
        base_usd=args.base_usd,
        num_real=args.num_real,
        num_rand=args.num_rand,
        num_val=args.num_val,
        seed=args.seed,
        real_seed=args.real_seed,
        real_sampling=args.real_sampling,
        rand_sampling=args.rand_sampling,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
