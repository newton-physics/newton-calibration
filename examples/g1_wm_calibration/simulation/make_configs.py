# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sample 1024 train, 64 test, five synthetic targets, and the ideal configuration."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from ..parameters import BODIES, DIM, Ideal, triangle_ok
from ._artifacts import require_empty


def draw(ideal: Ideal, sampler, count: int) -> np.ndarray:
    """Reject draws whose principal inertias violate a body's triangle inequality."""
    if count < 0:
        raise ValueError("Configuration counts must be nonnegative")
    if count == 0:
        return np.empty((0, DIM), dtype=np.float64)
    kept = []
    while sum(len(part) for part in kept) < count:
        theta = 2 * sampler.random(1024) - 1
        kept.append(theta[triangle_ok(ideal.physical(theta)["diag"])])
    return np.concatenate(kept)[:count]


def config_json(ideal: Ideal, theta: np.ndarray, name: str, split: str) -> dict:
    """Describe one normalized configuration and its SI physical values."""
    phys = {key: value[0] for key, value in ideal.physical(theta).items()}
    return {
        "name": name,
        "split": str(split),
        "theta": theta.reshape(DIM).tolist(),
        "bodies": {
            body: {
                "mass": phys["mass"][i],
                "com": phys["com"][i].tolist(),
                "principal_inertia": phys["diag"][i].tolist(),
            }
            for i, body in enumerate(BODIES)
        },
        "joints": {
            joint: {
                "offset": phys["offset"][i],
                "armature": phys["armature"][i],
                "friction": phys["friction"][i],
                "damping": phys["damping"][i],
            }
            for i, joint in enumerate(ideal.joints)
        },
    }


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ideal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New configuration directory.")
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--count", type=int, default=5, help="Synthetic target robots, including r0.")
    return parser


def main(argv: list[str] | None = None):
    args = create_parser().parse_args(argv)
    require_empty([args.out])
    if args.train != 1024 or args.test != 64:
        raise ValueError("The retained four-offset WM corpus requires 1024 train and 64 test configurations")
    if args.count < 1:
        raise ValueError("count must be positive")
    from scipy.stats import qmc  # noqa: PLC0415

    ideal = Ideal.load(args.ideal)
    theta = draw(ideal, qmc.Sobol(d=DIM, scramble=True, seed=args.seed), args.train + args.test)
    rng = np.random.default_rng(args.seed + 2)
    targets = []
    while len(targets) < args.count:
        target = rng.uniform(-1, 1, (1, DIM))
        if triangle_ok(ideal.physical(target)["diag"])[0]:
            targets.append(target[0])
    all_theta = np.concatenate([theta, targets[0][None], ideal.theta()[None]])
    split = np.array(["train"] * args.train + ["test"] * args.test + ["real", "ideal"])
    args.out.mkdir(parents=True)
    np.savez(
        args.out / "configs.npz",
        theta=all_theta.astype(np.float64),
        split=split,
        **{key: value.astype(np.float64) for key, value in ideal.physical(all_theta).items()},
    )
    names = (
        [f"train_{i:04d}" for i in range(args.train)] + [f"test_{i:02d}" for i in range(args.test)] + ["real", "ideal"]
    )
    for i, (name, subset) in enumerate(zip(names, split, strict=True)):
        write_json(args.out / subset / f"{name}.json", config_json(ideal, all_theta[i], name, subset))
    for robot, target in enumerate(targets):
        directory = args.out / f"r{robot}"
        directory.mkdir()
        if robot == 0:
            shutil.copyfile(args.out / "configs.npz", directory / "configs.npz")
        else:
            per_robot = all_theta.copy()
            per_robot[args.train + args.test] = target
            np.savez(
                directory / "configs.npz",
                theta=per_robot,
                split=split,
                **{key: value.astype(np.float64) for key, value in ideal.physical(per_robot).items()},
            )
        write_json(directory / "real.json", config_json(ideal, target, f"real_r{robot}", "real"))
    write_json(
        args.out / "complete.json",
        {
            "status": "complete",
            "train": args.train,
            "test": args.test,
            "seed": args.seed,
            "target_index": args.train + args.test,
            "dimension": DIM,
            "target_count": args.count,
        },
    )
    print("CONFIGS_DONE", args.out / "configs.npz", flush=True)


if __name__ == "__main__":
    main()
