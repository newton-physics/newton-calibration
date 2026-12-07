# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Import the matching Newton Go2 asset's frozen velocity policy, without fitting."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import newton
import torch
import yaml

from .params import JOINTS, Ideal


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ideal", type=Path, required=True)
    p.add_argument("--assets", type=Path)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "policy.pt"
    if target.exists() or target.with_suffix(".json").exists():
        raise FileExistsError("Controller import never overwrites prior artifacts")
    asset = args.assets if args.assets is not None else Path(newton.utils.download_asset("unitree_go2"))
    if asset.is_file():
        asset = asset.parent.parent
    if (asset / "unitree_go2").is_dir():
        asset = asset / "unitree_go2"
    source, config = asset / "rl_policies/mjw_go2.pt", asset / "rl_policies/go2.yaml"
    c = yaml.safe_load(config.read_text())
    if tuple(c["mjw_joint_names"]) != JOINTS:
        raise ValueError("Published controller joint order differs from plant")
    if c["action_scale"] != 0.25 or c["mjw_joint_stiffness"] != [50.0] * 12 or c["mjw_joint_damping"] != [1.0] * 12:
        raise ValueError("Published Go2 controller contract changed")
    model = torch.jit.load(str(source), map_location="cpu").eval()
    if model(torch.zeros(2, 48)).shape != (2, 12):
        raise ValueError("Published controller network dimensions changed")
    ideal = Ideal.load(args.ideal)

    def digest(x):
        return hashlib.sha256(Path(x).read_bytes()).hexdigest()

    contract = {
        "kind": "newton_go2_mjw_frozen_velocity_policy",
        "source": "unitree_go2/rl_policies/mjw_go2.pt",
        "checkpoint_sha256": digest(source),
        "source_config_sha256": digest(config),
        "source_asset_sha256": digest(asset / "usd/go2.usda"),
        "ideal_sha256": digest(args.ideal),
        "observation_dim": 48,
        "action_dim": 12,
        "home": c["mjw_joint_pos"],
        "joint_names": c["mjw_joint_names"],
        "kp": c["mjw_joint_stiffness"],
        "kd": c["mjw_joint_damping"],
        "armature": c["mjw_joint_armature"],
        "action_scale": c["action_scale"],
        "raw_action_clip": 100.0,
        "nominal_root_com": ideal.com[0].tolist(),
        "physics_dt_s": 0.002,
        "control_dt_s": 0.02,
        "state_joint_coordinate": "encoder=physical-offset",
        "policy_receives_theta": False,
        "observation": "body nominal-COM v3, body omega3, projected unit gravity3, commands3, encoder q-home12, dq12, previous raw action12",
        "velocity_adapter": "root link velocity plus omega cross rotated nominal COM; no target theta",
        "training_updates_this_project": 0,
    }
    shutil.copyfile(source, target)
    shutil.copyfile(config, args.out / "source_go2.yaml")
    shutil.copyfile(asset / "rl_policies/LICENSE", args.out / "SOURCE_LICENSE")
    target.with_suffix(".json").write_text(json.dumps(contract, indent=2) + "\n")
    print(json.dumps({"status": "imported", "policy": str(target), "sha256": contract["checkpoint_sha256"]}))


if __name__ == "__main__":
    main()
