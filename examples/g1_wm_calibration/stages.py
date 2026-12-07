# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Execute the data, training, and reporting stages in the chosen runtime."""

# ruff: noqa: PLC0415 -- Load the optional runtime only inside the selected stage.

import importlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

from .arguments import (
    HELDOUT_CLIPS,
    REFERENCE_MODEL_SHA256,
    create_parser,
    identification_settings,
    validate_args,
    world_model_settings,
)
from .artifacts import read_json, sha256_file, write_json
from .run import HERE, layout


def _copy_identical(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise FileExistsError(f"Existing artifact differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def check(args) -> dict:
    """Check the optional scientific runtime and exact NeRD source dependency."""
    manifest = read_json(HERE / "runtime/manifest.json")
    packages = {}
    for name in (
        "torch",
        "numpy",
        "newton",
        "warp-lang",
        "mujoco",
        "mujoco-warp",
        "nvidia-physicsnemo",
        "physicsnemo-robotics",
    ):
        packages[name] = importlib.metadata.version(name)
    importlib.import_module("isaaclab_tasks.contrib.g1_tracking.tracking")
    importlib.import_module("isaaclab_rl.supermimic.networks")
    module = importlib.import_module("physicsnemo_robotics.models.parallel_nerd.model")
    source_root = Path(module.__file__).resolve().parents[3]
    for relative, expected in manifest["physicsnemo_robotics"]["module_sha256"].items():
        if sha256_file(source_root / relative) != expected:
            raise ValueError(f"PhysicsNeMo Robotics differs from the selected dependency: {relative}")
    for name in ("torch", "newton", "warp-lang", "mujoco", "mujoco-warp", "nvidia-physicsnemo"):
        expected = manifest["packages"][name]["version"]
        actual = packages[name]
        if actual.split("+")[0] != expected.split("+")[0]:
            raise ValueError(f"{name}: expected {expected}, found {actual}")
    paths = layout(args)
    result = {
        "status": "complete",
        "python": sys.version,
        "packages": packages,
        "runtime_manifest_sha256": sha256_file(HERE / "runtime/manifest.json"),
        "model_present": paths["model"].is_file(),
        "controller_present": paths["policy"].is_file(),
        "assets_present": all(paths[name].exists() for name in ("usd", "mjcf", "motions")),
    }
    if getattr(args, "robot_profile", None):
        from examples.wm_calibration.config import profile_identity

        result["robot_profile"] = profile_identity(args.robot_profile)
    if paths["model"].is_file():
        from .model import load_world_model

        model = load_world_model(paths["model"], "cpu")
        result.update(
            model_sha256=sha256_file(paths["model"]), parameter_count=sum(p.numel() for p in model.parameters())
        )
        result["retained_checkpoint_match"] = result["model_sha256"] == REFERENCE_MODEL_SHA256
    write_json(paths["workspace"] / "runtime_check.json", result)
    return result


def import_data(args) -> dict:
    """Import the retained 500 Hz recording bytes and their fixed sampling plans."""
    from .data import DenseTrajectories, import_legacy_dataset

    if args.source_workspace is None:
        raise ValueError("import-data requires --source-workspace")
    source = args.source_workspace.expanduser().resolve()
    paths = layout(args)
    workspace = paths["workspace"]
    if args.source_model and sha256_file(args.source_model) != REFERENCE_MODEL_SHA256:
        raise ValueError("Retained-data import requires the selected frozen world-model checkpoint")
    reference = read_json(HERE / "evidence/reference.json")
    output = source / "output"
    _copy_identical(output / "ideal.json", paths["ideal"])
    _copy_identical(output / "probe_env.json", paths["probe"])
    _copy_identical(output / "configs/configs.npz", paths["configs"])
    rows = {}
    for robot in args.robots:
        base = output if robot == 0 else output / f"real_robots/r{robot}"
        raw = base / "data_2ms/real" if robot == 0 else base / "data_2ms"
        configs = output / "configs/configs.npz" if robot == 0 else base / "configs.npz"
        target = workspace / f"data/targets/r{robot}"
        expected = reference["robots"][str(robot)]["data_sha256"]
        provenance = {
            "physics_dt": args.physics_dt,
            "recording_dt": args.physics_dt,
            "control_dt": args.control_dt,
            "source": "retained native 500 Hz recording, identified by exact content hashes",
            "expected_sha256": expected,
        }
        if (target / "complete.json").exists():
            dataset = DenseTrajectories(target)
            receipt = dataset.receipts[0]
            for name in ("states", "actions", "index", "configs"):
                extension = "npz" if name == "configs" else "npy"
                if receipt["file_sha256"][f"{name}.{extension}"] != expected[name]:
                    raise ValueError(f"Existing imported r{robot} differs from the retained recording")
        else:
            receipt = import_legacy_dataset(raw, target, configs=configs, provenance=provenance)
        _copy_identical(configs, workspace / f"configs/r{robot}/configs.npz")
        rows[str(robot)] = receipt["file_sha256"]
    if args.source_model:
        _copy_identical(args.source_model.expanduser().resolve(), paths["model"])
    policy = source / "checkpoints/nerd_s0/last.pt"
    if policy.is_file() and args.policy is None:
        _copy_identical(policy, paths["policy"])
    assets = source / "data/g1_tracking"
    if assets.is_dir() and args.assets is None:
        destination = workspace / "assets/g1_tracking"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            if destination.resolve() != assets.resolve():
                raise FileExistsError("Existing asset link points to another source")
        elif not destination.exists():
            destination.symlink_to(assets, target_is_directory=True)
    result = {
        "status": "complete",
        "robots": rows,
        "window_manifests": str((args.source_manifests or HERE / "evidence/windows").resolve()),
        "arrays_modified": False,
        "model_sha256": sha256_file(paths["model"]) if paths["model"].is_file() else None,
    }
    write_json(workspace / "input_source.json", result)
    return result


def prepare(args) -> dict:
    """Prepare or verify the fixed training/development coordinates."""
    from .data import DenseTrajectories, FitCandidates, development_windows, prepare_manifests

    paths = layout(args)
    workspace = paths["workspace"]
    probe = read_json(paths["probe"])
    if probe["clips"] != read_json(HERE / "evidence/clips.json")["clips"]:
        raise ValueError("The 40-clip G1 recipe and its four held-out clips are required")
    clips = [index for index, name in enumerate(probe["clips"]) if name not in HELDOUT_CLIPS]
    manifest_source = args.source_manifests
    if manifest_source is None and (workspace / "input_source.json").exists():
        manifest_source = Path(read_json(workspace / "input_source.json")["window_manifests"])
    result = {}
    for robot in args.robots:
        dataset = DenseTrajectories(
            workspace / f"data/targets/r{robot}", workspace / f"configs/r{robot}/configs.npz", clips=clips
        )
        destination = workspace / f"manifests/r{robot}"
        if (destination / "development.json").exists() or (destination / "fit.json").exists():
            windows, _ = development_windows(dataset, args.window, destination / "development.json")
            fitting = FitCandidates(dataset, args.window, destination / "fit.json", windows)
            result[str(robot)] = {
                "verified_existing": True,
                "development_windows": len(windows),
                "fit_candidates": int(fitting.counts.sum()),
            }
        else:
            kwargs = {}
            if manifest_source:
                kwargs = {
                    "development_manifest": manifest_source / f"r{robot}/development.json",
                    "fit_manifest": manifest_source / f"r{robot}/fit.json",
                }
            result[str(robot)] = prepare_manifests(dataset, destination, W=args.window, robot=robot, **kwargs)
    return result


def train_wm(args) -> dict:
    """Train the baseline and the selected continuation on the same four shards."""
    from .wm_training import train_world_model

    paths = layout(args)
    workspace = paths["workspace"]
    result = {}
    baseline = workspace / "weights/baseline"
    for stage in ("baseline", "continuation"):
        destination = workspace / f"weights/{stage}"
        profile = getattr(args, "robot_profile", None)
        options = {}
        if profile is not None:
            options = {"floor_scale": profile["world_model"]["floor_scale"], "robot_profile": profile}
        result[stage] = train_world_model(
            workspace / "data/wm",
            paths["configs"],
            destination,
            stage=stage,
            init_checkpoint=baseline / "best.pt" if stage == "continuation" else None,
            device=args.device,
            settings=world_model_settings(args, stage),
            **options,
        )
    _copy_identical(workspace / "weights/continuation/best.pt", paths["model"])
    return result


def identify(args) -> dict:
    """Fit each requested robot from Ideal using the frozen world model."""
    from .calibration import identify as fit

    paths = layout(args)
    workspace = paths["workspace"]
    result = {}
    for robot in args.robots:
        result[str(robot)] = fit(
            workspace / f"data/targets/r{robot}",
            workspace / f"configs/r{robot}/configs.npz",
            paths["ideal"],
            workspace / f"manifests/r{robot}/development.json",
            workspace / f"manifests/r{robot}/fit.json",
            workspace / f"fits/r{robot}",
            model=paths["model"],
            device=args.device,
            settings=identification_settings(args),
            robot_profile=getattr(args, "robot_profile", None),
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """Dispatch one non-simulator stage without the outer subprocess launcher."""
    parser = create_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    if getattr(args, "robot_profile", None) and args.robot_profile["robot"]["name"] != "g1":
        parser.error("Other robot profiles must use examples.wm_calibration.run")
    functions = {
        "check": check,
        "import-data": import_data,
        "prepare": prepare,
        "train-wm": train_wm,
        "identify": identify,
    }
    if args.stage == "report":
        from .report import summarize

        result = summarize(
            layout(args)["workspace"],
            args.robots,
            rotations=args.rotations,
            score_control_steps=args.score_control_steps,
            window_control_steps=args.window_control_steps,
        )
    elif args.stage in functions:
        result = functions[args.stage](args)
    else:
        parser.error("Simulator and run stages must use examples.g1_wm_calibration.run")
    if getattr(args, "robot_profile", None):
        from examples.wm_calibration.config import profile_identity

        result["robot_profile"] = profile_identity(args.robot_profile)
        write_json(layout(args)["workspace"] / "stage_receipts" / f"{args.stage}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
