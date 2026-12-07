# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Adapt fixed-base Franka FR3 collection, learning and replay to the shared CLI."""

# ruff: noqa: PLC0415 -- Keep optional scientific imports at stage boundaries.

from __future__ import annotations

import hashlib
import html
import importlib
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[2]
_PACKAGE = "examples.franka_wm_calibration"


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def default_profile() -> dict:
    """Read the Franka example without loading Torch or a simulator."""
    return json.loads((_REPOSITORY / "examples/wm_calibration/configs/franka.json").read_text())


def validate_profile(profile) -> None:
    """Require the seven-axis fixed-base Franka encoder state/loss contract."""
    expected = {
        "name": "franka",
        "joint_count": 7,
        "state_dim": 14,
        "parameter_dim": 77,
        "sensor_channels": [14, 14],
        "loss_denominator": 14,
    }
    if profile["robot"] != expected:
        raise ValueError("Franka FR3 requires joints7/state14/theta77/encoder14 loss")
    if profile["timing"] != {"physics_dt": 0.002, "control_dt": 0.02}:
        raise ValueError("Franka requires 2 ms physics/recording and 20 ms controls")
    options = profile.get("adapter_options", {})
    allowed = {
        "smoke",
        "wm_train_configs",
        "wm_dev_configs",
        "wm_episodes_per_config",
        "target_configs",
        "target_fit_episodes",
        "target_heldout_episodes",
        "duration_s",
        "seed",
    }
    if options.keys() - allowed or not isinstance(options.get("smoke", False), bool):
        raise ValueError("Unknown Franka adapter options or non-boolean smoke marker")
    dataset = profile["dataset"]
    if dataset["robots"] != list(range(dataset["count"])):
        raise ValueError("Franka configuration IDs must be contiguous from zero")
    if not options.get("smoke", False):
        if dataset["count"] != 5 or dataset["development_windows"] != 288:
            raise ValueError("Full Franka runs require five configurations and 288 development windows")
        if any(key in options for key in allowed - {"smoke", "seed"}):
            raise ValueError("Reduced Franka collection settings require adapter_options.smoke=true")
    if profile["evaluation"]["rotations"] != 3 or dataset["train_offsets"] != [0, 1, 2, 3]:
        raise ValueError("Franka uses four WM episodes per configuration and three replay rotations")


def layout(args) -> dict:
    """Resolve all Franka inputs and generated outputs under one workspace."""
    root = Path(args.workspace).expanduser().resolve()
    return {
        "workspace": root,
        "ideal": root / "inputs/ideal.json",
        "prepared": root / "inputs/prepared",
        "protocol": root / "inputs/prepared/protocol.json",
        "wm": root / "inputs/wm_data",
        "target": root / "inputs/target_data",
        "model": Path(args.model).expanduser().resolve() if args.model else root / "weights/world_model.pt",
        "fits": root / "fits",
        "manifests": root / "manifests",
        "evaluations": root / "evaluations",
        "assets": Path(args.assets).expanduser().resolve() if args.assets else None,
    }


def commands(stage, args, profile):
    """Build the same selected-runtime command for dry runs and execution."""
    from examples.wm_calibration.config import runtime_options

    validate_profile(profile)
    return [
        [
            str(Path(args.runtime_python).expanduser().absolute()),
            "-m",
            _PACKAGE + ".workflow",
            stage,
            *runtime_options(args),
        ]
    ]


def runtime_environment(args=None, profile=None):
    """Expose Franka independently of the G1 Isaac Lab overlay."""
    environment = dict(os.environ)
    overlay = (_REPOSITORY / "examples/g1_wm_calibration/runtime").resolve()
    entries = [
        str(_REPOSITORY),
        *(p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != overlay),
    ]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(entries))
    environment.pop("G1_WM_RUNTIME_OVERLAY", None)
    return environment


def execute(stage, args, profile):
    """Execute a stage and retain its exact command, exit status and duration."""
    from examples.wm_calibration.config import profile_identity

    for index, command in enumerate(commands(stage, args, profile)):
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        logs = layout(args)["workspace"] / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stem = f"{stage}-{time.time_ns()}-{index}"
        started = time.time()
        with (logs / f"{stem}.log").open("x") as stream:
            process = subprocess.Popen(
                command,
                cwd=args.runtime_root or _REPOSITORY,
                env=runtime_environment(),
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        _write(
            logs / f"{stem}.json",
            {
                "argv": command,
                "returncode": code,
                "started_unix": started,
                "duration_seconds": time.time() - started,
                "robot_profile": profile_identity(profile),
            },
        )
        if code:
            print((logs / f"{stem}.log").read_text()[-12000:], file=sys.stderr)
            raise subprocess.CalledProcessError(code, command)


def _check(args, profile):
    manifest = json.loads((_REPOSITORY / "examples/wm_calibration/runtime.json").read_text())
    versions = {}
    for name, entry in manifest["packages"].items():
        version = importlib.metadata.version(name)
        if version.split("+")[0] != entry["version"].split("+")[0]:
            raise ValueError(f"{name}: require {entry['version']}, found {version}")
        versions[name] = version
    module = importlib.import_module("physicsnemo_robotics.models.parallel_nerd.model")
    source = Path(module.__file__).resolve().parents[3]
    for name, expected in manifest["physicsnemo_robotics"]["module_sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"ParallelNeRD source differs from the pinned runtime: {name}")
    result = {"status": "complete", "robot": "franka", "packages": versions, "timing": profile["timing"]}
    _write(layout(args)["workspace"] / "runtime_check.json", result)
    return result


def _probe(args, profile):
    from .sim import FrankaSim

    paths = layout(args)
    if paths["ideal"].exists():
        raise FileExistsError(paths["ideal"])
    with_sim = FrankaSim(
        num_envs=1,
        device=args.device,
        metadata_dir=paths["ideal"].parent,
        asset_root=paths["assets"],
        **profile["timing"],
    )
    try:
        return {"status": "complete", "robot": "franka", "robot_model": "Franka Research 3", **with_sim.metadata()}
    finally:
        with_sim.close()


def _configs(args, profile):
    from .protocol import prepare

    paths = layout(args)
    options = dict(profile.get("adapter_options", {}))
    smoke = options.pop("smoke", False)
    options.setdefault("target_configs", profile["dataset"]["count"])
    return prepare(paths["ideal"], paths["prepared"], smoke=smoke, options=options)


def _collect(args, profile, kind):
    from .collection import collect

    paths = layout(args)
    return collect(
        protocol=paths["protocol"],
        ideal=paths["ideal"],
        kind=kind,
        out=paths["target" if kind == "target" else "wm"],
        device=args.device,
        assets=paths["assets"],
        smoke=profile.get("adapter_options", {}).get("smoke", False),
    )


def _train(args, profile):
    from .data import sha256_file
    from .training import train

    paths = layout(args)
    destination = paths["workspace"] / "weights/training"
    if paths["model"].exists():
        raise FileExistsError(paths["model"])
    result = train(
        data=paths["wm"],
        out=destination,
        profile=profile,
        device=args.device,
        smoke=profile.get("adapter_options", {}).get("smoke", False),
    )
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(destination / "best.pt", paths["model"])
    if sha256_file(paths["model"]) != result["best_sha256"]:
        raise ValueError("Franka exported model differs from its training checkpoint")
    return result


def _prepare(args, profile):
    from .data import Trajectories
    from .fit import FrozenSplit, freeze_split

    paths, result = layout(args), {}
    for robot in args.robots:
        data = Trajectories(paths["target"], robot_ids=[str(robot)], load_theta=False, verify_files=True)
        path = paths["manifests"] / f"robot_{robot}.json"
        if not path.exists():
            freeze_split(
                data,
                path,
                window=args.window,
                development_count=profile["dataset"]["development_windows"],
                seed=args.seed,
            )
        split = FrozenSplit(data, path, args.window)
        result[str(robot)] = {"development_windows": len(split.development), "fit_windows": int(split.counts.sum())}
    return result


def _identify(args, profile):
    from newton_calibration.world_model import fit_world_model_parameters

    from .fit import calibration_inputs

    paths, result = layout(args), {}
    for robot in args.robots:
        case = calibration_inputs(
            paths["target"],
            paths["ideal"],
            paths["model"],
            paths["manifests"] / f"robot_{robot}.json",
            robot,
            args.device,
            profile["identification"],
            profile,
        )
        result[str(robot)] = fit_world_model_parameters(
            case,
            paths["fits"] / f"robot_{robot}",
            settings=profile["identification"],
            device=args.device,
            robot_profile=profile,
        )
    return result


def _evaluate(args, profile):
    from .evaluation import run_evaluation

    return run_evaluation(layout(args), robot_ids=args.robots, profile=profile, device=args.device)


def _report(args, profile):
    paths = layout(args)
    results = json.loads((paths["evaluations"] / "results.json").read_text())
    directory = paths["workspace"] / "reports"
    _write(directory / "results.json", results)
    (directory / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Franka WM calibration</title>"
        "<h1>Franka FR3 world-model calibration</h1><pre>" + html.escape(json.dumps(results, indent=2)) + "</pre>"
    )
    return results


def _import(args, profile):
    from .data import Trajectories
    from .wm import load_world_model

    if args.source_workspace is None:
        raise ValueError("Franka import-data requires --source-workspace")
    source, paths = Path(args.source_workspace).resolve(), layout(args)
    for relative in ["inputs/ideal.json", "inputs/prepared", "inputs/target_data"]:
        original, destination = source / relative, paths["workspace"] / relative
        if not original.exists():
            raise FileNotFoundError(original)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            destination.symlink_to(original, target_is_directory=True)
        else:
            shutil.copy2(original, destination)
    data = Trajectories(paths["target"], load_theta=False, verify_files=True)
    if (data.physics_dt, data.control_dt) != (profile["timing"]["physics_dt"], profile["timing"]["control_dt"]):
        raise ValueError("Imported Franka data rates differ")
    model = args.source_model or source / "weights/world_model.pt"
    load_world_model(model, "cpu", **profile["timing"])
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    if paths["model"].exists():
        raise FileExistsError(paths["model"])
    shutil.copy2(model, paths["model"])
    return {"status": "complete", "data_sha256": data.data_sha256}


def run_stage(stage, args, profile):
    """Execute one Franka stage inside the selected scientific runtime."""
    validate_profile(profile)
    if stage in ("collect-target", "collect-wm"):
        return _collect(args, profile, "target" if stage == "collect-target" else "wm")
    functions = {
        "check": _check,
        "probe": _probe,
        "configs": _configs,
        "train-wm": _train,
        "prepare": _prepare,
        "identify": _identify,
        "evaluate": _evaluate,
        "report": _report,
        "import-data": _import,
    }
    return functions[stage](args, profile)


def main(argv=None):
    """Parse shared arguments before running a single adapter-owned stage."""
    from examples.wm_calibration.run import parse_args

    args, profile = parse_args(argv)
    result = run_stage(args.stage, args, profile)
    _write(layout(args)["workspace"] / "stage_receipts" / f"{args.stage}-{time.time_ns()}.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
