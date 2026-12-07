# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Execute the Go2 adapter for the configurable frozen-WM workflow.

Optional simulation and learning dependencies load only in their stages. Target
parameters are opened only by collection and final truth evaluation.
"""

# Optional runtimes load only at execution boundaries.
# ruff: noqa: PLC0415

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_REPOSITORY = Path(__file__).resolve().parents[2]
_PACKAGE = "examples.go2_wm_calibration"


def default_profile() -> dict:
    """Return the bundled Go2 recipe for compact adapter configurations."""
    return json.loads((Path(__file__).parents[1] / "wm_calibration/configs/go2.json").read_text())


def validate_profile(profile) -> None:
    """Validate Go2 morphology and native data/model sampling contracts."""
    expected = {
        "name": "go2",
        "joint_count": 12,
        "state_dim": 37,
        "parameter_dim": 139,
        "sensor_channels": [27, 36],
        "loss_denominator": 36,
    }
    if any(profile["robot"].get(key) != value for key, value in expected.items()):
        raise ValueError("Go2 profile requires joints12/state37/theta139/sensor27-over36")
    if profile["timing"] != {"physics_dt": 0.002, "control_dt": 0.02}:
        raise ValueError("Go2 physics/recording must be 0.002 s and control must be 0.02 s")
    dataset = profile["dataset"]
    if dataset["count"] != 5 or dataset["robots"] != list(range(5)) or dataset["train_offsets"] != [0, 1, 2, 3]:
        raise ValueError("Go2 requires five robots and four WM data offsets")
    if dataset["development_windows"] != 288:
        raise ValueError("Go2 requires 288 globally disjoint development windows")
    if profile["evaluation"]["rotations"] != 3:
        raise ValueError("Go2 evaluation requires three fixed rotations")


def layout(args) -> dict:
    """Resolve the adapter's portable workspace paths."""
    root = Path(args.workspace).expanduser().resolve()
    return {
        "workspace": root,
        "ideal": root / "inputs/ideal.json",
        "prepared": root / "inputs/prepared",
        "protocol": root / "inputs/prepared/protocol.json",
        "policy": Path(args.policy).expanduser().resolve() if args.policy else root / "inputs/policy.pt",
        "model": Path(args.model).expanduser().resolve() if args.model else root / "weights/world_model.pt",
        "target": root / "inputs/target_data",
        "wm": root / "inputs/wm_data",
        "assets": Path(args.assets).expanduser().resolve() if args.assets else None,
        "manifests": root / "manifests",
        "fits": root / "fits",
        "evaluation": root / "evaluations",
    }


def commands(stage, args, profile) -> list[list[str]]:
    """Build the actual stage command without creating files or processes."""
    from examples.wm_calibration.config import runtime_options

    if profile["robot"]["name"] != "go2":
        raise ValueError("Go2 workflow requires robot.name=go2")
    return [
        [
            str(Path(args.runtime_python).expanduser().absolute()),
            "-m",
            _PACKAGE + ".workflow",
            stage,
            *runtime_options(args),
        ]
    ]


def runtime_environment(args=None, profile=None) -> dict:
    """Expose Go2 modules without activating the Isaac Lab G1 overlay."""
    environment = dict(os.environ)
    overlay = (_REPOSITORY / "examples/g1_wm_calibration/runtime").resolve()
    entries = [str(_REPOSITORY)]
    entries.extend(
        entry
        for entry in environment.get("PYTHONPATH", "").split(os.pathsep)
        if entry and Path(entry).expanduser().resolve() != overlay
    )
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(entries))
    environment.pop("G1_WM_RUNTIME_OVERLAY", None)
    return environment


def execute(stage, args, profile):
    """Run a stage with the selected interpreter and retain its exit evidence."""
    results = []
    for index, command in enumerate(commands(stage, args, profile)):
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        logs = layout(args)["workspace"] / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stem = f"{stage}-{time.time_ns()}-{index}"
        started = time.time()
        with (logs / f"{stem}.log").open("w") as stream:
            process = subprocess.Popen(
                command,
                cwd=args.runtime_root or _REPOSITORY,
                env=runtime_environment(),
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                returncode = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        from examples.wm_calibration.config import profile_identity

        from .data import atomic_json

        receipt = {
            "argv": command,
            "started_unix": started,
            "duration_seconds": time.time() - started,
            "returncode": returncode,
            "robot_profile": profile_identity(profile),
        }
        atomic_json(logs / f"{stem}.json", receipt)
        if returncode:
            print((logs / f"{stem}.log").read_text()[-12000:], file=sys.stderr)
            raise subprocess.CalledProcessError(returncode, command)
        results.append(receipt)
    return results


def _require_timing(data, profile):
    import numpy as np

    for name in ("physics_dt", "control_dt"):
        if not np.isclose(getattr(data, name), profile["timing"][name], rtol=0, atol=1e-12):
            raise ValueError(
                f"Go2 {name} differs from selected 500 Hz profile; 200 Hz artifacts require recollection/retraining"
            )


def dense_loss(model, data, trajectories, starts, theta, device, *, window=32, grad=False, chunk=512):
    """Compute the 27/36 sensor window sum with one batch denominator."""
    import torch

    from .objectives import SENSOR_OBSERVABLE, trajectory_errors

    if not len(trajectories) or chunk < 1:
        raise ValueError("A nonempty window batch and positive chunk are required")
    total = 0.0
    with torch.set_grad_enabled(grad):
        for first in range(0, len(trajectories), chunk):
            states, actions, _ = data.gather(trajectories[first : first + chunk], starts[first : first + chunk], window)
            states = torch.from_numpy(states).to(device)
            actions = torch.from_numpy(actions).to(device)
            predictions = model.rollout(states[:, 0], actions, theta.expand(len(states), -1))
            values = trajectory_errors(model, predictions, states[:, 1:], objective=SENSOR_OBSERVABLE).sum(1)
            if grad:
                (values.sum() / len(trajectories)).backward()
            total += float(values.detach().sum())
    result = total / len(trajectories)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite Go2 SysID objective")
    return result


def _map_starts(fit, trajectories, starts, window):
    return fit.map_starts(trajectories, starts, window)


def calibration_inputs(data, ideal, model, split_manifest, robot, device, settings, profile):
    """Prepare a frozen observed-data case for the shared calibration lifecycle."""
    import numpy as np

    from .data import Trajectories
    from .fit import FrozenSplit, stratified
    from .params import DIM, Ideal
    from .wm import assert_model_timing, load_world_model

    observed = Trajectories(data, robot_ids=[str(robot)], load_theta=False, verify_files=True)
    if observed.manifest["kind"] != "target" or not len(observed.table):
        raise ValueError("Go2 identification requires nonempty observed target trajectories")
    _require_timing(observed, profile)
    fitting = FrozenSplit(observed, split_manifest, settings["window"])
    if len(fitting.development) != profile["dataset"]["development_windows"]:
        raise ValueError("Go2 development count differs from selected profile")
    frozen = load_world_model(model, device, **profile["timing"])
    _require_timing(frozen, profile)
    assert_model_timing(frozen, observed)
    if frozen.theta_dim != DIM or frozen.out_norm.var.numel() != 36:
        raise ValueError("Go2 checkpoint must have theta139 and output36")
    if not np.isclose(frozen.floor_scale, profile["world_model"]["floor_scale"], rtol=0, atol=1e-12):
        raise ValueError("Checkpoint output floor differs from selected profile")
    frozen.eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    identity = {
        "corpus_sha256": observed.corpus_sha256,
        "table_sha256": observed.table_sha256,
        "protocol_sha256": observed.protocol_sha256,
        "robot_id": str(robot),
        "episode_ids": [episode["episode_id"] for episode in observed.episodes],
        **observed.timing,
    }
    return {
        "model": frozen,
        "data": observed,
        "fit": fitting,
        "windows": fitting.development,
        "initial": Ideal.load(ideal).theta().astype(np.float32),
        "paths": {
            "data_manifest": Path(data) / "manifest.json",
            "ideal": Path(ideal),
            "model": Path(model),
            "split_manifest": Path(split_manifest),
        },
        "dense_loss": dense_loss,
        "sample": stratified,
        "map_starts": _map_starts,
        "uses_privileged_window_initial_state": True,
        "sensor_observations_only": True,
        "reference_steps": list(range(1, settings["window"] + 1)),
        "data_identity": identity,
        "source_paths": sorted(Path(__file__).parent.glob("*.py")),
    }


def _copy_identical(source, destination):
    from .data import sha256_file

    source, destination = Path(source), Path(destination)
    if destination.exists():
        if not source.is_file() or sha256_file(source) != sha256_file(destination):
            raise FileExistsError(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _link_directory(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    if not source.is_dir():
        raise FileNotFoundError(source)
    if destination.exists():
        if destination.resolve() != source:
            raise FileExistsError(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=True)


def _check(args, profile):
    from .data import atomic_json, sha256_file

    manifest_path = _REPOSITORY / "examples/wm_calibration/runtime.json"
    manifest = json.loads(manifest_path.read_text())
    packages = {}
    for name in ("torch", "numpy", "newton", "warp-lang", "mujoco", "mujoco-warp", "nvidia-physicsnemo"):
        actual = importlib.metadata.version(name)
        expected = manifest["packages"][name]["version"]
        if actual.split("+")[0] != expected.split("+")[0]:
            raise ValueError(f"{name}: expected {expected}, found {actual}")
        packages[name] = actual
    module = importlib.import_module("physicsnemo_robotics.models.parallel_nerd.model")
    source_root = Path(module.__file__).resolve().parents[3]
    for relative, expected in manifest["physicsnemo_robotics"]["module_sha256"].items():
        if sha256_file(source_root / relative) != expected:
            raise ValueError(f"ParallelNeRD source differs from pinned dependency: {relative}")
    result = {
        "status": "complete",
        "robot": "go2",
        "packages": packages,
        "timing": profile["timing"],
        "runtime_manifest_sha256": sha256_file(manifest_path),
    }
    atomic_json(layout(args)["workspace"] / "runtime_check.json", result)
    return result


def _import_data(args, profile):
    from .data import Trajectories, atomic_json
    from .wm import load_world_model

    if args.source_workspace is None:
        raise ValueError("import-data requires source_workspace")
    source, paths = Path(args.source_workspace).resolve(), layout(args)
    # Accept only the observable, versioned corpus format. No resampling can
    # turn a 200 Hz learned transition into the selected 500 Hz transition.
    target = source / "inputs/target_data"
    observed = Trajectories(target, load_theta=False, verify_files=True)
    _require_timing(observed, profile)
    checkpoint = Path(args.source_model) if args.source_model else source / "weights/world_model.pt"
    frozen = load_world_model(checkpoint, "cpu", **profile["timing"])
    _require_timing(frozen, profile)
    _link_directory(target, paths["target"])
    for relative in ("inputs/prepared", "inputs/wm_data"):
        if (source / relative).is_dir():
            _link_directory(source / relative, paths["workspace"] / relative)
    for relative in ("ideal.json", "layout.json", "policy.pt", "policy.json"):
        if relative != "layout.json" or (source / "inputs" / relative).exists():
            _copy_identical(source / "inputs" / relative, paths["workspace"] / "inputs" / relative)
    _copy_identical(checkpoint, paths["model"])
    result = {
        "status": "complete",
        "robot": "go2",
        "corpus_sha256": observed.corpus_sha256,
        "timing": profile["timing"],
        "arrays_modified": False,
    }
    atomic_json(paths["workspace"] / "input_source.json", result)
    return result


def _probe(args, profile):
    paths = layout(args)
    command = [
        sys.executable,
        "-m",
        _PACKAGE + ".probe",
        "--out",
        str(paths["workspace"] / "inputs"),
        "--device",
        args.device,
        "--physics-dt",
        str(profile["timing"]["physics_dt"]),
        "--control-dt",
        str(profile["timing"]["control_dt"]),
    ]
    if paths["assets"]:
        command.extend(("--assets", str(paths["assets"])))
    subprocess.run(command, check=True, env=runtime_environment(), cwd=_REPOSITORY)
    result = json.loads((paths["workspace"] / "inputs/checks.json").read_text())
    from .data import atomic_json

    atomic_json(paths["workspace"] / "inputs/probe.json", result)
    return result


def _configs(args, profile):
    from .prepare import prepare

    paths = layout(args)
    if not paths["ideal"].is_file():
        raise FileNotFoundError("Run probe to read the nominal Go2 asset before configs")
    if not paths["policy"].is_file():
        # Import the frozen policy in the selected runtime using its normal CLI.
        command = [
            sys.executable,
            "-m",
            _PACKAGE + ".import_policy",
            "--ideal",
            str(paths["ideal"]),
            "--out",
            str(paths["policy"].parent),
        ]
        if paths["policy"].name != "policy.pt":
            raise ValueError("A supplied policy must already exist with its adjacent JSON contract")
        if paths["assets"]:
            command.extend(("--assets", str(paths["assets"])))
        subprocess.run(command, check=True, env=runtime_environment(), cwd=_REPOSITORY)
    if paths["protocol"].is_file():
        protocol = json.loads(paths["protocol"].read_text())
        if protocol.get("physics_dt_s") != profile["timing"]["physics_dt"]:
            raise ValueError("Existing prepared Go2 experiment has incompatible physics timing")
        return {"status": "verified_existing", "protocol": str(paths["protocol"])}
    return prepare(
        SimpleNamespace(
            out=paths["prepared"],
            ideal=paths["ideal"],
            policy=paths["policy"],
            seed=args.seed,
            wm_shards=1,
            pilot=False,
            robot_profile=profile,
            **profile["timing"],
        )
    )


def _collect(args, profile, kind):
    from .collection import collect_plan, load_configs, verify_prepared_inputs
    from .data import atomic_json, canonical_sha256, runtime_signature, sha256_file, source_identity
    from .policy import load_policy
    from .sim import Go2Sim

    paths = layout(args)
    prepared = paths["prepared"]
    config = prepared / ("configs/wm_configs.npz" if kind == "wm" else "private/target_configs.npz")
    plan = prepared / ("plans/wm_shard_0.json" if kind == "wm" else "plans/targets.json")
    experiment, plans = verify_prepared_inputs(
        paths["protocol"], plan, config, paths["policy"], kind=kind, **profile["timing"]
    )
    theta, config_ids = load_configs(config)
    if kind == "target":
        plans = [row for row in plans if int(row["metadata"]["robot_id"]) in args.robots]
    policy = load_policy(paths["policy"], args.device)
    protocol = {
        "experiment": experiment,
        "experiment_protocol_sha256": canonical_sha256(experiment),
        "collection_plan_sha256": sha256_file(plan),
        "formal": True,
        "policy_sha256": sha256_file(paths["policy"]),
        "policy_contract": policy.contract,
        "source_identity": source_identity(),
        "runtime": runtime_signature(),
        "config_generation_sha256": sha256_file(config),
    }
    from .data import timing_metadata

    protocol.update(timing_metadata(**profile["timing"]))
    destination = paths["wm" if kind == "wm" else "target"]
    sim = Go2Sim(
        num_envs=64 if args.device.startswith("cuda") else 1,
        device=args.device,
        asset_root=paths["assets"],
        **profile["timing"],
    )
    try:
        result = collect_plan(
            sim,
            policy,
            plans,
            theta,
            config_ids,
            destination,
            kind=kind,
            protocol=protocol,
            verify_inputs=lambda: verify_prepared_inputs(
                paths["protocol"],
                plan,
                config,
                paths["policy"],
                kind=kind,
                **profile["timing"],
                expected_protocol_sha256=protocol["experiment_protocol_sha256"],
            ),
        )
        atomic_json(destination / "complete.json", {"status": "complete", "morphology": "go2", **result})
        return result
    finally:
        sim.close()


def _prepare(args, profile):
    from .data import Trajectories
    from .fit import FrozenSplit, freeze_splits, heldout_commands

    paths, result = layout(args), {}
    for robot in args.robots:
        observed = Trajectories(paths["target"], robot_ids=[str(robot)], load_theta=False, verify_files=True)
        _require_timing(observed, profile)
        if observed.manifest["kind"] != "target":
            raise ValueError("Splits require observable target data")
        destination = paths["manifests"] / f"robot_{robot}.json"
        if not destination.exists():
            source = Path(args.source_manifests) / destination.name if args.source_manifests else None
            if source is not None:
                _copy_identical(source, destination)
            else:
                freeze_splits(
                    observed,
                    destination,
                    heldout_command_ids=heldout_commands(observed),
                    W=args.window,
                    dev_count=profile["dataset"]["development_windows"],
                    seed=args.seed,
                    scope={"robot_id": str(robot)},
                )
        frozen = FrozenSplit(observed, destination, args.window)
        result[str(robot)] = {
            "development_windows": len(frozen.development),
            "fit_candidates": int(frozen.counts.sum()),
            "split_sha256": frozen.sha256,
        }
    return result


def _train(args, profile):
    from .training import train

    paths, results = layout(args), {}
    for phase in ("baseline", "continuation"):
        destination = paths["workspace"] / "weights" / phase
        complete = destination / "complete.json"
        if complete.exists():
            from .data import sha256_file

            previous = json.loads(complete.read_text())
            if previous.get("status") != "complete" or previous.get("best_sha256") != sha256_file(
                destination / "best.pt"
            ):
                raise ValueError("Existing WM completion/checkpoint binding is invalid")
            run_path = destination / "run.json"
            if previous.get("run_sha256") != sha256_file(run_path):
                raise ValueError("Existing WM completion/run binding is invalid")
            recorded_run = json.loads(run_path.read_text())
            recorded = recorded_run["settings"]
            if any(recorded.get(key) != value for key, value in profile["world_model"][phase].items()):
                raise ValueError("Existing WM run uses different selected training settings")
            if profile["world_model"][phase].get("fixed_steps", False):
                updates = profile["world_model"][phase]["max_updates"]
                if (
                    previous.get("fixed_steps") is not True
                    or previous.get("early_stopping") is not False
                    or any(
                        previous.get(key) != updates
                        for key in ("requested_updates", "completed_updates", "optimizer_updates")
                    )
                ):
                    raise ValueError("Existing WM run did not complete the selected fixed update count")
            if phase == "continuation":
                source = recorded_run.get("initial_checkpoint")
                baseline = paths["workspace"] / "weights/baseline"
                if not isinstance(source, dict) or (
                    source.get("sha256") != sha256_file(baseline / "best.pt")
                    or source.get("receipt_sha256") != sha256_file(baseline / "complete.json")
                ):
                    raise ValueError("Existing WM continuation belongs to a different selected baseline")
            from .wm import load_world_model

            restored = load_world_model(destination / "best.pt", "cpu", **profile["timing"])
            if restored.floor_scale != profile["world_model"]["floor_scale"]:
                raise ValueError("Existing WM checkpoint uses a different output floor")
            if previous.get("data_corpus_sha256") != sha256_file(paths["wm"] / "manifest.json"):
                raise ValueError("Existing WM completion belongs to another corpus")
            results[phase] = previous
            continue
        results[phase] = train(
            data=paths["wm"],
            out=destination,
            profile=profile,
            device=args.device,
            init_checkpoint=paths["workspace"] / "weights/baseline/best.pt" if phase == "continuation" else None,
        )
    _copy_identical(paths["workspace"] / "weights/continuation/best.pt", paths["model"])
    return results


def _identify(args, profile):
    from newton_calibration.world_model import fit_world_model_parameters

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

    paths = layout(args)
    return run_evaluation(
        protocol=paths["protocol"],
        corpus=paths["target"],
        ideal=paths["ideal"],
        private_configs=paths["prepared"] / "private/target_configs.npz",
        fits=paths["fits"],
        out=paths["evaluation"],
        assets=paths["assets"],
        policy=paths["policy"],
        model=paths["model"],
        device=args.device,
        robot_ids=args.robots,
        rotations=range(args.rotations),
        window_control_steps=args.window_control_steps,
        score_control_steps=args.score_control_steps,
        robot_profile=profile,
    )


def _report(args, profile):
    import html

    from .data import atomic_json

    paths = layout(args)
    files = sorted(paths["evaluation"].glob("*.json"))
    if not files:
        raise FileNotFoundError("Run evaluate before report")
    results = {path.name: json.loads(path.read_text()) for path in files}
    report = paths["workspace"] / "reports"
    report.mkdir(parents=True, exist_ok=True)
    atomic_json(report / "results.json", {"robot": "go2", "timing": profile["timing"], "evaluation": results})
    content = html.escape(json.dumps(results, indent=2))
    (report / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Go2 WM calibration</title>"
        "<h1>Go2 world-model calibration</h1><p>Ideal, WM, and truth Newton replay.</p>"
        f"<pre>{content}</pre>"
    )
    return {"status": "complete", "report": str(report / "index.html")}


def run_stage(stage, args, profile):
    """Execute one stage inside the scientific runtime."""
    if profile["robot"]["name"] != "go2" or profile["timing"] != {"physics_dt": 0.002, "control_dt": 0.02}:
        raise ValueError("The Go2 backend requires its 500 Hz robot profile")
    functions = {
        "check": _check,
        "import-data": _import_data,
        "probe": _probe,
        "configs": _configs,
        "prepare": _prepare,
        "train-wm": _train,
        "identify": _identify,
        "evaluate": _evaluate,
        "report": _report,
    }
    if stage in ("collect-target", "collect-wm"):
        return _collect(args, profile, "target" if stage == "collect-target" else "wm")
    try:
        function = functions[stage]
    except KeyError as error:
        raise ValueError(f"Unknown Go2 stage {stage!r}") from error
    return function(args, profile)


def main(argv=None) -> int:
    """Run a Go2 stage through the common profile-aware CLI."""
    from examples.wm_calibration.run import parse_args

    args, profile = parse_args(argv)
    if args.dry_run:
        for command in commands(args.stage, args, profile):
            print(shlex.join(command))
        return 0
    result = run_stage(args.stage, args, profile)
    from .data import atomic_json

    atomic_json(
        layout(args)["workspace"] / "stage_receipts" / f"{args.stage}-{time.time_ns()}.json",
        {"stage": args.stage, "robot": "go2", "result": result},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
