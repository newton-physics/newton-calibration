# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Optional Torch and model dependencies are loaded only at execution boundaries.

"""Fit the frozen world model through the common calibration lifecycle.

The fixed identification protocol produces a last-update candidate. It does not
assess physical identifiability or confer the framework's acceptance status.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .asset import Asset, Environment
from .data import Trace
from .decision import Decision
from .evaluator import Evaluator
from .evidence import Evidence, Experiment
from .optimizer import Optimizer
from .parameters import Parameter, Parameters
from .play import Play
from .rollout import Rollout
from .template import Template
from .tuning import Tuning
from .validator import Validator

_DEFAULTS = {
    "steps": 800,
    "batch_size": 512,
    "window": 32,
    "learning_rate": 0.01,
    "adam_betas": [0.9, 0.999],
    "adam_epsilon": 1e-8,
    "seed": 0,
    "eval_every": 25,
}

# Instances live only for identify(), so immutable model/data need not be
# serialized into the framework's construction identity.
_CONTEXTS: dict[str, _Context] = {}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float_sha256(theta: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(theta, dtype="<f4").tobytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _synchronize(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)


def _settings(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    supplied = dict(overrides or {})
    if supplied.keys() - _DEFAULTS.keys():
        raise ValueError(f"unknown identification settings: {sorted(supplied.keys() - _DEFAULTS.keys())}")
    result = {**_DEFAULTS, **supplied}
    for name in ("steps", "batch_size", "window", "eval_every"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name in ("learning_rate", "adam_epsilon"):
        if not np.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    betas = list(result["adam_betas"])
    if len(betas) != 2 or any(not np.isfinite(beta) or not 0 <= beta < 1 for beta in betas):
        raise ValueError("adam_betas must contain two finite values in [0, 1)")
    result["adam_betas"] = betas
    return result


class _Context:
    def __init__(
        self,
        model: Any,
        data: Any,
        fit: Any,
        windows: np.ndarray,
        device: str,
        settings: dict,
        *,
        loss=None,
        sampler=None,
        start_mapper=None,
    ) -> None:
        self.model, self.data, self.fit = model, data, fit
        self.windows, self.device, self.settings = windows, str(device), settings
        self.loss = loss
        self.sampler, self.start_mapper = sampler, start_mapper

    def sample(self, batch: int, window: int, rng):
        trajectories, starts = self.sampler(self.fit, batch, window, rng)
        trajectories, starts = np.asarray(trajectories), np.asarray(starts)
        if (
            trajectories.shape != (batch,)
            or starts.shape != (batch,)
            or not np.issubdtype(trajectories.dtype, np.integer)
            or not np.issubdtype(starts.dtype, np.integer)
            or np.any(trajectories < 0)
            or np.any(starts < 0)
        ):
            raise ValueError("The sampling adapter must return nonnegative integer trajectory/start vectors")
        return trajectories, starts

    def map_starts(self, trajectories, starts, window):
        mapped = np.asarray(self.start_mapper(self.fit, trajectories, starts, window))
        if mapped.shape != starts.shape or not np.issubdtype(mapped.dtype, np.integer) or np.any(mapped < 0):
            raise ValueError("The sampling adapter must map starts to nonnegative integer source coordinates")
        return mapped

    def evaluate(self, theta: Any) -> float:
        import torch

        values = np.asarray(theta, dtype="<f4")
        candidate = torch.as_tensor(values.copy(), dtype=torch.float32, device=self.device)
        value = self.loss(
            self.model,
            self.data,
            self.windows[:, 0],
            self.windows[:, 1],
            candidate,
            self.device,
            window=self.settings["window"],
        )
        if not np.isfinite(value) or value < 0:
            raise FloatingPointError("invalid development loss")
        return value


class _WMEnvironment(Environment):
    def __init__(self, context: _Context, values: Mapping[str, float], names: tuple[str, ...]) -> None:
        self.context = context
        self.applied_parameters = {name: float(np.float32(values[name])) for name in names}
        self.theta = np.asarray([self.applied_parameters[name] for name in names], dtype=np.float32)

    def run(self, times: np.ndarray, *, seed: int, deadline: float | None) -> Trace:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("development evaluation deadline exceeded")
        value = self.context.evaluate(self.theta)
        # Squared scoring of this scalar is exactly the historical dense loss.
        return Trace(np.asarray(times).copy(), np.asarray([[np.sqrt(value)]], dtype=np.float64))


class _WMAsset(Asset):
    def create_environment(self, template: Template, parameter_values: Mapping, experiment_settings: Mapping):
        return _WMEnvironment(_CONTEXTS[self.config["context"]], parameter_values, tuple(self.baseline_parameters))


class _WMEvaluator(Evaluator):
    def __init__(self, *, sensor_channels: int, denominator: int, window: int):
        super().__init__()
        self.sensor_channels, self.denominator, self.window = sensor_channels, denominator, window

    @property
    def metric_spec(self) -> dict[str, Any]:
        return {
            **super().metric_spec,
            "objective": f"sensor{self.sensor_channels}_normalized_SSE_over_{self.denominator}_sum_{self.window}_steps_mean_windows",
            "trace": "sqrt_of_dense_scalar_loss_against_zero",
            "metrics": ["sqrt_dense_loss", "maximum_aggregate_feature"],
            "repeatability_scope": "fixed_development_scalar_only",
        }


class _WMDecision(Decision):
    def next_action(self, state: Mapping[str, Any], request: Mapping[str, Any]):
        if request["purpose"] == "train":
            state = dict(state)
            reports = dict(state["analysis_reports"])
            reports.pop("identifiability", None)
            state["analysis_reports"] = reports
            if not any(batch["purpose"] == "train" for batch in state["batch_history"]):
                state["best_candidate"] = None
        return super().next_action(state, request)


class _WMTuning(Tuning):
    def sensitivity(self) -> dict[str, Any]:
        self._check_locked()
        report = {"status": "not_assessed", "scope": "fixed identification protocol; no sensitivity analysis"}
        self.state.analysis_reports["sensitivity"] = report
        self._save()
        return report

    def identifiability(self, sensitivity_report: Mapping[str, Any]) -> dict[str, Any]:
        self._check_locked()
        self.parameters.freeze()
        self._parameter_lock = self.parameters.parameter_space_id
        self.state.identity["parameter_space"] = self._parameter_lock
        report = {
            "status": "not_assessed",
            "conclusive": False,
            "raw_dimension": len(self.parameters.names),
            "scope": "fixed identification protocol; no physical identifiability claim",
        }
        self.state.analysis_reports["identifiability"] = report
        self._save()
        return report


class _WMPlay(Play):
    def export_usd(self, comparison: Mapping[str, Any], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.write_text(
            '#usda 1.0\n\ndef Scope "DenseObjective" {\n'
            '    custom string scope = "Scalar dense loss; no robot position traces"\n'
            "    custom bool accepted = false\n}\n",
            encoding="utf-8",
        )
        return path


class _WMAdam(Optimizer):
    """One lifecycle proposal contains the complete prescribed Adam experiment."""

    def __init__(self, context: str, output: str, settings: Mapping[str, Any]) -> None:
        super().__init__(batch_size=1, seed=settings["seed"])
        self.context_key, self.output = context, output
        self.settings = dict(settings)

    def initialize(self, parameters: Parameters) -> None:
        import torch

        super().initialize(parameters)
        self.parameters = parameters
        self.context = _CONTEXTS[self.context_key]
        torch.manual_seed(self.seed)
        self.theta = torch.tensor(
            parameters.baseline, dtype=torch.float32, device=self.context.device, requires_grad=True
        )
        self.adam = torch.optim.Adam(
            [self.theta],
            lr=self.settings["learning_rate"],
            betas=tuple(self.settings["adam_betas"]),
            eps=self.settings["adam_epsilon"],
        )
        self.completed_updates = 0
        self.done = False

    def ask(self, batch_size: int):
        import torch

        if batch_size != 1 or self.done or self._pending is not None:
            raise RuntimeError("the fixed Adam protocol requires one unconsumed proposal")
        out, config, context = Path(self.output), self.settings, self.context
        initial_theta = self.theta.detach().cpu().numpy().astype("<f4")
        np.save(out / "theta_initial.npy", initial_theta)
        initial = context.evaluate(initial_theta)
        best, best_iteration = initial, 0
        np.save(out / "theta_best.npy", initial_theta)
        samples, checkpoints = [], []
        history = [{"iteration": 0, "optimizer_updates": 0, "eval_loss": initial}]

        def checkpoint(iteration: int, value: float) -> None:
            folder = out / "checkpoints" / f"{iteration:04d}"
            folder.mkdir(parents=True)
            np.save(folder / "theta.npy", self.theta.detach().cpu().numpy().astype("<f4"))
            checkpoints.append({"iteration": iteration, "eval_loss": value, "sha256": _sha256(folder / "theta.npy")})
            _write_json(out / "checkpoint_manifest.json", {"checkpoints": checkpoints})

        def backward(trajectories: np.ndarray, starts: np.ndarray) -> float:
            loss = context.loss(
                context.model,
                context.fit,
                trajectories,
                starts,
                self.theta,
                context.device,
                window=config["window"],
                grad=True,
            )
            if not np.isfinite(loss) or self.theta.grad is None or not bool(torch.isfinite(self.theta.grad).all()):
                raise FloatingPointError("invalid dense training loss or theta gradient")
            return loss

        checkpoint(0, initial)
        trajectories, starts = context.sample(config["batch_size"], config["window"], np.random.default_rng(self.seed))
        backward(trajectories, starts)
        self.adam.zero_grad(set_to_none=True)
        _synchronize(context.device)
        if self.adam.state or _float_sha256(self.theta.detach().cpu().numpy()) != _float_sha256(initial_theta):
            raise RuntimeError("gradient warmup changed the initial parameters or Adam state")
        rng = np.random.default_rng(self.seed)
        training_seconds = 0.0
        started_unix, loop_tick = time.time(), time.perf_counter()
        for iteration in range(1, config["steps"] + 1):
            trajectories, starts = context.sample(config["batch_size"], config["window"], rng)
            observed = context.map_starts(trajectories, starts, config["window"])
            sample = {
                "iteration": iteration,
                "batch_sha256": hashlib.sha256(
                    np.column_stack((trajectories, starts)).astype("<i8").tobytes()
                ).hexdigest(),
                "raw_source_sha256": hashlib.sha256(
                    np.column_stack((trajectories, observed)).astype("<i8").tobytes()
                ).hexdigest(),
            }
            samples.append(sample)
            _synchronize(context.device)
            tick = time.perf_counter()
            self.adam.zero_grad(set_to_none=True)
            loss = backward(trajectories, starts)
            self.adam.step()
            with torch.no_grad():
                self.theta.clamp_(-1, 1)
            _synchronize(context.device)
            training_seconds += time.perf_counter() - tick
            self.completed_updates = iteration
            row = {"iteration": iteration, "optimizer_updates": iteration, "loss": loss, **sample}
            if iteration % config["eval_every"] == 0 or iteration == config["steps"]:
                value = context.evaluate(self.theta.detach().cpu().numpy())
                row["eval_loss"] = value
                if value < best:
                    best, best_iteration = value, iteration
                    np.save(out / "theta_best.npy", self.theta.detach().cpu().numpy().astype("<f4"))
                checkpoint(iteration, value)
                _write_json(out / "history.json", [*history, row])
                _write_json(out / "sampling.json", {"samples": samples})
            history.append(row)
        if int(self.adam.state[self.theta]["step"].item()) != config["steps"]:
            raise RuntimeError("Adam update count differs from the fixed protocol")
        last = self.theta.detach().cpu().numpy().astype("<f4")
        if not np.isfinite(last).all():
            raise FloatingPointError("nonfinite final candidate")
        np.save(out / "theta_last.npy", last)
        torch.save(self.adam.state_dict(), out / "optimizer_last.pt")
        _write_json(out / "history.json", history)
        _write_json(out / "sampling.json", {"samples": samples})
        self.receipt = {
            "optimizer_updates": self.completed_updates,
            "last_iteration": self.completed_updates,
            "best_iteration": best_iteration,
            "best_eval_loss": best,
            "initial_eval_loss": initial,
            "final_eval_loss": history[-1]["eval_loss"],
            "started_unix": started_unix,
            "finished_unix": time.time(),
            "training_seconds": training_seconds,
            "total_training_loop_seconds": time.perf_counter() - loop_tick,
            "skipped_non_finite": 0,
        }
        return self._batch(self.parameters.encode(last))

    def tell(self, result: Any) -> None:
        self._accept(result)
        self.done = True

    def diagnostics(self) -> dict[str, Any]:
        return {**super().diagnostics(), "exhausted": self.done, "optimizer_updates": self.completed_updates}

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "settings": self.settings, "optimizer_updates": self.completed_updates}


def fit_world_model_parameters(
    case: Mapping[str, Any],
    out: str | Path,
    *,
    settings: Mapping[str, Any] | None = None,
    device: str = "cuda",
    robot_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit normalized parameters through a frozen differentiable world model.

    Experimental: this function and its adapter mapping may change without a
    deprecation period. The adapter owns the model, data, objective and sampling
    coordinates. The optimizer uses float32 Adam, projects parameters into
    [-1, 1], and exports the last update as an unaccepted candidate.

    Args:
        case: Prepared mapping with model (a Torch module), data, fit, windows
            (integer development coordinates, shape [N, 2]), initial (normalized
            parameter vector), paths (named input files including model),
            data_identity (JSON-serializable recording fingerprints), and optional
            source_paths. Required callbacks are ``dense_loss``, ``sample``, and
            ``map_starts``; their signatures are in the adapter guide. The loss
            returns a finite scalar and performs backward when ``grad=True``.
        out: New output directory; existing directories are never overwritten.
        settings: Optional fixed Adam settings and update budget.
        device: Torch execution device.
        robot_profile: JSON-serializable dimensions, timing, and loss contract.

    Returns:
        Completion receipt for the last-update candidate. Sensitivity and
        identifiability remain unassessed; this does not publish an accepted
        calibrated asset.
    """
    import torch

    profile = json.loads(json.dumps(robot_profile or case.get("robot_profile", {}), allow_nan=False))
    config = _settings({**profile.get("identification", {}), **dict(settings or {})})
    if not profile.get("robot") or not profile.get("timing"):
        raise ValueError("A robot profile must describe the prepared model, dimensions, and timing")
    robot, timing = profile["robot"], profile["timing"]
    for hook in ("dense_loss", "sample", "map_starts"):
        if not callable(case.get(hook)):
            raise ValueError(f"Prepared case must supply a callable {hook} adapter")
    dimensions = {name: robot[name] for name in ("joint_count", "state_dim", "parameter_dim")}
    if any(type(value) is not int for value in dimensions.values()):
        raise ValueError("Robot dimensions must be integers")
    sensor = robot["sensor_channels"]
    sensor_count = int(sensor[0] if isinstance(sensor, (list, tuple)) else sensor)
    denominator = int(robot["loss_denominator"])
    if any(value <= 0 for value in dimensions.values()) or not 0 < sensor_count <= denominator:
        raise ValueError("Robot dimensions and the supervised loss contract must be positive and consistent")
    initial = np.asarray(case["initial"], dtype="<f4")
    if initial.shape != (dimensions["parameter_dim"],) or not np.isfinite(initial).all() or (np.abs(initial) > 1).any():
        raise ValueError("Identification requires a finite, bounded robot-specific Ideal initializer")
    windows = np.asarray(case["windows"])
    expected_windows = profile.get("dataset", {}).get("development_windows", len(windows))
    if windows.shape != (expected_windows, 2) or not np.issubdtype(windows.dtype, np.integer):
        raise ValueError("Prepared development windows differ from the selected robot profile")
    frozen_model, dataset, fitting = case["model"], case["data"], case["fit"]
    if hasattr(frozen_model, "theta_dim") and frozen_model.theta_dim != dimensions["parameter_dim"]:
        raise ValueError("World-model parameter dimension differs from the selected robot")
    if hasattr(frozen_model, "out_norm") and frozen_model.out_norm.var.numel() != denominator:
        raise ValueError("World-model output dimension differs from the selected robot")
    model_timing = getattr(frozen_model, "timing", frozen_model)
    for key in ("physics_dt", "control_dt"):
        actual = getattr(model_timing, key, None)
        if actual is not None and not np.isclose(float(actual), timing[key], rtol=0, atol=1e-12):
            raise ValueError("World-model timing differs from the selected robot profile")
    paths = {name: Path(path).resolve() for name, path in case["paths"].items()}
    if not paths.get("model", Path()).is_file():
        raise ValueError("Prepared case must identify its world-model checkpoint")
    data_identity = case.get("data_identity", getattr(dataset, "data_sha256", None))
    if not data_identity:
        raise ValueError("Prepared case must bind the observed dataset identity")
    profile_identity = {
        name: profile[name]
        for name in ("schema_version", "config_path", "config_sha256", "profile_sha256")
        if name in profile
    }
    profile_identity["robot"] = robot["name"]
    output = Path(out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    inputs = {name: _sha256(path) for name, path in paths.items() if path.is_file()}
    source_paths = [Path(__file__), *(Path(path) for path in case.get("source_paths", []))]
    if profile.get("config_path"):
        source_paths.append(Path(profile["config_path"]))
    source_sha256 = {}
    for path in source_paths:
        name = f"{path.parent.name}/{path.name}"
        digest = _sha256(path)
        if name in source_sha256 and source_sha256[name] != digest:
            raise ValueError("Ambiguous adapter source names in the prepared case")
        source_sha256[name] = digest
    effective = {
        **{name: str(path) for name, path in paths.items()},
        "out": str(output),
        "device": str(device),
        "robot_profile": profile,
        "robot_config": profile_identity,
        **config,
    }
    _write_json(output / "effective_args.json", effective)
    frozen_model.eval()
    for parameter in frozen_model.parameters():
        parameter.requires_grad_(False)
    key = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
    if key in _CONTEXTS:
        raise RuntimeError("duplicate concurrent identification output")
    _CONTEXTS[key] = _Context(
        frozen_model,
        dataset,
        fitting,
        windows,
        str(device),
        config,
        loss=case.get("dense_loss"),
        sampler=case.get("sample"),
        start_mapper=case.get("map_starts"),
    )
    parameters = Parameters(
        [Parameter(f"theta_{index:03d}", (-1.0, 1.0), float(value)) for index, value in enumerate(initial)]
    )
    asset = _WMAsset(
        parameters.as_dict(parameters.baseline),
        config={
            "context": key,
            "input_sha256": inputs,
            "robot_config": profile_identity,
            "dimensions": dimensions,
            "timing": timing,
        },
    )
    optimizer = _WMAdam(key, str(output), config)
    tuning = _WMTuning(
        evidence=Evidence(
            [Experiment("development", "identification", np.zeros((1, 1)))],
            sources={
                "data_sha256": data_identity,
                "source_sha256": source_sha256,
                "robot_config": profile_identity,
                **inputs,
            },
        ),
        asset=asset,
        evaluator=_WMEvaluator(sensor_channels=sensor_count, denominator=denominator, window=config["window"]),
        parameters=parameters,
        rollout=Rollout(parameter_rtol=0, parameter_atol=6e-8),
        optimizer=optimizer,
        decision=_WMDecision(max_trials=1, max_generations=1, max_rollouts=32, max_seconds=1e12, target=0),
        validator=Validator(),
        template=Template(
            numeric_settings={
                "backend": "frozen_world_model",
                "physics_dt": timing["physics_dt"],
                "control_dt": timing["control_dt"],
                "dtype": "float32",
            },
            discretization={"parameter_count": dimensions["parameter_dim"], "window": config["window"]},
            fixed_parameters={},
            experiment_settings={"development": {"seed": config["seed"]}},
            refinements=(),
            qualification_mode="repeatability",
            precision_tolerance=1e-12,
        ),
        play=_WMPlay(),
        workspace=output / "framework",
        orthogonalize=False,
    )
    try:
        result = tuning.run()
        if tuning.state.fatal_error or optimizer.completed_updates != config["steps"] or not optimizer.done:
            raise RuntimeError(tuning.state.fatal_error or "fixed identification protocol did not complete")
        verify_inputs = case.get("verify_unchanged")
        if verify_inputs is None:
            verify_inputs = getattr(fitting, "verify_unchanged", getattr(dataset, "verify_unchanged", None))
        if callable(verify_inputs):
            verify_inputs()
        last = np.load(output / "theta_last.npy", allow_pickle=False)
        values = parameters.as_dict(last)
        candidate_path = asset.export(values, output / "candidate_asset.json")
        reloaded = asset.reload(candidate_path)
        payload = json.loads(candidate_path.read_text())
        restored = np.asarray([reloaded.baseline_parameters[name] for name in parameters.names], dtype="<f4")
        if (
            payload["parameters"] != values
            or dict(reloaded.baseline_parameters) != values
            or not np.array_equal(last, restored)
        ):
            raise RuntimeError("exported and reloaded candidate payload differs from theta_last")
        reloaded.export(reloaded.baseline_parameters, output / "candidate_asset_reloaded.json")
        if _sha256(candidate_path) != _sha256(output / "candidate_asset_reloaded.json"):
            raise RuntimeError("candidate changed after reload and export")
        artifacts = [
            "theta_initial.npy",
            "theta_last.npy",
            "theta_best.npy",
            "optimizer_last.pt",
            "history.json",
            "sampling.json",
            "checkpoint_manifest.json",
            "candidate_asset.json",
            "candidate_asset_reloaded.json",
            "effective_args.json",
        ]
        receipt = {
            "kind": "world_model_parameter_identification",
            "robot": robot["name"],
            "robot_config": profile_identity,
            "dimensions": dimensions,
            "timing": timing,
            "sensor_channels": sensor_count,
            "loss_mean_denominator": denominator,
            "status": "complete",
            "method": "wm",
            "training": config,
            **optimizer.receipt,
            "main_evaluation_theta": "theta_last.npy",
            "secondary_evaluation_theta": "theta_best.npy",
            "world_model_retrained": False,
            "world_model_frozen": True,
            "model_sha256": inputs["model"],
            "input_sha256": inputs,
            "source_sha256": source_sha256,
            "data_sha256": data_identity,
            "initial_float32_sha256": _float_sha256(initial),
            "last_float32_sha256": _float_sha256(last),
            "artifact_sha256": {name: _sha256(output / name) for name in artifacts},
            "framework_acceptance": result.acceptance,
            "framework_run_directory": str(result.run_directory),
            "candidate_accepted": False,
            "candidate_payload_verified": True,
            "sensitivity": "not_assessed",
            "identifiability": "not_assessed",
            "qualification_mode": "repeatability",
            "supervised_reference_steps": case.get("reference_steps"),
            "all_32_steps_supervised": config["window"] == 32 and case.get("reference_steps") == list(range(1, 33)),
            "uses_privileged_window_initial_state": bool(case.get("uses_privileged_window_initial_state", False)),
            "loss_uses_sensor_observables_only": bool(case.get("sensor_observations_only", False)),
            "is_end_to_end_sensor_only": False,
            "early_stopping": False,
            "gradient_clipping": False,
            "prior": "none",
            "noise": "clean",
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        }
        _write_json(output / "fit_receipt.json", receipt)
        _write_json(output / "complete.json", receipt)
        return receipt
    finally:
        _CONTEXTS.pop(key, None)
