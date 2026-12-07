# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Optional Torch and model dependencies are loaded only at execution boundaries.
# ruff: noqa: PLC0415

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

from newton_calibration import (
    Asset,
    Decision,
    Environment,
    Evaluator,
    Evidence,
    Experiment,
    Optimizer,
    Parameter,
    Parameters,
    Play,
    Rollout,
    Template,
    Trace,
    Tuning,
    Validator,
)

from .arguments import IDENTIFICATION as _DEFAULTS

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


def _dense_loss(*args: Any, **kwargs: Any) -> float:
    from .objective import dense_loss

    return dense_loss(*args, **kwargs)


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
    def __init__(self, model: Any, data: Any, fit: Any, windows: np.ndarray, device: str, settings: dict) -> None:
        self.model, self.data, self.fit = model, data, fit
        self.windows, self.device, self.settings = windows, str(device), settings

    def evaluate(self, theta: Any) -> float:
        import torch

        values = np.asarray(theta, dtype="<f4")
        candidate = torch.as_tensor(values.copy(), dtype=torch.float32, device=self.device)
        value = _dense_loss(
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
    @property
    def metric_spec(self) -> dict[str, Any]:
        return {
            **super().metric_spec,
            "objective": "sensor61_normalized_SSE_over_70_sum_32_steps_mean_windows",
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

        from .data import stratified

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
            loss = _dense_loss(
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
        trajectories, starts = stratified(
            context.fit, config["batch_size"], config["window"], np.random.default_rng(self.seed)
        )
        backward(trajectories, starts)
        self.adam.zero_grad(set_to_none=True)
        _synchronize(context.device)
        if self.adam.state or _float_sha256(self.theta.detach().cpu().numpy()) != _float_sha256(initial_theta):
            raise RuntimeError("gradient warmup changed the initial parameters or Adam state")
        rng = np.random.default_rng(self.seed)
        training_seconds = 0.0
        started_unix, loop_tick = time.time(), time.perf_counter()
        for iteration in range(1, config["steps"] + 1):
            trajectories, starts = stratified(context.fit, config["batch_size"], config["window"], rng)
            observed = context.fit.map_starts(trajectories, starts, config["window"])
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


def identify(
    data: str | Path,
    configs: str | Path,
    ideal: str | Path,
    development_manifest: str | Path,
    fit_manifest: str | Path,
    out: str | Path,
    *,
    model: str | Path,
    device: str = "cuda",
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run fixed Adam identification and export the unaccepted last-update candidate."""
    import torch

    from .data import DenseTrajectories, FitCandidates, development_windows
    from .model import load_world_model
    from .parameters import DIM, Ideal

    config = _settings(settings)
    paths = {
        name: Path(value).resolve()
        for name, value in (
            ("data", data),
            ("configs", configs),
            ("ideal", ideal),
            ("development_manifest", development_manifest),
            ("fit_manifest", fit_manifest),
            ("model", model),
        )
    }
    output = Path(out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    manifest = json.loads(paths["development_manifest"].read_text())
    if "identification_clips" not in manifest:
        raise ValueError("development manifest must declare the identification clips")
    from .arguments import HELDOUT_CLIPS

    clip_names = json.loads((Path(__file__).parent / "evidence/clips.json").read_text())["clips"]
    expected_clips = [index for index, name in enumerate(clip_names) if name not in HELDOUT_CLIPS]
    if sorted(manifest["identification_clips"]) != expected_clips:
        raise ValueError("identification must exclude the four fixed held-out motion clips")
    dataset = DenseTrajectories(paths["data"], paths["configs"], clips=manifest["identification_clips"])
    if sorted(dataset.table[:, 2].tolist()) != expected_clips:
        raise ValueError("identification requires exactly one trajectory for each of the 36 fitting clips")
    windows, _ = development_windows(dataset, config["window"], paths["development_manifest"])
    if windows.shape != (288, 2) or len(dataset.table) != 36:
        raise ValueError("fixed identification requires 288 development windows over 36 trajectories")
    if any(np.count_nonzero(windows[:, 0] == index) != 8 for index in range(36)) or np.any(windows[:, 1] % 200):
        raise ValueError("fixed identification requires eight 0.4 s grid windows per trajectory")
    fitting = FitCandidates(dataset, config["window"], paths["fit_manifest"], windows)
    initial = np.asarray(Ideal.load(paths["ideal"]).theta(), dtype="<f4")
    if initial.shape != (DIM,) or DIM != 326 or not np.isfinite(initial).all() or (np.abs(initial) > 1).any():
        raise ValueError("identification requires the finite 326-coordinate float32 Ideal initializer")
    inputs = {name: _sha256(path) for name, path in paths.items() if name != "data"}
    source_sha256 = {
        name: _sha256(Path(__file__).with_name(name))
        for name in ("calibration.py", "data.py", "model.py", "objective.py", "parameters.py")
    }
    effective = {
        **{name: str(path) for name, path in paths.items()},
        "out": str(output),
        "device": str(device),
        **config,
    }
    _write_json(output / "effective_args.json", effective)
    frozen_model = load_world_model(paths["model"], str(device))
    frozen_model.eval()
    for parameter in frozen_model.parameters():
        parameter.requires_grad_(False)
    key = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
    if key in _CONTEXTS or len(_CONTEXTS) >= 4:
        raise RuntimeError("too many concurrent identification contexts or duplicate output")
    _CONTEXTS[key] = _Context(frozen_model, dataset, fitting, windows, str(device), config)
    parameters = Parameters(
        [Parameter(f"theta_{index:03d}", (-1.0, 1.0), float(value)) for index, value in enumerate(initial)]
    )
    asset = _WMAsset(parameters.as_dict(parameters.baseline), config={"context": key, "input_sha256": inputs})
    optimizer = _WMAdam(key, str(output), config)
    tuning = _WMTuning(
        evidence=Evidence(
            [Experiment("development", "identification", np.zeros((1, 1)))],
            sources={"data_sha256": dataset.data_sha256, "source_sha256": source_sha256, **inputs},
        ),
        asset=asset,
        evaluator=_WMEvaluator(),
        parameters=parameters,
        rollout=Rollout(parameter_rtol=0, parameter_atol=6e-8),
        optimizer=optimizer,
        decision=_WMDecision(max_trials=1, max_generations=1, max_rollouts=32, max_seconds=1e12, target=0),
        validator=Validator(),
        template=Template(
            numeric_settings={
                "backend": "frozen_world_model",
                "physics_dt": 0.002,
                "control_dt": 0.02,
                "dtype": "float32",
            },
            discretization={"parameter_count": DIM, "window": config["window"]},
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
            "kind": "G1_frozen_WM_dense500_2ms_fit",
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
            "data_sha256": dataset.data_sha256,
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
            "all_32_steps_supervised": config["window"] == 32,
            "uses_privileged_window_initial_state": True,
            "loss_uses_sensor61_only": True,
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
