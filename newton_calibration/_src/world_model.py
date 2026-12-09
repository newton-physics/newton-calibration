# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Optional Torch and model dependencies are loaded only at execution boundaries.

"""Fit parameters through a frozen differentiable world model via ``Tuning``.

This module is independent of robot morphology, state representation, and
simulator backend. The caller supplies a frozen world model, observed dataset,
initial parameter vector, and sampling/loss callbacks (or defaults to
:func:`dense_world_model_loss` and identity start mapping).
"""

from __future__ import annotations

import hashlib
import inspect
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
from .world_model_network import dense_world_model_loss

_DEFAULTS = {
    "steps": 800,
    "batch_size": 512,
    "window": 32,
    "loss_stride": 1,
    "loss_type": "l2",
    "huber_delta": 2.0,
    "grad_clip_norm": None,
    "prior_weight": 1.0,
    "learning_rate": 0.01,
    "adam_betas": [0.9, 0.999],
    "adam_epsilon": 1e-8,
    "seed": 0,
    "eval_every": 25,
}

# Instances live only for the duration of fit_world_model_parameters().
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
    for name in ("steps", "batch_size", "window", "loss_stride", "eval_every"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name in ("learning_rate", "adam_epsilon", "huber_delta"):
        if isinstance(result[name], bool) or not np.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if result["loss_type"] not in ("l2", "huber"):
        raise ValueError(f"loss_type must be 'l2' or 'huber', got {result['loss_type']!r}")
    clip_val = result["grad_clip_norm"]
    if clip_val is not None:
        if isinstance(clip_val, bool) or not np.isfinite(clip_val) or clip_val <= 0:
            raise ValueError("grad_clip_norm must be None or positive finite")
        result["grad_clip_norm"] = float(clip_val)
    pw = result["prior_weight"]
    if isinstance(pw, bool) or not np.isfinite(pw) or pw < 0:
        raise ValueError("prior_weight must be nonnegative and finite")
    result["prior_weight"] = float(pw)
    betas = list(result["adam_betas"])
    if len(betas) != 2 or any(not np.isfinite(beta) or not 0 <= beta < 1 for beta in betas):
        raise ValueError("adam_betas must contain two finite values in [0, 1)")
    result["adam_betas"] = betas
    return result


def _identity_map_starts(_fit: Any, _trajectories: Any, starts: Any, _window: int) -> np.ndarray:
    return np.asarray(starts, dtype=np.int64)


class _Context:
    def __init__(
        self,
        model: Any,
        data: Any,
        fit: Any,
        windows: np.ndarray,
        device: str,
        settings: dict[str, Any],
        *,
        loss,
        sampler,
        start_mapper,
        projector=None,
        prior_mask: np.ndarray | None = None,
    ) -> None:
        self.model, self.data, self.fit = model, data, fit
        self.windows, self.device, self.settings = windows, str(device), settings
        self.loss = loss
        self.sampler, self.start_mapper = sampler, start_mapper
        self.projector = projector
        self.prior_mask = prior_mask
        sig = inspect.signature(loss)
        self.accepts_loss_type = "loss_type" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    def loss_kwargs(self, *, grad: bool = False) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "window": self.settings["window"],
            "loss_stride": self.settings["loss_stride"],
        }
        if grad:
            kw["grad"] = True
        if self.accepts_loss_type:
            kw["loss_type"] = self.settings["loss_type"]
            kw["huber_delta"] = self.settings["huber_delta"]
        return kw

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
            raise ValueError("The sampling callback must return nonnegative integer trajectory/start vectors")
        return trajectories, starts

    def map_starts(self, trajectories, starts, window):
        mapped = np.asarray(self.start_mapper(self.fit, trajectories, starts, window))
        if mapped.shape != starts.shape or not np.issubdtype(mapped.dtype, np.integer) or np.any(mapped < 0):
            raise ValueError("The start-mapping callback must return nonnegative integer source coordinates")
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
            **self.loss_kwargs(grad=False),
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
        # Squared scoring of this scalar equals the dense development loss.
        return Trace(np.asarray(times).copy(), np.asarray([[np.sqrt(value)]], dtype=np.float64))


class _WMAsset(Asset):
    def create_environment(self, template: Template, parameter_values: Mapping, experiment_settings: Mapping):
        return _WMEnvironment(_CONTEXTS[self.config["context"]], parameter_values, tuple(self.baseline_parameters))


class _WMEvaluator(Evaluator):
    def __init__(self, *, observation_channels: int, denominator: int, window: int):
        super().__init__()
        self.observation_channels, self.denominator, self.window = observation_channels, denominator, window

    @property
    def metric_spec(self) -> dict[str, Any]:
        return {
            **super().metric_spec,
            "objective": (
                f"obs{self.observation_channels}_normalized_SSE_over_{self.denominator}"
                f"_sum_{self.window}_steps_mean_windows"
            ),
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
            '    custom string scope = "Scalar dense loss; no spatial traces"\n'
            "    custom bool accepted = false\n}\n",
            encoding="utf-8",
        )
        return path


class _WMAdam(Optimizer):
    """Execute the fixed-budget float32 Adam identification loop as one lifecycle proposal."""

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
        initial_t = torch.as_tensor(initial_theta, dtype=torch.float32, device=context.device)
        if context.prior_mask is not None:
            prior_mask_t = torch.as_tensor(context.prior_mask, dtype=torch.float32, device=context.device)
            has_prior = config["prior_weight"] > 0.0 and bool((prior_mask_t != 0).any())
        else:
            prior_mask_t = None
            has_prior = False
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
                **context.loss_kwargs(grad=True),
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
            if has_prior and prior_mask_t is not None:
                self.theta.grad.add_(config["prior_weight"] * prior_mask_t * (self.theta.detach() - initial_t))
            if config["grad_clip_norm"] is not None:
                torch.nn.utils.clip_grad_norm_([self.theta], config["grad_clip_norm"])
            self.adam.step()
            with torch.no_grad():
                self.theta.clamp_(-1, 1)
                if context.projector is not None:
                    projected = np.asarray(
                        context.projector(self.theta.detach().cpu().numpy()),
                        dtype="<f4",
                    )
                    self.theta.copy_(torch.as_tensor(projected, dtype=torch.float32, device=self.theta.device))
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
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit normalized parameters through a frozen differentiable world model.

    Experimental: this function and its case mapping may change without a
    deprecation period. The optimizer is independent of robot morphology or
    simulator backend: it uses float32 Adam, projects parameters into [-1, 1],
    and exports the last update as an unaccepted candidate through ``Tuning``.

    Args:
        case: Mapping with ``model`` (frozen Torch module), ``data``, ``fit``,
            integer development ``windows`` (shape ``[N, 2]``), normalized
            ``initial`` parameters, ``paths`` (including ``model``),
            ``data_identity``, and ``sample(fit, batch, window, rng)``.
            Optional callbacks ``dense_loss`` and ``map_starts`` default to
            :func:`dense_world_model_loss` and identity start mapping.
        out: New output directory; existing directories are never overwritten.
        settings: Optional fixed Adam settings and update budget.
        device: Torch execution device.
        profile: System-agnostic profile describing ``system``, ``timing``,
            and optional ``identification`` / ``dataset`` settings.

    Returns:
        Completion receipt for the last-update candidate. Sensitivity and
        identifiability remain unassessed; this does not publish an accepted
        calibrated asset.
    """
    import torch

    effective_profile = json.loads(json.dumps(profile or case.get("profile", {}), allow_nan=False))
    config = _settings({**effective_profile.get("identification", {}), **dict(settings or {})})
    if not effective_profile.get("system") or not effective_profile.get("timing"):
        raise ValueError("A profile must declare system dimensions and timing")
    system, timing = effective_profile["system"], effective_profile["timing"]
    if not callable(case.get("sample")):
        raise ValueError("Prepared case must supply a callable sample callback")
    loss_fn = case.get("dense_loss") or dense_world_model_loss
    start_mapper = case.get("map_starts") or _identity_map_starts
    if not callable(loss_fn) or not callable(start_mapper):
        raise ValueError("dense_loss and map_starts callbacks must be callable")

    dimensions = {name: system[name] for name in ("state_dim", "action_dim", "parameter_dim")}
    if any(type(value) is not int or value <= 0 for value in dimensions.values()):
        raise ValueError("System state_dim, action_dim, and parameter_dim must be positive integers")
    obs_channels = int(system.get("observation_channels", dimensions["state_dim"]))
    denominator = int(system.get("loss_denominator", obs_channels))
    if not 0 < obs_channels <= denominator:
        raise ValueError("observation_channels and loss_denominator must be positive and consistent")

    initial = np.asarray(case["initial"], dtype="<f4")
    if initial.shape != (dimensions["parameter_dim"],) or not np.isfinite(initial).all() or (np.abs(initial) > 1).any():
        raise ValueError("Identification requires a finite, bounded [-1, 1] initializer matching parameter_dim")
    windows = np.asarray(case["windows"])
    expected_windows = effective_profile.get("dataset", {}).get("development_windows", len(windows))
    if windows.shape != (expected_windows, 2) or not np.issubdtype(windows.dtype, np.integer):
        raise ValueError("Prepared development windows differ from the profile")

    frozen_model, dataset, fitting = case["model"], case["data"], case["fit"]
    if hasattr(frozen_model, "theta_dim") and frozen_model.theta_dim != dimensions["parameter_dim"]:
        raise ValueError("World-model parameter dimension differs from the system profile")
    if hasattr(frozen_model, "out_norm") and frozen_model.out_norm.var.numel() != denominator:
        raise ValueError("World-model output dimension differs from the system profile")
    model_timing = getattr(frozen_model, "timing", frozen_model)
    for key in ("physics_dt", "control_dt"):
        actual = getattr(model_timing, key, None)
        if actual is not None and not np.isclose(float(actual), timing[key], rtol=0, atol=1e-12):
            raise ValueError("World-model timing differs from the system profile")

    paths = {name: Path(path).resolve() for name, path in case["paths"].items()}
    if not paths.get("model", Path()).is_file():
        raise ValueError("Prepared case must identify its world-model checkpoint")
    data_identity = case.get("data_identity", getattr(dataset, "data_sha256", None))
    if not data_identity:
        raise ValueError("Prepared case must bind the observed dataset identity")
    profile_identity = {
        name: effective_profile[name]
        for name in ("schema_version", "config_path", "config_sha256", "profile_sha256")
        if name in effective_profile
    }
    profile_identity["system"] = system["name"]

    output = Path(out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    inputs = {name: _sha256(path) for name, path in paths.items() if path.is_file()}
    source_paths = [Path(__file__), *(Path(path) for path in case.get("source_paths", []))]
    if effective_profile.get("config_path"):
        source_paths.append(Path(effective_profile["config_path"]))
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
        "profile": effective_profile,
        "system_config": profile_identity,
        **config,
    }
    _write_json(output / "effective_args.json", effective)
    frozen_model.eval()
    for parameter in frozen_model.parameters():
        parameter.requires_grad_(False)
    key = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
    if key in _CONTEXTS:
        raise RuntimeError("duplicate concurrent identification output")
    prior_mask_raw = case.get("prior_mask")
    prior_mask_arr = None
    if prior_mask_raw is not None:
        prior_mask_arr = np.asarray(prior_mask_raw, dtype="<f4")
        if prior_mask_arr.shape != (dimensions["parameter_dim"],) or not np.isfinite(prior_mask_arr).all():
            raise ValueError("prior_mask must be a finite 1D vector matching parameter_dim")

    _CONTEXTS[key] = _Context(
        frozen_model,
        dataset,
        fitting,
        windows,
        str(device),
        config,
        loss=loss_fn,
        sampler=case["sample"],
        start_mapper=start_mapper,
        projector=case.get("project_theta"),
        prior_mask=prior_mask_arr,
    )
    parameters = Parameters(
        [Parameter(f"theta_{index:03d}", (-1.0, 1.0), float(value)) for index, value in enumerate(initial)]
    )
    asset = _WMAsset(
        parameters.as_dict(parameters.baseline),
        config={
            "context": key,
            "input_sha256": inputs,
            "system_config": profile_identity,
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
                "system_config": profile_identity,
                **inputs,
            },
        ),
        asset=asset,
        evaluator=_WMEvaluator(observation_channels=obs_channels, denominator=denominator, window=config["window"]),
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
        uses_privileged = bool(case.get("uses_privileged_window_initial_state", False))
        sensor_only = bool(case.get("sensor_observations_only", False))
        ref_steps = case.get("reference_steps")
        receipt = {
            "kind": "world_model_parameter_identification",
            "system": system["name"],
            "system_config": profile_identity,
            "dimensions": dimensions,
            "timing": timing,
            "observation_channels": obs_channels,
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
            "supervised_reference_steps": ref_steps,
            "all_window_steps_supervised": ref_steps == list(range(1, config["window"] + 1)),
            "uses_privileged_window_initial_state": uses_privileged,
            "loss_uses_sensor_observables_only": sensor_only,
            "is_end_to_end_sensor_only": sensor_only and not uses_privileged,
            "early_stopping": False,
            "gradient_clipping": config["grad_clip_norm"] is not None,
            "prior": (
                "l2_to_initial"
                if config["prior_weight"] > 0.0 and prior_mask_arr is not None and bool(np.any(prior_mask_arr != 0))
                else "none"
            ),
            "noise": "clean",
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        }
        _write_json(output / "fit_receipt.json", receipt)
        _write_json(output / "complete.json", receipt)
        return receipt
    finally:
        _CONTEXTS.pop(key, None)
