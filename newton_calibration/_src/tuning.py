# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The common lifecycle. Cases compose members and do not replace run()."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import ArrayLike

from .asset import Asset
from .data import (
    BatchResult,
    Episode,
    RunState,
    TrialBatch,
    TuningResult,
    ValidationResult,
    identity,
    plain,
    write_json,
)
from .decision import Decision
from .evaluator import Evaluator
from .evidence import Evidence, Experiment
from .optimizer import Optimizer
from .parameters import Parameters
from .play import Play
from .rollout import Rollout
from .template import Template
from .validator import Validator


def _member_config(member: Optimizer | Validator) -> dict[str, Any]:
    """Represent injected callables by qualified name in the run configuration."""
    config = vars(member).copy()
    for key, value in config.items():
        if callable(value):
            module = getattr(value, "__module__", type(value).__module__)
            name = getattr(value, "__qualname__", type(value).__qualname__)
            config[key] = {"callable": f"{module}.{name}"}
    return config


class WorkStopped(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Tuning:
    """Pass the ten members to ``Tuning`` to run preparation, analysis, search,
    export/reload, retesting, and validation. Compose members and implement case adapters
    for your application.

    ``run()`` does the complete lifecycle. ``validate()`` checks ``asset`` on the
    validation data without a search, and does not use ``parameters``, ``optimizer``,
    or ``play``."""

    def __init__(
        self,
        *,
        evidence: Evidence,
        asset: Asset,
        evaluator: Evaluator,
        parameters: Parameters | None = None,
        rollout: Rollout,
        optimizer: Optimizer | None = None,
        decision: Decision,
        validator: Validator,
        template: Template,
        play: Play | None = None,
        workspace: str | os.PathLike[str] = "workspace",
        analysis_step: float = 0.03,
        rank_tolerance: float = 1e-3,
        allow_rank_reduction: bool = False,
        orthogonalize: bool = True,
        record_traces: bool = True,
    ) -> None:
        """Initialize the run.

        Args:
            parameters: Required by ``run()``. Defaults to ``None``.
            optimizer: Required by ``run()``. Defaults to ``None``.
            play: Required by ``run()``. Defaults to ``None``.
            workspace: The parent directory for distinct run directories with timestamp and
                random suffix. Defaults to ``"workspace"``.
            analysis_step: Finite-difference step in per-parameter normalized coordinates,
                requiring ``0 < step <= 0.25``. Defaults to ``0.03``.
            rank_tolerance: Relative rank threshold with ``0 < tolerance < 1``. The
                singular-value cutoff is ``max(s_max * tolerance, 1e-10)``. Defaults to ``1e-3``.
            allow_rank_reduction: If enabled, allow search in retained identifiable
                combinations of nonzero rank. Defaults to ``False``.
            orthogonalize: If enabled, build search coordinates from local SVD combinations.
                Required for rank reduction. The search box encloses the rotated parameter
                cube, so with many parameters most samples fall outside the physical bounds and
                are rejected as ``invalid_parameters``; with full rank, pass ``False`` to search
                the original coordinates. Defaults to ``True``.
            record_traces: If enabled, save every episode trace and per-sample feature in
                ``batches/*.json`` and the sensitivity Jacobians in ``run_state.json``. If
                disabled, batch files keep trial values, scores, statuses and applied parameters,
                and the Jacobians go to ``analysis/sensitivity.npz``, referenced with its SHA-256.
                Use ``False`` for long recordings or large batches. Scoring, selection and
                ``comparison.usda`` are unaffected. Defaults to ``True``.
        """
        self.evidence, self.asset, self.evaluator = evidence, asset, evaluator
        self.parameters, self.rollout, self.optimizer = parameters, rollout, optimizer
        self.decision, self.validator, self.template, self.play = (
            decision,
            validator,
            template,
            play,
        )
        self.workspace = Path(workspace).expanduser().resolve()
        run_name = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        self.run_directory = self.workspace / run_name
        if not 0 < analysis_step <= 0.25 or not 0 < rank_tolerance < 1:
            raise ValueError("invalid analysis step or rank tolerance")
        self.analysis_step = analysis_step
        self.rank_tolerance = rank_tolerance
        self.allow_rank_reduction = allow_rank_reduction
        self.orthogonalize = orthogonalize
        self.record_traces = bool(record_traces)
        self.state = RunState()
        self._started = False
        self._clock: float | None = None
        self._counter = 0
        self._baseline: BatchResult | None = None
        self._best: tuple[BatchResult, int] | None = None
        self.comparison: dict[str, Any] | None = None
        self._parameter_lock: str | None = None
        self._replayed_episodes: list[Episode] = []

    def _save(self) -> None:
        self.state.elapsed_s = time.monotonic() - self._clock
        write_json(self.run_directory / "run_state.json", self.state)

    def _authorize(
        self,
        purpose: str,
        count: int,
        experiments: Sequence[Experiment | None],
        *,
        minimum_batch: int | None = None,
    ) -> int:
        self.state.elapsed_s = time.monotonic() - self._clock
        self.state.phase = purpose
        request = {
            "purpose": purpose,
            "count": count,
            "episodes_per_trial": sum(e.repeats for e in experiments if e is not None) or 1,
            "minimum_batch": count if minimum_batch is None else minimum_batch,
            "reserve_rollouts": (
                sum(e.repeats for e in self.evidence.validation_data)
                + (1 + (1 if self.template.qualification_mode == "repeatability" else len(self.template.refinements)))
                * sum(e.repeats for e in self.evidence.train_data)
                if purpose not in {"validation", "training_retest", "failure"}
                else 0
            ),
        }
        action = self.decision.next_action(self.state.view(), request)
        self.state.decision_history.append({"request": request, **asdict(action)})
        self._save()
        if action.action == "stop":
            raise WorkStopped(action.reason)
        if action.action != "continue" or not 1 <= action.batch_size <= count:
            raise ValueError("Decision returned an invalid work authorization")
        return action.batch_size

    def _check_locked(self) -> None:
        if self.template.template_id != self.state.identity["template"]:
            raise RuntimeError("template changed during run")
        if self.evidence.fingerprint() != self.state.identity["evidence"]:
            raise RuntimeError("evidence changed during run")
        if self.asset.asset_id != self.state.identity["asset"]:
            raise RuntimeError("baseline asset changed during run")
        if self.evaluator.evaluation_id != self.state.identity["evaluation"]:
            raise RuntimeError("evaluation protocol changed during run")
        if self._parameter_lock and self.parameters.parameter_space_id != self._parameter_lock:
            raise RuntimeError("parameter space changed during run")

    def evaluate_batch(
        self,
        trials: TrialBatch,
        experiments: Sequence[Experiment],
        purpose: str,
        *,
        asset: Asset | None = None,
        template: Template | None = None,
    ) -> BatchResult:
        self._authorize(purpose, len(trials.trial_ids), experiments)
        return self._execute(trials, experiments, purpose, asset=asset, template=template)

    def _execute(
        self,
        trials: TrialBatch,
        experiments: Sequence[Experiment],
        purpose: str,
        *,
        asset: Asset | None = None,
        template: Template | None = None,
    ) -> BatchResult:
        if (
            len(trials.trial_ids) == 0
            or len(set(trials.trial_ids)) != len(trials.trial_ids)
            or trials.search_values.ndim != 2
            or len(trials.search_values) != len(trials.trial_ids)
            or not np.isfinite(trials.search_values).all()
            or ((trials.search_values < 0) | (trials.search_values > 1)).any()
        ):
            raise ValueError("invalid trial batch")
        values = self.parameters.decode(trials.search_values)
        within_bounds = self.parameters.check_bounds(values)
        requests = [
            (trial_id, self.parameters.as_dict(value) if valid else None)
            for trial_id, value, valid in zip(trials.trial_ids, values, within_bounds, strict=True)
        ]
        return self._simulate(
            requests,
            values,
            trials.search_values,
            experiments,
            purpose,
            asset=asset or self.asset,
            template=template or self.template,
            parameter_space=self.parameters.parameter_space_id,
        )

    def _evaluate_asset(
        self,
        asset: Asset,
        experiments: Sequence[Experiment],
        purpose: str,
        *,
        template: Template | None = None,
    ) -> BatchResult:
        """Simulate ``asset`` with its ``baseline_parameters``.

        After the search space is frozen, the values go through the search coordinates, as
        the candidates of the search do. Otherwise the rollout receives them unchanged.

        Raises:
            WorkStopped: ``Decision`` refused the work, or an episode reached the deadline, so
                the evaluation is incomplete.
        """
        if self._parameter_lock:
            # A candidate at a bound can reload just outside it; the reload tolerance limits the clamp.
            bounds = self.parameters.bounds
            trials = self._physical_trials(
                np.clip([asset.baseline_parameters[k] for k in self.parameters.names], bounds[:, 0], bounds[:, 1]),
                "validation",
            )
            result = self.evaluate_batch(trials, experiments, purpose, asset=asset, template=template)
        else:
            self._authorize(purpose, 1, experiments)
            values = dict(asset.baseline_parameters)
            result = self._simulate(
                [("validation-0", values)],
                np.array([list(values.values())], dtype=np.float64),
                np.empty((1, 0)),
                experiments,
                purpose,
                asset=asset,
                template=template or self.template,
            )
        if any(e.status == "timeout" for e in result.episode_records):
            raise WorkStopped("time_budget_exhausted")
        return result

    def _simulate(
        self,
        requests: Sequence[tuple[str, dict[str, float] | None]],
        values: np.ndarray,
        search_values: np.ndarray,
        experiments: Sequence[Experiment],
        purpose: str,
        *,
        asset: Asset,
        template: Template,
        parameter_space: str | None = None,
    ) -> BatchResult:
        self._check_locked()
        trial_ids = tuple(trial_id for trial_id, _ in requests)
        usage = self.state.budget_usage.setdefault(purpose, {"trials": 0, "rollouts": 0})
        usage["trials"] += len(requests)
        # Account all scheduled requests, even rejected or failed ones.
        usage["rollouts"] += len(requests) * sum(e.repeats for e in experiments)
        began = time.monotonic()
        episodes = self.rollout.execute_batch(
            template, asset, requests, experiments, deadline=self._clock + self.decision.max_seconds
        )
        scores = self.evaluator.score_batch(episodes, trial_ids, experiments)
        result = BatchResult(
            trial_ids,
            search_values.copy(),
            values.copy(),
            *scores,
            episodes,
            {
                **self.state.identity,
                "template": template.template_id,
                **({} if parameter_space is None else {"parameter_space": parameter_space}),
                "asset": asset.asset_id,
            },
            purpose,
        )
        batch_id = f"batch-{self._counter:05d}"
        self._counter += 1
        artifact = self.run_directory / "batches" / f"{batch_id}.json"
        write_json(artifact, asdict(result) if self.record_traces else _batch_summary(result))
        if purpose in {"train", "baseline"}:
            for i in range(len(result.trial_ids)):
                if result.feasible[i] and (
                    self.state.best_candidate is None
                    or float(result.objectives[i]) < self.state.best_candidate["objective"]
                ):
                    self.state.best_candidate = {
                        "trial_id": result.trial_ids[i],
                        "parameters": dict(requests[i][1]),
                        "objective": float(result.objectives[i]),
                        "max_error": float(result.metrics[i, 1]),
                        "batch_ref": str(artifact.relative_to(self.run_directory)),
                    }
                    self._best = (result, i)
        self.state.batch_history.append(
            {
                "batch_id": batch_id,
                "purpose": purpose,
                "trial_ids": result.trial_ids,
                "objectives": result.objectives.copy(),
                "valid_mask": result.valid_mask.copy(),
                "identity": dict(result.identity),
                "artifact": str(artifact.relative_to(self.run_directory)),
                "wall_s": time.monotonic() - began,
                "best_objective": (self.state.best_candidate["objective"] if self.state.best_candidate else None),
            }
        )
        self._save()
        infrastructure = [e.error for e in episodes if e.status == "execution_error"]
        if infrastructure:
            raise RuntimeError("; ".join(infrastructure))
        return result

    def _physical_trials(self, values: ArrayLike, prefix: str) -> TrialBatch:
        rows = np.atleast_2d(np.asarray(values, dtype=np.float64))
        return TrialBatch(tuple(f"{prefix}-{i}" for i in range(len(rows))), self.parameters.encode(rows))

    def _require_settings(self, experiments: Sequence[Experiment]) -> None:
        for e in experiments:
            if e.id not in self.template.experiment_settings:
                raise ValueError(f"template missing experiment {e.id}")

    def _start(self) -> None:
        if self._started:
            raise RuntimeError("each Tuning object runs once; construct another for a new run")
        self.workspace.mkdir(parents=True, exist_ok=True)
        # Reserve a new directory atomically; never reuse an existing run.
        self.run_directory.mkdir()
        self._started = True
        self._clock = time.monotonic()
        self.evidence.prepare()
        self.asset = self.asset.load_or_create()
        if set(self.asset.baseline_parameters) & set(self.template.fixed_parameters):
            raise ValueError("calibrated and fixed parameter sets overlap")
        self.template.resolve()
        self._require_settings(self.evidence.validation_data)

    def _record_setup(self, search_settings: Mapping[str, Any]) -> None:
        self.template.freeze()
        package_root = Path(__file__).parent.parent
        package_sources = {
            p.relative_to(package_root).as_posix(): identity(p.read_text())
            for p in sorted(package_root.rglob("*.py"))
            if "tests" not in p.relative_to(package_root).parts
        }
        self.state.identity = {
            "template": self.template.template_id,
            "asset": self.asset.asset_id,
            "evidence": self.evidence.evidence_id,
            "evaluation": self.evaluator.evaluation_id,
            "code": identity(package_sources),
        }
        validator = {
            "type": f"{type(self.validator).__module__}.{type(self.validator).__qualname__}",
            "config": _member_config(self.validator),
        }
        self.state.run_id = identity(
            {**self.state.identity, "decision": self.decision, "validator": validator, **search_settings}
        )
        self.state.template_snapshot = self.template.snapshot()
        versions = {
            "python": platform.python_version(),
            "platform": platform.platform(),
        }
        for name in ("numpy", "cma", "pyglet"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        write_json(
            self.run_directory / "resolved.json",
            {
                "schema": "newton-calibration/0.2",
                "workspace": str(self.workspace),
                "run_directory": str(self.run_directory),
                "identity": self.state.identity,
                "template": self.template.snapshot(),
                "parameters": search_settings.get("parameters"),
                "evidence": {
                    "train": self.evidence.train_data,
                    "validation": self.evidence.validation_data,
                    "sources": self.evidence.sources,
                },
                "asset": self.asset.snapshot(),
                "evaluator": self.evaluator.metric_spec,
                "validator": validator,
                "versions": versions,
                "source_hashes": package_sources,
                "decision": self.decision,
                "batch_records": "full" if self.record_traces else "summary",
            },
        )

    def _require_refinements(self) -> None:
        if self.template.qualification_mode == "refinement" and not self.template.refinements:
            self.state.analysis_reports["numerical"] = {
                "passed": False,
                "reason": "declare at least one numerical refinement",
            }
            raise ValueError("numerical qualification requires explicit refinement settings")

    def _refined_template(self, change: Mapping[str, Mapping[str, Any]] | None) -> Template:
        if change is None:
            return self.template
        refined = self.template.refined(change)
        if (
            refined.numeric_settings == self.template.numeric_settings
            and refined.discretization == self.template.discretization
        ):
            raise ValueError("refinement must actually change numerical or discrete settings")
        return refined

    def prepare(self) -> None:
        if self.parameters is None or self.optimizer is None or self.play is None:
            raise ValueError("run() requires parameters, optimizer, and play")
        self._start()
        if not self.evidence.train_data:
            raise ValueError("training observations required")
        self._require_settings(self.evidence.train_data)
        if dict(self.asset.baseline_parameters) != self.parameters.as_dict(self.parameters.baseline):
            raise ValueError("asset baseline and Parameters baseline disagree")
        self._record_setup(
            {
                "parameters": self.parameters.snapshot(),
                "optimizer": type(self.optimizer).__name__,
                "optimizer_config": _member_config(self.optimizer),
                "analysis": [
                    self.analysis_step,
                    self.rank_tolerance,
                    self.allow_rank_reduction,
                    self.orthogonalize,
                ],
            }
        )
        baseline = self._physical_trials(self.parameters.baseline, "baseline")
        self._baseline = self.evaluate_batch(baseline, self.evidence.train_data, "baseline")
        if not self._baseline.valid_mask.all():
            raise RuntimeError("baseline did not produce complete finite observations")
        self._require_refinements()
        # Include representative points; qualification is never fed to the optimizer.
        anchors = np.stack(
            [
                self.parameters.baseline,
                self.parameters.from_normalized(np.full_like(self.parameters.baseline, 0.25)),
                self.parameters.from_normalized(np.full_like(self.parameters.baseline, 0.75)),
            ]
        )
        probes = self._physical_trials(anchors, "qualification")
        coarse = self.evaluate_batch(probes, self.evidence.train_data, "qualification")
        reports = []
        changes = (None,) if self.template.qualification_mode == "repeatability" else self.template.refinements
        for change in changes:
            refined_template = self._refined_template(change)
            refined = self.evaluate_batch(probes, self.evidence.train_data, "qualification", template=refined_template)
            good = bool(coarse.valid_mask.all() and refined.valid_mask.all())
            difference = float(np.abs(coarse.features - refined.features).max()) if good else None
            passed = good and difference <= self.template.precision_tolerance
            reports.append(
                {
                    "template": refined_template.template_id,
                    "feature_difference_max": difference,
                    "passed": passed,
                }
            )
        self.state.analysis_reports["numerical"] = {
            "mode": self.template.qualification_mode,
            "scope": "fixed_configuration_only"
            if self.template.qualification_mode == "repeatability"
            else "declared_refinements",
            "passed": all(x["passed"] for x in reports),
            "probes": reports,
            "tolerance": self.template.precision_tolerance,
        }
        if not self.state.analysis_reports["numerical"]["passed"]:
            raise ValueError(f"{self.template.qualification_mode} difference exceeds tolerance")
        self._save()

    def sensitivity(self) -> dict[str, Any]:
        self._check_locked()
        p = len(self.parameters.names)
        anchors = [
            self.parameters.to_normalized(self.parameters.baseline),
            np.full(p, 0.25),
            np.full(p, 0.75),
        ]
        jacobians = []
        for a, anchor in enumerate(anchors):
            perturbations = []
            spans = []
            for j in range(p):
                left, right = anchor.copy(), anchor.copy()
                left[j] = max(0, float(anchor[j]) - self.analysis_step)
                right[j] = min(1, float(anchor[j]) + self.analysis_step)
                perturbations.extend([left, right])
                spans.append(float(right[j] - left[j]))
            physical = self.parameters.from_normalized(np.stack(perturbations))
            result = self.evaluate_batch(
                self._physical_trials(physical, f"sensitivity-{a}"),
                self.evidence.train_data,
                "analysis",
            )
            if not result.valid_mask.all():
                raise ValueError("sensitivity probes failed; do not treat them as zero sensitivity")
            columns = [(result.features[2 * j + 1] - result.features[2 * j]) / spans[j] for j in range(p)]
            jacobians.append(np.stack(columns, axis=1))
        stacked = np.concatenate(jacobians) / len(anchors) ** 0.5
        report = {
            "anchors": np.stack(anchors),
            "jacobian": stacked,
            "per_anchor_jacobians": jacobians,
            "column_norms": np.linalg.norm(stacked, axis=0),
            "step": self.analysis_step,
            "scope": "local finite differences on training data",
        }
        self.state.analysis_reports["sensitivity"] = plain(
            report
            if self.record_traces
            else self._store_arrays(report, "sensitivity", ("jacobian", "per_anchor_jacobians"))
        )
        self._save()
        return report

    def _store_arrays(self, report: Mapping[str, Any], name: str, keys: Sequence[str]) -> dict[str, Any]:
        """Move large arrays of an analysis report into ``analysis/<name>.npz`` with its hash."""
        path = self.run_directory / "analysis" / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for key in keys:
            value = report[key]
            if isinstance(value, (list, tuple)):
                arrays.update({f"{key}_{i}": np.asarray(v) for i, v in enumerate(value)})
            else:
                arrays[key] = np.asarray(value)
        np.savez(path, **arrays)
        stored = {k: v for k, v in report.items() if k not in keys}
        stored["arrays"] = {
            "path": str(path.relative_to(self.run_directory)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shapes": {k: list(v.shape) for k, v in arrays.items()},
        }
        return stored

    def identifiability(self, sensitivity_report: Mapping[str, Any]) -> dict[str, Any]:
        j = sensitivity_report["jacobian"]
        _, singular_values, vh = np.linalg.svd(j, full_matrices=False)
        threshold = max(float(singular_values[0]) * self.rank_tolerance, 1e-10)
        rank = int((singular_values > threshold).sum())
        p = len(self.parameters.names)
        conclusive = rank == p or (rank > 0 and self.allow_rank_reduction)
        basis = vh[:rank].T
        transformed = j @ basis
        norms = np.linalg.norm(transformed, axis=0)
        correlation = (transformed.T @ transformed) / np.maximum(norms[:, None] * norms[None, :], 1e-30)
        per_anchor = []
        for local in sensitivity_report["per_anchor_jacobians"]:
            effect = local @ basis
            n = np.linalg.norm(effect, axis=0)
            c = effect.T @ effect / np.maximum(n[:, None] * n[None, :], 1e-30)
            per_anchor.append(c)
        report = {
            "rank": rank,
            "raw_dimension": p,
            "conclusive": conclusive,
            "singular_values": singular_values,
            "threshold": threshold,
            "combined_response_correlation": correlation,
            "per_anchor_response_correlation": per_anchor,
            "rank_reduction_authorized": self.allow_rank_reduction,
            "fixed_unidentified_directions": p - rank,
            "scope": "local; not a proof of global uniqueness",
        }
        if conclusive and self.orthogonalize:
            self.parameters.set_mapping(self.parameters.to_normalized(self.parameters.baseline), basis)
        elif conclusive and rank < p:
            raise ValueError("rank reduction requires combination mapping")
        self.parameters.freeze()
        self._parameter_lock = self.parameters.parameter_space_id
        report["mapping"] = self.parameters.snapshot()
        self.state.identity["parameter_space"] = self._parameter_lock
        self.state.analysis_reports["identifiability"] = plain(report)
        self._save()
        return report

    def _failure(self, error: BaseException) -> str:
        self.state.fatal_error = f"{type(error).__name__}: {error}"
        self.state.errors.append(self.state.fatal_error)
        if self._clock is None:
            self._clock = time.monotonic()
        try:
            self._authorize("failure", 1, self.evidence.train_data or (None,))
        except WorkStopped as stop:
            return stop.reason
        raise RuntimeError("Decision must stop when fatal_error is set")

    def _validate(self, asset: Asset, search_features: np.ndarray | None = None) -> str:
        """Apply the validator and the numerical recheck to ``asset`` and return the acceptance.

        Args:
            asset: The asset to simulate with its ``baseline_parameters``.
            search_features: Training features of the selected search candidate. With them,
                the training experiments are retested first and the recheck compares their
                repeated features with ``search_features``. Without them, the recheck
                repeats each evaluation that the validator requested on the validation
                experiments and compares it with that evaluation. Defaults to ``None``.
        """
        after_search = search_features is not None
        # Evaluations to repeat in the numerical recheck, each with its nominal features.
        references: list[tuple[Sequence[Experiment], np.ndarray]] = []

        def check(experiments: Sequence[Experiment], purpose: str) -> dict[str, Any]:
            def evaluate(candidate: Asset, subset: Sequence[Experiment]) -> BatchResult:
                if candidate is not asset:
                    raise ValueError("validator cannot substitute the candidate asset")
                result = self._evaluate_asset(asset, subset, purpose)
                if purpose == "training_retest":
                    self._replayed_episodes.extend(result.episode_records)
                elif not after_search:
                    references.append((tuple(subset), result.features[0].copy()))
                return result

            return self.validator.validate(asset, experiments, evaluate)

        self._require_refinements()
        changes = (None,) if self.template.qualification_mode == "repeatability" else self.template.refinements
        recheck_templates = [self._refined_template(change) for change in changes]
        try:
            if after_search:
                training = check(self.evidence.train_data, "training_retest")
                self.state.analysis_reports["training_retest"] = training
                if not training["passed"]:
                    return "rejected_training"
                references.append((self.evidence.train_data, search_features))
            report = check(self.evidence.validation_data, "validation")
            # Retest under the explicitly selected qualification policy.
            final_checks = []
            for recheck_template in recheck_templates:
                for experiments, nominal in references:
                    finer = self._evaluate_asset(asset, experiments, "validation", template=recheck_template)
                    error = float(np.abs(finer.features[0] - nominal).max())
                    final_checks.append(
                        {
                            "passed": bool(finer.valid_mask.all()) and error <= self.template.precision_tolerance,
                            "feature_difference_max": error,
                        }
                    )
            report["numerical_retest"] = final_checks
            report["qualification_mode"] = self.template.qualification_mode
            report["passed"] = report["passed"] and all(c["passed"] for c in final_checks)
            self.state.validation_report = report
            if report["passed"]:
                return "accepted"
            if report["status"] == "unvalidated":
                return "unvalidated"
            if not all(c["passed"] for c in final_checks):
                return "rejected_numerics"
            return "rejected_validation"
        except WorkStopped as stop:
            self.state.validation_report = {
                "passed": False,
                "status": "incomplete",
                "reason": stop.reason,
            }
            return "unvalidated"

    def validate(self) -> ValidationResult:
        """Validate ``asset`` on ``evidence.validation_data`` without a search.

        The method simulates ``asset.baseline_parameters``, applies the validator to each
        validation experiment, and repeats the simulation under the qualification policy
        of the template. ``Decision`` budgets the work and the run directory records it.
        The method does not use ``parameters``, ``optimizer``, or ``play``, and it does not
        release the asset. It does not simulate the training data: ``Evidence`` checks
        them against the validation data, and the template needs no settings for them.
        Use a fresh instance for each call.
        """
        if self._started:
            raise RuntimeError("Tuning objects cannot be run twice")
        if not self.evidence.validation_data:
            raise ValueError("validation experiments required")
        acceptance = "run_failed"
        try:
            try:
                self._start()
                self._record_setup(search_settings={})
                acceptance = self._validate(self.asset)
            except Exception as error:
                if not self._started:
                    raise
                self.state.termination_reason = self._failure(error)
                if self.state.analysis_reports.get("numerical", {}).get("passed") is False:
                    acceptance = "rejected_numerics"
            self.state.phase = "completed"
            self._save()
            result = ValidationResult(
                acceptance, self.state.validation_report, dict(self.state.identity), self.run_directory
            )
            write_json(self.run_directory / "result.json", result)
            return result
        finally:
            self.rollout.close()

    def _finish(self) -> tuple[str, Path | None]:
        candidate = self.state.best_candidate
        if self.state.analysis_reports.get("numerical", {}).get("passed") is False:
            return "rejected_numerics", None
        if self.state.fatal_error:
            return "run_failed", None
        if candidate is None:
            return "no_feasible_candidate", None
        analysis = self.state.analysis_reports.get("identifiability", {})
        if not analysis.get("conclusive", False):
            return "inconclusive", None
        if candidate["objective"] > self.validator.max_objective or candidate["max_error"] > self.validator.max_error:
            return "rejected_training", None
        candidate_path = self.asset.export(candidate["parameters"], self.run_directory / "candidate_asset.json")
        self.state.artifact_refs["candidate_asset"] = str(candidate_path)
        loaded = self.asset.reload(candidate_path)
        reloaded = dict(loaded.baseline_parameters)
        # Assets that store parameters at reduced precision reload within the Rollout readback tolerance.
        rtol = getattr(self.rollout, "parameter_rtol", 0.0)
        atol = getattr(self.rollout, "parameter_atol", 0.0)
        if reloaded.keys() != candidate["parameters"].keys() or any(
            not math.isclose(float(reloaded[k]), float(v), rel_tol=rtol, abs_tol=atol)
            for k, v in candidate["parameters"].items()
        ):
            raise ValueError("exported/reloaded asset parameters differ from selected candidate")
        self.state.analysis_reports["export_roundtrip"] = {
            "selected": candidate["parameters"],
            "reloaded": reloaded,
            "readback_rtol": rtol,
            "readback_atol": atol,
        }
        best_result, best_index = self._best
        acceptance = self._validate(loaded, best_result.features[best_index])
        published = None
        if acceptance == "accepted":
            release = self.run_directory / "release"
            release.mkdir(exist_ok=True)
            published = loaded.release(candidate_path, release)
            write_json(release / "template.json", self.template.snapshot())
            write_json(
                release / "manifest.json",
                {
                    "asset": published.name,
                    "template": "template.json",
                    "identity": self.state.identity,
                    "parameters": candidate["parameters"],
                    "analysis": analysis,
                    "validation": self.state.validation_report,
                },
            )
            self.state.artifact_refs["released_asset"] = str(published)
        return acceptance, published

    def run(self) -> TuningResult:
        """Start with ``result = tuning.run()``. Calling ``prepare()``, ``sensitivity()``,
        ``identifiability(report)``, and ``evaluate_batch(...)`` manually requires following
        the lifecycle, freezing, and budget protocols. Let ``run()`` manage those steps, using
        a fresh instance for each run."""
        if self._started:
            raise RuntimeError("Tuning objects cannot be run twice")
        acceptance, published = "run_failed", None
        try:
            try:
                self.prepare()
                self.identifiability(self.sensitivity())
                self.optimizer.initialize(self.parameters)
                while True:
                    self.state.optimizer_snapshot.update(
                        {
                            "state": self.optimizer.state_dict(),
                            "diagnostics": self.optimizer.diagnostics(),
                        }
                    )
                    count = self._authorize(
                        "train",
                        self.optimizer.batch_size,
                        self.evidence.train_data,
                        minimum_batch=self.optimizer.batch_size if self.optimizer.full_batch else 1,
                    )
                    trials = self.optimizer.ask(count)
                    result = self._execute(trials, self.evidence.train_data, "train")
                    self.optimizer.tell(result)
                    self.state.optimizer_snapshot = {
                        "state": self.optimizer.state_dict(),
                        "diagnostics": self.optimizer.diagnostics(),
                    }
                    if hasattr(self.optimizer, "checkpoint"):
                        checkpoint = self.run_directory / "checkpoints" / f"{self._counter:05d}.pkl"
                        checkpoint.parent.mkdir(exist_ok=True)
                        temporary = checkpoint.with_suffix(".tmp")
                        temporary.write_bytes(self.optimizer.checkpoint())
                        temporary.replace(checkpoint)
                        self.state.optimizer_snapshot["checkpoint"] = str(checkpoint.relative_to(self.run_directory))
                    self._save()
            except WorkStopped as stop:
                self.state.termination_reason = stop.reason
            except Exception as error:
                # Do not modify existing files after workspace preparation fails.
                if not self._started:
                    raise
                self.state.termination_reason = self._failure(error)
            try:
                acceptance, published = self._finish()
            except Exception as error:
                self._failure(error)
                acceptance, published = "run_failed", None
            if self._baseline is not None and self._best is not None:
                try:
                    best, index = self._best
                    calibrated = tuple(self._replayed_episodes) or tuple(
                        e for e in best.episode_records if e.trial_id == best.trial_ids[index]
                    )
                    self.comparison = self.play.compare(
                        self._baseline.episode_records,
                        calibrated,
                        self.evidence.train_data,
                        accepted=acceptance == "accepted",
                    )
                    self.comparison["identity"] = plain(self.state.identity)
                    self.comparison["baseline_parameters"] = dict(self.asset.baseline_parameters)
                    self.comparison["calibrated_parameters"] = self.state.best_candidate["parameters"]
                    self.play.export_usd(self.comparison, self.run_directory / "comparison.usda")
                    self.state.artifact_refs["comparison_usd"] = "comparison.usda"
                except Exception as error:
                    self.state.errors.append(f"presentation: {type(error).__name__}: {error}")
            self.state.phase = "completed"
            self._save()
            result = TuningResult(
                acceptance,
                self.state.termination_reason or "unknown",
                self.state.best_candidate["parameters"] if self.state.best_candidate else None,
                published,
                self.run_directory,
            )
            write_json(self.run_directory / "result.json", result)
            return result
        finally:
            self.rollout.close()


def _batch_summary(result: BatchResult) -> dict[str, Any]:
    """A batch record without traces or per-sample features: scores, statuses and bindings."""
    return {
        "trial_ids": result.trial_ids,
        "search_values": result.search_values,
        "parameter_values": result.parameter_values,
        "objectives": result.objectives,
        "metrics": result.metrics,
        "constraints": result.constraints,
        "valid_mask": result.valid_mask,
        "episode_records": [
            {
                "trial_id": e.trial_id,
                "experiment_id": e.experiment_id,
                "repeat": e.repeat,
                "status": e.status,
                "error": e.error,
                "applied_parameters": e.applied_parameters,
            }
            for e in result.episode_records
        ],
        "identity": result.identity,
        "purpose": result.purpose,
        "records": "summary",
    }
