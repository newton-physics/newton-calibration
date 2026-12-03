# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compose the actuator calibration from the standard Tuning members."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from newton_calibration import Evaluator, Play, Rollout, Tuning

from .asset import ArticulationAsset
from .config import ActuatorCase, build_case, load_config, make_search, make_template, make_validator
from .data import load_evidence, resolve_asset

# Newton stores joint quantities in single precision.
READBACK = {"parameter_rtol": 1e-6, "parameter_atol": 1e-9}


def as_case(config):
    """An :class:`ActuatorCase` from a case, a validated configuration, or a configuration file path."""
    if isinstance(config, ActuatorCase):
        return config
    if isinstance(config, (str, os.PathLike)):
        config = load_config(config)
    return build_case(config)


def scored_samples(experiment):
    """Time samples of ``experiment`` that the Evaluator scores."""
    if experiment.mask is None:
        return len(np.asarray(experiment.reference))
    mask = np.asarray(experiment.mask, dtype=bool)
    return int(mask.reshape(len(mask), -1).any(axis=1).sum())


def make_tuning(
    config,
    usd_path=None,
    workspace="workspace/actuator",
    *,
    evidence=None,
    data_root=None,
    device=None,
):
    """Return a Tuning that evaluates each generation in ``search.world_count`` replicated worlds.

    Args:
        config: Configuration file path, validated :class:`.schema.ActuatorConfig`, or
            :class:`ActuatorCase`.
        usd_path: Robot USD; without it, the configured dataset file at the pinned revision.
        workspace: Run directory root.
        evidence: Experiments to calibrate against, for example built with
            :func:`.data.experiment` from your own recordings. Without it, the configured
            dataset is loaded. Each experiment needs ``command_q`` and ``initial_q`` inputs
            and position references for the configured joints, sampled at the control rate.
        data_root: Local directory that replaces the remote dataset source.
        device: Warp device.
    """
    case = as_case(config)
    usd_path = resolve_asset(case.config.asset, case.config.dataset, usd_path, data_root)
    if evidence is None:
        evidence = load_evidence(case, data_root)
    train, validation = evidence.train_data, evidence.validation_data
    scored = sum(scored_samples(e) for e in train)
    template = make_template(case, [e.id for e in train + validation], scored)
    optimizer, decision = make_search(case, len(train), len(validation))
    world_count = case.config.search.world_count
    rollout = Rollout(worlds=world_count, **READBACK)
    asset = ArticulationAsset(
        case.parameters.as_dict(case.parameters.baseline),
        usd_path=usd_path,
        joints=case.joints,
        fixed_parameters=case.fixed_parameters,
        fixed_base=case.config.asset.fixed_base,
        world_count=world_count,
        # Every chunk replays all training recordings in one pass, one world per candidate and recording.
        recordings=[e.inputs for e in train],
        device=device,
    )
    return Tuning(
        evidence=evidence,
        asset=asset,
        evaluator=Evaluator(loss="squared_error"),
        parameters=case.parameters,
        rollout=rollout,
        optimizer=optimizer,
        decision=decision,
        validator=make_validator(case),
        template=template,
        play=Play(),
        workspace=Path(workspace),
        allow_rank_reduction=case.config.analysis.allow_rank_reduction,
        orthogonalize=case.config.analysis.orthogonalize,
        # Long recordings: per-candidate traces would dominate run time and disk use.
        record_traces=case.config.record_traces,
    )
