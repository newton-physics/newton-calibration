# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare G1 data and state conventions for the shared WM parameter fitter."""

# ruff: noqa: PLC0415 -- Load optional model dependencies at execution boundaries.

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import fit_world_model_parameters


def _dense_loss(*args, **kwargs):
    from .objective import dense_loss

    return dense_loss(*args, **kwargs)


def _map_starts(fitting, trajectories, starts, window):
    return fitting.map_starts(trajectories, starts, window)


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
    robot_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run fixed Adam identification and export the unaccepted last-update candidate."""
    from .arguments import IDENTIFICATION
    from .data import DenseTrajectories, FitCandidates, development_windows, stratified
    from .model import load_world_model
    from .parameters import DIM, Ideal

    config = {**IDENTIFICATION, **dict(settings or {})}
    if robot_profile is None:
        from examples.wm_calibration.config import load_profile

        robot_profile = load_profile(Path(__file__).parents[1] / "wm_calibration/configs/g1.json")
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
    manifest = json.loads(paths["development_manifest"].read_text())
    if "identification_clips" not in manifest:
        raise ValueError("development manifest must declare the identification clips")
    from .arguments import HELDOUT_CLIPS

    clip_names = json.loads((Path(__file__).parent / "evidence/clips.json").read_text())["clips"]
    expected_clips = [index for index, name in enumerate(clip_names) if name not in HELDOUT_CLIPS]
    if sorted(manifest["identification_clips"]) != expected_clips:
        raise ValueError("identification must exclude the four fixed held-out motion clips")
    dataset = DenseTrajectories(
        paths["data"], paths["configs"], clips=manifest["identification_clips"], load_theta=False
    )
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
    frozen_model = load_world_model(paths["model"], str(device))
    case = {
        "model": frozen_model,
        "data": dataset,
        "fit": fitting,
        "windows": windows,
        "initial": initial,
        "paths": paths,
        "dense_loss": _dense_loss,
        "sample": stratified,
        "map_starts": _map_starts,
        "uses_privileged_window_initial_state": True,
        "sensor_observations_only": True,
        "reference_steps": list(range(1, config["window"] + 1)),
        "data_identity": dataset.data_sha256,
        "source_paths": [
            Path(__file__).with_name(name)
            for name in ("calibration.py", "data.py", "model.py", "objective.py", "parameters.py")
        ],
    }
    return fit_world_model_parameters(case, out, settings=config, device=device, robot_profile=robot_profile)
