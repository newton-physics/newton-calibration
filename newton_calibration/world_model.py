# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental training and parameter identification with differentiable world models.

Robot examples supply their state algebra, observations, dataset and simulator.
Every callable exported by this module is experimental and may change without
a deprecation period. Importing it does not import Torch, any robot example,
or a simulation backend.
"""

from ._src.world_model import fit_world_model_parameters
from ._src.world_model_collection import collect_world_model_data
from ._src.world_model_config import attach_profile as attach_robot_profile
from ._src.world_model_config import effective_profile as effective_robot_profile
from ._src.world_model_config import load_adapter as load_robot_adapter
from ._src.world_model_config import load_profile as load_robot_profile
from ._src.world_model_config import profile_defaults as robot_profile_defaults
from ._src.world_model_config import profile_identity as robot_profile_identity
from ._src.world_model_config import runtime_options as robot_runtime_options
from ._src.world_model_config import validate_profile as validate_robot_profile
from ._src.world_model_learning import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)

__all__ = [
    "attach_robot_profile",
    "collect_world_model_data",
    "effective_robot_profile",
    "evaluate_world_model",
    "fit_world_model_normalizers",
    "fit_world_model_parameters",
    "load_robot_adapter",
    "load_robot_profile",
    "robot_profile_defaults",
    "robot_profile_identity",
    "robot_runtime_options",
    "run_world_model_training",
    "validate_robot_profile",
    "world_model_evaluation_sets",
    "world_model_learning_rate",
]
