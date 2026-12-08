# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental training and parameter identification with differentiable world models.

This domain module is independent of robot morphology, state geometry, and
simulator backends. Systems with vector states can use
:class:`EuclideanStateSpace` directly; systems with Lie-group or partial
observation geometry subclass :class:`StateSpace`. Every symbol exported by
this module is experimental and may change without a deprecation period.
Importing it does not load Torch, ParallelNeRD, any example, or a simulator.
"""

from ._src.world_model import fit_world_model_parameters
from ._src.world_model_collection import collect_world_model_data
from ._src.world_model_config import (
    attach_profile,
    effective_profile,
    load_adapter,
    load_profile,
    profile_defaults,
    profile_identity,
    runtime_options,
    validate_profile,
)
from ._src.world_model_learning import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)
from ._src.world_model_network import (
    EuclideanStateSpace,
    StateSpace,
    create_world_model,
    dense_world_model_loss,
)

__all__ = [
    "EuclideanStateSpace",
    "StateSpace",
    "attach_profile",
    "collect_world_model_data",
    "create_world_model",
    "dense_world_model_loss",
    "effective_profile",
    "evaluate_world_model",
    "fit_world_model_normalizers",
    "fit_world_model_parameters",
    "load_adapter",
    "load_profile",
    "profile_defaults",
    "profile_identity",
    "run_world_model_training",
    "runtime_options",
    "validate_profile",
    "world_model_evaluation_sets",
    "world_model_learning_rate",
]
