# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental training and parameter identification with differentiable world models.

This domain module is independent of robot morphology and simulator backends.
Fixed-base and vector-state systems use :class:`EuclideanStateSpace`; floating-base
articulated systems use :class:`FloatingBaseStateSpace`. Every symbol exported by
this module is experimental and may change without a deprecation period.
Importing it does not load Torch, USD, or any simulator.
"""

from ._src.world_model import fit_world_model_parameters
from ._src.world_model_collection import collect_world_model_data
from ._src.world_model_learning import (
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
    world_model_learning_rate,
)
from ._src.world_model_network import (
    EuclideanStateSpace,
    FloatingBaseStateSpace,
    StateSpace,
    compute_loss_stride,
    create_world_model,
    dense_world_model_loss,
)
from ._src.world_model_usd import (
    USDParameterSpec,
    export_perturbed_usd,
    extract_usd_spec,
    flatten_base_usd,
    read_usd_physical,
    resolve_usd_path,
    triangle_ok,
)

__all__ = [
    "EuclideanStateSpace",
    "FloatingBaseStateSpace",
    "StateSpace",
    "USDParameterSpec",
    "collect_world_model_data",
    "compute_loss_stride",
    "create_world_model",
    "dense_world_model_loss",
    "evaluate_world_model",
    "export_perturbed_usd",
    "extract_usd_spec",
    "fit_world_model_normalizers",
    "fit_world_model_parameters",
    "flatten_base_usd",
    "read_usd_physical",
    "resolve_usd_path",
    "run_world_model_training",
    "triangle_ok",
    "world_model_evaluation_sets",
    "world_model_learning_rate",
]
