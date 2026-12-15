.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

API Reference
=============

.. currentmodule:: newton_calibration

.. autosummary::
   :toctree: _generated
   :nosignatures:

   Asset
   BatchEnvironment
   BatchResult
   CMAES
   Decision
   DecisionResult
   Environment
   Episode
   Evaluator
   Evidence
   Experiment
   GridSearch
   LevenbergMarquardt
   Optimizer
   Parameter
   Parameters
   Play
   Rollout
   RunState
   SimulationError
   Template
   Trace
   TrialBatch
   Tuning
   TuningResult
   Validator

Experimental world-model workflow
---------------------------------

Every symbol in this domain module is experimental and may change without
the normal deprecation period. See the :doc:`../world-model-calibration` guide.

.. currentmodule:: newton_calibration.world_model

.. autosummary::
   :toctree: _generated
   :nosignatures:

   EuclideanStateSpace
   FloatingBaseStateSpace
   StateSpace
   USDParameterSpec
   collect_world_model_data
   compute_loss_stride
   create_world_model
   dense_world_model_loss
   evaluate_world_model
   export_perturbed_usd
   extract_usd_spec
   fit_world_model_normalizers
   fit_world_model_parameters
   flatten_base_usd
   read_usd_physical
   resolve_usd_path
   run_world_model_training
   triangle_ok
   world_model_evaluation_sets
   world_model_learning_rate
