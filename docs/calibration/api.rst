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

Every callable in this domain module is experimental; its adapter contract
may change without the normal deprecation period. See the
:doc:`../world-model-calibration` guide.

.. currentmodule:: newton_calibration.world_model

.. autosummary::
   :toctree: _generated
   :nosignatures:

   attach_robot_profile
   collect_world_model_data
   effective_robot_profile
   fit_world_model_parameters
   load_robot_adapter
   load_robot_profile
   robot_profile_defaults
   robot_profile_identity
   robot_runtime_options
   validate_robot_profile
   evaluate_world_model
   fit_world_model_normalizers
   run_world_model_training
   world_model_evaluation_sets
   world_model_learning_rate
