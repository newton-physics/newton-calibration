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

Every symbol in this domain module is experimental; its adapter contract
may change without the normal deprecation period. See the
:doc:`../world-model-calibration` guide.

.. currentmodule:: newton_calibration.world_model

.. autosummary::
   :toctree: _generated
   :nosignatures:

   EuclideanStateSpace
   StateSpace
   attach_profile
   collect_world_model_data
   create_world_model
   dense_world_model_loss
   effective_profile
   evaluate_world_model
   fit_world_model_normalizers
   fit_world_model_parameters
   load_adapter
   load_profile
   profile_defaults
   profile_identity
   run_world_model_training
   runtime_options
   validate_profile
   world_model_evaluation_sets
   world_model_learning_rate
