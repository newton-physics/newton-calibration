# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Use the shared configuration API for example workflow orchestration."""

from newton_calibration import world_model as _shared

attach_profile = _shared.attach_robot_profile
effective_profile = _shared.effective_robot_profile
load_adapter = _shared.load_robot_adapter
load_profile = _shared.load_robot_profile
profile_defaults = _shared.robot_profile_defaults
profile_identity = _shared.robot_profile_identity
runtime_options = _shared.robot_runtime_options
validate_profile = _shared.validate_robot_profile
