# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Use the shared system-agnostic configuration API for example workflow orchestration."""

from newton_calibration import world_model as _shared

attach_profile = _shared.attach_profile
effective_profile = _shared.effective_profile
load_adapter = _shared.load_adapter
load_profile = _shared.load_profile
profile_defaults = _shared.profile_defaults
profile_identity = _shared.profile_identity
runtime_options = _shared.runtime_options
validate_profile = _shared.validate_profile
