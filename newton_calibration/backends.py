# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional batch execution backends."""

from ._src.backends import ThreadedBatchEnvironment

__all__ = ["ThreadedBatchEnvironment"]
