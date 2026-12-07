# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small artifact helpers used by the external-runtime stages."""

from __future__ import annotations

from pathlib import Path


def require_empty(paths) -> None:
    existing = [str(path) for path in map(Path, paths) if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
