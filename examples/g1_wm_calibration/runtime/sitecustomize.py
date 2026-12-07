# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Activate the G1 task overlay for an explicitly launched recipe subprocess."""

import hashlib
import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path


class _G1RuntimeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, modules):
        self.modules = modules

    def find_spec(self, fullname, path=None, target=None):
        entry = self.modules.get(fullname)
        if entry is None:
            return None
        source, package = entry
        return importlib.util.spec_from_file_location(
            fullname, source, submodule_search_locations=[str(source.parent)] if package else None
        )


def _activate():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    modules = {}
    for relative, record in manifest["files"].items():
        source = root / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError(f"G1 runtime source checksum mismatch: {relative}")
        parts = Path(relative).parts
        if len(parts) >= 4 and parts[0] == "source" and source.suffix == ".py":
            names = list(parts[2:])
            package = names[-1] == "__init__.py"
            names = names[:-1] if package else [*names[:-1], source.stem]
            modules[".".join(names)] = (source, package)
    sys.meta_path.insert(0, _G1RuntimeFinder(modules))


if os.environ.get("G1_WM_RUNTIME_OVERLAY") == "1":
    try:
        _activate()
    except Exception as error:
        # Python ignores ordinary sitecustomize failures; a bad source lock must stop the command.
        sys.stderr.write(f"Cannot activate the G1 runtime: {error}\n")
        sys.stderr.flush()
        os._exit(78)
