# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared subprocess execution and stage-log recording for workflow adapters."""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

from .artifacts import write_json
from .config import profile_identity


def execute_commands(
    stage: str,
    commands: list[list[str]],
    *,
    workspace: Path,
    cwd: Path,
    env: dict[str, str],
    dry_run: bool = False,
    profile: dict | None = None,
) -> None:
    """Run stage commands sequentially, retaining logs and timing receipts."""
    for index, command in enumerate(commands):
        print(shlex.join(command), flush=True)
        if dry_run:
            continue
        logs = workspace / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stem = f"{stage}-{time.time_ns()}-{index}"
        started = time.time()
        with (logs / f"{stem}.log").open("x") as stream:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                returncode = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        receipt = {
            "argv": command,
            "returncode": returncode,
            "started_unix": started,
            "duration_seconds": time.time() - started,
            "log": str(logs / f"{stem}.log"),
        }
        if profile is not None:
            receipt["profile_identity"] = profile_identity(profile)
        write_json(logs / f"{stem}.json", receipt)
        if returncode:
            print((logs / f"{stem}.log").read_text()[-12000:], file=sys.stderr)
            raise subprocess.CalledProcessError(returncode, command)
