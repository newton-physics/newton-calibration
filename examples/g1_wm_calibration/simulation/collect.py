# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect the original four-offset WM corpus or a synthetic target at 500 Hz.

Each train_o0..3 shard has exactly 1088 environments: configurations in the
train/test rows, clip (environment + offset) % 40, and one environment block.
A target shard has 40 environments, one per clip. States include the terminal
physics state; each 50 Hz controller action occupies ten successive 500 Hz
rows, followed by a zero terminal action. No interpolation is performed.
"""

from __future__ import annotations

import json
import mmap
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..artifacts import sha256_file as sha256
from ..artifacts import write_json
from ._artifacts import require_empty
from .session import create_parser as _runtime_parser
from .session import parse_runtime_args, runtime_input_manifest, session
from .timing import PhysicsTiming


def release_pages(array):
    if isinstance(array, np.memmap):
        array.flush()
        if hasattr(array._mmap, "madvise"):
            array._mmap.madvise(mmap.MADV_DONTNEED)


def write_shard_fine(out: Path, record: dict, config_of_env: np.ndarray, offset: int) -> dict:
    """Transpose the time-major disk spool once, using at most a 64-fine-frame copy.

    Same env-major state/action bytes and index semantics as the historical writer.
    Environment count, controller calls and scene-update hook are unchanged.
    """
    out.mkdir(parents=True, exist_ok=True)
    k = record["substeps"]
    lengths = k * record["length"] + 1
    first = np.r_[0, np.cumsum(lengths[:-1])]
    total = int(lengths.sum())
    states = np.lib.format.open_memmap(
        out / "states.npy", mode="w+", dtype=np.float32, shape=(total, record["states"].shape[2])
    )
    actions = np.lib.format.open_memmap(out / "actions.npy", mode="w+", dtype=np.float32, shape=(total, 29))
    index = np.zeros((len(lengths), 6), dtype=np.int64)
    for low in range(0, int(lengths.max()), 64):
        high = min(low + 64, int(lengths.max()))
        chunk = np.array(record["states"][low:high], copy=True)
        for e, n in enumerate(lengths):
            end = min(high, int(n))
            if end > low:
                states[int(first[e]) + low : int(first[e]) + end] = chunk[: end - low, e]
        release_pages(record["states"])
        release_pages(states)
    for low in range(0, int(record["length"].max()), 64):
        high = min(low + 64, int(record["length"].max()))
        chunk = np.array(record["actions"][low:high], copy=True)
        for e, length in enumerate(record["length"]):
            end = min(high, int(length))
            if end > low:
                actions[int(first[e]) + low * k : int(first[e]) + end * k] = np.repeat(chunk[: end - low, e], k, axis=0)
        release_pages(record["actions"])
        release_pages(actions)
    for e, n in enumerate(lengths):
        actions[int(first[e] + n - 1)] = 0.0
        index[e] = (config_of_env[e], record["clip"][e], first[e], n, record["failed"][e], offset)
    release_pages(states)
    release_pages(actions)
    with (out / "index.npy.tmp").open("xb") as stream:
        np.save(stream, index)
    (out / "index.npy.tmp").replace(out / "index.npy")
    summary = {
        "trajectories": len(index),
        "states": total,
        "substeps": k,
        "failed": int(record["failed"].sum()),
        "seconds": record["seconds"],
        "storage": "time-major disk mmap spool; bounded transpose; unchanged environment slots and simulation calls",
    }
    write_json(out / "summary.json", summary)
    return summary


def create_parser():
    parser = _runtime_parser(__doc__)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--ideal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "test"], help="train test, or real.")
    offsets = parser.add_mutually_exclusive_group()
    offsets.add_argument("--offset", type=int, choices=range(4))
    offsets.add_argument("--offsets", nargs="+", help="WM corpus offsets; default: 0 1 2 3.")
    parser.add_argument("--target-usd", type=Path, help="Existing target asset; otherwise author a separate copy.")
    parser.add_argument("--log-every", type=int, default=1000)
    return parser


def collection_shards(args) -> list[tuple[Path, int]]:
    """Resolve exact shard destinations before any file or simulator is created."""
    splits = [part for value in args.splits for part in value.split(",")]
    if splits == ["real"]:
        if args.offset not in (None, 0) or args.offsets is not None:
            raise ValueError("Target collection uses offset 0 and every motion clip once")
        return [(args.out, 0)]
    if set(splits) != {"train", "test"} or len(splits) != 2:
        raise ValueError("WM collection requires --splits train test; target collection uses --splits real")
    if args.target_usd is not None:
        raise ValueError("--target-usd applies only to --splits real")
    if args.offset is not None:
        return [(args.out, args.offset)]
    offsets = [int(part) for value in (args.offsets or ["0", "1", "2", "3"]) for part in value.split(",")]
    if sorted(offsets) != [0, 1, 2, 3]:
        raise ValueError("The WM corpus requires exactly four offsets: 0 1 2 3")
    return [(args.out / f"train_o{offset}", offset) for offset in offsets]


def _collect_one(args, out: Path, offset: int, configs, ideal_info: dict, timing: PhysicsTiming) -> dict:
    from .apply import apply_configs, rows  # noqa: PLC0415
    from .rollout import play_fine  # noqa: PLC0415
    from .session import load_policy  # noqa: PLC0415

    is_target = [part for value in args.splits for part in value.split(",")] == ["real"]
    out.mkdir(parents=True)
    shutil.copyfile(args.configs, out / "configs.npz")
    if is_target:
        from .target_asset import write_target_asset  # noqa: PLC0415

        matches = np.flatnonzero(configs["split"] == "real")
        if len(matches) != 1:
            raise ValueError("Expected exactly one real configuration")
        target = int(matches[0])
        usd = args.target_usd or write_target_asset(
            args.usd, out / "target_asset", configs, target, ideal_info["joints"]
        )
        config_of_env = np.full(40, target)
    else:
        config_of_env = np.flatnonzero(np.isin(configs["split"], ("train", "test")))
        if len(config_of_env) != 1088 or np.count_nonzero(configs["split"] == "train") != 1024:
            raise ValueError("WM collection requires 1024 train and 64 test configurations, one block")
        usd = args.usd
    input_paths = {
        "configs": args.configs,
        "ideal": args.ideal,
        "policy_checkpoint": args.checkpoint,
        "target_usd" if is_target else "ideal_usd": usd,
    }
    inputs = {name: {"sha256": sha256(path)} for name, path in input_paths.items()}
    runtime_hashes, runtime_files = runtime_input_manifest(args)
    with session(args, num_envs=len(config_of_env), usd_path=usd, armature_from_usd=is_target) as (
        env,
        native,
        checkpoint,
        env_cfg,
    ):
        motion_names = list(native.command_manager.get_term("motion").motion.names)
        if len(motion_names) != 40:
            raise ValueError("The retained collection requires exactly 40 motion clips")
        if is_target:
            command = native.command_manager.get_term("motion")
            command.xi[:, 1:30] = command.xi.new_tensor(configs["offset"][target]).expand(40, -1)
        else:
            apply_configs(native, rows(configs, config_of_env), ideal_info["scene_body_index"])
        record = play_fine(
            env,
            native,
            load_policy(checkpoint, native, env_cfg),
            offset=offset,
            log_every=args.log_every,
            storage_dir=out / ".recording",
        )
    if record["substeps"] != timing.control_stride or record["states"].shape[2] != 71:
        raise ValueError("Expected ten actual 2 ms physics states per 29-action controller step, state dimension 71")
    summary = write_shard_fine(out, record, config_of_env, offset)
    summary.update(
        timing=timing.to_dict(),
        collection="new_simulation_every_physics_step",
        downsampled=False,
        control_steps_by_trajectory=[int(length) for length in record["length"]],
        failed_by_trajectory=[bool(failed) for failed in record["failed"]],
        clips=record["clip"].tolist(),
        motion_names=motion_names,
        formal_collection_eligible=record["collection_trace"]["formal"],
        max_control_steps=None,
        actual_timing=record["actual_timing"],
        physics_step_trace=record["physics_step_trace"],
        collection_trace=record["collection_trace"],
        inputs=inputs,
        runtime_inputs_sha256=runtime_hashes,
        runtime_input_files_sha256=runtime_files,
    )
    write_json(out / "summary.json", summary)
    for name in ("states", "actions"):
        del record[name]
    shutil.rmtree(out / ".recording")
    write_json(
        out / "complete.json",
        {
            "kind": "g1_wm_dense500_collection",
            "schema_version": 1,
            "status": "complete",
            "timing": timing.to_dict(),
            "summary": summary,
            "file_sha256": {
                name: sha256(out / name) for name in ("states.npy", "actions.npy", "index.npy", "configs.npz")
            },
        },
    )
    return summary


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_runtime_args(create_parser(), argv)
    timing = PhysicsTiming(args.physics_dt, args.control_dt)
    shards = collection_shards(args)
    require_empty([path for path, _offset in shards])
    if len(shards) > 1:
        # A fresh runtime process per shard retains the original launcher lifecycle.
        child_args = []
        index = 0
        while index < len(argv):
            value = argv[index]
            if value == "--out":
                index += 2
            elif value == "--offsets":
                index += 1
                while index < len(argv) and not argv[index].startswith("--"):
                    index += 1
            elif value.startswith(("--out=", "--offsets=")):
                index += 1
            else:
                child_args.append(value)
                index += 1
        for out, offset in shards:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "examples.g1_wm_calibration.simulation.collect",
                    *child_args,
                    "--out",
                    str(out),
                    "--offset",
                    str(offset),
                ],
                check=True,
            )
        return
    ideal_info = json.loads(args.ideal.read_text())
    with np.load(args.configs, allow_pickle=False) as configs:
        for out, offset in shards:
            summary = _collect_one(args, out, offset, configs, ideal_info, timing)
            print("COLLECT_DONE", out, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
