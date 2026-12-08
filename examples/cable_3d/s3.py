# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage S3: release dynamics of the 3D cable with generalized Maxwell bending and twisting.

    python -m examples.cable_3d.s3 [--dataset DEV.json] [--release RELEASE.npz] \
        [--release-summary RELEASE.json] [--s2-run S2_RUN] [--baseline BASELINE.json] \
        [--thresholds THRESHOLDS.json] [--run]

The files default to the bundled ``data/``, ``configs/s3-*.json`` and the archived S2 run
(``archive/s2``).

Evidence: the EXP-01 development takes with a usable release (RELEASE.json, written by the processing
step that detects lift and release from the band chain). Each take is the band slots relative to the
first band, 0-2 s after release at 60 Hz, after a 20 Hz low-pass; unseen bands are masked.

Model: the dynamic reference rod (refrod_dyn) with the frozen S2 statics (relaxed stiffness, rest
curvature, clamp tilt, roll corrections and clamp distances from S2_RUN). Before the lift the cable
is relaxed; the farthest band visible through the hold follows its measured path with a stiff spring
(quasi-static); at the release the spring is removed. Free: a fast and a slow Maxwell branch
(stiffness and relaxation time each), applied to bending and, scaled by the S2 twist ratio, twisting.
The simulated trajectories get the same low-pass before they are compared.
"""

import argparse
import json
import math
import multiprocessing
import os
import threading
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from newton_calibration import (
    Asset,
    Decision,
    Environment,
    Evaluator,
    Evidence,
    Experiment,
    Parameter,
    Parameters,
    Play,
    Rollout,
    SimulationError,
    Template,
    Trace,
    Tuning,
    Validator,
)

from .evidence import SCALE_M, experiments, load_records
from .lm import LevenbergMarquardt

DEV_LENGTHS = (0.30, 0.50)
WINDOW_S = 2.0
RATE_HZ = 60.0
LOWPASS_HZ = 20.0
MIN_RUN_S = 0.3  # shorter visible runs of a band are masked: the low-pass needs a few periods
MAX_FILL_S = 0.1  # gaps up to this long are bridged for filtering only (never scored)
PRE_S = 0.5  # measured samples before the release kept for filtering

NUMERIC = {
    "solver": "reference_rod_dynamic_float64",
    "dt": 5.0e-4,
    "solver_tolerance": 1.0e-9,
    "quasi_static_step_s": 0.05,
}
# 5 mm, not the 10 mm of S2: a 0.50 m take lifted 418 mm is strongly bent while held, and at 10 mm
# the held shape changed by up to 1.67 mm under segment/2 (gate 1.0 mm). Convergence is second order
# (10 -> 5 mm 1.67 mm, 5 -> 2.5 mm 0.43 mm at that point).
DISCRETIZATION = {"segment_length_m": 0.005}
REFINEMENTS = (
    {"numeric_settings": {"dt": NUMERIC["dt"] / 2}},
    {"discretization": {"segment_length_m": DISCRETIZATION["segment_length_m"] / 2}},
    {"numeric_settings": {"quasi_static_step_s": NUMERIC["quasi_static_step_s"] / 2}},
)
BRANCH_PARAMETERS = {  # name: (lower, upper, unit); log transform
    "fast_stiffness": (5.0e-4, 2.0e-2, "N m^2"),
    "fast_tau_s": (0.02, 1.0, "s"),
    "slow_stiffness": (1.0e-4, 1.0e-2, "N m^2"),
    "slow_tau_s": (1.0, 30.0, "s"),
}


def lowpass(t, y, hz=LOWPASS_HZ):
    """Zero-phase 4th-order Butterworth low-pass of uniformly sampled y (time along axis 0)."""
    fs = 1.0 / float(np.median(np.diff(t)))
    sos = butter(4, hz, fs=fs, output="sos")
    return sosfiltfilt(sos, y, axis=0)


def _filtered_runs(t, y, hz):
    """Low-pass one band coordinate with gaps: bridge gaps up to MAX_FILL_S, filter each run long
    enough, return the filtered series (NaN outside usable runs) and the mask of measured samples."""
    seen = ~np.isnan(y)
    out = np.full_like(y, np.nan)
    if seen.sum() < 2:
        return out, seen
    good = np.flatnonzero(seen)
    filled = y.copy()
    for a, b in pairwise(good):
        if 1 < b - a and t[b] - t[a] <= MAX_FILL_S:
            filled[a + 1 : b] = np.interp(t[a + 1 : b], [t[a], t[b]], [y[a], y[b]])
    ok = ~np.isnan(filled)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if t[stop - 1] - t[start] >= MIN_RUN_S:
            out[start:stop] = lowpass(t[start:stop], filled[start:stop], hz)
    return out, seen


def grid():
    return np.arange(int(round(WINDOW_S * RATE_HZ)) + 1) / RATE_HZ


def measured_reference(t, bands, hz=LOWPASS_HZ):
    """Reference (grid, 3 (S-1)) in metres relative to the first band and its mask.

    t: times relative to the release (s, 120 Hz); bands: (frames, slots, 3) mm with NaN where unseen.
    """
    g = grid()
    filt = np.full(bands.shape, np.nan)
    seen = np.zeros(bands.shape, dtype=bool)
    for s in range(bands.shape[1]):
        for c in range(3):
            filt[:, s, c], seen[:, s, c] = _filtered_runs(t, bands[:, s, c], hz)
    idx = np.array([int(np.argmin(np.abs(t - x))) for x in g])
    if np.abs(t[idx] - g).max() > 1e-6:
        raise ValueError("measured samples do not fall on the 60 Hz grid; check the release time")
    rel = (filt[idx, 1:] - filt[idx, :1]) / 1000.0
    ok = seen[idx, 1:] & seen[idx, :1] & ~np.isnan(rel)
    ok = ok.all(axis=2, keepdims=True) & np.ones_like(ok)
    return np.where(ok, rel, 0.0).reshape(len(g), -1), ok.reshape(len(g), -1)


def build_evidence(dataset, release_npz, release_summary, *, lengths=DEV_LENGTHS):
    """Experiments and settings for every usable development take."""
    _, recs = load_records(dataset, card="EXP-01", lengths=lengths)
    exps, s2_settings = experiments(recs, split="development")
    summary = json.loads(Path(release_summary).read_text())
    rz = np.load(release_npz)
    by_id = {f"{r['condition']}/{r['repeat']}": r for r in recs}
    out, settings = [], {}
    for e in exps:
        info = summary.get(e.id)
        if info is None or not info.get("usable"):
            continue
        t, bands = rz[f"{e.id}|t"], rz[f"{e.id}|bands"]
        pre_slots = rz[f"{e.id}|pre_slots"].astype(int)
        reference, mask = measured_reference(t, bands)
        if not mask.any():
            raise ValueError(f"{e.id}: no band seen after the release")
        pre = np.asarray(by_id[e.id]["pre"]["shape_mm"], float) / 1000.0
        arcs = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pre, axis=0), axis=1))]
        slot_arcs = np.interp(np.arange(int(pre_slots[-1]) + 1), pre_slots, arcs)
        if reference.shape[1] != 3 * (len(slot_arcs) - 1):
            raise ValueError(f"{e.id}: slot count of the trajectories differs from the pre-lift shape")
        out.append(Experiment(id=e.id, group=e.id, reference=reference, times=grid(), scale=SCALE_M, mask=mask))
        settings[e.id] = {
            **s2_settings[e.id],
            "slot_arcs_m": slot_arcs.tolist(),
            "spring_slot": int(rz[f"{e.id}|spring_slot"]),
            "release_t_s": float(info["detected"]["release_t"]),
            "path_t_s": np.round(rz[f"{e.id}|path_t"], 6).tolist(),
            "path_mm": np.round(rz[f"{e.id}|path"], 3).tolist(),
            "pre_first_band_mm": (pre[0] * 1000.0).tolist(),
            "lowpass_hz": LOWPASS_HZ,
        }
    if not out:
        raise ValueError("no usable release takes")
    return out, settings


# ---- forward model (runs in worker processes) ----

SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
}


def _pin_to_core(cores):
    os.sched_setaffinity(0, {cores.get()})


def worker_pool(workers):
    """Process pool of single-threaded workers, each pinned to its own CPU core.

    Forked workers inherit the parent's initialized thread pools, and JAX's CPU backend starts its
    own threads regardless of the XLA flags: 16 workers ran about 250 threads each on 32 cores (load
    near 300). Workers are therefore spawned with single-thread BLAS settings and each is pinned to
    one core, which bounds every thread it starts.
    """
    os.environ.update(SINGLE_THREAD_ENV)
    allowed = sorted(os.sched_getaffinity(0))
    workers = int(workers)
    if not 0 < workers <= len(allowed):
        raise ValueError(f"{workers} workers for {len(allowed)} available cores")
    ctx = multiprocessing.get_context("spawn")
    cores = ctx.Queue()
    for core in allowed[-workers:]:
        cores.put(core)
    return ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_pin_to_core, initargs=(cores,))


def _simulate(numeric, discretization, settings, params):
    for key, value in SINGLE_THREAD_ENV.items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"release model worker must run single-threaded: {key}={os.environ.get(key)!r}")
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("release model worker must be pinned to one core (use worker_pool)")
    from .release import ReleaseModel, material_from  # noqa: PLC0415  (jax only in workers)

    try:
        material = material_from(
            params,
            [(params["fast_stiffness"], params["fast_tau_s"]), (params["slow_stiffness"], params["slow_tau_s"])],
        )
        model = ReleaseModel(
            settings, params, material, segment=discretization["segment_length_m"], tol=numeric["solver_tolerance"]
        )
        dt = float(numeric["dt"])
        steps = int(round((WINDOW_S + 0.1) / dt))
        step_t = np.arange(1, steps + 1) * dt
        origin = model.origin(settings["pre_first_band_mm"])
        pos, held = model.run(
            settings["slot_arcs_m"],
            np.asarray(settings["path_t_s"]),
            np.asarray(settings["path_mm"]),
            origin,
            settings["release_t_s"],
            step_t,
            spring_slot=settings["spring_slot"],
            dt=dt,
            qs_step=float(numeric["quasi_static_step_s"]),
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    pre = int(round(PRE_S / dt))
    t = np.r_[-np.arange(pre, -1, -1) * dt, step_t]
    series = np.concatenate([np.repeat(held[None], pre + 1, axis=0), pos], axis=0)
    filt = lowpass(t, series.reshape(len(t), -1), settings["lowpass_hz"]).reshape(series.shape)
    g = grid()
    sampled = np.stack([np.interp(g, t, filt[:, k // 3, k % 3]) for k in range(filt.shape[1] * 3)], -1)
    sampled = sampled.reshape(len(g), -1, 3)
    rel = (sampled[:, 1:] - sampled[:, :1]) / 1000.0
    return {"values": rel.reshape(len(g), -1), "positions": sampled / 1000.0}


def _picklable(value):
    """Plain dicts and lists from the frozen (read-only) Template data, for the worker processes."""
    if isinstance(value, Mapping):
        return {k: _picklable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_picklable(v) for v in value]
    return value


class ReleaseEnvironment(Environment):
    def __init__(self, asset, template, params, settings):
        self.asset, self.template, self.settings = asset, template, _picklable(settings)
        self.applied_parameters = {k: float(v) for k, v in params.items()}

    def run(self, times, *, seed, deadline):
        if not np.allclose(times, grid(), atol=1e-9, rtol=0):
            raise ValueError("release experiments are observed on the fixed 60 Hz grid")
        future = self.asset.pool().submit(
            _simulate,
            _picklable(self.template.numeric_settings),
            _picklable(self.template.discretization),
            self.settings,
            self.applied_parameters,
        )
        out = future.result()
        if "error" in out:
            raise SimulationError(f"release model: {out['error']}")
        return Trace(grid(), out["values"], out["positions"])


class ReleaseCableAsset(Asset):
    """Threaded rollout hands each episode to a shared process pool (``workers`` processes)."""

    def __init__(self, baseline_parameters, *, config=None):
        super().__init__(baseline_parameters, config=config)
        self._pool = None
        self._lock = threading.Lock()

    def pool(self):
        with self._lock:
            if self._pool is None:
                self._pool = worker_pool(self.config.get("workers", 16))
            return self._pool

    def create_environment(self, template, parameter_values, experiment_settings):
        if template.numeric_settings.get("solver") != NUMERIC["solver"]:
            raise ValueError("ReleaseCableAsset runs the dynamic reference rod only")
        return ReleaseEnvironment(self, template, parameter_values, experiment_settings)


class ReleaseValidator(Validator):
    """Per-take point RMS over the scored band positions, with a limit per free length."""

    def __init__(self, limits, lengths_by_experiment):
        self.limits = dict(limits)
        self.rms_limits = {}
        for key, value in self.limits.items():
            if key.startswith("take_point_rms_m_"):
                if not (isinstance(value, (int, float)) and value > 0):
                    raise ValueError(f"threshold {key} must be positive")
                self.rms_limits[key.removeprefix("take_point_rms_m_")] = float(value)
        self.lengths = dict(lengths_by_experiment)
        missing = sorted(set(self.lengths.values()) - set(self.rms_limits))
        if missing:
            raise ValueError(f"thresholds lack take_point_rms_m_ for lengths {missing}")
        # the lifecycle's overall gate on the best candidate: mean over takes cannot exceed the loosest
        # per-take limit; there is no maximum-error gate (point RMS only, user decision)
        super().__init__(max_objective=(max(self.rms_limits.values()) / SCALE_M) ** 2 / 3.0, max_error=1.0e9)

    def validate(self, candidate_asset, validation_data, evaluate):
        if not validation_data:
            return {"passed": False, "status": "unvalidated", "experiments": []}
        reports = []
        for experiment in validation_data:
            result = evaluate(candidate_asset, (experiment,))
            episode = result.episode_records[0]
            ok = episode.status == "completed" and episode.trace is not None and bool(result.valid_mask[0])
            rms = float("inf")
            if ok:
                d = (np.asarray(episode.trace.values) - experiment.reference)[experiment.mask].reshape(-1, 3)
                rms = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
            limit = self.rms_limits[self.lengths[experiment.id]]
            reports.append(
                {
                    "experiment": experiment.id,
                    "valid": ok,
                    "point_rms_m": rms,
                    "limit_m": limit,
                    "passed": ok and rms <= limit,
                    "objective": float(result.objectives[0]),
                }
            )
        return {
            "passed": all(r["passed"] for r in reports),
            "status": "evaluated",
            "experiments": reports,
            "limits": self.limits,
        }


def frozen_s2(run_dir):
    """S2 candidate and fixed parameters (statics, clamp, rolls, clamp distances)."""
    run = Path(run_dir)
    resolved = json.loads((run / "resolved.json").read_text())
    candidate = json.loads((run / "candidate_asset.json").read_text())["parameters"]
    return {**resolved["template"]["fixed_parameters"], **candidate}


def parameter_space(baseline):
    b = baseline["parameters"]
    return Parameters(
        [Parameter(name, (lo, hi), float(b[name]), unit, "log") for name, (lo, hi, unit) in BRANCH_PARAMETERS.items()]
    )


def build_tuning(
    *,
    dataset,
    release_npz,
    release_summary,
    s2_run,
    baseline,
    thresholds,
    workspace,
    workers=16,
    max_generations=40,
    max_seconds=48 * 3600.0,  # 5 mm segments; the 2.5 mm qualification solves take ~50 min each at 0.50 m
):
    base = json.loads(Path(baseline).read_text())
    limits = json.loads(Path(thresholds).read_text())
    if limits.get("approved_by_user") is not True:
        raise ValueError("thresholds file must record approved_by_user: true")
    train, settings = build_evidence(dataset, release_npz, release_summary)
    parameters = parameter_space(base)
    fixed = frozen_s2(s2_run)
    overlap = set(fixed) & set(parameters.names)
    if overlap:
        raise ValueError(f"S2 fixes S3 parameters {sorted(overlap)}")
    evidence = Evidence(
        train,
        (),
        sources={
            "dataset": Path(dataset).name,
            "release": Path(release_npz).name,
            "s2_run": Path(s2_run).name,
            "baseline_source": base.get("source", "unspecified"),
        },
    )
    largest = max(int(e.mask.sum()) for e in train)
    template = Template(
        numeric_settings=dict(NUMERIC),
        discretization=dict(DISCRETIZATION),
        fixed_parameters=fixed,
        experiment_settings=settings,
        refinements=REFINEMENTS,
        precision_tolerance=float(limits["numerical_gate_m"]) / SCALE_M * math.sqrt(1.0 / len(train) / largest),
    )
    lengths = {e.id: settings[e.id]["length_key"] for e in train}
    search = LevenbergMarquardt()
    return Tuning(
        evidence=evidence,
        asset=ReleaseCableAsset(parameters.as_dict(parameters.baseline), config={"workers": workers}),
        evaluator=Evaluator(loss="squared_error"),
        parameters=parameters,
        rollout=Rollout(capacity=workers, parameter_rtol=1e-12, parameter_atol=1e-15),
        optimizer=search,
        decision=Decision(
            max_trials=(parameters.dimension + 1) * max_generations,
            max_rollouts=10**7,
            max_generations=max_generations,
            max_seconds=max_seconds,
            target=1e-6,
        ),
        validator=ReleaseValidator(limits, lengths),
        template=template,
        play=Play(),
        workspace=workspace,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    case = Path(__file__).resolve().parent
    ap.add_argument("--dataset", default=str(case / "data" / "static_shapes.json"))
    ap.add_argument("--release", default=str(case / "data" / "release.npz"))
    ap.add_argument("--release-summary", default=str(case / "data" / "release.json"))
    ap.add_argument(
        "--s2-run", default=str(case / "archive" / "s2"), help="directory with resolved.json and candidate_asset.json"
    )
    ap.add_argument("--baseline", default=str(case / "configs" / "s3-baseline.json"))
    ap.add_argument("--thresholds", default=str(case / "configs" / "s3-thresholds.json"))
    ap.add_argument("--workspace", default="workspace/cable-3d-s3")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    tuning = build_tuning(
        dataset=args.dataset,
        release_npz=args.release,
        release_summary=args.release_summary,
        s2_run=args.s2_run,
        baseline=args.baseline,
        thresholds=args.thresholds,
        workspace=args.workspace,
        workers=args.workers,
    )
    print("constructed:", len(tuning.evidence.train_data), "release experiments,", tuning.parameters.dimension, "free")
    if not args.run:
        return 0
    result = tuning.run()
    print(result.acceptance, result.termination_reason, result.run_directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
