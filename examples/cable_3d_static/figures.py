# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the README and recipe figures (needs matplotlib).

    python -m examples.cable_3d_static.figures [--workers N]

README figures, from ``archive/gravity_free.json``:

- ``figures/natural_shapes.png``: gravity-free shapes for each free length in the clamp frame;
- ``figures/takes_050.png``: the first 0.50 m take of each roll: measured markers, the model under
  gravity and the gravity-free shape at the same clamp, side view of the motion-capture frame.

Figures of the recipe page ``docs/calibration/recipes/static-cable.md``, in its ``images/``:

- ``static-cable-roll-scan.png``: the measured 0.30 m takes at the four rolls, side and end views;
- ``static-cable-validation.png``: the 0.40 m validation takes, measured and predicted with the roll
  from the twist bars only. The prediction is simulated at the archived candidate, and its point RMS
  must equal the one in ``archive/summary.json``;
- ``static-cable-fit-050.png`` and ``static-cable-gravity-free.png``: the two README figures, the first
  as a 2 x 2 grid for the narrower page.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
DOCS_IMAGES = CASE.parents[1] / "docs" / "calibration" / "recipes" / "images"
ROLLS_DEG = (0, 90, 180, 270)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ORDINAL = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b")  # free length, short to long
GRAVITY, FREE = "#2a78d6", "#eb6834"


def _style(plt):
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def natural_shapes(shapes, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    views = ((1, "y: d1 at the clamp (mm)", "Side view"), (2, "z (mm)", "Top view"))
    for ax, (j, label, title) in zip(axes, views, strict=True):
        for color, (length, shape) in zip(ORDINAL, shapes["natural_shapes"].items(), strict=True):
            p = np.asarray(shape["points_m"]) * 1000
            ax.plot(p[:, 0], p[:, j], color=color, lw=2, solid_capstyle="round", label=f"{length} m")
            ax.plot(p[-1, 0], p[-1, j], "o", ms=5, color=color, mec=SURFACE, mew=1.5)
        ax.plot(0, 0, "s", ms=6, color=INK2)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x: along the clamp axis (mm)")
        ax.set_ylabel(label)
        ax.set_title(title, loc="left")
    axes[1].legend(title="free length", loc="lower right", fontsize=8.5, title_fontsize=8.5)
    fig.suptitle(
        "Gravity-free shape for each free length, clamp frame (square: clamp; dot: tip marker)",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def takes_050(shapes, plt, columns=4):
    """The first 0.50 m take of each roll; ``columns`` 4 for one row (README), 2 for a 2 x 2 grid."""
    takes = [t for t in shapes["takes"].values() if t["free_length_m"] == 0.5]
    first = {}
    for t in sorted(takes, key=lambda t: t["repeat"]):
        first.setdefault(t["roll_deg"], t)
    size = (11, 6.8) if columns == 4 else (6.2, 10.4)
    fig, axes = plt.subplots(4 // columns, columns, figsize=size, sharex=True, sharey=True, squeeze=False)
    for ax, roll in zip(axes.flat, sorted(first), strict=True):
        t = first[roll]
        g, f = np.asarray(t["gravity_m"]) * 1000, np.asarray(t["gravity_free_m"]) * 1000
        m = np.array([p for p in t["measured_m"] if p is not None]) * 1000
        ax.plot(f[:, 0], f[:, 1], color=FREE, lw=2, ls=(0, (4, 2)), label="gravity-free, same clamp")
        ax.plot(g[:, 0], g[:, 1], color=GRAVITY, lw=2, label="model under gravity")
        ax.plot(m[:, 0], m[:, 1], "o", ms=4, color=INK, label="measured markers")
        ax.set_title(f"Roll {roll}°, {t['take']}", loc="left")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y: up (mm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    title = "0.50 m free length: measured, fitted under gravity and gravity-free at the same clamp (side view)"
    if columns == 4:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3, fontsize=9)
    else:
        title = title.replace(" and gravity-free", "\nand gravity-free")
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=2, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91 if columns == 4 else 0.9))
    return fig


def _clamp_mm(params):
    return np.array([params["clamp_x"], params["clamp_y"], params["clamp_z"]]) * 1000


def _view_grid(plt, title):
    """One row per roll; the side view on the left, the end view from the tip on the right."""
    fig, axes = plt.subplots(len(ROLLS_DEG), 2, figsize=(6.2, 9.6))
    for row, roll in zip(axes, ROLLS_DEG, strict=True):
        row[0].set_title(f"Roll {roll}°", loc="left")
        row[0].set_ylabel("y: up (mm)")
    axes[-1, 0].set_xlabel("Side view\nx: along the clamp axis (mm)")
    axes[-1, 1].set_xlabel("End view from the tip\nz (mm)")
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    return fig, axes


def _share_limits(axes, curves):
    """Same limits and an equal aspect down each column; curves[column] holds (horizontal, y) pairs."""
    for column, pairs in zip(axes.T, curves, strict=True):
        h = np.concatenate([p[0] for p in pairs])
        v = np.concatenate([p[1] for p in pairs])
        pad = 0.06 * max(np.ptp(h), np.ptp(v))
        for ax in column:
            ax.plot(0, 0, "s", ms=6, color=INK2, zorder=4)
            ax.set_xlim(h.min() - pad, h.max() + pad)
            ax.set_ylim(v.min() - pad, v.max() + pad)
            ax.set_aspect("equal", adjustable="box")


def _legend(fig, axes):
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    fig.legend(unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))


def roll_scan(data, clamp_mm, plt, length=0.30):
    """Measured markers and twist bars of every take at one free length, one row per roll."""
    fig, axes = _view_grid(plt, f"Measured {length:.2f} m takes, three repeats per roll\nClamp at the origin (square)")
    curves = [[], []]
    for row, roll in enumerate(ROLLS_DEG):
        takes = [r for r in data["records"] if r["free_length_m"] == length and r["roll_deg"] == roll]
        for take in sorted(takes, key=lambda r: r["repeat"]):
            m = np.asarray(take["markers"]["position_mm"]) - clamp_mm
            for col, j in enumerate((0, 2)):
                axes[row, col].plot(m[:, j], m[:, 1], "-o", color=INK, lw=1.2, ms=3.5, label="tape markers")
                curves[col].append((m[:, j], m[:, 1]))
                for bar in take["bars"]:
                    e = np.asarray(bar["ends_mm"]) - clamp_mm
                    axes[row, col].plot(e[:, j], e[:, 1], color=FREE, lw=2, label="paper twist bars")
                    curves[col].append((e[:, j], e[:, 1]))
    _share_limits(axes, curves)
    _legend(fig, axes)
    return fig


def predict_validation(workers):
    """Validation takes at the archived candidate, with the roll from the twist bars only.

    Returns the candidate's parameters and {take id: (settings, measured tracked markers, predicted rod
    points, point RMS)} in metres. The point RMS must match the archived validation report to 1e-6 m.
    """
    from .asset import run_episode, worker_pool  # noqa: PLC0415
    from .evidence import channel_counts, experiments, load  # noqa: PLC0415
    from .gravity_free import load_candidate, take_jobs  # noqa: PLC0415
    from .run import FIXED  # noqa: PLC0415

    params, config = load_candidate(CASE / "archive" / "candidate_asset.json")
    _, validation, settings = experiments(load(), tip_extension=FIXED["tip_extension"])
    ids = [e.id for e in validation]
    jobs = take_jobs(params, config, settings, ids, boundary="bars")
    outs = [run_episode(j) for j in jobs] if workers <= 1 else list(worker_pool(workers).map(run_episode, jobs))
    archived = json.loads((CASE / "archive" / "summary.json").read_text())["validation"]["experiments"]
    archived = {r["experiment"]: r["point_rms_m"] for r in archived}
    result = {}
    for experiment, out in zip(validation, outs, strict=True):
        if "error" in out:
            raise RuntimeError(f"{experiment.id}: {out['error']}")
        n = channel_counts(settings[experiment.id])[0]
        measured = experiment.reference[0, :n].reshape(-1, 3)
        predicted = np.asarray(out["values"][:n]).reshape(-1, 3)
        rms = float(np.sqrt(np.mean(np.sum((predicted - measured) ** 2, axis=1))))
        if abs(rms - archived[experiment.id]) > 1e-6:  # the tolerance of verify.py
            raise RuntimeError(
                f"{experiment.id}: point RMS {rms:.9f} m differs from the archived {archived[experiment.id]:.9f} m"
            )
        result[experiment.id] = (settings[experiment.id], measured, np.asarray(out["points"]), rms)
    return params, result


def validation_040(params, predictions, plt):
    """The validation takes, measured and predicted, one row per roll."""
    clamp = _clamp_mm(params)
    fig, axes = _view_grid(
        plt, "0.40 m validation takes, three per roll: measured, and\npredicted with the roll from the twist bars"
    )
    curves = [[], []]
    for row, roll in enumerate(ROLLS_DEG):
        takes = [p for p in predictions.values() if p[0]["roll_deg"] == roll]
        for _settings, measured, points, _rms in takes:
            m, g = measured * 1000 - clamp, points * 1000 - clamp
            for col, j in enumerate((0, 2)):
                axes[row, col].plot(g[:, j], g[:, 1], color=GRAVITY, lw=2, label="predicted")
                axes[row, col].plot(m[:, j], m[:, 1], "o", ms=3.5, color=INK, label="measured markers")
                curves[col] += [(m[:, j], m[:, 1]), (g[:, j], g[:, 1])]
        rms = sorted(p[3] * 1000 for p in takes)
        axes[row, 0].set_title(f"Roll {roll}°: {rms[0]:.1f} to {rms[-1]:.1f} mm point RMS", loc="left")
    _share_limits(axes, curves)
    _legend(fig, axes)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4, help="worker processes for the validation predictions")
    args = ap.parse_args()

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from .evidence import load  # noqa: PLC0415

    _style(plt)
    shapes = json.loads((CASE / "archive" / "gravity_free.json").read_text())
    params, predictions = predict_validation(args.workers)
    out = CASE / "figures"
    out.mkdir(exist_ok=True)
    DOCS_IMAGES.mkdir(parents=True, exist_ok=True)
    figures = (
        (out / "natural_shapes.png", lambda: natural_shapes(shapes, plt)),
        (out / "takes_050.png", lambda: takes_050(shapes, plt)),
        (DOCS_IMAGES / "static-cable-gravity-free.png", lambda: natural_shapes(shapes, plt)),
        (DOCS_IMAGES / "static-cable-fit-050.png", lambda: takes_050(shapes, plt, columns=2)),
        (DOCS_IMAGES / "static-cable-roll-scan.png", lambda: roll_scan(load(), _clamp_mm(params), plt)),
        (DOCS_IMAGES / "static-cable-validation.png", lambda: validation_040(params, predictions, plt)),
    )
    for path, make in figures:
        fig = make()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
