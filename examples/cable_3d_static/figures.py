# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the README figures from ``archive/gravity_free.json`` (needs matplotlib).

    python -m examples.cable_3d_static.figures

- ``figures/natural_shapes.png``: gravity-free shapes for each free length in the clamp frame;
- ``figures/takes_050.png``: the first 0.50 m take of each roll: measured markers, the model under
  gravity and the gravity-free shape at the same clamp, side view of the motion-capture frame.
"""

import json
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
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


def takes_050(shapes, plt):
    takes = [t for t in shapes["takes"].values() if t["free_length_m"] == 0.5]
    first = {}
    for t in sorted(takes, key=lambda t: t["repeat"]):
        first.setdefault(t["roll_deg"], t)
    fig, axes = plt.subplots(1, 4, figsize=(11, 6.8), sharex=True, sharey=True)
    for ax, roll in zip(axes, sorted(first), strict=True):
        t = first[roll]
        g, f = np.asarray(t["gravity_m"]) * 1000, np.asarray(t["gravity_free_m"]) * 1000
        m = np.array([p for p in t["measured_m"] if p is not None]) * 1000
        ax.plot(f[:, 0], f[:, 1], color=FREE, lw=2, ls=(0, (4, 2)), label="gravity-free, same clamp")
        ax.plot(g[:, 0], g[:, 1], color=GRAVITY, lw=2, label="model under gravity")
        ax.plot(m[:, 0], m[:, 1], "o", ms=4, color=INK, label="measured markers")
        ax.set_title(f"Roll {roll}°, {t['take']}", loc="left")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm)")
    axes[0].set_ylabel("y: up (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3, fontsize=9)
    fig.suptitle(
        "0.50 m free length: measured, fitted under gravity and gravity-free at the same clamp (side view)",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def main():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    _style(plt)
    shapes = json.loads((CASE / "archive" / "gravity_free.json").read_text())
    out = CASE / "figures"
    out.mkdir(exist_ok=True)
    for name, make in (("natural_shapes.png", natural_shapes), ("takes_050.png", takes_050)):
        fig = make(shapes, plt)
        fig.savefig(out / name, dpi=130)
        plt.close(fig)
        print(out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
