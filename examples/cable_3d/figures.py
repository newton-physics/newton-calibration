# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the README figure from the bundled evidence and archived S3 predictions.

    python -m examples.cable_3d.figures [--output PATH]

``figures/release.png``: vertical motion of the most distal band tracked in at least 90 % of the
samples after release, measured and predicted by the archived S3 model, for the take with the median
training point RMS at each free length (not a selected best case). Untracked samples are gaps. Needs matplotlib, which is not a declared dependency of the package.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import s3

CASE = Path(__file__).resolve().parent
DATA = CASE / "data"
ARCHIVE = CASE / "archive"
OUTPUT = CASE / "figures" / "release.png"

# Categorical slots 1 and 2 of the reference palette; identity is also carried by line style and
# direct labels.
MEASURED, MODEL = "#2a78d6", "#eb6834"
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def median_takes():
    """Take id with the median training point RMS per free length, from the S3 training retest."""
    report = json.loads((ARCHIVE / "s3" / "summary.json").read_text())["training_retest"]["experiments"]
    by_length = {}
    for entry in report:
        by_length.setdefault(entry["experiment"][:5], []).append(entry)
    out = {}
    for length, entries in sorted(by_length.items()):
        ranked = sorted(entries, key=lambda e: e["point_rms_m"])
        out[length] = ranked[(len(ranked) - 1) // 2]
    return out


MIN_TRACKED = 0.9


def distal_slot(mask):
    """Index of the most distal slot tracked in at least MIN_TRACKED of the samples."""
    tracked = np.flatnonzero(mask[:, 1::3].mean(axis=0) >= MIN_TRACKED)
    if tracked.size == 0:
        raise ValueError(f"no band is tracked in {MIN_TRACKED:.0%} of the samples")
    return int(tracked[-1])


def vertical(values, slot, mask=None):
    """Vertical (mocap Y) position of one slot relative to the first band, in mm."""
    y = values[:, 1::3][:, slot] * 1000.0
    if mask is not None:
        y = np.where(mask[:, 1::3][:, slot], y, np.nan)
    return y


def main():
    import matplotlib  # noqa: PLC0415  (optional: only for the figure)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default=str(OUTPUT))
    args = ap.parse_args()
    experiments, _ = s3.build_evidence(DATA / "static_shapes.json", DATA / "release.npz", DATA / "release.json")
    by_id = {e.id: e for e in experiments}
    takes = median_takes()
    with np.load(ARCHIVE / "predictions.npz", allow_pickle=False) as saved:
        predictions = {k: saved[k] for k in saved.files}

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": TEXT})
    fig, axes = plt.subplots(1, len(takes), figsize=(10.0, 3.6), sharey=False, facecolor=SURFACE)
    for ax, (length, entry) in zip(np.atleast_1d(axes), takes.items(), strict=True):
        e = by_id[entry["experiment"]]
        t = np.asarray(e.times)
        mask = np.asarray(e.mask, dtype=bool)
        slot = distal_slot(mask)
        measured = vertical(np.asarray(e.reference), slot, mask)
        model = vertical(predictions[f"s3|{e.id}"], slot)
        ax.set_facecolor(SURFACE)
        ax.plot(t, measured, color=MEASURED, lw=2.0, label="measured")
        ax.plot(t, model, color=MODEL, lw=2.0, ls=(0, (5, 2)), label="S3 model")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("time after release (s)", color=MUTED)
        ax.set_title(
            f"{length.replace('m', ' m')} free length, {e.id.split('_', 1)[1]}: "
            f"point RMS {entry['point_rms_m'] * 1e3:.1f} mm",
            color=TEXT,
            loc="left",
            fontsize=10,
        )
        last = np.flatnonzero(np.isfinite(measured))[-1]
        ax.annotate("measured", (t[last], measured[last]), xytext=(4, 6), textcoords="offset points", color=TEXT)
        ax.annotate("model", (t[-1], model[-1]), xytext=(4, -12), textcoords="offset points", color=TEXT)
    np.atleast_1d(axes)[0].set_ylabel("distal band height above first band (mm)", color=MUTED)
    fig.legend(
        *np.atleast_1d(axes)[0].get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        frameon=False,
        labelcolor=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 0.97, 0.92))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
