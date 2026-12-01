<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Viewing and maintaining calibration results

Results and their supporting evidence are bundled in the repository. This repository
does not configure a hosted results site or an automatic publishing workflow.

## Local preview

From the repository root:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/` for the results index. Check narrow and desktop layouts and
the source links. Stop the server when finished.

- [Results index](../index.html)
- [Cable case study](../examples/cable_3d/README.md)
- [Cable specification and decision record](../examples/cable_3d/TUNING-SPEC.md)

Source links are relative to the repository, so browsing the evidence requires the
surrounding checkout.

## What the cable results are made of

| Part | Content |
|---|---|
| `examples/cable_3d/data/` | Processed observations: static shapes, release trajectories and detected release times |
| `examples/cable_3d/configs/` | Baselines and approved thresholds of both stages |
| `examples/cable_3d/archive/` | Per stage: the frozen configuration and identities of the run, the selected candidate, a summary of its reports; the archived predictions of the selected candidate; the S2 validation report |

Check them from the repository root:

```bash
python -m pip install -e ".[cma,cable,rod]"
python -m examples.cable_3d.verify
python -m examples.cable_3d.replay
```

`verify` fails when the bundled data, configurations or stage factories no longer
reproduce the identities recorded by the runs, or when a recorded score or outcome no
longer follows from the archived predictions. `replay` re-simulates selected takes and
fails when the reference rods no longer reproduce the archive within its tolerances.

## Update the figure

The figure in the README and the results index is generated from the bundled
measurements and the archived predictions. Regenerate it from the repository root:

```bash
python -m pip install matplotlib
python -m examples.cable_3d.figures
```

Matplotlib is a figure-generation dependency, not a core runtime dependency.

Retain the status and scope statements with every figure or table: both runs are
recorded as `unvalidated`, the S2 statics passed an external validation that became a
consistency check after a later model change, and the S3 release dynamics have no
independent validation. Git tracks revisions of the bundled files. Do not rewrite
archived records to match a changed model; record new runs separately. Check links and
run `verify` before submitting the change.
