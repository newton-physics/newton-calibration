<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Configurable world-model calibration

This is the robot-independent command-line entry point for
`newton_calibration.world_model`. G1, GO2 and Franka are separate examples selected
through JSON configuration; the dispatcher has no robot registry.

```bash
uv run -m examples.wm_calibration.run identify \
  --config examples/wm_calibration/configs/g1.json --dry-run
uv run -m examples.wm_calibration.run identify \
  --config examples/wm_calibration/configs/go2.json --dry-run
uv run -m examples.wm_calibration.run identify \
  --config examples/wm_calibration/configs/franka.json --dry-run
```

All three profiles use 500 Hz observations, 2 ms physics, 50 Hz control, and the
same continuous 30,000-update Adam WM training and 800-update SysID settings.
Each example supplies its own parameter mapping, dimensions, sensor objective,
data adapter, controller, and simulator. Models and recordings cannot be interchanged between robots or
between 200 Hz and 500 Hz.

See the [architecture and adapter guide](../../docs/world-model-calibration.md),
[G1 quick start](../g1_wm_calibration/README.md), and
[GO2 quick start](../go2_wm_calibration/README.md), and
[Franka quick start](../franka_wm_calibration/README.md).
