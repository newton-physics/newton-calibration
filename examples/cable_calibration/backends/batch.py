# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pack independent, contact-free rods into one Newton model per batch."""

import newton
import warp as wp

from newton_calibration import Asset, BatchEnvironment, Rollout


class ClampRollout(Rollout):
    """Preserve the absolute tolerance for quantities inferred from the clamp joint."""

    def _readback_atol(self, name):
        if name.endswith("_clamp_angle_offset_deg") or name == "clamp_rotational_compliance":
            return 2e-5
        return super()._readback_atol(name)


class PackedCableAsset(Asset):
    def create_batch_environment(self, template, parameter_values, experiment_settings):
        return CableBatchEnvironment(self, template, parameter_values, experiment_settings)


class CableBatchEnvironment(BatchEnvironment):
    def __init__(self, asset, template, parameter_values, settings):
        self.parts = []
        try:
            with wp.ScopedDevice(template.numeric_settings["device"]):
                for parameters in parameter_values:
                    part = asset.part_type(template, parameters, settings, asset.config)
                    self.parts.append(part)
                # The stage adapter has already expressed gravity in the solver frame.
                builder = newton.ModelBuilder(gravity=self.parts[0].builder.gravity)
                for part in self.parts:
                    body_offset, joint_offset = builder.body_count, builder.joint_count
                    builder.add_builder(part.builder)
                    part.bodies += body_offset
                    part.joints += joint_offset
                    if part.plug_body is not None:
                        part.plug_body += body_offset
                self.parts[0]._initialize(builder, self.parts)
                self.applied_parameters = [part.applied_parameters for part in self.parts]
        except Exception:
            self.close()
            raise

    def run(self, times, *, seed, deadline):
        return self.parts[0].run_batch(times, seed=seed, deadline=deadline)

    def close(self):
        for part in self.parts:
            part.close()
        self.parts.clear()
