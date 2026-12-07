# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 reference-motion tracking with native environment managers."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-Motion-Tracking-G1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1TrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-Vision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxVisionTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-Blind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxBlindTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-PPO",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxPpoTrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1BoxPpoTeacherRunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-PPO-Vision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxPpoVisionTrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1BoxPpoTeacherRunnerCfg",
    },
)


gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-OmniRetarget",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxOmniRetargetEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1BoxOmniRetargetRunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-HDMI",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxHdmiEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1BoxHdmiRunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Objects-Vision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1ObjectsVisionTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Objects-Blind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1ObjectsBlindTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Objects-MaskedVision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1ObjectsMaskedVisionTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-Command",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxCommandEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Box-MaskedVision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1BoxMaskedVisionTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Terrain-Vision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1TerrainVisionTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Terrain-Blind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1TerrainBlindTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Terrain-Scan",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1TerrainScanTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)

gym.register(
    id="IsaacContrib-Motion-Tracking-G1-Terrain-Depth",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_tracking_env_cfg:G1TerrainDepthTrackingEnvCfg",
        "default_agent": "supermimic",
        "supermimic_cfg_entry_point": "isaaclab_rl.supermimic.supermimic_cfg:SuperMimicCfg",
    },
)
