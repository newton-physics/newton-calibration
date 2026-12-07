# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy baselines for the box-tracking task: a PPO tracker that sees the box's true state (the teacher of
teacher-student pipelines), with BeyondMimic's PPO settings."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class G1BoxPpoTeacherRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "g1_box_ppo_teacher"
    clip_actions = 20.0
    # The reference frame is the start frame plus the episode step: a random initial step would leave the clip.
    init_at_random_ep_len = False
    obs_groups = {"actor": ["policy", "goal", "box"], "critic": ["policy", "goal", "box"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1BoxOmniRetargetRunnerCfg(G1BoxPpoTeacherRunnerCfg):
    """OmniRetarget (arXiv 2509.26633) on this task: PPO whose policy is blind to the object -- proprioception and
    the robot's reference motion -- while the critic may see the object."""

    experiment_name = "g1_box_omniretarget"
    obs_groups = {"actor": ["policy", "goal"], "critic": ["policy", "goal", "box"]}


@configclass
class G1BoxHdmiRunnerCfg(G1BoxPpoTeacherRunnerCfg):
    """HDMI (arXiv 2509.16757) on this task: PPO whose policy sees proprioception, a phase variable (with the
    clip's identity, since one policy covers all clips here) and the object's measured pose relative to the robot,
    and acts by residuals on the reference joint angles."""

    experiment_name = "g1_box_hdmi"
    obs_groups = {"actor": ["policy", "phase", "box"], "critic": ["policy", "phase", "box", "goal"]}
