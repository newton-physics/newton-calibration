# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learning and checkpoint settings for the native SuperMimic workflow."""

from isaaclab.utils import configclass


@configclass
class DreamerCfg:
    """DreamerV3 recurrent state-space world model (``world_model=dreamerv3``).

    Architecture and loss scales follow DreamerV3: a layer-normalized GRU, 32 categorical latents with
    1% uniform mixing, a learned initial state, and KL balancing with one free nat.
    """

    deter: int = 1024
    """GRU state width."""
    hidden: int = 1024
    """Width of the RSSM input/output projections."""
    stoch: int = 32
    """Number of categorical latents."""
    classes: int = 32
    """Classes per categorical latent."""
    units: int = 1024
    """Width of the encoder, decoder and increment head."""
    layers: int = 3
    """Hidden layers of the encoder, decoder and increment head."""
    unimix: float = 0.01
    free_nats: float = 1.0
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    decoder_scale: float = 1.0
    """Weight of the auxiliary observation reconstruction."""
    increment_scale: float = 1.0
    """Weight of the frame-local transition reconstruction used to integrate imagined states."""
    open_loop_scale: float = 0.0
    """Optional weight of SuperMimic's open-loop regression through the prior (zero for pure DreamerV3)."""
    batch_length: int = 16
    """Replay sequence length; the final ``world_model_window`` steps also measure open-loop prediction."""
    batch_size: int = 1024
    lr_scale: float = 0.5
    """World-model learning rate relative to ``learning_rate``."""
    imagine_sample: bool = True
    """Sample prior latents during imagination (DreamerV3) instead of using their mode."""


@configclass
class PureDreamerCfg:
    """DreamerV3 world model trained as in R2-Dreamer (``world_model=dreamerv3-pure``), model size 12M.

    Architecture, loss scales and optimizer are the reference defaults. Only the batch size differs: 256 sequences
    of 64 steps replay as many transitions per update round as the MLP model's 2048 windows of 8 steps.
    """

    deter: int = 2048
    hidden: int = 256
    stoch: int = 32
    classes: int = 16
    units: int = 256
    blocks: int = 8
    """Blocks of the block-diagonal GRU."""
    dyn_layers: int = 1
    img_layers: int = 2
    obs_layers: int = 1
    mlp_layers: int = 3
    """Hidden layers of the encoder and decoder."""
    head_layers: int = 1
    """Hidden layers of the reward and continuation heads."""
    reward_bins: int = 255
    unimix: float = 0.01
    free_nats: float = 1.0
    dyn_scale: float = 1.0
    rep_scale: float = 0.1
    recon_scale: float = 1.0
    reward_loss_scale: float = 1.0
    cont_loss_scale: float = 1.0
    batch_size: int = 256
    batch_length: int = 64
    lr: float = 4e-5
    eps: float = 1e-20
    agc: float = 0.3
    agc_pmin: float = 1e-3
    warmup: int = 1000
    """Linear learning-rate warmup in world-model updates."""
    imagine_sample: bool = True
    increment: bool = False
    """Observe the heading- and position-invariant state and imagine by integrating decoded frame-local increments,
    as ``world_model=dreamerv3`` does, instead of decoding the absolute state."""
    increment_scale: float = 1.0
    """Weight of the frame-local transition regression (``increment`` only)."""
    action_scale: float = 1.0
    """Divisor applied to actions before DreamerV3's ``a / max(|a|, 1)``, which assumes actions in [-1, 1].
    SuperMimic's joint-offset actions span [-20, 20] and a third of a trained policy's components exceed one."""
    xi_dynamics: bool = False
    """Feed the normalized episode context to every GRU transition, as ``world_model=dreamerv3`` and the MLP model
    do, instead of to the encoder alone, which imagination does not run."""


@configclass
class NeRDCfg:
    """Width of the one-frame ParallelNeRD dynamics network (``world_model=nerd-one-frame``).

    The defaults are PhysicsNeMo Robotics' own (3.6M parameters); ``num_heads=8, intermediate_size=1024`` matches
    the MLP's 8.8M. Every layer attends to the current frame only, so the network is a Markov map like the MLP.
    """

    num_heads: int = 5
    """Query heads; the hidden width is ``num_heads * head_dim``."""
    head_dim: int = 64
    """Width of each query head and of the shared key and value head."""
    intermediate_size: int = 640
    """SwiGLU branch width."""
    head_hidden: int = 128
    """Hidden width of the two-layer prediction head."""


@configclass
class VisualCfg:
    """DreamerV3 visual world model over egocentric depth and proprioception.

    It is trained the DreamerV3 way (one-step reconstruction on posterior latents plus balanced KL) next to the
    physical world model, which keeps SuperMimic's open-loop regression. Its latent feeds the actor an embedding and
    carries the manipulated object through imagination with a frame-local increment head.
    """

    enabled: bool = False
    """Train a vision policy: needs a task with a depth observation group and an object the policy does not see."""
    deter: int = 512
    """GRU state width."""
    hidden: int = 512
    """Width of the RSSM input/output projections."""
    stoch: int = 32
    classes: int = 32
    units: int = 512
    """Width of the observation encoders and decoder heads."""
    layers: int = 2
    """Hidden layers of the decoder heads."""
    cnn_depth: int = 32
    """Channels of the first of four stride-2 convolutions; each next one doubles them."""
    unimix: float = 0.01
    free_nats: float = 1.0
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    depth_scale: float = 1.0
    proprio_scale: float = 1.0
    privileged_scale: float = 1.0
    box_scale: float = 1.0
    proprio_target: str = "absolute"
    """What the proprioception head decodes: ``absolute`` (the current observation), ``increment`` (its change since
    the previous step) or ``both``."""
    batch_size: int = 256
    batch_length: int = 16
    """Transitions per replay sequence; the last ``world_model_window`` of them also measure open-loop prediction."""
    updates: int = 2
    """Visual world-model updates per learning iteration."""
    lr: float = 1e-4
    embedding: int = 256
    """Width of the latent embedding the actor receives."""
    imagine_sample: bool = True
    """Sample prior latents during imagination (DreamerV3) instead of using their mode."""
    mask_depth: float = 0.0
    """Share of the replayed sequences whose depth images are hidden from a random step on, so that the model also
    learns to follow the scene from proprioception alone. When positive, imagination runs in that mode: the latent
    is updated from the physical model's proprioception instead of rolling the prior from the actions."""
    detach_embedding: bool = False
    """Stop the policy gradient at the latent the actor reads, so the embedding is an input only."""
    grad_scale: float = 1.0
    """Scale of the policy gradient that reaches the actions through the visual model (the object's reward and the
    embedding's history); zero leaves the physical model as the only gradient path."""
    box_readout: str = "increment"
    """How imagination reads the object from the latent: ``increment`` integrates the increment head from the
    replayed start state; ``absolute`` takes the object's pose and velocities relative to the robot from the
    privileged head at every step and places them on the physical model's robot; ``physical`` lets the physical
    world model predict the object from its privileged state, leaving the visual model the actor's embedding only."""
    box_blend: float = 0.0
    """Complementary filter on the imagined object position (``box_readout=increment``): after each integrated
    increment the position moves this share of the way toward the privileged head's direct read-out placed on the
    physical model's robot. Zero keeps the pure increment; the read-out's own error is not accumulated, so a small
    gain bounds the drift over long horizons."""
    detach_proprio: bool = False
    """With hidden images (``mask_depth`` > 0), stop the policy gradient at the physical model's proprioception that
    the visual model reads in imagination, so the visual model's gradient reaches the actions through its action
    input alone."""
    depth_loss: str = "mse"
    """Per-pixel depth loss: ``mse`` (squared error, which averages over uncertain edges) or ``l1`` (absolute
    error, whose optimum is the median and keeps a step a step)."""
    depth_edge_scale: float = 0.0
    """Weight of a second depth loss on the image's vertical and horizontal differences, which a blurred edge
    fails where the plain squared error barely notices it."""
    privileged_dim: int = 0
    """Width of the privileged decoder target; zero is the object task's (object relative to the robot, root height
    and velocity). The training entry point sets it for a terrain task: height map, height above ground, velocity."""
    proprio_posterior: bool = True
    """Whether, in the actor's imagination, a model trained with ``mask_depth`` follows the physical model's
    proprioception (a posterior with the image hidden). False rolls its prior from the actions alone."""



@configclass
class SuperMimicCfg:
    """SuperMimic settings; task timing, observations and reference goals belong to the environment."""

    seed: int = 0
    experiment_name: str = "g1_tracking"
    max_iterations: int = 14_000
    buffer_steps: int = 1000
    """Replay capacity in control steps per world."""
    update_to_data_ratio: float = 0.4
    """Learning iterations per physical control step."""
    horizon: int = 32
    """Differentiable imagined rollout length."""
    world_model_window: int = 8
    world_model_batches: int = 10
    world_model_batch_size: int = 2048
    policy_batch_size: int = 4096
    learning_rate: float = 2e-4
    gae_lambda: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    warmup_steps: int = 64
    world_model_only_iterations: int = 500
    learning_rate_decay_iterations: int = 250_000
    image_policy: bool = False
    """Without a visual world model, whether the actor reads the task's depth image through its own convolutional
    encoder (a terrain task whose image imagination can compute: ``TrackingObjective.terrain_depth``)."""
    scan_mode: str = "lookup"
    """How the physical world model treats the height map on terrain: ``lookup`` reads the true one at every step,
    ``auxiliary`` also predicts the next one, ``carry`` predicts it and feeds its prediction back in rollouts."""
    scan_error_scale: float = 0.1
    """Height [m] that counts as one unit of error of the physical model's predicted height map."""
    scan_loss_weight: float = 0.1
    """Weight of the predicted height map's error next to the robot state's in the physical model's loss."""
    height_map: bool = True
    """On a terrain task, whether the physical world model reads the height map around the root."""
    world_model: str = "mlp"
    """Dynamics architecture: ``mlp``, ``nerd-one-frame`` (optional PhysicsNeMo Robotics), ``dreamerv3`` or
    ``dreamerv3-pure`` (trained exactly as the R2-Dreamer DreamerV3 reference)."""
    dreamer: DreamerCfg = DreamerCfg()
    dreamer_pure: PureDreamerCfg = PureDreamerCfg()
    nerd: NeRDCfg = NeRDCfg()
    visual: VisualCfg = VisualCfg()
    amp: str = "bf16"
    """Neural projection precision: ``bf16`` or ``none``. Geometry always uses float32."""
    compile: bool = True
    """Compile the tensor rollout, objective and regression functions with Torch."""
    save_interval: int = 2000
    save_interval_seconds: float = 120.0
    """Maximum time between checkpoint requests, checked at iteration boundaries."""
    log_interval: int = 50
    max_hours: float | None = None
    """Cumulative training-hour budget, including prior progress when resuming."""
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_id: str | None = None
    wandb_name: str | None = None
