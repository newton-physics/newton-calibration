# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Portions derived from SuperMimic (MIT), Copyright (c) 2026 ETH Zurich, Chong Zhang.
# See docs/licenses/dependencies/supermimic-license.txt.

"""The G1 tracking task's native scene, manager terms and Newton physics preset."""

from pathlib import Path

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import (
    CommandTermCfg,
    DatasetExportMode,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RecorderManagerBaseCfg,
    RecorderTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.paths import ISAACLAB_ROOT
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.utils import PresetCfg

from .motion import CONTROL_DT
from .tracking import DEPTH_MAX, DEPTH_SHAPE, RewardCfg  # noqa: F401

G1_DATA_DIR = Path(ISAACLAB_ROOT) / "data/g1_tracking"

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


# Per-joint (effort limit, velocity limit, armature) by motor type.
_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS = {
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


G1_CFG = ArticulationCfg(
    # Prepare the matching 29-DoF MJCF and convert it to USD before constructing this task.
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(G1_DATA_DIR / "g1_usd/g1_29dof/g1_29dof.usda"),
        variants={"Physics": "mujoco"},
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
        articulation_props=NewtonArticulationCfg(self_collision_enabled=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "joints": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            joint_effort_limit={f".*{name}_joint": motor[0] for name, motor in JOINT_MOTORS.items()},
            joint_velocity_limit={f".*{name}_joint": motor[1] for name, motor in JOINT_MOTORS.items()},
            stiffness={f".*{name}_joint": motor[2] * NATURAL_FREQ**2 for name, motor in JOINT_MOTORS.items()},
            damping={
                f".*{name}_joint": 2 * DAMPING_RATIO * motor[2] * NATURAL_FREQ for name, motor in JOINT_MOTORS.items()
            },
            armature={f".*{name}_joint": motor[2] for name, motor in JOINT_MOTORS.items()},
        )
    },
)


@configclass
class TrackingPhysicsCfg(PresetCfg):
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True
        ),
        num_substeps=4,
        use_cuda_graph=True,
    )
    default = newton_mjwarp


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=0.3, dynamic_friction=0.3)
        ),
    )
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    object: RigidObjectCfg | None = None
    """One manipulated rigid body whose reference trajectory accompanies the motions (see ``object_dir``)."""
    terrain: AssetBaseCfg | None = None
    """Static mesh with the terrain of every clip (see ``terrain_path``)."""
    depth_camera: CameraCfg | None = None
    """Egocentric depth camera (see :func:`depth_camera_cfg`)."""
    object_contact: ContactSensorCfg | None = None
    """Contact forces between the object and the robot's bodies, for tests that count what holds the object."""
    # The object set (see ``OBJECT_SET``): every environment holds them all, the clip decides which one is in play.
    object_h2r_largebox: RigidObjectCfg | None = None
    object_any4hdmi_largebox: RigidObjectCfg | None = None
    object_any4hdmi_smallbox: RigidObjectCfg | None = None
    object_any4hdmi_trashcan: RigidObjectCfg | None = None
    object_any4hdmi_plasticbox: RigidObjectCfg | None = None
    object_any4hdmi_suitcase: RigidObjectCfg | None = None


# OMOMO large box retargeted to the G1 (H2ROI release): the tight box scaled by 0.7601, resting half a height up.
BOX_SIZE = (0.2547, 0.2567, 0.2737)
BOX_MASS = 0.5


def box_object_cfg(size=BOX_SIZE, mass: float = BOX_MASS, friction: float = 0.6) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=friction, dynamic_friction=friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, size[2] / 2)),
    )


@configclass
class HullCfg(sim_utils.MeshFileCfg):
    """A convex hull read from an ``.npz`` file: ``mesh`` is ``<file>:<key>`` (see ``mdp.spawn_hull``)."""

    func = "isaaclab_tasks.contrib.g1_tracking.mdp:spawn_hull"


OBJECT_SET = {
    # key: (extents [m], height of the object's frame above the ground at rest [m]); a key is <source>_<object>.
    "h2r_largebox": (BOX_SIZE, BOX_SIZE[2] / 2),
    "any4hdmi_largebox": ((0.3711, 0.3648, 0.3245), 0.1567),
    "any4hdmi_smallbox": ((0.3055, 0.3451, 0.1866), 0.1024),
    "any4hdmi_trashcan": ((0.2405, 0.2742, 0.2258), 0.1229),
    "any4hdmi_plasticbox": ((0.4067, 0.2037, 0.2811), 0.1420),
    "any4hdmi_suitcase": ((0.2954, 0.3837, 0.2974), 0.1503),
}
"""The retargeted OMOMO objects (``tools/make_object_hulls.py``): the H2ROI box is a cuboid, the others are the
convex hulls of their meshes in ``omomo_g1/meshes/hulls.npz``."""
OBJECT_HULLS = str(G1_DATA_DIR / "omomo_g1/meshes/hulls.npz")


def hull_object_cfg(key: str, mass: float = BOX_MASS, friction: float = 0.6) -> RigidObjectCfg:
    index = list(OBJECT_SET).index(key)
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object_" + key,
        spawn=HullCfg(
            mesh=f"{OBJECT_HULLS}:{key}",
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mesh_collision_props=sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=friction, dynamic_friction=friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.2)),
            semantic_tags=[("class", key)],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(30.0 + 2.0 * index, 30.0, OBJECT_SET[key][1])),
    )


def _set_box_cfg() -> RigidObjectCfg:
    cfg = box_object_cfg()
    cfg.prim_path = "{ENV_REGEX_NS}/Object_h2r_largebox"
    cfg.spawn.semantic_tags = [("class", "h2r_largebox")]
    cfg.init_state.pos = (30.0, 30.0, BOX_SIZE[2] / 2)
    return cfg


TORSO_PRIM = "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link"


def depth_camera_cfg(shape: tuple[int, int] = DEPTH_SHAPE, segmentation: bool = False) -> CameraCfg:
    """The G1's onboard D435i as a depth camera: the ``d435_link`` mount of the MJCF (0.058 m ahead of and 0.43 m
    above the torso origin, pitched 47.6 degrees down) with the sensor's 87-degree horizontal field of view.
    ``segmentation`` adds the semantic class of every pixel (the objects' ``semantic_tags``)."""
    return CameraCfg(
        prim_path=TORSO_PRIM + "/depth_camera",
        offset=CameraCfg.OffsetCfg(
            pos=(0.0576235, 0.01753, 0.42987), rot=(0.0, 0.403545, 0.0, 0.91496), convention="world"
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=1.93, horizontal_aperture=3.663003227519435, clipping_range=(0.05, 10.0)
        ),
        width=shape[1],
        height=shape[0],
        data_types=["distance_to_image_plane"] + (["semantic_segmentation"] if segmentation else []),
        update_latest_camera_pose=True,
        # Rays that hit nothing read the far clip instead of the renderer's zero; class ids, not colours.
        renderer_cfg=NewtonWarpRendererCfg(depth_clipping_behavior="max", colorize_semantic_segmentation=False),
    )


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type = "isaaclab_tasks.contrib.g1_tracking.mdp:MotionCommand"
    resampling_time_range = (1.0e9, 1.0e9)
    motion_dir: str = str(G1_DATA_DIR / "lafan1_g1")
    """Directory containing metric/xyzw/radian 36-channel motion CSV or NumPy files."""
    object_dir: str | None = None
    """Directory of per-clip object trajectories (``<clip>.npz`` with ``pos`` and ``quat_xyzw``); needs the scene
    object."""
    kinematics_path: str = str(G1_DATA_DIR / "g1_description/g1_29dof.xml")
    """MJCF matching the scene asset, used for differentiable link kinematics."""
    source_fps: float = 30.0
    goal_frames: int = 10
    gamma: float = 0.99
    evaluation: bool = False
    evaluation_clip_offset: int = 0
    reset_noise: bool = True
    objective: RewardCfg = RewardCfg()
    goal_mode: str = "reference"
    """``reference``: the goal is the upcoming reference frames; ``phase``: only the clip's identity (one-hot) and
    the phase within it, so the reference reaches the policy through the reward alone; ``command``: a velocity
    command in the heading frame and the task's one-hot, both read off the reference (see ``segment_file``)."""
    goal_object: bool = True
    """Whether the goal carries the object's reference trajectory next to the robot's."""
    object_offset_pos: float = 0.0
    """Half-range [m] of a uniform horizontal shift of the object at resets where its reference lies at rest, so
    that it is not where the reference says. Also applied in evaluation, with a fixed draw per clip."""
    object_offset_yaw: float = 0.0
    """Half-range [rad] of a uniform yaw of the object about its own centre, applied with ``object_offset_pos``."""
    observe_object: bool = True
    """Whether the analytic policy observation carries the object's state; a vision policy leaves it out."""
    observe_height_map: bool = False
    """On a terrain task, whether the policy observation carries the true height map around the root."""
    terrain_path: str | None = None
    """Height rasters of the clips' terrains (``.npz``, see :class:`~.terrain.TerrainField`); the scene then holds
    the matching static mesh and every episode plays on its clip's terrain."""
    height_map_spacing: float = 0.15
    """Distance [m] between the samples of the 1.5 m height map read off the terrain (0.15: 11 x 11)."""
    segment_file: str | None = None
    """JSON that lists the clips to use and splits each into tasks (``tools/segment_h2r.py``); ``goal_mode="command"``
    takes its commands from it."""
    velocity_tasks: list[str] | None = None
    """Tasks of the ``segment_file`` whose velocity command is given; in the others it reads zero. None gives all."""
    hold_last_frame: bool = False
    """Whether an episode that outlives its clip stays on the clip's last frame (for tests that run on)."""
    offset_per_environment: bool = False
    """Whether evaluation displaces the object by a fixed draw per environment instead of per clip."""
    depth_object_only: bool = False
    """Whether the depth image keeps only the pixels of the object in play (its semantic class in the camera's
    segmentation); the others read ``depth_fill``. Needs the object set and a camera with segmentation."""
    depth_blank: bool = False
    """Whether the depth image is blank (every pixel reads 1): the visual model then filters proprioception alone."""
    depth_fill: float = 0.0
    """Value, as a fraction of the depth range, of the pixels that ``depth_object_only`` hides."""
    object_keys: list[str] | None = None
    """Names of the objects when clips use different ones: scene entities ``object_<key>``, and each clip's object
    file names its own as ``<source>_<object>``."""
    object_sizes: list[tuple[float, float, float]] | None = None
    """Extents [m] of the objects of ``object_keys``; the simulation context carries those of the one in play."""
    context_object_size: bool = True
    """Whether the simulation context carries the extents of the object in play (zero otherwise)."""
    object_rest_heights: list[float] | None = None
    """Height [m] of each object's frame above the ground at rest, where the ones not in play are put."""


@configclass
class CommandsCfg:
    motion = MotionCommandCfg()


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        class_type="isaaclab_tasks.contrib.g1_tracking.mdp:ContextJointPositionAction",
        asset_name="robot",
        joint_names=[".*"],
        scale={
            name: 0.25 * G1_CFG.actuators["joints"].joint_effort_limit[name] / stiffness
            for name, stiffness in G1_CFG.actuators["joints"].stiffness.items()
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(
            func="isaaclab_tasks.contrib.g1_tracking.mdp:joint_pos_rel", noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObservationTermCfg(func=mdp.joint_vel, noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5))
        angular_velocity = ObservationTermCfg(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2))
        gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))
        previous_action = ObservationTermCfg(func=mdp.last_action)
        orientation = ObservationTermCfg(
            func="isaaclab_tasks.contrib.g1_tracking.mdp:relative_orientation",
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        )
        history_length = 10
        flatten_history_dim = False
        concatenate_terms = True
        enable_corruption = True

    @configclass
    class GoalCfg(ObservationGroupCfg):
        reference = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "motion"})

    policy = PolicyCfg()
    goal = GoalCfg()


@configclass
class RewardsCfg:
    tracking = RewardTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:tracking_reward", weight=1.0)


@configclass
class TerminationsCfg:
    failed = TerminationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:tracking_failure")
    clip_end = TerminationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:clip_end", time_out=True)
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)


@configclass
class EventsCfg:
    context = EventTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:randomize_context", mode="startup")


@configclass
class TransitionRecorderCfg(RecorderTermCfg):
    class_type = "isaaclab_tasks.contrib.g1_tracking.mdp:TransitionRecorder"
    record_to_episodes: bool = False


@configclass
class RecordersCfg(RecorderManagerBaseCfg):
    transition: TransitionRecorderCfg | None = None
    dataset_export_mode = DatasetExportMode.EXPORT_NONE


@configclass
class G1TrackingEnvCfg(ManagerBasedRLEnvCfg):
    scene = TrackingSceneCfg(num_envs=4096, env_spacing=0.0)
    commands = CommandsCfg()
    actions = ActionsCfg()
    observations = ObservationsCfg()
    rewards = RewardsCfg()
    terminations = TerminationsCfg()
    events = EventsCfg()
    recorders = RecordersCfg()
    sim = sim_utils.SimulationCfg(dt=CONTROL_DT, render_interval=1, physics=TrackingPhysicsCfg())
    decimation = 1
    episode_length_s = 10.0

    def play_mode(self):
        self.commands.motion.evaluation = True
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 1.0e9
        self.scene.ground.spawn.physics_material.static_friction = 1.0
        self.scene.ground.spawn.physics_material.dynamic_friction = 1.0


@configclass
class BoxObservationsCfg(ObservationsCfg):
    @configclass
    class BoxPolicyCfg(ObservationsCfg.PolicyCfg):
        object = ObservationTermCfg(
            func="isaaclab_tasks.contrib.g1_tracking.mdp:object_state_rel",
            noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02),
        )

    policy = BoxPolicyCfg()


@configclass
class G1BoxTrackingEnvCfg(G1TrackingEnvCfg):
    """Tracking of the OMOMO large-box motions with the box in the scene: its state joins the robot's everywhere."""

    scene = TrackingSceneCfg(num_envs=4096, env_spacing=0.0, object=box_object_cfg())
    observations = BoxObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_dir = str(G1_DATA_DIR / "omomo_g1/motions/h2r")
        self.commands.motion.object_dir = str(G1_DATA_DIR / "omomo_g1/objects/h2r")


@configclass
class VisionObservationsCfg(ObservationsCfg):
    @configclass
    class DepthCfg(ObservationGroupCfg):
        image = ObservationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:depth_image")

    depth = DepthCfg()


@configclass
class G1BoxVisionTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """Box tracking for a vision policy: an egocentric depth image replaces the box state among the observations."""

    scene = TrackingSceneCfg(
        num_envs=4096, env_spacing=0.0, object=box_object_cfg(), depth_camera=depth_camera_cfg()
    )
    observations = VisionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.observe_object = False


def object_set_scene_cfg(depth: bool, segmentation: bool = False) -> TrackingSceneCfg:
    return TrackingSceneCfg(
        num_envs=4096,
        env_spacing=0.0,
        depth_camera=depth_camera_cfg(segmentation=segmentation) if depth else None,
        object_h2r_largebox=_set_box_cfg(),
        **{f"object_{key}": hull_object_cfg(key) for key in list(OBJECT_SET)[1:]},
    )


def _use_object_set(cfg):
    motion = cfg.commands.motion
    motion.motion_dir = str(G1_DATA_DIR / "omomo_g1/motions")
    motion.object_dir = str(G1_DATA_DIR / "omomo_g1/objects")
    motion.object_keys = list(OBJECT_SET)
    motion.object_sizes = [size for size, _ in OBJECT_SET.values()]
    motion.object_rest_heights = [rest for _, rest in OBJECT_SET.values()]
    motion.observe_object = False


@configclass
class G1ObjectsVisionTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """Tracking of all the retargeted OMOMO motions (H2ROI and any4hdmi, six objects) for a vision policy."""

    scene = object_set_scene_cfg(depth=True)
    observations = VisionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_object_set(self)


@configclass
class G1ObjectsMaskedVisionTrackingEnvCfg(G1ObjectsVisionTrackingEnvCfg):
    """The object-set vision task whose depth image shows the object in play alone: every other pixel is blanked
    with the camera's semantic segmentation."""

    scene = object_set_scene_cfg(depth=True, segmentation=True)

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.depth_object_only = True


@configclass
class G1ObjectsBlindTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """The object-set task whose policy observes neither the object's state nor an image."""

    scene = object_set_scene_cfg(depth=False)
    observations = ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_object_set(self)


def _tagged_box_cfg() -> RigidObjectCfg:
    cfg = box_object_cfg()
    cfg.spawn.semantic_tags = [("class", "object")]
    return cfg


@configclass
class G1BoxMaskedVisionTrackingEnvCfg(G1BoxVisionTrackingEnvCfg):
    """Box tracking for a vision policy whose depth image shows the box alone (the other pixels read 1); the goal
    stays the reference motion."""

    scene = TrackingSceneCfg(
        num_envs=4096, env_spacing=0.0, object=_tagged_box_cfg(), depth_camera=depth_camera_cfg(segmentation=True)
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.depth_object_only = True
        self.commands.motion.depth_fill = 1.0


@configclass
class G1BoxCommandEnvCfg(G1BoxVisionTrackingEnvCfg):
    """Box carrying on commands: the policy is given a velocity command and the task (pick up, carry, put down)
    instead of the reference motion, and its visual model sees the box alone in the depth image. The reference still
    shapes the reward."""

    scene = TrackingSceneCfg(
        num_envs=4096, env_spacing=0.0, object=_tagged_box_cfg(), depth_camera=depth_camera_cfg(segmentation=True)
    )

    def __post_init__(self):
        super().__post_init__()
        motion = self.commands.motion
        motion.goal_mode = "command"
        motion.goal_frames = 1
        motion.segment_file = str(G1_DATA_DIR / "omomo_g1/segments_h2r.json")
        motion.depth_object_only = True
        motion.depth_fill = 1.0


@configclass
class TerrainTrackingPhysicsCfg(PresetCfg):
    """Newton's own collision pipeline, which collides the robot with a triangle mesh (MuJoCo's treats a mesh as its
    convex hull), as the G1 terrain task sets it up."""

    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=500, nconmax=300, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=False
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
        num_substeps=4,
        use_cuda_graph=True,
    )
    default = newton_mjwarp


GRAIL_LOCO_DIR = G1_DATA_DIR / "grail_loco"


def terrain_mesh_cfg(split: str = "train") -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="/World/terrain", spawn=sim_utils.UsdFileCfg(usd_path=str(GRAIL_LOCO_DIR / f"terrain_{split}.usd"))
    )


def _use_terrain(cfg, split: str = "train"):
    motion = cfg.commands.motion
    motion.motion_dir = str(GRAIL_LOCO_DIR / "motions" / split)
    motion.terrain_path = str(GRAIL_LOCO_DIR / f"terrain_{split}.npz")
    motion.source_fps = 25.0
    motion.goal_mode = "command"
    motion.goal_frames = 1


@configclass
class G1TerrainVisionTrackingEnvCfg(G1TrackingEnvCfg):
    """Walking over the terrains of the GRAIL locomotion clips (curbs, slopes, stairs) on a velocity command: the
    policy is not given the reference, which shapes the reward alone, and a depth image shows the ground ahead."""

    scene = TrackingSceneCfg(num_envs=4096, env_spacing=0.0, depth_camera=depth_camera_cfg(), terrain=terrain_mesh_cfg())
    observations = VisionObservationsCfg()
    sim = sim_utils.SimulationCfg(dt=CONTROL_DT, render_interval=1, physics=TerrainTrackingPhysicsCfg())

    def __post_init__(self):
        super().__post_init__()
        _use_terrain(self)


@configclass
class G1TerrainBlindTrackingEnvCfg(G1TrackingEnvCfg):
    """The terrain task without the camera: proprioception and the velocity command only."""

    scene = TrackingSceneCfg(num_envs=4096, env_spacing=0.0, terrain=terrain_mesh_cfg())
    sim = sim_utils.SimulationCfg(dt=CONTROL_DT, render_interval=1, physics=TerrainTrackingPhysicsCfg())

    def __post_init__(self):
        super().__post_init__()
        _use_terrain(self)


@configclass
class TerrainScanObservationsCfg(ObservationsCfg):
    @configclass
    class ScanPolicyCfg(ObservationsCfg.PolicyCfg):
        height_map = ObservationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:height_map")

    policy = ScanPolicyCfg()


@configclass
class G1TerrainScanTrackingEnvCfg(G1TerrainBlindTrackingEnvCfg):
    """The terrain task whose policy reads the true height map around its root (no camera, no visual model)."""

    observations = TerrainScanObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.observe_height_map = True


@configclass
class TerrainDepthObservationsCfg(ObservationsCfg):
    @configclass
    class DepthCfg(ObservationGroupCfg):
        image = ObservationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:terrain_depth_image")

    depth = DepthCfg()


@configclass
class G1TerrainDepthTrackingEnvCfg(G1TerrainBlindTrackingEnvCfg):
    """The terrain task whose policy reads a depth image directly (no visual model): the image shows the terrain
    alone and is computed from the height raster, so imagination can produce it at the predicted pose."""

    observations = TerrainDepthObservationsCfg()


@configclass
class G1BoxBlindTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """Box tracking whose policy observes neither the box state nor an image: only proprioception and the goal."""

    observations = ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.observe_object = False


@configclass
class PpoObservationsCfg:
    """Observation groups for on-policy baselines: the SuperMimic policy's inputs as flat vectors, the object's
    true state as a privileged group, and the depth image."""

    @configclass
    class ProprioCfg(ObservationsCfg.PolicyCfg):
        flatten_history_dim = True

    @configclass
    class BoxCfg(ObservationGroupCfg):
        object = ObservationTermCfg(
            func="isaaclab_tasks.contrib.g1_tracking.mdp:object_state_rel",
            noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02),
        )
        enable_corruption = True

    @configclass
    class PhaseCfg(ObservationGroupCfg):
        phase = ObservationTermCfg(func="isaaclab_tasks.contrib.g1_tracking.mdp:motion_phase")

    policy = ProprioCfg()
    goal = ObservationsCfg.GoalCfg()
    box = BoxCfg()
    phase = PhaseCfg()


@configclass
class PpoVisionObservationsCfg(PpoObservationsCfg):
    depth = VisionObservationsCfg.DepthCfg()


@configclass
class G1BoxPpoTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """The box-tracking task with the observation groups of the on-policy baselines (no camera)."""

    observations = PpoObservationsCfg()


@configclass
class G1BoxPpoVisionTrackingEnvCfg(G1BoxTrackingEnvCfg):
    """The box-tracking task with the on-policy baselines' observation groups and the depth camera."""

    scene = TrackingSceneCfg(
        num_envs=4096, env_spacing=0.0, object=box_object_cfg(), depth_camera=depth_camera_cfg()
    )
    observations = PpoVisionObservationsCfg()



@configclass
class G1BoxOmniRetargetEnvCfg(G1BoxPpoTrackingEnvCfg):
    """OmniRetarget's setting: the policy follows the robot's reference only; the object is in the reward alone."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.goal_object = False


@configclass
class G1BoxHdmiEnvCfg(G1BoxPpoTrackingEnvCfg):
    """HDMI's setting: actions are residuals on the reference joint angles."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.class_type = "isaaclab_tasks.contrib.g1_tracking.mdp:ReferenceJointPositionAction"
