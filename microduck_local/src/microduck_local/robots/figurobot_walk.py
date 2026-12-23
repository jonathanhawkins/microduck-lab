"""Figurobot FR-R1 as a body the walking env can run — and the get-up trains on.

Every number below is either COPIED from the vendor's
`robots/FR-R1/README.md` at `figurobot.FIGUROBOT_SHA` (and says so), or
MEASURED in this repo's MuJoCo (and says how). Nothing is inherited from the
duck, the G1 or Asimov: those are three other robots, and the most repeated
mistake in this repo is a window measured on one body silently governing
another.

**The vendor ships torque motors (`<motor>`), not servos.** The MJCF's 27
actuators are `gear=1` torque inputs with `ctrlrange` = the max torque, i.e.
the trainer is expected to run the PD loop itself (README section 3 gives the
gains). So `walk_spec` REPLACES them with MuJoCo position servos carrying
exactly those gains — the one place two stacks can silently disagree
(`add-a-robot` section 4: "a policy trained against kp 150 and driven at
MuJoCo's default flails").

**Two vendor publications disagree, and this file sides with the README.** The
MJCF's header comment says the training default has `ankle_pitch -0.12`; the
README's table AND its Python block both say `-0.22`. The README is the
document that claims to be the training parameters and it is internally
consistent, so it wins; the disagreement is recorded here rather than averaged
(`AGENTS.md`: "cross-check two independent publications").

**One gain is an interpretation, not a copy.** The README's PD table covers 25
joints and stops before the head; its footnote says the head joints use
`arm_motor` DYNAMICS (armature 0.0027, damping 0.0094, friction 0.069) — which
the MJCF already carries. It publishes no head kp/kd. The head is driven here
with the arm motor's kp/kd (the shoulder row) because the footnote names that
motor class, and the effort/speed limits are the README's own head rows.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from . import figurobot as F
from .spec import RobotSpec as _SPEC_BASE

# ------------------------------------------------------------ the contract

#: README section 2: index 0-26, "identical to the URDF joint order and the
#: MJCF <actuator> ctrl[0:27] order". Asserted against the model by name.
JOINT_NAMES: tuple[str, ...] = (
    "l_hip_pitch_joint", "l_hip_roll_joint", "l_hip_yaw_joint",
    "l_knee_pitch_joint", "l_ankle_pitch_joint", "l_ankle_roll_joint",
    "r_hip_pitch_joint", "r_hip_roll_joint", "r_hip_yaw_joint",
    "r_knee_pitch_joint", "r_ankle_pitch_joint", "r_ankle_roll_joint",
    "waist_yaw_joint", "chest_roll_joint", "chest_pitch_joint",
    "l_shoulder_pitch_joint", "l_shoulder_roll_joint", "l_upper_arm_yaw_joint",
    "l_elbow_pitch_joint", "l_wrist_roll_joint",
    "r_shoulder_pitch_joint", "r_shoulder_roll_joint", "r_upper_arm_yaw_joint",
    "r_elbow_pitch_joint", "r_wrist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
)
NUM_JOINTS = len(JOINT_NAMES)

#: README section 4, `default_joint_pos`, verbatim. Note the hip-pitch and
#: shoulder SIGNS flip left/right because the AXES do (`0 -1 0` on the left
#: hip, `0 1 0` on the right) while both knees share `0 1 0` — a mirror
#: helper with one uniform sign is the trap `add-a-robot` 4b records.
DEFAULT_POSE_BY_NAME: dict[str, float] = {
    "l_hip_pitch_joint": 0.18, "l_hip_roll_joint": 0.0, "l_hip_yaw_joint": 0.0,
    "l_knee_pitch_joint": 0.40, "l_ankle_pitch_joint": -0.22,
    "l_ankle_roll_joint": 0.0,
    "r_hip_pitch_joint": -0.18, "r_hip_roll_joint": 0.0, "r_hip_yaw_joint": 0.0,
    "r_knee_pitch_joint": 0.40, "r_ankle_pitch_joint": -0.22,
    "r_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0, "chest_roll_joint": 0.0, "chest_pitch_joint": 0.0,
    "l_shoulder_pitch_joint": -0.18, "l_shoulder_roll_joint": -1.18,
    "l_upper_arm_yaw_joint": -0.47, "l_elbow_pitch_joint": 0.60,
    "l_wrist_roll_joint": 0.0,
    "r_shoulder_pitch_joint": 0.18, "r_shoulder_roll_joint": 1.18,
    "r_upper_arm_yaw_joint": 0.47, "r_elbow_pitch_joint": -0.60,
    "r_wrist_roll_joint": 0.0,
    "head_yaw_joint": 0.0, "head_pitch_joint": 0.0,
}
DEFAULT_POSE = np.array([DEFAULT_POSE_BY_NAME[n] for n in JOINT_NAMES],
                        np.float32)

#: README section 2: `(effort N*m, no-load velocity rad/s)` per joint, which
#: the MJCF's `actuatorfrcrange` repeats for effort. The two ends of a DC
#: motor's speed-torque line — see `FigurobotDcMotor`.
LIMITS: dict[str, tuple[float, float]] = {
    "hip_pitch": (1.60, 6.283), "hip_roll": (1.60, 6.283),
    "hip_yaw": (0.53, 6.032), "knee_pitch": (1.60, 6.283),
    "ankle_pitch": (1.60, 6.283), "ankle_roll": (1.20, 6.283),
    "waist_yaw": (1.20, 6.283), "chest_roll": (1.20, 6.283),
    "chest_pitch": (1.20, 6.283),
    "shoulder_pitch": (0.40, 5.236), "shoulder_roll": (0.40, 5.236),
    "upper_arm_yaw": (0.20, 6.872), "elbow_pitch": (0.40, 5.236),
    "wrist_roll": (0.14, 4.189),
    "head_yaw": (0.20, 8.378), "head_pitch": (0.40, 6.283),
}

#: README section 3: `(kp N*m/rad, kd N*m*s/rad)`. Joint armature, damping and
#: friction are the MJCF's default classes, which match the same table, so
#: they are left where the vendor put them. The two head rows are the
#: shoulder's gains — the module docstring says why that is an interpretation.
GAINS: dict[str, tuple[float, float]] = {
    "hip_pitch": (7.999755844, 0.610388818),
    "hip_roll": (10.0, 0.457791613),
    "hip_yaw": (2.441555271, 0.053409022),
    "knee_pitch": (7.999755844, 0.366233291),
    "ankle_pitch": (9.155832265, 0.412012452),
    "ankle_roll": (8.679728987, 0.244155527),
    "waist_yaw": (10.0, 0.152597204),
    "chest_roll": (2.441555271, 0.071720686),
    "chest_pitch": (3.662332906, 0.059512910),
    "shoulder_pitch": (1.220777635, 0.061038882),
    "shoulder_roll": (1.220777635, 0.061038882),
    "upper_arm_yaw": (0.610388818, 0.015259720),
    "elbow_pitch": (1.220777635, 0.061038882),
    "wrist_roll": (0.438259171, 0.009155832),
    "head_yaw": (1.220777635, 0.061038882),      # interpretation: arm_motor
    "head_pitch": (1.220777635, 0.061038882),    # interpretation: arm_motor
}


def group_of(joint: str) -> str:
    """`l_hip_pitch_joint` -> `hip_pitch`. Raises on an unknown joint."""
    core = joint.removesuffix("_joint")
    for prefix in ("l_", "r_"):
        if core.startswith(prefix):
            core = core[len(prefix):]
            break
    if core not in GAINS:
        raise KeyError(f"no published gain group for {joint!r}")
    return core


def gains_for(joint: str) -> tuple[float, float, float, float]:
    """`(kp, kd, effort, no-load speed)` for one joint."""
    g = group_of(joint)
    kp, kd = GAINS[g]
    eff, vlim = LIMITS[g]
    return kp, kd, eff, vlim


# -------------------------------------------------------- our observation

#: OURS, not the vendor's — they publish no policy, so no layout to mirror.
#: Asimov's 78-float SHAPE (gyro, gravity, twist, joints, joint vel, last
#: action) so a get-up and a future walker on this body share one contract and
#: a handoff needs no translation, and every float is something the robot
#: SENSES: the MJCF's IMU site and the 27 encoders. No world-frame height, no
#: contact list, no linear velocity — the get-up's deployable-switch lesson.
OBS_ANG_VEL = (0, 3)
OBS_GRAVITY = (3, 6)
OBS_COMMAND = (6, 9)
OBS_JOINT_POS = (9, 9 + NUM_JOINTS)
OBS_JOINT_VEL = (OBS_JOINT_POS[1], OBS_JOINT_POS[1] + NUM_JOINTS)
OBS_LAST_ACTION = (OBS_JOINT_VEL[1], OBS_JOINT_VEL[1] + NUM_JOINTS)
OBS_DIM = OBS_LAST_ACTION[1]                       # 90
ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05

#: target = default + ACTION_SCALE * action, clipped at the spec's 4.0 ->
#: +/-2 rad from the default. Asimov ran 0.25 (+/-1 rad) and six of its nine
#: authored get-up poses needed more; a robot that has to fold a 0.62 m body
#: off the floor needs the travel, and `ctrlrange` below is the JOINT range,
#: so no command can ask for travel the hardware does not have.
ACTION_SCALE = 0.5

#: Observation noise, uniform half-widths. Not published by the vendor; these
#: are the IMU noise the MJCF's own `<sensor noise=>` declares (gyro 0.005,
#: orientation 0.001 -> a gravity vector ~0.002) widened x2-4 as training DR,
#: and encoder noise of the order of a 12-bit encoder (0.0015 rad).
NOISE_ANG_VEL = 0.02
NOISE_GRAVITY = 0.01
NOISE_JOINT_POS = 0.005
NOISE_JOINT_VEL = 0.3

#: README section 5's control-latency advice is 20-50 ms. The env's own lag
#: is 0 or 1 control step (0-20 ms) — the LOW end. Recorded, not hidden.
VENDOR_DELAY_MS = (20.0, 50.0)

STAND_KEY = "STAND"
IMU_SITE = "imu"
GYRO_SENSOR = "angular-velocity"
TRUNK_BODY = "base_link"
HEAD_BODY = "head_pitch_link"
FOOT_BODIES = ("l_ankle_roll_link", "r_ankle_roll_link")
FOOT_GEOMS = {"left": ("l_sole",), "right": ("r_sole",)}

#: MEASURED by `measure_stand()` — the default pose settled on the floor for
#: 3 s under these servos. base_link height and the head's (see the tests).
STAND_Z = 0.306
#: The 70 deg tilt cut every body here uses; the get-up does not terminate.
FALL_GRAVITY_Z = float(-np.cos(np.deg2rad(70.0)))
FALL_HEIGHT = 0.12


# ---------------------------------------------------------------- the model

def _base_spec(standalone: bool) -> mujoco.MjSpec:
    F.require_figurobot()
    spec = mujoco.MjSpec.from_file(str(F.xml_path()))
    base = F.xml_path().parent
    rel = spec.meshdir or ""
    if rel and not os.path.isabs(rel):
        spec.meshdir = str((base / rel).resolve())
    if not standalone:
        for g in list(spec.worldbody.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                spec.delete(g)
        for light in list(spec.worldbody.lights):
            spec.delete(light)
    return spec


def _name_collision_geoms(spec: mujoco.MjSpec) -> None:
    """Name every collision geom `<body>_col`, the soles `l_sole`/`r_sole`.

    The export ships them unnamed, and a contact you cannot name is a contact
    nothing can ask about — `standing_report`'s "only feet on the floor" is a
    question about geom identity.
    """
    for body in spec.bodies:
        for g in body.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            if g.name:
                continue
            if body.name == "l_ankle_roll_link":
                g.name = "l_sole"
            elif body.name == "r_ankle_roll_link":
                g.name = "r_sole"
            else:
                g.name = f"{body.name}_col"


def walk_spec(standalone: bool = True) -> mujoco.MjSpec:
    """The MJCF with its torque motors REPLACED by the vendor's PD servos."""
    spec = _base_spec(standalone)
    _name_collision_geoms(spec)
    by_joint = {j.name: j for j in spec.joints}
    missing = [n for n in JOINT_NAMES if n not in by_joint]
    if missing:
        raise RuntimeError(f"{F.REPO} at {F.FIGUROBOT_SHA[:12]} has no joint(s) {missing}")
    for a in list(spec.actuators):
        spec.delete(a)
    for name in JOINT_NAMES:
        kp, kd, effort, _v = gains_for(name)
        lo, hi = by_joint[name].range
        a = spec.add_actuator()
        a.name = name
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.gainprm[0] = kp
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.biasprm[1] = -kp
        a.biasprm[2] = -kd
        a.ctrllimited = 1
        a.ctrlrange = [lo, hi]
        a.forcelimited = 1
        a.forcerange = [-effort, effort]

    key = spec.add_key()
    key.name = STAND_KEY
    probe = _base_spec(True).compile()
    qpos = np.array(probe.qpos0, np.float64).copy()
    qpos[0:3] = [0.0, 0.0, STAND_Z]
    qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for name in JOINT_NAMES:
        qpos[int(probe.joint(name).qposadr[0])] = DEFAULT_POSE_BY_NAME[name]
    key.qpos = qpos
    key.qvel = np.zeros(probe.nv)
    key.ctrl = DEFAULT_POSE.astype(np.float64)
    return spec


@lru_cache(maxsize=2)
def walk_model(standalone: bool = True) -> mujoco.MjModel:
    return walk_spec(standalone).compile()


def walk_scene_xml(dest: Path | None = None) -> Path:
    """Write (atomically, only if changed) and return the training scene."""
    out = (dest or F.cache_dir()) / "scene_walk_figurobot.xml"
    xml = walk_spec(True).to_xml()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_text() != xml:
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_text(xml)
        os.replace(tmp, out)
    return out


def measure_stand(seconds: float = 3.0) -> dict[str, float]:
    """Settle the default pose on the floor under the servos; read heights.

    Spawned 2 cm high so it ARRIVES, then read after `seconds` — the figure
    `STAND_Z` records and `test_figurobot` re-measures.
    """
    from .. import contract as C
    m = walk_model(True)
    m.opt.timestep = C.PHYSICS_DT
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(STAND_KEY).id)
    d.qpos[2] += 0.02
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    up = d.xmat[m.body(TRUNK_BODY).id].reshape(3, 3)[2, 2]
    return {"base_z": float(d.qpos[2]),
            "head_z": float(d.xpos[m.body(HEAD_BODY).id][2]),
            "upright": float(up),
            "speed": float(np.linalg.norm(d.qvel[:3]))}


# ------------------------------------------------------- the speed-torque

def motor_limits():
    """The published envelope in `JOINT_NAMES` order, as `asimov_motor`'s
    `MotorLimits`. `peak` IS `effort`: the vendor publishes one torque (max)
    and one speed (no-load), which are the stall and free-running ends of a
    brushed DC motor's line. The straight line between them is the standard
    DC-motor model, and THAT is the interpretation this file adds — no
    intermediate point is published. Unlike Asimov there is no continuous
    rating below the peak, so the window is `[-tau(v), tau(v)]` with
    `tau(v) = effort * (1 - v/vlim)`."""
    from .asimov_motor import MotorLimits
    eff = np.array([gains_for(n)[2] for n in JOINT_NAMES], float)
    vlim = np.array([gains_for(n)[3] for n in JOINT_NAMES], float)
    return MotorLimits(effort=eff, peak=eff.copy(), vlim=vlim,
                       source=f"{F.REPO}@{F.FIGUROBOT_SHA[:12]} README")


def _dc_motor_cls():
    from .asimov_motor import DcMotorClip

    class FigurobotDcMotor(DcMotorClip):
        """`asimov_motor.DcMotorClip` with Figurobot's published line."""

        def __init__(self, model, data):
            super().__init__(model, data, lim=motor_limits(),
                             joint_names=JOINT_NAMES)

    return FigurobotDcMotor


# ------------------------------------------------------------------- body

CONTRACT_ID = "figurobot-fr-r1-90-v0"


def obs_slots() -> tuple:
    from .policy_contract import Slot
    return (
        Slot("base_ang_vel", *OBS_ANG_VEL),
        Slot("projected_gravity", *OBS_GRAVITY),
        Slot("twist_cmd", *OBS_COMMAND),
        Slot("joint_pos_rel", *OBS_JOINT_POS),
        Slot("joint_vel", *OBS_JOINT_VEL),
        Slot("last_action", *OBS_LAST_ACTION),
    )


class FigurobotBody(_SPEC_BASE):
    """Figurobot FR-R1 at level 1 — `spec()` builds the one instance."""

    TASKS = ("walk", "getup", "route")

    def contract(self):
        from .. import contract as C
        from .policy_contract import declare
        return declare(
            self, id=CONTRACT_ID, rate_hz=round(1.0 / C.CTRL_DT, 6),
            slots=obs_slots(),
            deploy="this repo's own 90-float layout, built only from the IMU "
                   "and the 27 encoders the robot has; Figurobot publishes no "
                   "policy and NOTHING here has run on an FR-R1")

    def ready(self) -> bool:
        return F.ready()

    def fetch(self):
        return F.fetch()

    def setup_hint(self) -> str:
        return F.setup_hint()

    def look(self) -> str:
        return "generic"

    def env_class(self, task: str = "walk"):
        from . import figurobot_env as E
        if task in ("walk", ""):
            return E.FigurobotWalkEnv
        if task == "getup":
            return E.FigurobotGetupEnv
        if task == "route":
            return E.FigurobotRouteEnv
        raise NotImplementedError(
            f"figurobot has no {task!r} task — it has {', '.join(self.TASKS)}")

    def train_env_kwargs(self, args) -> dict:
        """The get-up's knobs, read in the TRAINER so they land in run.json."""
        from . import figurobot_env as E
        return E.knobs_from_environ()

    def attach(self, spec_, prefix: str, frame) -> None:
        robot = walk_spec(standalone=False)
        robot.option.timestep = spec_.option.timestep
        spec_.attach(robot, prefix=prefix, frame=frame)

    def robot_model(self):
        return _base_spec(False).compile()

    def visual_scene(self) -> dict:
        return _visual_scene()

    def frames(self):
        from .body import RobotFrames
        return RobotFrames(base=TRUNK_BODY, head_pitch_joint="head_pitch_joint",
                           head_pitch_sign=1.0)


@lru_cache(maxsize=1)
def _visual_scene() -> dict:
    from .g1 import extract_visual_scene
    from .mjcf_body import visual_geom_group, visual_vert_scale
    model = _base_spec(False).compile()
    group = visual_geom_group(model)
    return extract_visual_scene(model, group=group, normals=True,
                                vert_scale=visual_vert_scale(model, group))


@lru_cache(maxsize=1)
def spec():
    return FigurobotBody(
        id=F.BODY_ID,
        title="Figurobot FR-R1",
        noun="Figurobot",
        kind="legged",
        joint_names=JOINT_NAMES,
        joint_groups=F.joint_groups(JOINT_NAMES),
        default_pose=DEFAULT_POSE,
        action_scale=np.full(NUM_JOINTS, ACTION_SCALE, np.float32),
        obs_dim=OBS_DIM,
        base_body=TRUNK_BODY,
        gyro_sensor=GYRO_SENSOR,
        foot_geoms=FOOT_GEOMS,
        floor_geom="floor",
        scene_fn=walk_scene_xml,
        stand_keyframe=STAND_KEY,
        pose_joint_ids=None,
        fall_gravity_z=FALL_GRAVITY_Z,
        fall_height=FALL_HEIGHT,
        com_bodies=(TRUNK_BODY,),
        lin_vel_x_range=(-0.3, 0.4),
        lin_vel_y_range=(-0.2, 0.2),
        ang_vel_z_range=(-0.8, 0.8),
        twist_obs_slice=OBS_COMMAND,
        min_forward_cmd=0.1,
        # A 1.36 kg body: the duck's (0.8 kg) +/-0.3 m/s shove is the nearer
        # mass, and the G1's 0.4 would be a 34 kg number on a toy.
        push_vel_range=(-0.3, 0.3),
        lab_spacing_m=0.843,   # 3.522 x the 0.2393 m it measures at STAND
        sole_tol=0.001,
        ground_tol=0.005,
        noise_gyro=NOISE_ANG_VEL,
        noise_gravity=NOISE_GRAVITY,
        noise_joint_pos=NOISE_JOINT_POS,
        noise_joint_vel=NOISE_JOINT_VEL,
        extra={"repo": F.REPO, "sha": F.FIGUROBOT_SHA,
               "licences": ("model: Apache-2.0",)},
    )
