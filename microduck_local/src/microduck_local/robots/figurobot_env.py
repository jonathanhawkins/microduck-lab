"""Figurobot FR-R1 envs: a minimal walk env and THE GET-UP.

The get-up is built from what the Asimov 1 and Microduck get-ups cost to
learn (`AGENTS.md`, `behaviors/getup.py`, `robots/asimov_env.py`). Each lesson
below names the line of code that carries it, so a reader can check the
carrying rather than take it on trust:

1. **The motor model is the published speed-torque line, from step one.**
   Asimov's get-up exceeded its vendor's ratings on 82 % of rise frames and
   went 48/48 -> 0/48 once the real envelope was applied. Here `actuator`
   defaults to `"dc"` (`FigurobotWalkEnv.MOTOR_ENV`) and the flat clamp is the
   opt-out, not the default.
2. **Exploration is a CURRICULUM problem, so the world is laddered and the pay
   is not** (the duck's tilt ladder, `behaviors/getup.py`): `tilt_range`
   walks the spawn from "tipping over, still catchable" to "flat on the
   floor". Every rung has the SAME reward.
3. **Start from settled states, not arriving ones** (the duck's `_getup_place`
   and Asimov's `settle_onto_floor`): a flat spawn is placed by its COLLISION
   GEOMS' world AABBs, never a bounding sphere (Asimov's rbound error was
   63 mm), then let go LIMP (`kp 0`, the vendor's own `kd` — Menlo's
   "limp is Kp 0, Kd>0, not zero torque") until it comes to rest.
4. **No termination at all.** Asimov's cut armed on `trunk_z < start - 0.15`
   ended its low rungs in 7-9 steps and nothing could be taught there; a cut
   armed by success pays failure in episode length. Every episode here runs
   its full `max_episode_s`, and `test_figurobot` prices zero action's
   length.
5. **Signed shaping, never best-so-far.** Three monotone terms on Asimov
   (`arm_push`, `tuck`, `rotate`) read zero exactly where they were needed.
   `rise` and `rotate` here are potential DIFFERENCES (head height,
   uprightness): dense from step one, negative when the robot sinks, zero
   round any closed cycle — so flailing cannot farm them.
6. **A held state needs a per-step salary**, ramped by dwell so dwelling beats
   flickering (`stand`). A best-so-far term pays for touching a stand, never
   for holding one.
7. **One definition of standing, here, called by every scorer**
   (`standing_report`): trunk up, upright, HEAD up (the duck's rungs 3-5 kept
   the trunk and lost the head, because nothing priced head height) and
   NOTHING BUT SOLES on the floor, read off MuJoCo's contact list.
8. **A get-up that hops is not a get-up** (Asimov passed its pose test 23/24
   while airborne 1.04 s of 3.4): `flight_penalty` charges every step with no
   floor contact at all.
9. **Stillness is priced where it is wanted and nowhere else**:
   `joint_vel_penalty` and `home` are gated on `standing`, so neither can
   price the rise (the "hoist only what cannot price the task" rule).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np

from .. import contract as C
from ..walk_env import MicroduckWalkEnv

_NEG_Z_ = np.array([0.0, 0.0, -1.0])
from . import figurobot_walk as W

#: Episode length. 6 s: the duck rose in 0.2-1.3 s and Asimov in ~3.4 s; a
#: 0.62 m robot is the duck's scale, and the last 2 s are the HOLD.
EPISODE_S = 6.0

#: Measured by `figurobot_walk.measure_stand` (3 s settle, zero action).
HEAD_STAND_Z = 0.5435
BASE_STAND_Z = 0.3055

#: `standing_report`'s thresholds. 0.80 / 0.85 of the measured stand: a
#: squat with the feet under it and the head up is not yet standing; 0.9 on
#: the trunk's up-axis is 25.8 deg of lean.
STAND_BASE_FRAC = 0.80
STAND_HEAD_FRAC = 0.85
STAND_UPRIGHT = 0.90
#: ...and BOTH soles within this many degrees of level. Added 2026-12-20,
#: after Jonathan saw that the feet were not flat in the stand: the clause
#: before it asked only that SOME sole geom touch the floor, and the 2 mm
#: sole touched on its EDGE passes that. Measured over the frames the old
#: test called standing: `fig-f1` (rise from a deep squat) median 0.3 deg,
#: 3 % of frames with a foot past 10; `fig-v4b` (the MPC route's top)
#: median 47.7 deg, 100 % past 10; the MPC route's own "stands" median
#: 99.7 deg — on the sides of the feet, ankle roll at its stop. Every
#: floor-route number before this date counted those.
FOOT_FLAT_DEG = 10.0

#: The tilt ladder's final rung: flat on the floor, every side.
TILT_FLAT = (80.0, 180.0)
#: Spawns tilted at least this far are SETTLED limp before the episode starts
#: (lying); lighter tilts start mid-fall, which is the point of those rungs.
SETTLE_ABOVE_DEG = 75.0
SETTLE_S = 1.5

#: THE CROUCH FAMILY — the task's own states, not a cache that happened to
#: plug in (AGENTS.md, 2026-10-08). MEASURED open loop under the dc envelope
#: (`tests/test_figurobot.test_a_deep_squat_HOLDS_on_the_soles`): ramped from
#: the stance, a squat with the knees at 1.5-1.8 rad, the ankles at their
#: -0.58 dorsiflexion limit and a 0.3-0.6 rad lean holds on its soles for 6 s
#: with the trunk at 0.19-0.23 m (62-74 % of standing). So the END of a rise
#: is physically there and recoverable. A crouch tilted FORWARD and settled
#: under its servos lands on knees and hands (all fours); tilted BACK it sits
#: with its knees tucked — the two states a policy that has learned to sit
#: up (stage 1, 600 k steps: it sits up from supine and parks there, legs
#: straight out) cannot reach by accident.
#:
#: THE SAMPLED REGION IS THE MEASURED ONE, and the first version was not. It
#: drew knee 0.8-1.9, lean 0-0.6, arms -0.3-1.2 and a 10 % joint jitter, and
#: scored on zero action (`scripts/probe_figurobot_crouch.py`) only 7 of 16
#: draws even STARTED on their feet at tilt 0 — 1 of 16 over the trained
#: 0-90 deg — so `fig-getup-v2` trained 1.9 M steps on a "crouch" family that
#: was a second lying family, with no anchor, and learned to sit. Inside the
#: region the open-loop sweep measured as holdable, 14-15 of 16 start on their
#: feet and ZERO ACTION STANDS UP from 6-8 of 16: the do-nothing policy
#: succeeds there, which is what makes it an anchor.
#:
#: Then a SECOND fault, in the pose rather than the region: `crouch_pose`
#: pinned the ankle at its limit at every depth, so shallow squats (knee
#: 0.3-0.9) fell under zero action 0/48. With the ankle following the
#: stance's ratio, the do-nothing policy stands from them 10/12, 8/12 and
#: 7/12 at knee 0.3-0.6, 0.6-0.9 and 0.9-1.2 — DEPTH is now a ladder whose
#: shallow end is solved by doing nothing, which is what a reverse curriculum
#: needs (`crouch_knee`, the CROUCH knob's 4th and 5th values). Lean only
#: helps once the ankle is at its limit (at knee 0.3-1.2 a 0.3-0.6 lean drops
#: zero action to 1/12; at 1.5-1.8 it lifts it 0 -> 4/12), so the lean is
#: drawn from 0-0.3 and pushed forward with depth past the ankle's limit.
CROUCH_KNEE = (0.4, 1.8)
CROUCH_LEAN = (0.0, 0.3)
CROUCH_LEAN_PER_KNEE = 0.5   # extra lean per rad of knee past ANKLE_LIMIT_KNEE
ANKLE_LIMIT_KNEE = 0.58 / 0.55
CROUCH_SETTLE_S = 0.8
CROUCH_ARM = (0.0, 1.0)
CROUCH_JITTER = 0.03

#: The HANDS-AND-FEET pike: a squat folded so far forward (lean past the
#: 1.2 rad at which the soles alone still carry it) that straight arms take
#: the floor. Measured settled for 1 s: head 0.19-0.23 m on two soles and two
#: hands, while the same fold with the arms not reaching drops onto its HEAD
#: (0.055 m). It is the waypoint between the floor and the squat on this
#: body: an upright SIT cannot be stood up from here (the ankles' 0.58 rad
#: dorsiflexion leaves the pelvis ~6 cm behind the ankle even in the deepest
#: feet-flat squat, so a seated robot cannot get its mass over its feet), and
#: a tall or half kneel tips flat in every variant tried. The hop above it,
#: bear (knee 1.8, lean 1.2) -> lean 0.6 -> stance, stands 8/8 open loop;
#: easing straight to the stance from the bear stands 0/8, so the order of
#: the joints matters and a policy has to learn it.
PIKE_KNEE = (1.2, 1.8)
PIKE_LEAN = (1.5, 2.1)
PIKE_ARM = (1.6, 2.0)

KNOB_PREFIX = "MICRODUCK_FIGUROBOT_"
#: Every knob this module reads from the environment, and what it sets. An
#: unknown `MICRODUCK_FIGUROBOT_*` key RAISES — "a knob nothing reads trains a
#: different experiment under the right name" (AGENTS.md).
#: Spelled out in full on purpose: `viz_server.known_env_keys` finds knobs by
#: scanning the source for literal names, and a composed one is invisible to it.
KNOB_NAMES = ("MICRODUCK_FIGUROBOT_TILT", "MICRODUCK_FIGUROBOT_MOTOR",
              "MICRODUCK_FIGUROBOT_JITTER", "MICRODUCK_FIGUROBOT_CROUCH",
              "MICRODUCK_FIGUROBOT_FILTER", "MICRODUCK_FIGUROBOT_PIKE",
              "MICRODUCK_FIGUROBOT_TUCK", "MICRODUCK_FIGUROBOT_LOAD",
              "MICRODUCK_FIGUROBOT_NARROW", "MICRODUCK_FIGUROBOT_STATES",
              "MICRODUCK_FIGUROBOT_TRACK", "MICRODUCK_FIGUROBOT_LAUNCH",
              "MICRODUCK_FIGUROBOT_FLAT", "MICRODUCK_FIGUROBOT_LIFT_GATE",
              "MICRODUCK_FIGUROBOT_ATTITUDE", "MICRODUCK_FIGUROBOT_EPISODE",
              "MICRODUCK_FIGUROBOT_HOME", "MICRODUCK_FIGUROBOT_CLEAN",
              "MICRODUCK_FIGUROBOT_SMOOTH", "MICRODUCK_FIGUROBOT_IDLE",
              "MICRODUCK_FIGUROBOT_STEP", "MICRODUCK_FIGUROBOT_SLIDE_CUT",
              "MICRODUCK_FIGUROBOT_ROUTE")
KNOBS = tuple(k[len(KNOB_PREFIX):] for k in KNOB_NAMES)


def knobs_from_environ(environ=None) -> dict:
    """The get-up knobs a TRAINER reads, so they land in `run.json`."""
    env = os.environ if environ is None else environ
    unknown = [k for k in env if k.startswith(KNOB_PREFIX)
               and k[len(KNOB_PREFIX):] not in KNOBS]
    if unknown:
        raise ValueError(f"unknown knob(s) {unknown}; this body reads "
                         f"{[KNOB_PREFIX + k for k in KNOBS]}")
    out: dict = {}
    if env.get(KNOB_PREFIX + "TILT"):
        lo, hi = (float(x) for x in env[KNOB_PREFIX + "TILT"].split(","))
        out["tilt_range"] = (lo, hi)
    if env.get(KNOB_PREFIX + "JITTER"):
        out["joint_jitter"] = float(env[KNOB_PREFIX + "JITTER"])
    if env.get(KNOB_PREFIX + "CROUCH"):
        v = [float(x) for x in env[KNOB_PREFIX + "CROUCH"].split(",")]
        if len(v) not in (3, 5, 7):
            raise ValueError("MICRODUCK_FIGUROBOT_CROUCH is p,tilt_lo,tilt_hi"
                             "[,knee_lo,knee_hi[,lean_lo,lean_hi]]")
        out["crouch_prob"] = v[0]
        out["crouch_tilt"] = (v[1], v[2])
        if len(v) >= 5:
            out["crouch_knee"] = (v[3], v[4])
        if len(v) == 7:
            out["crouch_lean"] = (v[5], v[6])
    if env.get(KNOB_PREFIX + "PIKE"):
        v = [float(x) for x in env[KNOB_PREFIX + "PIKE"].split(",")]
        if len(v) not in (1, 3):
            raise ValueError("MICRODUCK_FIGUROBOT_PIKE is p[,lean_lo,lean_hi]")
        out["pike_prob"] = v[0]
        if len(v) == 3:
            out["pike_lean"] = (v[1], v[2])
    if env.get(KNOB_PREFIX + "TUCK"):
        out["tuck"] = float(env[KNOB_PREFIX + "TUCK"])
    if env.get(KNOB_PREFIX + "STATES"):
        v = env[KNOB_PREFIX + "STATES"].split(",")
        if len(v) != 4:
            raise ValueError("MICRODUCK_FIGUROBOT_STATES is p,progress_lo,progress_hi,bank.npz")
        out["state_prob"] = float(v[0])
        out["state_range"] = (float(v[1]), float(v[2]))
        out["state_bank"] = str(v[3])
    if env.get(KNOB_PREFIX + "TRACK"):
        w, *tol = env[KNOB_PREFIX + "TRACK"].split(",")
        out["track"] = float(w)
        if tol:   # "w,tol": widen the kernel by tol (std x tol)
            out["track_tol"] = float(tol[0])
    if env.get(KNOB_PREFIX + "LAUNCH"):
        v = env[KNOB_PREFIX + "LAUNCH"].split(",")
        if len(v) < 3:
            raise ValueError("MICRODUCK_FIGUROBOT_LAUNCH is steps,base_z,bonus[,lower_z...]")
        out["launch"] = (int(v[0]), *(float(x) for x in v[1:]))
    if env.get(KNOB_PREFIX + "FLAT"):
        out["flat"] = float(env[KNOB_PREFIX + "FLAT"])
    if env.get(KNOB_PREFIX + "LIFT_GATE"):
        out["lift_gate"] = env[KNOB_PREFIX + "LIFT_GATE"].strip().lower() in ("1", "true", "yes", "on")
    if env.get(KNOB_PREFIX + "EPISODE"):
        # seconds. Why: the head-free flat route takes 3.1-6.8 s from its
        # floor state to the first flat stand, and a STAY must then hold to
        # the buzzer, so a 6 s episode cuts the slower routes off even when
        # they are executed perfectly.
        out["max_episode_s"] = float(env[KNOB_PREFIX + "EPISODE"])
    if env.get(KNOB_PREFIX + "HOME"):
        out["home"] = float(env[KNOB_PREFIX + "HOME"])
    if env.get(KNOB_PREFIX + "CLEAN"):
        # "touch,slide": the per-touchdown and per-(m/s)-of-skating charges
        # of the UPRIGHT phase; see `_clean_terms`.
        # "touch,slide[,min_air]": with min_air, a landing after at least
        # that many control steps in the air is a STEP and is free; only
        # the hops shorter than it are charged.
        v = [float(x) for x in env[KNOB_PREFIX + "CLEAN"].split(",")]
        if len(v) not in (2, 3):
            raise ValueError("MICRODUCK_FIGUROBOT_CLEAN is touch,slide[,min_air_steps]")
        out["clean"] = tuple(v)
    if env.get(KNOB_PREFIX + "SMOOTH"):
        # "joint_vel,action_rate": MULTIPLIERS on the two smoothness charges
        # (`W_JOINT_VEL`, `W_ACTION_RATE`), for a policy whose deliverable
        # is a calm finish rather than a fast rise.
        jv, ar = (float(x) for x in env[KNOB_PREFIX + "SMOOTH"].split(","))
        out["smooth"] = (jv, ar)
    if env.get(KNOB_PREFIX + "STEP"):
        # "w,min_air": a sole that lands after >= min_air control steps in
        # the air is a STEP, paid w x (feet gap at lift-off - gap now) —
        # SIGNED, so a step out and back sums to zero.
        # optional third value: the foot must rise this many metres above
        # its lift-off height, so a 4 mm scoot is not a step.
        v = env[KNOB_PREFIX + "STEP"].split(",")
        out["step"] = (float(v[0]), int(v[1]), *(float(x) for x in v[2:3]))
    if env.get(KNOB_PREFIX + "SLIDE_CUT"):
        # "metres,grace_steps": end the episode once the planted soles have
        # slid this far in total after the first grace_steps — sliding is
        # then not a way to finish, so the feet must be LIFTED to move.
        m_, g_ = env[KNOB_PREFIX + "SLIDE_CUT"].split(",")
        out["slide_cut"] = (float(m_), int(g_))
    if env.get(KNOB_PREFIX + "IDLE"):
        # per step in `standing_report()["idle"]` — the rest stand itself,
        # paid while HELD (a potential pays for touching it once).
        out["idle"] = float(env[KNOB_PREFIX + "IDLE"])
    if env.get(KNOB_PREFIX + "ATTITUDE"):
        v = [float(x) for x in env[KNOB_PREFIX + "ATTITUDE"].split(",")]
        out["attitude"] = v[0] if len(v) == 1 else (v[0], v[1])
    if env.get(KNOB_PREFIX + "NARROW"):
        out["narrow"] = float(env[KNOB_PREFIX + "NARROW"])
    if env.get(KNOB_PREFIX + "LOAD"):
        out["load"] = float(env[KNOB_PREFIX + "LOAD"])
    if env.get(KNOB_PREFIX + "ROUTE"):
        # "route.json[,residual_scale[,end_row[,tail_steps[,jitter[,style[,lead]]]]]]": the `route` task's reference — one
        # planner route, tracked by phase with a residual on its targets.
        v = env[KNOB_PREFIX + "ROUTE"].split(",")
        out["route"] = v[0]
        if len(v) > 1:
            out["route_residual"] = float(v[1])
        if len(v) > 2:      # track rows 0..end, then hold that row
            out["route_end"] = int(v[2])
        if len(v) > 3:      # ...for this many control steps
            out["route_tail"] = int(v[3])
        if len(v) > 4:      # floor starts: joints scrambled +/- this (rad), settled limp
            out["route_jitter"] = float(v[4])
        if len(v) > 5:
            out["route_style"] = float(v[5])
        if len(v) > 6:
            out["route_lead"] = float(v[6])
    if env.get(KNOB_PREFIX + "FILTER"):
        out["action_filter"] = float(env[KNOB_PREFIX + "FILTER"])
    out["actuator_force"] = (env.get(KNOB_PREFIX + "MOTOR") or "dc").strip().lower()
    return out


class FigurobotWalkEnv(MicroduckWalkEnv):
    """The walking env on Figurobot, in this repo's 90-float layout.

    Not trained yet: its air-time window and pose weights are UNMEASURED for
    this body (the G1 lesson — the duck's window paid on 0 % of G1 swings).
    It exists so the get-up subclasses a body-correct env, and so a future
    walker shares the get-up's observation contract.
    """

    W_HEAD_POSE = 0.0
    MOTOR_ENV = KNOB_PREFIX + "MOTOR"
    #: The published speed-torque line (`figurobot_walk.motor_limits`).
    MOTOR_MODEL_CLS = W._dc_motor_cls()

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("robot", W.spec())
        act = kwargs.get("actuator_force") or kwargs.get("actuator") or ""
        act = str(act or os.environ.get(self.MOTOR_ENV, "") or "dc").strip().lower()
        if act == "bam":
            raise ValueError("actuator='bam' is the duck's XL330 model; "
                             "Figurobot runs 'dc' (published) or 'xml'")
        kwargs["actuator_force"] = act
        kwargs.pop("actuator", None)
        super().__init__(*args, **kwargs)
        self._head_id = self.model.body(W.HEAD_BODY).id
        floor = self.model.geom("floor").id
        self._floor_geom = floor
        self._sole_ids = frozenset(self.model.geom(n).id
                                   for n in ("l_sole", "r_sole"))
        self._sole_list = [self.model.geom(n).id for n in ("l_sole", "r_sole")]
        self._sole_normal = self._level_sole_normals()

    def _level_sole_normals(self) -> list:
        """Each sole's floor-facing normal, in the sole geom's own frame,
        read at the default stance with the pelvis level (the pose that
        stands flat open loop) — so tilt is measured against the robot's
        OWN flat foot, not against a guess about the mesh's axes."""
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        d.qpos[self.joint_qpos_adr] = self.default_pose
        d.qpos[self._root_qpos + 3:self._root_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_kinematics(m, d)
        return [d.geom_xmat[g].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
                for g in self._sole_list]

    def foot_tilt_deg(self) -> tuple[float, float]:
        """(left, right) angle of each sole from level, degrees."""
        out = []
        for g, n in zip(self._sole_list, self._sole_normal):
            c = float((self.data.geom_xmat[g].reshape(3, 3) @ n)[2])
            out.append(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
        return out[0], out[1]

    def _get_obs(self) -> np.ndarray:
        gyro = self._gyro.astype(np.float32)
        gravity = self._projected_gravity()
        joint_pos = self._joint_pos_rel()
        joint_vel = self._joint_vel()
        self.prev_joint_vel = joint_vel
        if self.obs_noise:
            r, s, nj = self._rng, self.robot, self.nj
            gyro = gyro + r.uniform(-s.noise_gyro, s.noise_gyro, 3).astype(np.float32)
            gravity = gravity + r.uniform(-s.noise_gravity, s.noise_gravity, 3).astype(np.float32)
            joint_pos = joint_pos + r.uniform(-s.noise_joint_pos, s.noise_joint_pos, nj).astype(np.float32)
            joint_vel = joint_vel + r.uniform(-s.noise_joint_vel, s.noise_joint_vel, nj).astype(np.float32)
        obs = np.empty(self.robot.obs_dim, np.float32)
        obs[slice(*W.OBS_ANG_VEL)] = gyro * W.ANG_VEL_SCALE
        obs[slice(*W.OBS_GRAVITY)] = gravity
        obs[slice(*W.OBS_COMMAND)] = self.twist_cmd
        obs[slice(*W.OBS_JOINT_POS)] = joint_pos
        obs[slice(*W.OBS_JOINT_VEL)] = joint_vel * W.JOINT_VEL_SCALE
        obs[slice(*W.OBS_LAST_ACTION)] = self.last_action
        return obs

    def _sample_commands(self) -> None:
        r, s = self._rng, self.robot
        if r.uniform() < 0.2:
            self.twist_cmd[:] = 0.0
        else:
            self.twist_cmd[:] = (r.uniform(*s.lin_vel_x_range),
                                 r.uniform(*s.lin_vel_y_range),
                                 r.uniform(*s.ang_vel_z_range))

    def _compute_reward(self):
        reward, terms = super()._compute_reward()
        head = terms.pop("head_pose", 0.0)
        return float(reward - head), terms

    # ------------------------------------------------- shared measurements

    def floor_contacts(self) -> tuple[int, int]:
        """`(geoms touching the floor that are NOT soles, soles touching)`,
        from MuJoCo's contact list — never a clearance threshold."""
        d, floor = self.data, self._floor_geom
        other = soles = 0
        for c in d.contact[:d.ncon]:
            if c.geom1 == floor:
                g = c.geom2
            elif c.geom2 == floor:
                g = c.geom1
            else:
                continue
            if c.dist > 0.002:
                continue
            if g in self._sole_ids:
                soles += 1
            else:
                other += 1
        return other, soles

    def soles_on(self) -> tuple[bool, bool]:
        """Per foot (left, right): is that SOLE touching the floor."""
        d, floor = self.data, self._floor_geom
        on = [False, False]
        for c in d.contact[:d.ncon]:
            g = c.geom2 if c.geom1 == floor else c.geom1 if c.geom2 == floor else -1
            if g < 0 or c.dist > 0.002:
                continue
            for k, sid in enumerate(self._sole_list):
                if g == sid:
                    on[k] = True
        return on[0], on[1]

    def _clean_terms(self) -> tuple[float, float]:
        """`(touchdown charge, skating charge)` for this step, both <= 0.

        Written for the STUTTER (Jonathan, 2026-12-21: "stuttering steps
        that looks really bad"). CORRECTED the same day: `fig-nh8`'s 5-25
        "touchdowns" per episode were contact FLICKERS — 0-2 steps of air,
        0 mm of lift — so the touch charge prices something invisible. The
        visible stutter was leg jitter (160-220 deg/s) and the soles
        scrubbing 43-75 cm; the SKATE charge (a planted sole's horizontal
        speed) and `smooth` are the terms that see it, and the fix was a
        separate finisher policy (`docs/roadmap.md` Track 15). With
        `clean[2] = min_air`, a landing after that much air is free. Both are gated on the trunk above
        CLEAN_ABOVE_Z, so the floor phase, which rolls and slides on purpose,
        is not priced."""
        on = self.soles_on()
        prev, self._soles_on = self._soles_on, on
        air_before = list(self._air)
        self._air = [0 if o else a + 1 for o, a in zip(on, self._air)]
        self._step_gain = 0.0
        if self.slide_cut[0] and self.step_count > self.slide_cut[1]:
            v = np.zeros(6)
            for k, b in enumerate(self._foot_ids):
                if on[k] and prev[k]:
                    mujoco.mj_objectVelocity(self.model, self.data,
                                             mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
                    self._slid += float(np.hypot(v[3], v[4])) * C.CTRL_DT
        if self.step_pay[0]:
            gap = self.feet_apart()
            for k in range(2):
                fz = float(self.data.xpos[self._foot_ids[k]][2])
                if prev[k] and not on[k]:
                    self._gap_at_lift[k] = gap
                    self._z_at_lift[k] = self._z_peak[k] = fz
                elif not on[k]:
                    self._z_peak[k] = max(self._z_peak[k], fz)
                elif (not prev[k] and air_before[k] >= self.step_pay[1]
                      and self._z_peak[k] - self._z_at_lift[k] >= self.step_pay[2]):
                    self._step_gain += self.step_pay[0] * (self._gap_at_lift[k] - gap)
        if self.clean == (0.0, 0.0):
            return 0.0, 0.0
        if self.data.xpos[self.trunk_body_id][2] < CLEAN_ABOVE_Z:
            return 0.0, 0.0
        m_air = self.clean_min_air
        td = sum(1 for a, b, n in zip(prev, on, air_before) if b and not a
                 and (m_air is None or n < m_air))
        sk = 0.0
        v = np.zeros(6)
        for k, b in enumerate(self._foot_ids):
            if on[k]:
                mujoco.mj_objectVelocity(self.model, self.data,
                                         mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
                sk += float(np.hypot(v[3], v[4]))
        return -self.clean[0] * td, -self.clean[1] * sk

    def standing_report(self) -> dict:
        """THE definition of standing on this body. Every scorer calls it."""
        base_z = float(self.data.xpos[self.trunk_body_id][2])
        head_z = float(self.data.xpos[self._head_id][2])
        up = float(self.data.xmat[self.trunk_body_id][8])
        other, soles = self.floor_contacts()
        tilt = max(self.foot_tilt_deg())
        standing = is_standing(base_z, head_z, up, other, soles, tilt)
        feet, leg_off = self.feet_apart(), self.leg_off_deg()
        # `idle` sits BESIDE `standing`, not inside it, so every number
        # published against `standing` keeps its meaning.
        idle = bool(standing and feet <= IDLE_FEET_M and leg_off <= IDLE_LEG_DEG)
        arm_off = self.arm_off_deg()
        # `rest` sits BESIDE `idle` for the same reason: idle + the arms
        # hanging in their default pose.
        return {"standing": bool(standing), "base_z": base_z, "head_z": head_z,
                "upright": up, "other_contacts": other, "sole_contacts": soles,
                "foot_tilt": tilt, "feet_apart": feet, "leg_off_deg": leg_off,
                "idle": idle, "arm_off_deg": arm_off,
                "rest": bool(idle and arm_off <= REST_ARM_DEG)}


def is_standing(base_z: float, head_z: float, upright: float,
                other_contacts: int, sole_contacts: int, foot_tilt: float) -> bool:
    """The six clauses, as a pure function so each can be tested ALONE.
    `foot_tilt` is the WORSE sole's angle from level, degrees."""
    return bool(base_z >= STAND_BASE_FRAC * BASE_STAND_Z
                and head_z >= STAND_HEAD_FRAC * HEAD_STAND_Z
                and upright >= STAND_UPRIGHT
                and other_contacts == 0 and sole_contacts > 0
                and foot_tilt <= FOOT_FLAT_DEG)


def make_figurobot_env(**kwargs) -> FigurobotWalkEnv:
    return FigurobotWalkEnv(**kwargs)


def _collision_hulls(model, geoms) -> list:
    """`[(geom, hull vertices in the geom frame)]` for every mesh geom.

    The hull MuJoCo itself built and collides against (`mesh_graph`: numvert,
    numface, vert_edgeadr[numvert], vert_globalid[numvert], ...), so this is
    the collision surface by definition rather than a second opinion of it.
    """
    out = []
    for g in geoms:
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"collision geom {g} is not a mesh; "
                             "_lowest_point only knows meshes")
        mid = model.geom_dataid[g]
        a = model.mesh_vertadr[mid]
        v = np.asarray(model.mesh_vert[a:a + model.mesh_vertnum[mid]], float)
        gadr = model.mesh_graphadr[mid]
        if gadr < 0:
            out.append((int(g), v))
            continue
        nv = int(model.mesh_graph[gadr])
        ids = model.mesh_graph[gadr + 2 + nv:gadr + 2 + 2 * nv]
        out.append((int(g), v[np.asarray(ids, int)]))
    return out


def _quat_axis_angle(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2.0)
    return np.array([np.cos(angle / 2.0), *(axis * s)])


def _quat_mul(a, b) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


class FigurobotGetupEnv(FigurobotWalkEnv):
    """Stand up from where it fell, and stay up — see the module docstring."""

    # Weights. The salary dominates on purpose: a full rise is worth W_RISE +
    # W_ROTATE in shaping ONCE, a stand held for the last 2 s is worth
    # ~100 x W_STAND, so the shaping can only guide and never outbid holding.
    W_RISE = 20.0            # head-height potential difference
    W_ROTATE = 10.0          # uprightness potential difference
    W_STAND = 1.0            # per standing step, ramped by dwell
    W_HOME = 0.5             # per standing step, near the default stance
    W_JOINT_VEL = 0.01       # per standing step, mean qd^2 (rad/s)^2
    W_ACTION_RATE = 0.005    # every step, mean (a - a_prev)^2
    W_FLIGHT = 1.0           # every step with nothing on the floor
    #: Every step, mean(max(|a| - clip, 0)^2): EXACTLY zero inside the action
    #: clip, so it cannot price the task. The base env feeds the RAW action
    #: back as `last_action` and clips only what it applies, so without this
    #: a saturated output is free. It was missing here — `fig-rc1` emitted a
    #: deterministic -328 on its first step and ran away to -124,000 inside
    #: five, every joint pinned, while zero action stood from the same
    #: squats 9/16. The Asimov get-up recorded the same omission
    #: (`AsimovGetupEnv._regulariser_terms`: raw |a| past the clip on 37 %
    #: of steps); a charge that belongs to the ROBOT goes on every task.
    W_OVER_CLIP = 1.0
    DWELL_STEPS = 25         # 0.5 s to reach full salary
    HOME_STD2 = 0.05

    def __init__(self, *args, tilt_range: tuple[float, float] = TILT_FLAT,
                 joint_jitter: float = 0.4, crouch_prob: float = 0.0,
                 crouch_tilt: tuple[float, float] = (0.0, 120.0),
                 crouch_knee: tuple[float, float] = CROUCH_KNEE,
                 action_filter: float = 1.0, pike_prob: float = 0.0,
                 crouch_lean: tuple[float, float] | None = None,
                 pike_lean: tuple[float, float] = PIKE_LEAN, tuck: float = 0.0,
                 load: float = 0.0, narrow: float = 0.0,
                 state_prob: float = 0.0, state_range: tuple[float, float] = (0.0, 1.0),
                 state_bank: str | None = None, track: float = 0.0,
                 track_tol: float = 1.0,
                 launch: tuple | None = None, flat: float = 0.0,
                 lift_gate: bool = False, attitude: float | tuple = 0.0,
                 home: float = 0.0, clean: tuple = (0.0, 0.0),
                 smooth: tuple = (1.0, 1.0), idle: float = 0.0,
                 step: tuple = (0.0, 8), slide_cut: tuple = (0.0, 0),
                 **kwargs):
        kwargs.setdefault("max_episode_s", EPISODE_S)
        kwargs["terminate_on_fall"] = False
        kwargs["height_termination"] = False
        # Shoves are a STANDING robot's problem; the get-up's own spawns are
        # harder than any push, and a push mid-rise is noise in the curve.
        kwargs.setdefault("push_robot", False)
        super().__init__(*args, **kwargs)
        self.tilt_range = (float(tilt_range[0]), float(tilt_range[1]))
        self.joint_jitter = float(joint_jitter)
        self.crouch_prob = float(crouch_prob)
        self.crouch_tilt = (float(crouch_tilt[0]), float(crouch_tilt[1]))
        self.crouch_knee = (float(crouch_knee[0]), float(crouch_knee[1]))
        if not 0.0 < float(action_filter) <= 1.0:
            raise ValueError(f"action_filter is an EMA weight in (0, 1], got {action_filter}")
        #: `y += beta (a - y)` on the action before it is applied (1.0 = off).
        #: WHY, measured open loop from deep squats (knee 1.2-1.8, 12 eps):
        #: zero action SNAPS the servo targets to the stance and rises 6/12,
        #: keeps 4/12; the same zero action through beta 0.1 (tau ~0.2 s)
        #: rises 12/12, keeps 11/12 — and under std-0.6 white exploration
        #: noise still rises 10/12 where unfiltered it rises 1/12. A 1.4 kg
        #: body does not low-pass 50 Hz noise through its own inertia the way
        #: a 32 kg Asimov does, so the filter does it. The filter STATE is
        #: what `last_action` reports, so the observation stays Markov — and
        #: a robot running this policy must run the same filter and report
        #: the same state (recorded in run.json as `action_filter`).
        self.action_filter = float(action_filter)
        self.pike_prob = float(pike_prob)
        #: None = the depth-scaled default lean; a range = drawn flat from it
        #: (the lean LADDER: squat -> bear -> pike, one rung at a time).
        self.crouch_lean = None if crouch_lean is None else (
            float(crouch_lean[0]), float(crouch_lean[1]))
        self.pike_lean = (float(pike_lean[0]), float(pike_lean[1]))
        #: Weight of the SIGNED mass-over-feet potential (0 = off, the
        #: default every published number here was measured under). See
        #: `_phi_tuck`.
        self.tuck = float(tuck)
        #: Weight of the SIGNED weight-on-the-soles potential (0 = off). See
        #: `sole_load`.
        self.load = float(load)
        #: Weight of the SIGNED feet-together potential (0 = off). See
        #: `feet_apart`.
        self.narrow = float(narrow)
        #: A bank of recorded route states to spawn from (see
        #: `_spawn_from_bank`); `state_prob` of episodes start there.
        self.state_prob = float(state_prob)
        self.state_range = (float(state_range[0]), float(state_range[1]))
        self.state_bank = state_bank
        if self.state_prob > 0:
            if not state_bank:
                raise ValueError("state_prob > 0 needs a state_bank")
            z = np.load(state_bank)
            self._bank_qpos, self._bank_qvel = z["qpos"], z["qvel"]
            self._bank_prog = z["progress"]
            #: The servo TARGETS the controller held in each state (its
            #: filter state), when recorded: a state reached with momentum
            #: is a different state if the servos start somewhere else.
            self._bank_filt = z["filt"] if "filt" in z.files else None
            self._bank_src = z["source"] if "source" in z.files else None
        #: Per-step weight of tracking the bank ROUTE a spawn came from
        #: (0 = off); see `_track_term`.
        self.track = float(track)
        #: Multiplies both tracking kernel widths. At 1.0 (the default) the
        #: kernel is 0.05 rad^2 / 4 cm, and MEASURED on `fig-nh8` from the
        #: floor it pays only for the first ~20 steps and then exactly 0.000
        #: for the rest of every episode: the policy is off the route in
        #: 0.4 s and a kernel that narrow has no gradient back to it.
        self.track_tol = float(track_tol)
        #: (per-touchdown, per-m/s-of-skating) charges while the trunk is
        #: above CLEAN_ABOVE_Z. Off at (0, 0). See `_clean_terms`.
        self.clean = (float(clean[0]), float(clean[1]))
        #: landings after >= this many steps of air are free (None: all charged)
        self.clean_min_air = int(clean[2]) if len(clean) > 2 else None
        self._air = [0, 0]
        self.smooth = (float(smooth[0]), float(smooth[1]))
        self.idle = float(idle)
        self.step_pay = (float(step[0]), int(step[1]),
                         float(step[2]) if len(step) > 2 else 0.0)
        self._z_at_lift, self._z_peak = [0.0, 0.0], [0.0, 0.0]
        self.slide_cut = (float(slide_cut[0]), int(slide_cut[1]))
        self._slid = 0.0
        self._gap_at_lift = [0.0, 0.0]
        self._ref_i = -1
        #: The LAUNCH subgoal, `(steps, base_z, bonus)` or None (off, the
        #: default every other number here was measured under). A spawn
        #: that starts OFF its feet (a non-sole contact, or the pelvis below
        #: `base_z`) is paid `bonus` ONCE, the first step it is on its soles
        #: alone with the pelvis >= `base_z` and upright >= LAUNCH_UPRIGHT;
        #: if it has not got there by `steps`, the episode is TRUNCATED (a
        #: time limit, so it bootstraps, not a penalty). Why: on the MPC
        #: route the stand is two moves, a 0.5 s launch from the straddle
        #: onto the feet and a rise from there, and the policies that own
        #: the rise (`fig-v4b`) reach the launch's end 3/24 — exactly zero
        #: action's 3/24 — because nothing pays for it until a stand that
        #: the rise from 0.13 m rarely delivers. A chained subgoal: the
        #: launch is paid where it ends, and the episode then runs on so
        #: the rise is still practised from where the launch put it.
        #: Optional LOWER rungs (`launch[3:]`, pelvis heights below base_z)
        #: each pay `bonus * z / base_z` once, on the soles alone at that
        #: height: from the deepest launch states the robot gets its seat
        #: off the floor at 5-8 cm 5/16 and to 12 cm 2/16, so one bonus at
        #: the top pays for nothing it can already do.
        self.launch = None if launch is None else (
            int(launch[0]), float(launch[1]), float(launch[2]),
            *(float(z) for z in launch[3:]))
        if self.launch is not None and any(z >= self.launch[1] for z in self.launch[3:]):
            raise ValueError("launch rungs must lie below base_z")
        self._launch_open = False
        self._launch_rungs: list[float] = []
        #: Weight of the SIGNED flat-soles potential (0 = off). See
        #: `_phi_flat`. Why: `fig-flat2`, warm from the edge-stand lineage,
        #: rolls its soles 24 -> 44 -> 58 deg as it rises from the flat
        #: route's 0.75-0.9 band, slides off them and sits; the one episode
        #: in three that stood kept them under 10 deg. Nothing charged the
        #: roll until the stand failed to count.
        self.flat = float(flat)
        #: Scale `_phi_tuck` and `_phi_flat` by pelvis height over the
        #: stance's (0 on the floor, 1 standing). Why: `fig-flat9`, from the
        #: flat route's 0.3-0.5 band (face down on a wide fold, upright
        #: about -0.5), sat back and rolled into a FROG every time: pelvis
        #: 0.05 m, feet 0.53 m apart, soles flat, mass-to-feet gap 0.00.
        #: That pose maxes both potentials and also gains uprightness, so the
        #: economy ranked lying in it above the route's own states. Mass over
        #: flat feet is only worth something with the pelvis up.
        self.lift_gate = bool(lift_gate)
        #: Weight of the SIGNED rest-pose potential (0 = off): leg closeness
        #: to the default pose times pelvis height over the stance's
        #: (`_phi_home`). Why: Jonathan wants the get-up to END in the idle
        #: stand, and every flat stand so far ends 0.20-0.36 m wide with the
        #: legs 18-36 deg off it. `W_HOME`'s kernel reads exp(-5) = 0.007
        #: there, flat where the policy starts. Height-gated so it is worth
        #: nothing on the floor and cannot price the split the rise needs.
        self.home = float(home)
        #: A SCAFFOLD, to be faded to 0 over a chain (0 = off, the default).
        #: A PD torque on the trunk that turns its up-axis toward vertical,
        #: peak `attitude * weight * ATTITUDE_ARM_M` N.m, fading to zero as
        #: the trunk arrives. Why: on the head-free flat route the policy
        #: (`fig-nh2`) never makes the move from the route's own frog (pelvis
        #: 0.06 m, mass over the feet, upright ~0) to the split sit (upright
        #: +0.9, pelvis 0.18 m), not even with DR, noise and delay off (0/12
        #: either way). The planner does it in 0.7 s. A state no rollout
        #: reaches has no learned value, so this makes the rollouts reach it.
        #: The Asimov's lift assist tipped its trunk over the forearms; its
        #: ATTITUDE PD was the right kind of help, and this copies that.
        #: A (lo, hi) pair draws the strength per episode, so some episodes
        #: train with no help at all: `fig-nh3`, trained at a fixed 1.0,
        #: learned to LEAN on it and lost its unassisted top band (4/12 -> 0).
        self._attitude_range = (tuple(float(x) for x in attitude)
                                if isinstance(attitude, (tuple, list)) else None)
        self.attitude = (self._attitude_range[1] if self._attitude_range
                         else float(attitude))
        self._weight = float(self.model.body_subtreemass[
            int(self.model.body_rootid[self.trunk_body_id])]) * 9.81
        self._root_body = int(self.model.body_rootid[self.trunk_body_id])
        self._foot_ids = [self.model.body(n).id for n in W.FOOT_BODIES]
        if self.crouch_prob + self.pike_prob > 1.0 + 1e-9:
            raise ValueError("crouch_prob + pike_prob exceeds 1")
        self._filt = np.zeros(self.nj, np.float32)
        self._J = {n: i for i, n in enumerate(W.JOINT_NAMES)}
        lo = self.model.jnt_range[[self.model.joint(n).id for n in W.JOINT_NAMES], 0]
        hi = self.model.jnt_range[[self.model.joint(n).id for n in W.JOINT_NAMES], 1]
        self._jlo, self._jhi = lo, hi
        self._collide = np.array([g for g in range(self.model.ngeom)
                                  if self.model.geom_contype[g]
                                  and g != self._floor_geom])
        self._hulls = _collision_hulls(self.model, self._collide)
        self._act_gain = self.model.actuator_gainprm[self.ctrl_adr, 0].copy()
        self._act_bias = self.model.actuator_biasprm[self.ctrl_adr, :3].copy()

    # ------------------------------------------------------------- spawn

    def _lowest_point(self) -> float:
        """Lowest collision point, from each mesh geom's CONVEX HULL vertices
        (what MuJoCo collides) placed in world — exact for this body, whose
        every collision geom is a mesh.

        NOT the geom AABB. That was the first version, borrowed from
        `asimov_getup.body_lowest`, and `test_a_flat_spawn_starts_AT_REST...`
        caught it: a box rotated into world is a BOUND, and on these meshes it
        read 9-32 mm below the real surface of a robot lying at rest, so the
        tilted (unsettled) spawns started up to 3 cm in the air. Asimov's
        rbound trap in a new shape — every bound is wrong somewhere.
        """
        d = self.data
        low = np.inf
        for g, verts in self._hulls:
            z = d.geom_xpos[g][2] + verts @ d.geom_xmat[g][6:9]
            low = min(low, float(z.min()))
        return low

    def _settle_limp(self, seconds: float) -> None:
        m, d = self.model, self.data
        a = self.ctrl_adr
        m.actuator_gainprm[a, 0] = 0.0
        m.actuator_biasprm[a, 1] = 0.0
        try:
            for _ in range(int(round(seconds / m.opt.timestep))):
                mujoco.mj_step(m, d)
        finally:
            m.actuator_gainprm[a, 0] = self._act_gain
            m.actuator_biasprm[a, :3] = self._act_bias

    def crouch_pose(self, knee: float, lean: float, arm: float) -> np.ndarray:
        """A squat on flat feet: ankles at their dorsiflexion limit, hips
        folded to keep the trunk over the feet plus `lean`, arms `arm` rad
        forward. LEFT-side values; the right mirrors through each joint's OWN
        default sign (`add-a-robot` 4b: a uniform sign swings one arm the
        wrong way), which `test_crouch_pose_mirrors_the_default` pins."""
        J, q = self._J, self.default_pose.astype(float).copy()
        # The default stance bends the ankle 0.55x the knee (-0.22 at 0.40),
        # which keeps shin and thigh at equal and opposite tilts, the mass
        # over the feet. The first version pinned the ankle at its -0.58
        # limit for EVERY depth, so a SHALLOW squat had the shins pitched far
        # forward of the thighs and zero action fell from knee 0.3-0.9 in
        # 0/48 episodes while succeeding from knee 1.2 — the anchor was
        # missing exactly where it should be easiest. Follow the stance's
        # ratio down to the limit; below it, `lean` carries the balance.
        ankle = max(-0.58, -0.55 * knee)
        hip = knee + ankle + lean
        for side, sg in (("l", 1.0), ("r", -1.0)):
            q[J[f"{side}_knee_pitch_joint"]] = knee
            q[J[f"{side}_ankle_pitch_joint"]] = ankle
            q[J[f"{side}_hip_pitch_joint"]] = sg * hip
            # +LEFT shoulder pitch swings the hand FORWARD (forward
            # kinematics: hand +0.155 m along the trunk's x at +1.0 rad). The
            # first version wrote -sg*arm, so every "arms forward" squat had
            # its arms swung BACK into the -0.8 rad stop; the mirror test
            # passed because it checked symmetry, not direction.
            q[J[f"{side}_shoulder_pitch_joint"]] = sg * arm
        return np.clip(q, self._jlo + 0.02, self._jhi - 0.02)

    def _settle_held(self, target, seconds: float) -> None:
        """Let the pose settle under its OWN servos (and the dc envelope)."""
        m, d = self.model, self.data
        self._write_ctrl(target)
        for _ in range(int(round(seconds / m.opt.timestep))):
            if self._motor is not None:
                self._motor.before_step()
            mujoco.mj_step(m, d)

    def spawn(self, tilt_deg: float | None = None,
              family: str | None = None) -> float:
        """Pose a fallen robot. Returns the tilt it used, degrees."""
        r, m, d = self._rng, self.model, self.data
        # The bank's draw comes FIRST and only when the bank is on, so a run
        # without one draws exactly the numbers it always drew.
        if family is None and self.state_prob > 0 and r.uniform() < self.state_prob:
            family = "bank"
        if family is None:
            u = r.uniform()
            family = ("crouch" if u < self.crouch_prob else
                      "pike" if u < self.crouch_prob + self.pike_prob else "fall")
        self.spawn_family = family
        self._ref_i = -1
        if family == "bank":
            self._spawn_from_bank()
            return 0.0
        held = family in ("crouch", "pike")
        rng_tilt = (self.crouch_tilt if family == "crouch" else
                    (0.0, 0.0) if family == "pike" else self.tilt_range)
        tilt = float(r.uniform(*rng_tilt) if tilt_deg is None else tilt_deg)
        frac = min(1.0, tilt / 90.0)
        half = 0.5 * (self._jhi - self._jlo)
        if family == "crouch":
            knee = r.uniform(*self.crouch_knee)
            lean = (r.uniform(*self.crouch_lean) if self.crouch_lean is not None
                    else r.uniform(*CROUCH_LEAN) + CROUCH_LEAN_PER_KNEE
                    * max(0.0, knee - ANKLE_LIMIT_KNEE))
            base = self.crouch_pose(knee, lean, r.uniform(*CROUCH_ARM))
            q = base + r.uniform(-1.0, 1.0, self.nj) * half * CROUCH_JITTER
        elif family == "pike":
            q = self.crouch_pose(r.uniform(*PIKE_KNEE), r.uniform(*self.pike_lean),
                                 r.uniform(*PIKE_ARM))
            q[self._J["l_elbow_pitch_joint"]] = 0.02     # straight arms take
            q[self._J["r_elbow_pitch_joint"]] = -0.02    # the load
            q = q + r.uniform(-1.0, 1.0, self.nj) * half * CROUCH_JITTER
        else:
            # The default pose, jittered by up to `joint_jitter` of each
            # joint's half-range — more the flatter the fall, as a fallen
            # robot's limbs are wherever the floor left them.
            q = (self.default_pose
                 + r.uniform(-1.0, 1.0, self.nj) * half * self.joint_jitter * frac)
        q = np.clip(q, self._jlo + 0.02, self._jhi - 0.02)
        d.qpos[self.joint_qpos_adr] = q
        d.qvel[:] = 0.0
        yaw = r.uniform(-np.pi, np.pi)
        phi = r.uniform(-np.pi, np.pi)
        if held:
            # Forward (onto knees and hands) or back (sitting on its heels),
            # about the robot's own pitch axis — those are the route's states.
            phi = yaw + np.pi / 2 + (np.pi if r.uniform() < 0.5 else 0.0)
        q_tilt = _quat_axis_angle((np.cos(phi), np.sin(phi), 0.0), np.deg2rad(tilt))
        q_yaw = _quat_axis_angle((0, 0, 1), yaw)
        rq = self._root_qpos
        q_root = _quat_mul(q_tilt, q_yaw)
        if held:
            # Level the pose by its SOLE, not its pelvis. A squat's lean is
            # in the hips, so a pelvis set upright pitches the feet off the
            # floor by the lean and the robot tips back before the episode
            # starts — the first version did exactly that, and every crouch
            # spawn arrived lying flat, tilt 10 deg included.
            d.qpos[rq + 3:rq + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_kinematics(m, d)
            sole = d.xquat[m.body(W.FOOT_BODIES[0]).id].copy()
            level = np.array([sole[0], -sole[1], -sole[2], -sole[3]])
            q_root = _quat_mul(q_root, level)
        d.qpos[rq + 3:rq + 7] = q_root
        d.qpos[rq:rq + 2] = 0.0
        d.qpos[rq + 2] = 1.0
        mujoco.mj_forward(m, d)
        d.qpos[rq + 2] += -self._lowest_point() + 0.003
        mujoco.mj_forward(m, d)
        if held:
            self._settle_held(q, CROUCH_SETTLE_S)
        elif tilt >= SETTLE_ABOVE_DEG:
            self._settle_limp(SETTLE_S)
        self._prime_here()
        return tilt

    def _prime_here(self) -> None:
        m, d = self.model, self.data
        # The servos take over WHERE IT LIES, and the 0/1-step delay buffer
        # holds that same target — not the default pose (the duck's
        # `_getup_place` primes its BAM buffer for the same reason).
        here = d.qpos[self.joint_qpos_adr].copy()
        self._write_ctrl(here)
        scale = np.asarray(self.robot.action_scale, np.float32)
        self._delayed_action = np.clip(
            (here - self.default_pose) / scale, -self._act_clip, self._act_clip
        ).astype(np.float32)
        if self.action_filter < 1.0:
            # The filter starts at the target the servos already hold, and
            # the observation says so: doing nothing EASES toward the stance.
            self._filt = self._delayed_action.copy()
            self.last_action = self._filt.copy()
            self.prev_action = self._filt.copy()
        mujoco.mj_forward(m, d)

    def _spawn_from_bank(self) -> None:
        """Start from a recorded STATE of a route this body demonstrably
        took (`state_bank`: qpos, qvel, progress in [0, 1]), drawn from the
        band `state_range` of the route — the Asimov get-up's lesson that a
        curriculum is built from the TASK's own states, here states a
        sampling controller reached from the floor in this same physics."""
        r, m, d = self._rng, self.model, self.data
        lo, hi = self.state_range
        idx = np.flatnonzero((self._bank_prog >= lo) & (self._bank_prog <= hi))
        if idx.size == 0:
            raise ValueError(f"no bank state in progress band {self.state_range}")
        i = int(r.choice(idx))
        self._ref_i = i
        d.qpos[:] = self._bank_qpos[i]
        d.qvel[:] = self._bank_qvel[i]
        rq = self._root_qpos
        d.qpos[rq:rq + 2] = 0.0
        mujoco.mj_forward(m, d)
        self._prime_here()
        if self._bank_filt is not None:
            tgt = np.asarray(self._bank_filt[i], float)
            self._write_ctrl(tgt)
            scale = np.asarray(self.robot.action_scale, np.float32)
            a = np.clip((tgt - self.default_pose) / scale,
                        -self._act_clip, self._act_clip).astype(np.float32)
            self._delayed_action = a.copy()
            if self.action_filter < 1.0:
                self._filt = a.copy()
                self.last_action = a.copy()
                self.prev_action = a.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.data.xfrc_applied[:] = 0.0    # MuJoCo never clears it itself
        if self._attitude_range is not None:
            self.attitude = float(self.np_random.uniform(*self._attitude_range))
        opts = options or {}
        self.spawn_tilt = self.spawn(opts.get("tilt_deg"), opts.get("family"))
        self._refresh_derived()
        rep = self.standing_report()
        self._phi_h = self._phi_head(rep)
        self._phi_u = self._phi_up(rep)
        self._phi_t = self._phi_tuck()
        self._phi_l = self.sole_load()
        self._phi_n = self._phi_narrow()
        self._phi_f = self._phi_flat()
        self._phi_o = self._phi_home()
        self._soles_on = self.soles_on()
        self._air = [0, 0]
        self._gap_at_lift = [self.feet_apart()] * 2
        self._step_gain = 0.0
        self._slid = 0.0
        self._dwell = 0
        self._launch_open = (self.launch is not None
                             and not self._on_feet(rep, self.launch[1]))
        self._launch_rungs = ([z for z in self.launch[3:] if not self._on_feet(rep, z)]
                              if self._launch_open else [])
        self.prev_joint_vel = self._joint_vel().copy()
        self.trace: list[bool] = []
        return self._get_obs(), {}

    # ------------------------------------------------------------- reward

    @staticmethod
    def _on_feet(rep: dict, base_z: float) -> bool:
        """On the soles ALONE, pelvis at least `base_z`, upright: where the
        launch ends (see `launch`)."""
        return bool(rep["other_contacts"] == 0 and rep["sole_contacts"] > 0
                    and rep["base_z"] >= base_z
                    and rep["upright"] >= LAUNCH_UPRIGHT)

    @staticmethod
    def _phi_head(rep: dict) -> float:
        return float(np.clip(rep["head_z"] / HEAD_STAND_Z, 0.0, 1.0))

    @staticmethod
    def _phi_up(rep: dict) -> float:
        return 0.5 * (rep["upright"] + 1.0)

    def tuck_gap(self) -> float:
        """Horizontal distance, m, from the whole robot's centre of mass to
        the midpoint of its two feet. A robot SITTING on the floor has its
        mass 0.1-0.15 m behind its feet and no clause of `rise` or `rotate`
        can see that: an upright sit already banks ~all of both."""
        com = self.data.subtree_com[self._root_body][:2]
        mid = 0.5 * (self.data.xpos[self._foot_ids[0]][:2]
                     + self.data.xpos[self._foot_ids[1]][:2])
        return float(np.linalg.norm(com - mid))

    def sole_load(self) -> float:
        """Share of the body's weight the SOLES carry, from MuJoCo's contact
        forces, clipped to [0, 1]. `tuck_gap` cannot tell a sit with the feet
        drawn in from a squat on them: `fig-tuck1` drove the gap from 0.28 to
        ~0.08 m and sat. This can: a sit loads the pelvis, a hands-and-feet
        pike loads the hands, and only a robot on its feet reads 1."""
        d, floor, f6, fz = self.data, self._floor_geom, np.zeros(6), 0.0
        for i, c in enumerate(d.contact[:d.ncon]):
            g = c.geom2 if c.geom1 == floor else c.geom1 if c.geom2 == floor else -1
            if g in self._sole_ids:
                mujoco.mj_contactForce(self.model, d, i, f6)
                fz += abs(f6[0])
        return float(np.clip(fz / self._weight, 0.0, 1.0))

    def _track_term(self) -> float:
        """Reward for following the ROUTE a bank spawn was taken from: the
        controller's REALISED joint angles and pelvis height, time-indexed
        from the spawn (one bank row per `TRACK_ROW_STEPS` control steps),
        until that route's last row. Zero for every other spawn. The
        Asimov's `getup_ref` paid the same way along its authored waypoints;
        here the waypoints are a motion the physics itself produced, and the
        realised motion is smooth where the controller's COMMANDS were not
        (`dagger_figurobot_route.py` cloned the commands and learned nothing)."""
        if self.track <= 0.0 or self._ref_i < 0 or self._bank_src is None:
            return 0.0
        k = self._ref_i + self.step_count // TRACK_ROW_STEPS
        if k >= len(self._bank_src) or self._bank_src[k] != self._bank_src[self._ref_i]:
            return 0.0
        ref = self._bank_qpos[k]
        j = self.joint_qpos_adr
        e = self.data.qpos[j] - ref[j]
        dz = self.data.qpos[self._root_qpos + 2] - ref[self._root_qpos + 2]
        t = self.track_tol
        return self.track * float(np.exp(-np.mean(e * e) / (TRACK_STD2 * t * t))
                                  * np.exp(-(dz / (TRACK_Z_STD * t)) ** 2))

    def feet_apart(self) -> float:
        """Horizontal distance between the two ankles, m (0.07 in the
        stance). `fig-tuck1` reaches a MIDDLE SPLIT from the floor — soles
        0.556 m apart, pelvis 2.5 cm up, 92-94 % of the weight on the soles —
        which satisfies `tuck_gap` and `sole_load` both, and that policy did
        not rise from it. The split itself is NOT a dead end (corrected
        2026-12-20): the sampling planner, charged for head contact
        (`mpc_figurobot_route.py` `headc`), rolls into a split with the soles
        0.49 m apart and rises out of it to a flat-footed stand, then walks
        the feet in (`nohead2_floor1001`)."""
        a, b = (self.data.xpos[i][:2] for i in self._foot_ids)
        return float(np.linalg.norm(a - b))

    def _phi_narrow(self) -> float:
        return float(np.clip(1.0 - (self.feet_apart() - NARROW_FEET_M)
                             / NARROW_SPAN_M, 0.0, 1.0))

    def _phi_flat(self) -> float:
        """1 with both soles level, 0 with both at 90 deg or worse."""
        return float(np.clip(1.0 - np.mean(self.foot_tilt_deg()) / 90.0, 0.0, 1.0)
                     * self._lift())

    def leg_off_deg(self) -> float:
        """Mean |q - default| over the LEG joints, degrees."""
        if not hasattr(self, "_leg_ix"):
            self._leg_ix = np.array([i for i, n in enumerate(self._J)
                                     if any(k in n for k in ("hip", "knee", "ankle"))])
        q = self.data.qpos[self.joint_qpos_adr]
        return float(np.degrees(np.mean(np.abs(q - self.default_pose)[self._leg_ix])))

    def arm_off_deg(self) -> float:
        """Mean |q - default| over the ARM joints (shoulders, upper-arm yaw,
        elbows, wrists), degrees. `idle` never looked at them, which is how
        a finish with both arms bent forward passed as the rest stand."""
        if not hasattr(self, "_arm_ix"):
            self._arm_ix = np.array([i for i, n in enumerate(self._J)
                                     if any(k in n for k in ("shoulder", "upper_arm",
                                                             "elbow", "wrist"))])
        q = self.data.qpos[self.joint_qpos_adr]
        return float(np.degrees(np.mean(np.abs(q - self.default_pose)[self._arm_ix])))

    def _phi_home(self) -> float:
        z = float(self.data.xpos[self.trunk_body_id][2])
        return float(np.clip(1.0 - self.leg_off_deg() / HOME_SPAN_DEG, 0.0, 1.0)
                     * np.clip(z / BASE_STAND_Z, 0.0, 1.0))

    def _phi_tuck(self) -> float:
        return float(np.clip(1.0 - self.tuck_gap() / TUCK_GAP_M, 0.0, 1.0)
                     * self._lift())

    def _lift(self) -> float:
        """1, or with `lift_gate` the pelvis height over the stance's."""
        if not self.lift_gate:
            return 1.0
        z = float(self.data.xpos[self.trunk_body_id][2])
        return float(np.clip(z / BASE_STAND_Z, 0.0, 1.0))

    def _compute_reward(self):
        rep = self.standing_report()
        standing = rep["standing"]
        self._dwell = self._dwell + 1 if standing else 0
        phi_h, phi_u = self._phi_head(rep), self._phi_up(rep)
        rise = self.W_RISE * (phi_h - self._phi_h)
        rotate = self.W_ROTATE * (phi_u - self._phi_u)
        self._phi_h, self._phi_u = phi_h, phi_u
        terms = {"rise": rise, "rotate": rotate}
        # Signed potential difference, like rise/rotate: farm-resistant by
        # CANCELLATION (a closed cycle sums to zero), dense from step one,
        # and it never saturates at a sit the way best-so-far terms do.
        phi_t = self._phi_tuck()
        terms["tuck"] = self.tuck * (phi_t - self._phi_t)
        self._phi_t = phi_t
        phi_l = self.sole_load()
        terms["load"] = self.load * (phi_l - self._phi_l)
        self._phi_l = phi_l
        terms["track"] = self._track_term()
        terms["launch"] = 0.0
        for z in [z for z in self._launch_rungs if self._on_feet(rep, z)]:
            terms["launch"] += self.launch[2] * z / self.launch[1]
            self._launch_rungs.remove(z)
        if self._launch_open and self._on_feet(rep, self.launch[1]):
            terms["launch"] += self.launch[2]
            self._launch_open = False
            self._launch_rungs = []
        phi_f = self._phi_flat()
        terms["flat"] = self.flat * (phi_f - self._phi_f)
        self._phi_f = phi_f
        phi_o = self._phi_home()
        terms["home_pose"] = self.home * (phi_o - self._phi_o)
        self._phi_o = phi_o
        phi_n = self._phi_narrow()
        terms["narrow"] = self.narrow * (phi_n - self._phi_n)
        self._phi_n = phi_n
        if standing:
            ramp = min(1.0, self._dwell / self.DWELL_STEPS)
            terms["stand"] = self.W_STAND * ramp
            err = self._joint_pos_rel()
            terms["home"] = self.W_HOME * float(
                np.exp(-np.mean(err * err) / self.HOME_STD2))
            qd = self._joint_vel()
            terms["joint_vel_penalty"] = (-self.W_JOINT_VEL * self.smooth[0]
                                          * float(np.mean(qd * qd)))
        else:
            terms["stand"] = terms["home"] = terms["joint_vel_penalty"] = 0.0
        terms["idle"] = self.idle if rep.get("idle") else 0.0
        terms["touchdown_penalty"], terms["skate_penalty"] = self._clean_terms()
        terms["step"] = self._step_gain
        da = self.last_action - self.prev_action
        terms["action_rate_penalty"] = (-self.W_ACTION_RATE * self.smooth[1]
                                        * float(np.mean(da * da)))
        terms["over_clip_penalty"] = -self.W_OVER_CLIP * float(np.mean(np.square(
            np.maximum(np.abs(self.last_action) - self._act_clip, 0.0))))
        other, soles = rep["other_contacts"], rep["sole_contacts"]
        terms["flight_penalty"] = -self.W_FLIGHT if (other + soles) == 0 else 0.0
        return float(sum(terms.values())), terms

    def _apply_attitude_assist(self) -> float:
        """Write the attitude scaffold into `xfrc_applied`; returns |tau|.
        A no-op that touches nothing when the knob is off."""
        if self.attitude <= 0.0:
            return 0.0
        b = self.trunk_body_id
        u = self.data.xmat[b].reshape(3, 3)[:, 2]
        k = self.attitude * self._weight * ATTITUDE_ARM_M
        w = self.data.cvel[b][:3]          # angular velocity, world frame
        tau = k * np.cross(u, [0.0, 0.0, 1.0]) - ATTITUDE_DAMP_S * k * w
        n = float(np.linalg.norm(tau))
        if n > k:
            tau *= k / n
        self.data.xfrc_applied[b, 3:6] = tau
        return float(min(n, k))

    def step(self, action):
        self._apply_attitude_assist()
        if self.action_filter < 1.0:
            self._filt = (self._filt + self.action_filter
                          * (np.asarray(action, np.float32) - self._filt)
                          ).astype(np.float32)
            action = self._filt
        obs, reward, terminated, truncated, info = super().step(action)
        if self._launch_open and self.step_count >= self.launch[0]:
            truncated = True
        if self.slide_cut[0] and self._slid > self.slide_cut[0]:
            terminated = True
        self.trace.append(self._dwell > 0)
        if terminated or truncated:
            info["getup"] = score_trace(self.trace)
        return obs, reward, terminated, truncated, info


#: `idle` (in `standing_report`): the get-up has ENDED in the robot's own rest
#: stance — standing, feet no wider than this (0.07 in the stance), and the
#: leg joints within this many degrees of the default pose on average.
#: Jonathan's spec (2026-12-20): "back into its default rest stand position,
#: not all with its legs spread out". Zero action from a 0.16-0.20 m planner
#: stand reaches feet 0.07-0.08 m and 0.8-0.9 deg off, so this is attainable.
IDLE_FEET_M = 0.10
IDLE_LEG_DEG = 5.0
REST_FILTER = 0.1      # the rest stage's ease-in (FigurobotRouteEnv.route_rest)
REST_ARM_DEG = 8.0     # `rest`: idle AND the arms within this of default
#: `_phi_home` is 1 at the default pose and 0 this far off it (mean over legs).
HOME_SPAN_DEG = 60.0

#: `attitude`: the lever the scaffold's peak torque is quoted against, and
#: its rate damping in seconds.
ATTITUDE_ARM_M = 0.15
ATTITUDE_DAMP_S = 0.1

#: `_on_feet`: the launch ends upright at least this much (the MPC route
#: passes 0.93 there).
LAUNCH_UPRIGHT = 0.85

#: The mass-to-feet gap at which `_phi_tuck` reaches zero.
TUCK_GAP_M = 0.30

#: `_track_term`: one bank row per this many control steps (the MPC logs
#: every 40 ms), and the joint / pelvis-height tolerances.
#: `_clean_terms`: the trunk height above which stepping is priced.
CLEAN_ABOVE_Z = 0.20
TRACK_ROW_STEPS = 2
TRACK_STD2 = 0.05
TRACK_Z_STD = 0.04

#: `_phi_narrow` is 1 at the stance's ankle spacing and 0 this much wider.
NARROW_FEET_M = 0.07
NARROW_SPAN_M = 0.65

#: A rise is this many consecutive standing steps (0.5 s); a STAY is standing
#: on at least this fraction of the last `STAY_STEPS` steps (1 s).
RISE_STEPS = 25
STAY_STEPS = 50
STAY_FRAC = 0.9


def score_trace(trace) -> dict:
    """`rose`, `stayed` and the time of the rise, from a per-step standing
    trace — the ONE scorer, used by the env's info, the acceptance script
    and the tests."""
    t = np.asarray(trace, bool)
    run, t_rise = 0, None
    for i, s in enumerate(t):
        run = run + 1 if s else 0
        if run >= RISE_STEPS:
            t_rise = (i - RISE_STEPS + 1) * C.CTRL_DT
            break
    tail = t[-STAY_STEPS:]
    stayed = bool(len(tail) == STAY_STEPS and tail.mean() >= STAY_FRAC)
    return {"rose": t_rise is not None, "stayed": stayed, "t_rise": t_rise}


#: `FigurobotRouteEnv`: tracking kernels (joint mse rad^2, pelvis-height m,
#: gravity-direction distance), the deviation that ENDS an episode, the hold
#: after the route's last row, and the share of spawns at the route's start.
ROUTE_POSE_STD2 = 0.10
ROUTE_Z_STD = 0.05
ROUTE_G_STD = 0.25
ROUTE_CUT_POSE = 0.40
ROUTE_CUT_Z = 0.10
ROUTE_CUT_G = 0.70
ROUTE_TAIL_STEPS = 50
#: `route_style`: the per-joint error (rad), sole-height error (m) and planted-
#: foot speed (m/s) at which each style term falls to 1/e; a reference sole
#: under `ROUTE_PLANT_Z` and slower than `ROUTE_PLANT_V` counts as planted.
#: The joint kernel is LINEAR in the error, exp(-|e|/k): a Gaussian of 0.25 rad
#: was flat at the 0.7-1.9 rad the arms started off by, so it taught nothing.
STYLE_JOINT, STYLE_FOOT_Z, STYLE_SLIP, STYLE_RESIDUAL = 0.35, 0.012, 0.05, 0.05
#: A step is a LIFT: where the upright route swings a sole over `STEP_REF_Z`,
#: that sole on the floor (under `STEP_DRAG_Z`) ends the episode. `fig-mo2`
#: was paid for sole height and dragged the foot in at 0 mm regardless.
STEP_REF_Z, STEP_DRAG_Z, STEP_UPRIGHT = 0.015, 0.002, 0.7
STEP_LATE = 2
#: ...and a sole the route keeps planted ends it once it has slid this far (m)
#: from where it was put down. `fig-mo3` slid one 5-6 cm.
PLANT_SLIDE = 0.035
#: Where one foot is from the OTHER, in the pelvis's heading (m): the kernel's
#: 1/e, and the miss that ends an upright episode. Height alone was priced, so
#: with a drag fatal the safe step was a KICK: `fig-mo3` swung the foot 25 cm
#: out and 5 cm up where the person's goes 15 and 2.
STYLE_FEET, FEET_CUT = 0.03, 0.07
#: How far the CHEST's tilt is from the route's (rad, 1/e). `route_up` reads
#: the pelvis, and `fig-mo7` leaned its chest 22 deg sideways over a pelvis at
#: 6 where the person's are at 5 and 2.
STYLE_CHEST = 0.15
#: `style_heading`: e-fold (rad) of the turn away from the route. `fig-mo10`
#: turned 40 deg pivoting on its knees; no term read a heading.
STYLE_HEADING = 0.25
#: The residual's fade: from the row where the reference's leg joints stay
#: within FADE_NEAR (rad) of their last, over FADE_ROWS rows. On clip 139_16
#: that is 60-72; from 56 `fig-mo12` still stands 8/8, from 52 it falls.
FADE_NEAR, FADE_ROWS = 0.45, 12
ROUTE_PLANT_Z, ROUTE_PLANT_V = 0.006, 0.08
ROUTE_START_PROB = 0.25
#: After a hand-off, the episode runs on this long (the finisher's own 6 s).
FINISH_S = 8.0


_BOX8_ = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


class FigurobotRouteEnv(FigurobotGetupEnv):
    """ONE planner route from the floor, learned as a TIME-INDEXED skill: the
    DeepMimic recipe, with the planner's recorded servo targets as the
    feed-forward and the policy as a residual on top of them.

    Why (Track 15 of docs/roadmap.md). The sampling planner stands this body
    up flat-footed from the floor on a randomised plant, and nothing learned
    has: three DAgger clones rose from no band, PPO on the route's states
    (`STATES`, `TRACK`) owns the top half and parks in a split below it, and
    replaying the planner's targets OPEN LOOP stands 0/7. Every one of those
    policies had to infer from 90 floats WHERE ON THE ROUTE it was. Here it
    is told — the route's phase goes in the three command slots, which a
    get-up never used — and it only has to learn the FEEDBACK that the open-
    loop replay lacks. The phase is a clock on the robot (time since the
    get-up began), so this is deployable; the route's targets are a fixed
    table shipped beside the ONNX, like an animation.

    Episodes start from a recorded state of the route (reference-state
    init), `ROUTE_START_PROB` of them at its first row — the floor — and are
    CUT once the robot strays (`ROUTE_CUT_*`), so the split that four
    economies here paid for is worth nothing: it is off the route.
    """

    def __init__(self, *args, route: str | None = None,
                 route_residual: float = 0.5, route_end: int | None = None,
                 route_tail: int = ROUTE_TAIL_STEPS, route_jitter: float = 0.0,
                 route_rest: float = REST_FILTER, route_style: float = 0.0,
                 route_lead: float = 0.0,
                 **kwargs):
        kwargs.setdefault("action_filter", 0.3)
        super().__init__(*args, **kwargs)
        if not route:
            raise ValueError("the route task needs route=<planner route .json>")
        rows = json.loads(Path(route).read_text())
        #: Track only rows [0, route_end] and then HOLD that row for
        #: `route_tail` steps. Why: the planner's walk-in after its first
        #: stand (route 1008, rows 105-199) SLIDES the feet 0.44 -> 0.29 m
        #: with neither sole ever lifting, and ends 0.29 m wide, not in the
        #: rest stand — tracking it teaches the shuffle Jonathan objected to.
        #: The walk-in belongs to the finisher, which places its feet.
        if route_end is not None:
            rows = rows[:int(route_end) + 1]
        self.route_end = None if route_end is None else int(route_end)
        self.route_tail = int(route_tail)
        #: Floor starts land in a DIFFERENT pose: every joint moved up to this
        #: many radians off the route's first row, then settled limp for 1 s.
        #: Why: `fig-rt2` + `fig-fin10` end idle 21/24 from the route's own
        #: lying pose and 5-6/12 once the joints are +/-0.15-0.6 rad off it
        #: (a limp settle alone costs nothing: 11/12). A fall lands where it
        #: lands.
        self.route_jitter = float(route_jitter)
        self.route = str(route)
        self.route_residual = float(route_residual)
        self._rq = np.array([r["qpos"] for r in rows], float)
        self._rv = np.array([r["qvel"] for r in rows], float)
        self._rf = np.array([r["filt"] for r in rows], float)
        n = len(rows)
        self._rg = np.empty((n, 3))
        for i in range(n):
            q = self._rq[i, self._root_qpos + 3:self._root_qpos + 7]
            self._rg[i] = C.quat_rotate_inverse(q, _NEG_Z_)
        self._rows = n
        # The reference must pass: the planner's targets exceed the policy's
        # +/-4 clip on 22-27 % of rows, and a clipped feed-forward is not the
        # motion that stood. The JOINT limits still bound the servos.
        need = np.abs((self._rf - self.default_pose) / np.asarray(
            self.robot.action_scale)).max()
        self._act_clip = max(self._act_clip, float(need) + 2.0)
        self._r0 = 0
        self._res = np.zeros(self.nj, np.float32)
        self._route_clip = self._act_clip
        #: Set by whoever hands this robot to ANOTHER policy at the route's
        #: end (the lab's `Duck`, the scorers): from then on an action is that
        #: policy's, stepped exactly as `FigurobotGetupEnv` steps one — through
        #: `action_filter` (the lab swaps in the finisher's), the +/-4 clip,
        #: command slots zero, no route feed-forward and no route cut. Without
        #: it the finisher's actions would be ADDED to the planner's targets.
        self.handed_off = False
        #: The THIRD controller, after the finisher: once a handed-off robot
        #: first reaches `idle`, zero action -- the default pose, ARMS DOWN --
        #: eased in under this filter, while it stays standing. Why: `idle`
        #: never looked at the arms, and the finisher ends with them bent
        #: 18.3 deg off (0/12 `rest`); from `idle`, zero action ends 12/12
        #: `rest` at 0.8 deg with the legs unchanged. The repo's hold lesson
        #: again -- another controller, not another reward term. 0 = off.
        self.route_rest = float(route_rest or 0.0)
        self._resting = False
        #: Pay for moving LIKE the route, not merely near it (0 = off). Why:
        #: the wide pose kernel (0.10 rad^2 over all joints) let `fig-mo1`
        #: stand 24/24 with the arms 45-50 deg off the person's at the
        #: push-off, a 16 mm last step and the feet sliding.
        self.route_style = float(route_style or 0.0)
        #: Rows the feed-forward runs AHEAD of the phase. A mocap reference
        #: commands the pose of NOW, and the servo, filter and delay deliver it
        #: ~3 rows (0.12 s) later: with the base held on the route the joints
        #: miss by 6.7 deg rms at 0 and 3.6 at 3. A planner's `filt` is a
        #: recorded COMMAND, already early, so its routes keep 0.
        self.route_lead = float(route_lead or 0.0)
        self._sole_prev = None
        if self.route_style:
            self._ref_soles()

    def _soles_now(self) -> tuple[np.ndarray, np.ndarray]:
        """(lowest, 4th-lowest corner height) and centre xy of both soles."""
        m, d = self.model, self.data
        z, xy = np.empty((2, 2)), np.empty((2, 2))
        for k, g in enumerate(self._style_soles):
            c = np.sort(d.geom_xpos[g][2] + (_BOX8_ * m.geom_size[g])
                        @ d.geom_xmat[g].reshape(3, 3)[2])
            z[k] = c[0], c[3]
            xy[k] = d.geom_xpos[g][:2]
        return z, xy

    def _feet_now(self) -> np.ndarray:
        """Right sole from left sole (forward, left, up) in the hip line's
        heading: a pelvis bent over a crouch has no heading of its own."""
        d = self.data
        l, r = self._style_soles
        a = self._hip_heading()
        v = d.geom_xpos[r] - d.geom_xpos[l]
        c, s = np.cos(a), np.sin(a)
        return np.array([c * v[0] + s * v[1], c * v[1] - s * v[0], v[2]])

    def _feet_miss(self) -> float:
        """How far that is from the route's (m); 0 until a foot bears for good."""
        if not self._ref_bearing[int(round(self._row()))]:
            return 0.0
        return float(np.linalg.norm(self._feet_now() - self._ref(self._ref_feet)))

    def _chest_miss(self) -> float:
        """Angle (rad) between world up as the chest sees it now and in the
        route: every lean, and no heading."""
        now = self.data.xmat[self._chest].reshape(3, 3)[2]
        ref = self._ref(self._ref_chest)
        return float(np.arctan2(np.linalg.norm(np.cross(now, ref)), now @ ref))

    def _hip_heading(self) -> float:
        """Heading (rad) of the hip line: defined lying down too."""
        v = self.data.xanchor[self._hip_line[0]] - self.data.xanchor[self._hip_line[1]]
        return float(np.arctan2(-v[0], v[1]))

    def _heading_miss(self) -> float:
        """How far (rad) the robot has turned from the route since the episode
        began; the start's own heading is free."""
        r = int(round(self._row()))
        e = self._hip_heading() - self._ref_heading[r]
        if self._heading0 is None:
            self._heading0 = e
        return float(abs((e - self._heading0 + np.pi) % (2 * np.pi) - np.pi))

    def _ref_soles(self) -> None:
        """Per row: the route's own sole heights, and which soles it plants."""
        m, d = self.model, self.data
        self._style_soles = [m.geom(n).id for n in ("l_sole", "r_sole")]
        keep = d.qpos.copy(), d.qvel.copy()
        z, xy = np.empty((self._rows, 2, 2)), np.empty((self._rows, 2, 2))
        feet, chest = np.empty((self._rows, 3)), np.empty((self._rows, 3))
        self._hip_line = [m.joint(f"{s}_hip_pitch_joint").id for s in "lr"]
        self._ref_heading = np.empty(self._rows)
        self._chest = m.body("chest_pitch_link").id
        for i in range(self._rows):
            d.qpos[:] = self._rq[i]
            mujoco.mj_kinematics(m, d)
            z[i], xy[i] = self._soles_now()
            feet[i] = self._feet_now()
            chest[i] = d.xmat[self._chest].reshape(3, 3)[2]
            self._ref_heading[i] = self._hip_heading()
        d.qpos[:], d.qvel[:] = keep
        mujoco.mj_forward(m, d)
        v = np.linalg.norm(np.gradient(xy, axis=0), axis=2) / (TRACK_ROW_STEPS * C.CTRL_DT)
        self._ref_sole_z = z[:, :, 0]
        self._ref_feet, self._ref_chest = feet, chest
        self._ref_upright = self._rg[:, 2] < -STEP_UPRIGHT
        swing = z[:, :, 0] > STEP_REF_Z
        self._ref_plant = (z[:, :, 1] < ROUTE_PLANT_Z) & (v < ROUTE_PLANT_V)
        # From here on some foot is always planted.
        bare = np.nonzero(~self._ref_plant.any(1))[0]
        self._ref_bearing = np.arange(self._rows) > (bare[-1] if len(bare) else -1)
        # The rise is all but over once every leg joint stays this near its last.
        legs = self._rq[:, self.joint_qpos_adr[
            [i for i, n in enumerate(self.robot.joint_names) if "hip" in n or "knee" in n or "ankle" in n]]]
        far = np.abs(legs - legs[-1]).max(1) > FADE_NEAR
        self._fade_row = int(np.nonzero(far)[0][-1]) + 1 if far.any() else 0
        # A step is a sole in the air while the route is upright, or while the
        # OTHER foot bears: `fig-mo10` dragged its second foot 15 cm under it
        # from a crouch, where "upright" never looked.
        self._ref_swing = swing & (self._ref_upright[:, None] | self._ref_plant[:, ::-1])

    def _dragging(self) -> bool:
        """A sole on the floor where the route is stepping it, and has been for
        `STEP_LATE` rows: lifting late is not dragging."""
        r = int(round(self._row()))
        swing = self._ref_swing[r] & self._ref_swing[max(r - STEP_LATE, 0)]
        return bool(swing.any() and (self._soles_now()[0][swing, 0] < STEP_DRAG_Z).any())

    def _left_spot(self) -> bool:
        """A planted sole that has left its spot. The spot is where it first
        lay flat; lifting it, or the route lifting it, forgets the spot."""
        plant = self._ref_plant[int(round(self._row()))]
        z, xy = self._soles_now()
        for k in range(2):
            if not plant[k] or z[k, 0] > STEP_DRAG_Z:
                self._spot[k] = None
            elif self._spot[k] is None and z[k, 1] < ROUTE_PLANT_Z:
                self._spot[k] = xy[k].copy()
        return any(s is not None and np.linalg.norm(xy[k] - s) > PLANT_SLIDE
                   for k, s in enumerate(self._spot))

    def _style_terms(self) -> dict:
        w = self.route_style
        e = self.data.qpos[self.joint_qpos_adr] - self._ref(self._rq)[self.joint_qpos_adr]
        z, xy = self._soles_now()
        dz = z[:, 0] - self._ref(self._ref_sole_z)
        plant = self._ref_plant[int(round(self._row()))]
        slip = 1.0
        if self._sole_prev is not None and plant.any():
            v = np.linalg.norm(xy - self._sole_prev, axis=1) / C.CTRL_DT
            slip = float(np.exp(-v[plant] / STYLE_SLIP).mean())
        self._sole_prev = xy
        return {
            "style_joint": 0.5 * w * float(np.exp(-np.abs(e) / STYLE_JOINT).mean()),
            "style_residual": -STYLE_RESIDUAL * w * float(np.mean(self._res * self._res)),
            "style_step": 0.25 * w * float(np.exp(-(dz / STYLE_FOOT_Z) ** 2).mean()),
            "style_plant": 0.25 * w * slip,
            "style_feet": 0.5 * w * float(np.exp(-self._feet_miss() / STYLE_FEET)),
            "style_chest": 0.5 * w * float(np.exp(-self._chest_miss() / STYLE_CHEST)),
            "style_heading": 0.5 * w * float(np.exp(-self._heading_miss() / STYLE_HEADING)),
        }

    # The phase, in rows (one row = TRACK_ROW_STEPS control steps).
    def _row(self) -> float:
        return min(self._r0 + self.step_count / TRACK_ROW_STEPS, self._rows - 1.0)

    def _ref(self, arr, lead: float = 0.0):
        r = min(self._row() + lead, self._rows - 1.0)
        i = int(np.floor(r))
        j = min(i + 1, self._rows - 1)
        w = r - i
        return (1 - w) * arr[i] + w * arr[j]

    def _sample_commands(self) -> None:
        self.twist_cmd[:] = 0.0

    def _get_obs(self) -> np.ndarray:
        if getattr(self, "handed_off", False):
            self.twist_cmd[:] = 0.0
        elif hasattr(self, "_rows"):
            self.twist_cmd[:] = (self._row() / (self._rows - 1), 1.0, 0.0)
        return super()._get_obs()

    def spawn(self, tilt_deg=None, family=None) -> float:
        r, m, d = self._rng, self.model, self.data
        start = (r.uniform() < ROUTE_START_PROB) if family != "mid" else False
        self._r0 = 0 if (start or family == "floor") else int(r.integers(0, self._rows - 10))
        i = self._r0
        d.qpos[:] = self._rq[i]
        d.qvel[:] = self._rv[i]
        d.qpos[self._root_qpos:self._root_qpos + 2] = 0.0
        mujoco.mj_forward(m, d)
        if i == 0 and self.route_jitter > 0.0:
            j = self.joint_qpos_adr
            d.qpos[j] = np.clip(d.qpos[j] + r.uniform(-self.route_jitter, self.route_jitter, self.nj),
                                self._jlo, self._jhi)
            mujoco.mj_forward(m, d)
            self._settle_limp(1.0)
        self._prime_here()
        self._res[:] = 0.0
        self._sole_prev = None
        self._spot = [None, None]
        self._heading0 = None
        self.handed_off = False
        self._resting = False
        self._fin_filt = None
        self._act_clip = self._route_clip
        self.max_steps = int((self._rows - 1 - i) * TRACK_ROW_STEPS) + self.route_tail
        return 0.0

    def _deviation(self) -> tuple[float, float, float]:
        j = self.joint_qpos_adr
        e = self.data.qpos[j] - self._ref(self._rq)[j]
        dz = float(self.data.qpos[self._root_qpos + 2] - self._ref(self._rq)[self._root_qpos + 2])
        dg = float(np.linalg.norm(self._projected_gravity() - self._ref(self._rg)))
        return float(np.mean(e * e)), dz, dg

    def _compute_reward(self):
        pose, dz, dg = self._deviation()
        terms = {
            "route_pose": 0.5 * float(np.exp(-pose / ROUTE_POSE_STD2)),
            "route_z": 0.2 * float(np.exp(-(dz / ROUTE_Z_STD) ** 2)),
            "route_up": 0.3 * float(np.exp(-(dg / ROUTE_G_STD) ** 2)),
            "residual": -0.02 * float(np.mean(self._res * self._res)),
        }
        if self.route_style:
            terms.update(self._style_terms())
        rep = self.standing_report()
        self._stood = bool(rep["standing"])
        terms["stand_tail"] = (0.5 if (self._stood and self._row() >= self._rows - 1) else 0.0)
        return float(sum(terms.values())), terms

    def route_done(self) -> bool:
        """Standing (flat soles, `standing_report`) with the route's phase at
        its end: where the route policy hands over."""
        return self._row() >= self._rows - 1 and bool(self.standing_report()["standing"])

    def _finisher_step(self, action):
        if self._fin_filt is None:
            self._act_clip = 4.0
            self._fin_filt = np.clip(self._delayed_action, -4.0, 4.0).astype(np.float32)
            self.max_steps = self.step_count + int(FINISH_S / 0.02)
        a = np.asarray(action, np.float32)
        f = self.action_filter
        if self.route_rest > 0.0:
            r = self.standing_report()
            # Latched on the first `idle`, released if it ever stops
            # standing: zero action is PASSIVE and cannot catch a shove, the
            # finisher can.
            self._resting = r["standing"] and (self._resting or r["idle"])
            if self._resting:
                a, f = np.zeros_like(a), self.route_rest
        self._fin_filt = (self._fin_filt + f * (a - self._fin_filt)).astype(np.float32)
        obs, reward, terminated, truncated, info = FigurobotWalkEnv.step(self, self._fin_filt)
        self.trace.append(self._stood)
        if terminated or truncated:
            info["getup"] = score_trace(self.trace)
        return obs, reward, terminated, truncated, info

    def step(self, action):
        if self.handed_off:
            return self._finisher_step(action)
        a, f = np.asarray(action, np.float32), self.action_filter
        if self.route_style > 0.0:
            # The route ends in the rest stand, so near it there is nothing
            # left to correct: fade the residual out WITH the rise. Held to the
            # last row and dropped there, it made the ending three moves (up; a
            # 0.8 s creep of the knees with 11 deg of waist twist; the untwist).
            # A robot not standing once the route is over gets its policy back.
            if self.route_done():
                a, f = np.zeros_like(a), REST_FILTER
            elif self._row() < self._rows - 1:
                x = float(np.clip((self._row() - self._fade_row) / FADE_ROWS, 0.0, 1.0))
                a = a * np.float32(1.0 - x * x * (3.0 - 2.0 * x))
        self._res = (self._res + f * (a - self._res)).astype(np.float32)
        ff = (self._ref(self._rf, self.route_lead) - self.default_pose) / np.asarray(self.robot.action_scale)
        total = (ff + self.route_residual * self._res).astype(np.float32)
        obs, reward, terminated, truncated, info = FigurobotWalkEnv.step(self, total)
        pose, dz, dg = self._deviation()
        off = pose > ROUTE_CUT_POSE or abs(dz) > ROUTE_CUT_Z or dg > ROUTE_CUT_G
        off = off or (self.route_style > 0.0 and (
            self._dragging() or self._left_spot() or self._feet_miss() > FEET_CUT))
        if off and not truncated:
            terminated = True
        self.trace.append(self._stood)
        if terminated or truncated:
            info["getup"] = score_trace(self.trace)
            info["route_row"] = self._row()
        return obs, reward, terminated, truncated, info
