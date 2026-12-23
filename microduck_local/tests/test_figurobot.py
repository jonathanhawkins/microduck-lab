"""Figurobot FR-R1: the fetch, the body, and the get-up's instruments.

The offline cases run everywhere. The rest need `uv run fetch-robot figurobot`
and skip without it, as every fetched body's tests do.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from microduck_local.robots import figurobot as F

needs_model = pytest.mark.skipif(not F.ready(), reason="run `uv run fetch-robot figurobot`")


# ------------------------------------------------------------------ fetch

def test_an_lfs_pointer_is_refused_BY_NAME():
    """The commonest wrong answer for an LFS repo is the pointer, and a bare
    hash mismatch would not say so."""
    rel = "robots/FR-R1/meshes/base_link.STL"
    pointer = (b"version https://git-lfs.github.com/spec/v1\n"
               b"oid sha256:" + F.PINNED[rel][0].encode() + b"\nsize 2267784\n")
    with pytest.raises(RuntimeError, match="LFS POINTER"):
        F.verify(rel, pointer)


def test_meshes_come_from_the_LFS_host_and_text_from_raw():
    assert F.url_for("robots/FR-R1/meshes/base_link.STL").startswith(F.LFS_BASE)
    assert F.url_for(F.ROBOT_XML_REL).startswith(F.RAW_BASE)
    assert F.FIGUROBOT_SHA in F.LFS_BASE and F.FIGUROBOT_SHA in F.RAW_BASE


def test_fetch_is_atomic_verified_and_idempotent(tmp_path, monkeypatch):
    blobs = {"LICENSE": b"Apache License\n", "robots/FR-R1/a.STL": b"solid x"}
    monkeypatch.setattr(F, "PINNED", {
        k: (hashlib.sha256(v).hexdigest(), len(v)) for k, v in blobs.items()})
    calls = []

    def get(url):
        calls.append(url)
        rel = url.split(F.FIGUROBOT_SHA + "/", 1)[1]
        return blobs[rel]

    monkeypatch.setattr(F, "_get", get)
    F.fetch(tmp_path)
    assert F.ready(tmp_path) and len(calls) == 2
    F.fetch(tmp_path)
    assert len(calls) == 2, "a second fetch re-downloaded verified files"

    monkeypatch.setattr(F, "_get", lambda url: b"captive portal")
    (tmp_path / "LICENSE").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="refusing"):
        F.fetch(tmp_path)
    assert (tmp_path / "LICENSE").read_bytes() == b"tampered", \
        "a refused download must not replace the file on disk"


def test_joint_groups_label_every_joint_and_refuse_strangers():
    from microduck_local.robots.figurobot_walk import JOINT_NAMES
    groups = F.joint_groups(JOINT_NAMES)
    assert len(groups) == len(JOINT_NAMES) == 27
    assert groups[0] == "left leg" and groups[-1] == "head"
    with pytest.raises(RuntimeError):
        F.joint_groups(["tail_joint"])


def test_an_unknown_knob_is_refused_not_dropped():
    from microduck_local.robots.figurobot_env import knobs_from_environ
    with pytest.raises(ValueError, match="unknown knob"):
        knobs_from_environ({"MICRODUCK_FIGUROBOT_TILTS": "1,2"})
    k = knobs_from_environ({"MICRODUCK_FIGUROBOT_TILT": "20,70"})
    assert k == {"tilt_range": (20.0, 70.0), "actuator_force": "dc"}


def test_every_knob_is_visible_to_the_teach_guard():
    """`viz_server.known_env_keys` scans the SOURCE for literal names."""
    from microduck_local.robots.figurobot_env import KNOB_NAMES
    from microduck_local.viz_server import known_env_keys
    assert set(KNOB_NAMES) <= known_env_keys()


def test_score_trace_needs_a_HELD_rise_and_a_stand_AT_THE_BUZZER():
    from microduck_local.robots.figurobot_env import RISE_STEPS, STAY_STEPS, score_trace
    flicker = [True, False] * 150
    assert score_trace(flicker) == {"rose": False, "stayed": False, "t_rise": None}
    rose_and_fell = [False] * 50 + [True] * RISE_STEPS + [False] * 225
    s = score_trace(rose_and_fell)
    assert s["rose"] and not s["stayed"] and s["t_rise"] == pytest.approx(1.0)
    held = [False] * (300 - STAY_STEPS) + [True] * STAY_STEPS
    assert score_trace(held)["stayed"]


# ------------------------------------------------------------- the model

@needs_model
def test_joint_order_and_servos_are_the_vendors():
    import mujoco
    from microduck_local.robots import figurobot_walk as W
    m = W.walk_model(True)
    assert m.nu == 27
    for i, n in enumerate(W.JOINT_NAMES):
        a = m.actuator(i)
        assert a.name == n and m.actuator_trnid[i, 0] == m.joint(n).id
        kp, kd, eff, _v = W.gains_for(n)
        assert a.gainprm[0] == pytest.approx(kp)
        assert a.biasprm[1] == pytest.approx(-kp) and a.biasprm[2] == pytest.approx(-kd)
        assert tuple(a.forcerange) == pytest.approx((-eff, eff))
        assert tuple(a.ctrlrange) == pytest.approx(tuple(m.joint(n).range))
    assert m.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_AFFINE
    # The vendor's own MJCF effort limits are the README's.
    raw = mujoco.MjModel.from_xml_path(str(F.xml_path()))
    for n in W.JOINT_NAMES:
        assert raw.jnt_actfrcrange[raw.joint(n).id][1] == pytest.approx(W.gains_for(n)[2])


@needs_model
def test_the_mass_is_the_published_mass():
    from microduck_local.robots import figurobot_walk as W
    m = W.walk_model(True)
    assert m.body_subtreemass[m.body("base_link").id] == pytest.approx(1.361, abs=0.001)


@needs_model
def test_the_default_stance_holds_with_no_policy_at_the_recorded_height():
    from microduck_local.robots import figurobot_env as E
    from microduck_local.robots import figurobot_walk as W
    s = W.measure_stand(3.0)
    assert s["upright"] > 0.999 and s["speed"] < 0.01
    assert s["base_z"] == pytest.approx(E.BASE_STAND_Z, abs=0.002)
    assert s["head_z"] == pytest.approx(E.HEAD_STAND_Z, abs=0.002)


@needs_model
def test_the_dc_window_is_the_published_line_end_to_end():
    from microduck_local.robots.asimov_motor import torque_window
    from microduck_local.robots import figurobot_walk as W
    lim = W.motor_limits()
    lo, hi = torque_window(np.zeros(27), lim)
    assert hi == pytest.approx(lim.effort) and lo == pytest.approx(-lim.effort)
    lo, hi = torque_window(lim.vlim.copy(), lim)       # no-load speed
    assert hi == pytest.approx(0.0, abs=1e-9)
    lo, hi = torque_window(0.5 * lim.vlim, lim)
    assert hi == pytest.approx(0.5 * lim.effort)


@needs_model
def test_the_env_runs_the_dc_envelope_by_default():
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0)
    assert env.actuator_model == "dc" and env._motor is not None


@pytest.mark.parametrize("clause", ["base_z", "head_z", "upright",
                                    "other_contacts", "sole_contacts", "foot_tilt"])
def test_each_standing_clause_can_fail_the_stand_ALONE(clause):
    """Each clause flipped with the other four passing. The first version of
    this test bowed the robot AND lowered it 8 cm, so it failed on trunk
    height and sunk feet and never once exercised the head clause — and this
    robot's deepest bow (chest 0.82, head 0.52) still leaves the head at
    0.520 m, above the bar, so no bow can. The duck's rungs 3-5 kept the trunk
    up and dropped the head; this is the clause that catches that."""
    from microduck_local.robots import figurobot_env as E
    good = dict(base_z=E.BASE_STAND_Z, head_z=E.HEAD_STAND_Z, upright=1.0,
                other_contacts=0, sole_contacts=2, foot_tilt=0.0)
    assert E.is_standing(**good)
    bad = dict(base_z=0.5 * E.BASE_STAND_Z, head_z=0.5 * E.HEAD_STAND_Z,
               upright=0.5, other_contacts=1, sole_contacts=0, foot_tilt=45.0)
    assert not E.is_standing(**{**good, clause: bad[clause]})


@needs_model
def test_flat_is_OFF_by_default_and_SIGNED_when_on():
    from microduck_local.robots import figurobot_env as E
    off = E.FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    off.reset(seed=1)
    _, t = off._compute_reward()
    assert t["flat"] == 0.0
    on = E.FigurobotGetupEnv(seed=0, flat=60.0, domain_rand=False, obs_noise=False)
    on.reset(seed=1)
    phi0 = on._phi_flat()
    on.foot_tilt_deg = lambda: (0.0, 0.0)
    _, t = on._compute_reward()
    assert t["flat"] == pytest.approx(60.0 * (1.0 - phi0))
    on.foot_tilt_deg = lambda: (45.0, 45.0)
    _, t = on._compute_reward()
    assert t["flat"] == pytest.approx(-30.0)        # rolling the soles is charged
    assert E.knobs_from_environ({"MICRODUCK_FIGUROBOT_FLAT": "60"})["flat"] == 60.0


@needs_model
def test_a_stand_on_the_EDGE_of_a_foot_is_not_flat():
    """The default stance reads ~0 deg; rolling one ankle to its stop puts
    that sole on its edge, and the tilt says so."""
    import mujoco
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    m, d = env.model, env.data
    d.qpos[:] = m.qpos0
    d.qpos[env.joint_qpos_adr] = env.default_pose
    d.qpos[env._root_qpos + 3:env._root_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(m, d)
    assert max(env.foot_tilt_deg()) < 0.5
    roll = env._J["l_ankle_roll_joint"] if "l_ankle_roll_joint" in env._J else next(
        i for n, i in env._J.items() if "ankle_roll" in n and n.startswith("l"))
    q = env.default_pose.copy()
    q[roll] = m.jnt_range[m.joint(list(env._J)[roll]).id][0]
    d.qpos[env.joint_qpos_adr] = q
    mujoco.mj_kinematics(m, d)
    left, right = env.foot_tilt_deg()
    assert left > 20.0 and right < 0.5


@needs_model
def test_standing_report_needs_HEAD_UP_and_ONLY_SOLES():
    import mujoco
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    m, d = env.model, env.data
    mujoco.mj_resetDataKeyframe(m, d, env.key_stand)
    for _ in range(200):
        mujoco.mj_step(m, d)
    assert env.standing_report()["standing"]
    # Lying on the floor is not standing, whatever the height bookkeeping.
    env.reset(seed=3, options={"tilt_deg": 170.0})
    rep = env.standing_report()
    assert not rep["standing"] and rep["other_contacts"] > 0


@needs_model
def test_zero_action_from_the_floor_rises_NEVER_and_is_never_cut_short():
    """Price the do-nothing policy before believing any curve (AGENTS.md):
    zero action from flat never stands, and every episode runs its FULL
    length — Asimov's low rungs ended in 7-9 steps and taught nothing."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    for ep in range(3):
        env.reset(seed=ep)
        n, done = 0, False
        while not done:
            _o, _r, te, tr, info = env.step(np.zeros(env.nj, np.float32))
            n, done = n + 1, te or tr
        assert n == env.max_steps
        assert not info["getup"]["rose"]


@needs_model
def test_the_shaping_is_SIGNED_and_cancels_round_a_cycle():
    """`rise` + `rotate` over an episode equal W * (Phi_end - Phi_start):
    flailing that comes back to where it started nets exactly zero."""
    from microduck_local.robots import figurobot_env as E
    env = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    env.reset(seed=5)
    rep0 = env.standing_report()
    h0, u0 = env._phi_head(rep0), env._phi_up(rep0)
    rng = np.random.default_rng(0)
    for _ in range(60):
        env.step(rng.uniform(-2, 2, env.nj).astype(np.float32))
    rep = env.standing_report()
    want_rise = env.W_RISE * (env._phi_head(rep) - h0)
    want_rot = env.W_ROTATE * (env._phi_up(rep) - u0)
    assert env.reward_sums["rise"] == pytest.approx(want_rise, abs=1e-6)
    assert env.reward_sums["rotate"] == pytest.approx(want_rot, abs=1e-6)


@needs_model
def test_tuck_is_OFF_by_default_and_SIGNED_when_on():
    """The mass-over-feet potential is opt-in (every published number was
    measured without it), and when on it is W * (Phi_end - Phi_start), so it
    pays for GETTING the mass over the feet and charges for losing it."""
    from microduck_local.robots import figurobot_env as E
    off = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    off.reset(seed=5)
    on = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0), tuck=30.0)
    on.reset(seed=5)
    p0 = on._phi_tuck()
    rng = np.random.default_rng(0)
    for _ in range(60):
        a = rng.uniform(-2, 2, on.nj).astype(np.float32)
        off.step(a)
        on.step(a)
    assert off.reward_sums["tuck"] == 0.0
    assert on.reward_sums["tuck"] == pytest.approx(
        30.0 * (on._phi_tuck() - p0), abs=1e-6)
    assert E.knobs_from_environ({"MICRODUCK_FIGUROBOT_TUCK": "30"})["tuck"] == 30.0


@needs_model
def test_a_bank_spawn_starts_IN_the_recorded_state_and_only_in_its_band(tmp_path):
    """The route bank is states a controller REACHED; a spawn must land in
    one of them exactly (joints and velocities), drawn only from the asked
    progress band, with the servos holding where it lies."""
    from microduck_local.robots import figurobot_env as E
    src = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    Q, V = [], []
    for s in (1, 2, 3):
        src.reset(seed=s)
        Q.append(src.data.qpos.copy()); V.append(src.data.qvel.copy() + 0.1 * s)
    bank = tmp_path / "bank.npz"
    np.savez(bank, qpos=np.array(Q), qvel=np.array(V), progress=np.array([0.0, 0.5, 1.0]))
    env = E.FigurobotGetupEnv(seed=0, state_prob=1.0, state_range=(0.9, 1.0),
                              state_bank=str(bank), action_filter=0.1)
    env.reset(seed=7)
    assert env.spawn_family == "bank"
    j = env.joint_qpos_adr
    np.testing.assert_allclose(env.data.qpos[j], Q[2][j])
    np.testing.assert_allclose(env.data.qvel, V[2])
    np.testing.assert_allclose(env.data.ctrl[env.ctrl_adr], Q[2][j])
    with pytest.raises(ValueError):
        E.FigurobotGetupEnv(seed=0, state_prob=0.5)


@needs_model
def test_track_pays_only_ON_its_own_route_and_is_off_by_default(tmp_path):
    """`track` follows the route the spawn came from, row by row, and stops
    at that route's end — never into the next route in the bank."""
    from microduck_local.robots import figurobot_env as E
    src = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    src.reset(seed=1)
    q = src.data.qpos.copy()
    bank = tmp_path / "bank.npz"
    np.savez(bank, qpos=np.array([q, q, q]), qvel=np.zeros((3, len(src.data.qvel))),
             progress=np.array([0.0, 1.0, 0.0]), source=np.array(["a", "a", "b"]))
    on = E.FigurobotGetupEnv(seed=0, state_prob=1.0, state_range=(0.0, 0.0),
                             state_bank=str(bank), track=2.0,
                             domain_rand=False, obs_noise=False)
    on.reset(seed=3)
    assert on._ref_i in (0, 2)
    on._ref_i, on.step_count = 0, 0
    assert on._track_term() == pytest.approx(2.0, rel=1e-6)      # ON the route
    on.step_count = E.TRACK_ROW_STEPS * 2                         # row 2 is route "b"
    assert on._track_term() == 0.0
    off = E.FigurobotGetupEnv(seed=0, state_prob=1.0, state_range=(0.0, 0.0),
                              state_bank=str(bank), domain_rand=False, obs_noise=False)
    off.reset(seed=3)
    assert off._track_term() == 0.0


@needs_model
def test_launch_pays_ONCE_on_the_feet_and_cuts_a_launch_that_never_lands():
    """The LAUNCH subgoal: off by default; on, a spawn that starts on the
    floor is paid exactly once, the first step it is on its soles alone at
    pelvis >= base_z, and a launch that never lands is truncated at `steps`."""
    from microduck_local.robots import figurobot_env as E
    off = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0),
                              domain_rand=False, obs_noise=False)
    off.reset(seed=1)
    assert off.launch is None and not off._launch_open
    on = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0), launch=(5, 0.13, 50.0),
                             domain_rand=False, obs_noise=False)
    on.reset(seed=1)
    assert on._launch_open                       # it starts lying down
    _, terms = on._compute_reward()
    assert terms["launch"] == 0.0
    stand = {"other_contacts": 0, "sole_contacts": 2, "base_z": 0.2, "upright": 0.99}
    assert E.FigurobotGetupEnv._on_feet(stand, 0.13)
    assert not E.FigurobotGetupEnv._on_feet({**stand, "other_contacts": 1}, 0.13)
    assert not E.FigurobotGetupEnv._on_feet({**stand, "base_z": 0.12}, 0.13)
    assert not E.FigurobotGetupEnv._on_feet({**stand, "upright": 0.8}, 0.13)
    on.standing_report = lambda: {**stand, "standing": False, "head_z": 0.3}
    _, terms = on._compute_reward()
    assert terms["launch"] == 50.0
    _, terms = on._compute_reward()
    assert terms["launch"] == 0.0                # once, not per step
    cut = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0), launch=(5, 0.13, 50.0),
                              domain_rand=False, obs_noise=False)
    cut.reset(seed=1)
    for i in range(5):
        _, _, te, tr, _ = cut.step(np.zeros(cut.nj, np.float32))
    assert tr and not te
    assert E.knobs_from_environ({"MICRODUCK_FIGUROBOT_LAUNCH": "60,0.13,50"})["launch"] == (60, 0.13, 50.0)
    rungs = E.FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0),
                                launch=(60, 0.13, 50.0, 0.05, 0.09),
                                domain_rand=False, obs_noise=False)
    rungs.reset(seed=1)
    rungs.standing_report = lambda: {**stand, "base_z": 0.06, "standing": False, "head_z": 0.3}
    _, terms = rungs._compute_reward()
    assert terms["launch"] == pytest.approx(50.0 * 0.05 / 0.13)   # the 5 cm rung, once
    _, terms = rungs._compute_reward()
    assert terms["launch"] == 0.0
    rungs.standing_report = lambda: {**stand, "standing": False, "head_z": 0.3}
    _, terms = rungs._compute_reward()
    assert terms["launch"] == pytest.approx(50.0 * 0.09 / 0.13 + 50.0)
    with pytest.raises(ValueError):
        E.FigurobotGetupEnv(seed=0, launch=(60, 0.13, 50.0, 0.2))
    assert E.knobs_from_environ({"MICRODUCK_FIGUROBOT_LAUNCH": "60,0.13,50,0.05"})["launch"] == (60, 0.13, 50.0, 0.05)


@needs_model
def test_a_flat_spawn_starts_AT_REST_and_resting_on_the_floor():
    """Settled, not arriving (the duck's `_getup_place` lesson) and not
    buried or floating (Asimov's rbound lesson)."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, tilt_range=(80.0, 180.0))
    for ep in range(4):
        env.reset(seed=ep)
        assert np.linalg.norm(env.data.qvel[:3]) < 0.05
        assert -0.003 < env._lowest_point() < 0.003
        assert env.standing_report()["other_contacts"] > 0


@needs_model
def test_the_body_is_registered_and_its_contract_is_90_by_27():
    from microduck_local.robots import registry
    b = registry.get("figurobot")
    c = b.contract()
    assert (c.obs_dim, c.act_dim) == (90, 27)
    assert b.env_class("getup").__name__ == "FigurobotGetupEnv"


@needs_model
@pytest.mark.parametrize("knee,lean,arm", [(1.0, 0.0, 0.0), (1.5, 0.3, 0.0),
                                           (1.8, 0.45, 0.5)])
def test_a_deep_squat_HOLDS_on_the_soles(knee, lean, arm):
    """The crouch family's premise: the end of the route is a state the body
    can hold (reachable AND recoverable). Placed level BY THE SOLE — the first
    version levelled the pelvis, pitched the feet off the floor by the lean,
    and every crouch spawn arrived lying flat."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False,
                            crouch_prob=1.0)
    env.crouch_pose = (lambda *_a, q=env.crouch_pose(knee, lean, arm): q)
    env.reset(seed=1, options={"tilt_deg": 0.0, "family": "crouch"})
    rep = env.standing_report()
    assert rep["other_contacts"] == 0 and rep["sole_contacts"] > 0
    assert rep["upright"] > 0.9 and 0.17 < rep["base_z"] < 0.28
    assert np.linalg.norm(env.data.qvel[:3]) < 0.05


@needs_model
def test_crouch_pose_mirrors_the_default():
    """No crouch is a no-op on everything but legs and shoulders, and its
    right side mirrors the left through each joint's OWN default sign."""
    from microduck_local.robots import figurobot_walk as W
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0)
    q = env.crouch_pose(1.5, 0.3, 0.5)
    J = {n: i for i, n in enumerate(W.JOINT_NAMES)}
    for part in ("hip_pitch", "shoulder_pitch"):
        assert q[J[f"l_{part}_joint"]] == pytest.approx(-q[J[f"r_{part}_joint"]])
    assert q[J["l_knee_pitch_joint"]] == pytest.approx(q[J["r_knee_pitch_joint"]])
    untouched = [n for n in W.JOINT_NAMES if not any(
        k in n for k in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch"))]
    for n in untouched:
        assert q[J[n]] == pytest.approx(W.DEFAULT_POSE[J[n]], abs=1e-6)


@needs_model
def test_crouch_pose_ARM_means_forward():
    """Direction, not just symmetry: a larger `arm` puts BOTH hands further
    forward along the trunk, read off forward kinematics (the sign bug this
    pins swung them back and still mirrored perfectly)."""
    import mujoco
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    m, d = env.model, env.data

    def hands_x(arm):
        mujoco.mj_resetData(m, d)
        d.qpos[env.joint_qpos_adr] = env.crouch_pose(0.4, 0.0, arm)
        mujoco.mj_forward(m, d)
        return [d.xpos[m.body(f"{s}_wrist_roll_link").id][0] - d.xpos[1][0]
                for s in "lr"]

    back, fwd = hands_x(0.0), hands_x(1.0)
    assert all(f > b + 0.05 for f, b in zip(fwd, back)), (back, fwd)


def test_over_clip_is_zero_inside_the_clip_and_charges_outside():
    """A saturated raw output must cost something (fig-rc1 ran to -124,000
    with nothing charging it), and nothing inside the clip may be priced."""
    pytest.importorskip("mujoco")
    from microduck_local.robots import figurobot as F
    if not F.ready():
        pytest.skip("figurobot not fetched")
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    env.reset(seed=0)
    inside = np.full(env.nj, env._act_clip * 0.99, np.float32)
    env.step(inside)
    assert env.reward_sums["over_clip_penalty"] == 0.0
    env.step(np.full(env.nj, env._act_clip + 2.0, np.float32))
    assert env.reward_sums["over_clip_penalty"] == pytest.approx(-4.0 * env.W_OVER_CLIP)


def test_the_action_filter_makes_doing_nothing_a_RISE_from_a_deep_squat():
    """The curriculum's anchor, from both sides: from a deep squat, zero
    action SNAPPING to the stance mostly falls, the same zero action eased
    through the EMA mostly stands — and the filter state is what the
    observation reports, so the policy behind it stays Markov."""
    pytest.importorskip("mujoco")
    if not F.ready():
        pytest.skip("figurobot not fetched")
    from microduck_local.robots import figurobot_walk as W
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv

    def stays(beta):
        env = FigurobotGetupEnv(seed=7, crouch_prob=1.0, crouch_tilt=(0, 5),
                                crouch_knee=(1.5, 1.8), action_filter=beta,
                                domain_rand=False, obs_noise=False)
        n = 0
        for ep in range(4):
            obs, _ = env.reset(seed=300 + ep)
            if beta < 1.0:
                np.testing.assert_allclose(obs[slice(*W.OBS_LAST_ACTION)], env._filt)
                assert np.abs(env._filt).max() > 0.5      # it holds the SQUAT
            for _ in range(env.max_steps):
                _o, _r, te, tr, info = env.step(np.zeros(env.nj, np.float32))
                if te or tr:
                    break
            n += info["getup"]["stayed"]
        return n

    assert stays(0.1) >= 3
    assert stays(1.0) <= 1


@needs_model
def test_lift_gate_is_OFF_by_default_and_scales_tuck_and_flat_by_PELVIS_HEIGHT():
    """`fig-flat9` parked in a floor frog (pelvis 0.05 m, soles flat, gap 0)
    that maxed `tuck` and `flat`. Gated, those potentials are worth pelvis
    height over the stance's, so the frog banks almost nothing."""
    from microduck_local.robots.figurobot_env import BASE_STAND_Z, FigurobotGetupEnv
    off = FigurobotGetupEnv(seed=0)
    off.reset(seed=0)
    assert off.lift_gate is False and off._lift() == 1.0
    on = FigurobotGetupEnv(seed=0, lift_gate=True)
    on.reset(seed=0)
    z = float(on.data.xpos[on.trunk_body_id][2])
    want = min(max(z / BASE_STAND_Z, 0.0), 1.0)
    assert on._lift() == pytest.approx(want)
    on.lift_gate = False
    raw_t, raw_f = on._phi_tuck(), on._phi_flat()
    on.lift_gate = True
    assert on._phi_tuck() == pytest.approx(raw_t * want)
    assert on._phi_flat() == pytest.approx(raw_f * want)


@needs_model
def test_attitude_scaffold_is_OFF_by_default_and_RIGHTS_the_trunk_when_on():
    """The scaffold must touch nothing when off (every earlier run stays
    bit-identical), and when on must turn the trunk TOWARD upright."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    off = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    off.reset(seed=3)
    for _ in range(5):
        off.step(np.zeros(off.nj, np.float32))
    assert not off.data.xfrc_applied.any()
    on = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, attitude=1.0)
    on.reset(seed=3)
    import mujoco
    on.data.qvel[:] = 0.0
    mujoco.mj_forward(on.model, on.data)
    u = on.data.xmat[on.trunk_body_id].reshape(3, 3)[:, 2]
    assert on._apply_attitude_assist() > 0.0
    tau = on.data.xfrc_applied[on.trunk_body_id, 3:6]
    # turning u toward world +z is rotation about u x z
    assert float(np.dot(tau, np.cross(u, [0.0, 0.0, 1.0]))) > 0.0
    k = on.attitude * on._weight * 0.15
    assert np.linalg.norm(tau) <= k + 1e-9


@needs_model
def test_IDLE_is_the_default_stance_and_a_wide_stand_is_not_idle():
    """Jonathan's spec: the get-up ends in the robot's own rest stand, not a
    straddle. `idle` sits BESIDE `standing`; a wide flat stand passes
    `standing` and fails `idle`."""
    import mujoco
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    e = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, crouch_prob=0.0)
    e.reset(seed=0, options={"tilt_deg": 0.0})   # upright in the default stance
    d = e.data
    for _ in range(60):
        e.step(np.zeros(e.nj, np.float32))
    rep = e.standing_report()
    assert rep["standing"] and rep["idle"], rep
    assert rep["feet_apart"] < 0.10 and rep["leg_off_deg"] < 5.0
    # the same robot with the hips rolled out 45 deg each is not at rest
    j = list(e._J)
    for n, sgn in (("l_hip_roll_joint", 1.0), ("r_hip_roll_joint", -1.0)):
        d.qpos[e.joint_qpos_adr[j.index(n)]] += sgn * np.radians(45)
    mujoco.mj_forward(e.model, d)
    assert e.standing_report()["leg_off_deg"] > 5.0
    assert not e.standing_report()["idle"]


@needs_model
def test_home_pose_is_OFF_by_default_SIGNED_and_worth_NOTHING_on_the_floor():
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    off = FigurobotGetupEnv(seed=0)
    off.reset(seed=0)
    assert off.home == 0.0
    _r, terms = off._compute_reward()
    assert terms["home_pose"] == 0.0
    on = FigurobotGetupEnv(seed=0, home=100.0, tilt_range=(80.0, 180.0))
    on.reset(seed=0)
    # lying down the gate is ~0, so the potential is ~0 whatever the legs do
    assert on._phi_home() < 0.25


def test_track_tol_defaults_to_the_old_kernel_and_WIDENS_it_when_set():
    """`track_tol` 1 is the kernel every earlier run trained under; > 1 must
    pay MORE for the same off-route state (the 0.05 rad^2 kernel pays 0.000
    after ~20 steps on `fig-nh8` from the floor). The knob parses as "w,tol"."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    one = knobs_from_environ({"MICRODUCK_FIGUROBOT_TRACK": "4"})
    assert one["track"] == 4.0 and "track_tol" not in one
    two = knobs_from_environ({"MICRODUCK_FIGUROBOT_TRACK": "8,3"})
    assert two["track"] == 8.0 and two["track_tol"] == 3.0
    from pathlib import Path
    bank = Path(__file__).resolve().parents[1] / ".cache/figurobot_routes/flat_bank_v3.npz"
    if not bank.is_file():
        pytest.skip("route bank not built here")
    env = FigurobotGetupEnv(seed=0, state_prob=1.0, state_range=(0.0, 0.25),
                            state_bank=str(bank), track=1.0)
    assert env.track_tol == 1.0
    env.reset(seed=1)
    for _ in range(30):
        env.step(np.zeros(env.nj, np.float32))
    narrow = env._track_term()
    env.track_tol = 3.0
    wide = env._track_term()
    assert wide > narrow


@needs_model
def test_clean_stepping_is_OFF_by_default_and_charges_TOUCHDOWNS_only_upright():
    """`clean` prices the stutter: a touchdown per sole that lands, gated on
    the trunk above CLEAN_ABOVE_Z so the floor phase is never charged."""
    from microduck_local.robots.figurobot_env import (CLEAN_ABOVE_Z,
                                                      FigurobotGetupEnv, knobs_from_environ)
    assert knobs_from_environ({"MICRODUCK_FIGUROBOT_CLEAN": "3,2"})["clean"] == (3.0, 2.0)
    off = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    off.reset(seed=0, options={"tilt_deg": 0.0})
    off._soles_on = (False, False)
    assert off._clean_terms() == (0.0, 0.0)
    on = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, clean=(1.0, 0.0))
    on.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(25):                    # settle onto the soles
        on.step(np.zeros(on.nj, np.float32))
    assert on.data.xpos[on.trunk_body_id][2] > CLEAN_ABOVE_Z
    assert on.soles_on() == (True, True)
    on._soles_on = (False, False)          # both soles "just landed"
    assert on._clean_terms() == (-2.0, 0.0)
    assert on._clean_terms() == (0.0, 0.0)  # still planted: no new touchdown
    import microduck_local.robots.figurobot_env as FE
    old, FE.CLEAN_ABOVE_Z = FE.CLEAN_ABOVE_Z, 1.0   # trunk now "below" the gate
    try:
        on._soles_on = (False, False)
        assert on._clean_terms() == (0.0, 0.0)
    finally:
        FE.CLEAN_ABOVE_Z = old


@needs_model
def test_smooth_and_idle_are_OFF_by_default_and_IDLE_pays_only_the_rest_stand():
    """The finisher's two knobs. `smooth` multiplies the joint-velocity and
    action-rate charges; `idle` pays per step in `standing_report()["idle"]`
    and nowhere else — a stand with the legs spread earns nothing from it."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    k = knobs_from_environ({"MICRODUCK_FIGUROBOT_SMOOTH": "20,10",
                            "MICRODUCK_FIGUROBOT_IDLE": "2"})
    assert k["smooth"] == (20.0, 10.0) and k["idle"] == 2.0
    assert "idle" not in knobs_from_environ({}) and "smooth" not in knobs_from_environ({})
    runs = {}
    for name, kw in {"off": {}, "on": {"idle": 2.0, "smooth": (20.0, 10.0)}}.items():
        env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, **kw)
        env.reset(seed=0, options={"tilt_deg": 0.0})
        for _ in range(100):               # zero action finishes in the rest stand
            env.step(np.zeros(env.nj, np.float32))
        assert env.standing_report()["idle"]
        _, terms = env._compute_reward()
        runs[name] = terms
        import microduck_local.robots.figurobot_env as FE
        old, FE.IDLE_LEG_DEG = FE.IDLE_LEG_DEG, -1.0    # the SAME stand, now not idle
        try:
            rep = env.standing_report()
            assert rep["standing"] and not rep["idle"]
            assert env._compute_reward()[1]["idle"] == 0.0
        finally:
            FE.IDLE_LEG_DEG = old
    assert runs["off"]["idle"] == 0.0 and runs["on"]["idle"] == 2.0


@needs_model
def test_a_landing_after_MIN_AIR_steps_is_a_free_STEP_and_a_hop_is_charged():
    """`clean=(touch, slide, min_air)`: the stutter is hops, not steps. A sole
    that was in the air at least `min_air` control steps lands for free; one
    that left and came back sooner is charged `touch`."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    assert knobs_from_environ({"MICRODUCK_FIGUROBOT_CLEAN": "3,2,8"})["clean"] == (3.0, 2.0, 8.0)
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, clean=(1.0, 0.0, 8))
    env.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(25):
        env.step(np.zeros(env.nj, np.float32))
    assert env.soles_on() == (True, True)
    env._soles_on, env._air = (False, True), [2, 0]     # left foot: a 3-step hop
    assert env._clean_terms() == (-1.0, 0.0)
    env._soles_on, env._air = (False, True), [12, 0]    # left foot: a 13-step STEP
    assert env._clean_terms() == (0.0, 0.0)
    old = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, clean=(1.0, 0.0))
    old.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(25):
        old.step(np.zeros(old.nj, np.float32))
    old._soles_on, old._air = (False, True), [12, 0]    # no min_air: every landing
    assert old._clean_terms() == (-1.0, 0.0)


@needs_model
def test_STEP_pays_a_real_step_by_the_gap_it_closes_and_ignores_a_flicker():
    """`step=(w, min_air)`: a landing after >= min_air steps of air pays
    w x (gap at lift-off - gap now), signed; a contact flicker pays nothing,
    and the term is off by default."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    assert knobs_from_environ({"MICRODUCK_FIGUROBOT_STEP": "50,8"})["step"] == (50.0, 8)
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, step=(10.0, 8))
    env.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(25):
        env.step(np.zeros(env.nj, np.float32))
    gap = env.feet_apart()
    env._soles_on, env._air, env._gap_at_lift = (False, True), [10, 0], [gap + 0.2, 0.0]
    env._clean_terms()
    assert env._step_gain == pytest.approx(10.0 * 0.2)
    env._soles_on, env._air, env._gap_at_lift = (False, True), [2, 0], [gap + 0.2, 0.0]
    env._clean_terms()
    assert env._step_gain == 0.0                      # a 3-step flicker is not a step
    env._soles_on, env._air, env._gap_at_lift = (False, True), [10, 0], [gap - 0.05, 0.0]
    env._clean_terms()
    assert env._step_gain == pytest.approx(-10.0 * 0.05)   # stepping OUT costs
    off = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    off.reset(seed=0, options={"tilt_deg": 0.0})
    off._soles_on, off._air = (False, True), [10, 0]
    off._clean_terms()
    assert off._step_gain == 0.0


@needs_model
def test_SLIDE_CUT_ends_the_episode_once_the_soles_have_slid_too_far():
    """`slide_cut=(metres, grace)`: off by default; a quiet stand accrues
    ~nothing; past the budget the episode terminates."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    assert knobs_from_environ({"MICRODUCK_FIGUROBOT_SLIDE_CUT": "0.04,25"})["slide_cut"] == (0.04, 25)
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, slide_cut=(0.04, 0))
    env.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(60):
        _, _, te, _, _ = env.step(np.zeros(env.nj, np.float32))
    assert not te and env._slid < 0.04
    env._slid = 0.05
    assert env.step(np.zeros(env.nj, np.float32))[2]
    off = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False)
    off.reset(seed=0, options={"tilt_deg": 0.0})
    off._slid = 9.0
    assert not off.step(np.zeros(off.nj, np.float32))[2]


@needs_model
def test_STEP_min_lift_refuses_a_scoot():
    """A landing after enough air but a 4 mm rise is a scoot, not a step."""
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv, knobs_from_environ
    assert knobs_from_environ({"MICRODUCK_FIGUROBOT_STEP": "50,8,0.015"})["step"] == (50.0, 8, 0.015)
    env = FigurobotGetupEnv(seed=0, domain_rand=False, obs_noise=False, step=(10.0, 8, 0.015))
    env.reset(seed=0, options={"tilt_deg": 0.0})
    for _ in range(25):
        env.step(np.zeros(env.nj, np.float32))
    gap, z = env.feet_apart(), float(env.data.xpos[env._foot_ids[0]][2])
    for peak, pays in ((z + 0.004, False), (z + 0.03, True)):
        env._soles_on, env._air, env._gap_at_lift = (False, True), [10, 0], [gap + 0.2, 0.0]
        env._z_at_lift, env._z_peak = [z, 0.0], [peak, 0.0]
        env._clean_terms()
        assert (env._step_gain > 1.0) == pays


def test_the_lab_hands_the_riser_to_the_FINISHER_under_ITS_filter():
    """The get-up declares its finish: first stand -> `run:fig-fin7`, at the
    0.2 filter it trained behind, restored on hand-back."""
    from types import SimpleNamespace
    from microduck_local.behaviors import BEHAVIORS
    from microduck_local.viz_server import Duck
    b = BEHAVIORS["figurobot_getup"]
    assert b.handoff_policy == "run:fig-fin7" and b.handoff_filter == 0.2
    assert b.handoff_recenter is False
    assert b.handoff_fn(SimpleNamespace(standing_report=lambda: {"standing": True}))
    assert not b.handoff_fn(SimpleNamespace(standing_report=lambda: {"standing": False}))
    assert not b.handoff_fn(SimpleNamespace())          # a body with no report
    duck = SimpleNamespace(env=SimpleNamespace(action_filter=0.3), handoff_filter=0.2)
    Duck._set_handoff_filter(duck, True)
    assert duck.env.action_filter == 0.2
    Duck._set_handoff_filter(duck, False)
    assert duck.env.action_filter == 0.3
    none = SimpleNamespace(env=SimpleNamespace(action_filter=0.3), handoff_filter=None)
    Duck._set_handoff_filter(none, True)
    assert none.env.action_filter == 0.3


@needs_model
def test_a_TASK_run_of_the_getup_resolves_its_recipe_and_its_finish(tmp_path):
    """`train-walk --robot figurobot --task getup` writes run.json, never
    behavior.json — and the lab looked only at the latter, so the riser was
    seated without its finisher. It must resolve the recipe from run.json,
    and replay the riser's own filter and starts rather than the recipe's."""
    import json
    from microduck_local import viz_server as vs
    from microduck_local.run_record import REPLAY_KWARGS
    run = tmp_path / "fig-x"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({
        "robot": "figurobot", "task": "getup",
        "env_kwargs": {"action_filter": 0.3, "state_prob": 0.8, "domain_rand": True}}))
    p = str(run / "policy.onnx")
    assert vs.handoff_filter_for(p) == 0.2
    assert vs.handoff_fn_for(p) is not None
    assert vs.handoff_recenter_for(p) is False
    kw = vs.env_kwargs_for_policy_path(p)
    assert kw["action_filter"] == 0.3 and kw["state_prob"] == 0.8
    assert "domain_rand" not in kw and "action_filter" in REPLAY_KWARGS
    # never GUESS: a duck walk run, or a task no behavior owns, has no recipe
    (run / "run.json").write_text(json.dumps({"robot": "figurobot", "task": "walk"}))
    assert vs.handoff_filter_for(p) is None
    (run / "run.json").write_text(json.dumps({"robot": "microduck", "task": "getup"}))
    assert vs.handoff_filter_for(p) is None


ROUTE_1008 = Path(".cache/figurobot_routes/lat3_dr_floor1008.json")
needs_route = pytest.mark.skipif(
    not (F.ready() and ROUTE_1008.is_file()), reason="planner route not generated here")


@needs_route
def test_the_ROUTE_task_tells_the_policy_its_phase_and_cuts_when_it_strays():
    """The route task: the phase rides in the command slots, the planner's
    targets pass UNCLIPPED as the feed-forward (they exceed +/-4 on a quarter
    of rows, and the clipped replay was not the motion that stood), and an
    episode that leaves the route ENDS — the split other economies paid for
    earns nothing here."""
    import numpy as np
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv
    from microduck_local.robots import figurobot_walk as W
    env = FigurobotRouteEnv(route=str(ROUTE_1008), domain_rand=False, obs_noise=False)
    o, _ = env.reset(seed=0, options={"family": "floor"})
    cmd = slice(*W.OBS_COMMAND)
    assert o[cmd][0] == 0.0 and o[cmd][1] == 1.0
    need = np.abs((env._rf - env.default_pose) / np.asarray(env.robot.action_scale)).max()
    assert env._act_clip >= need > 4.0
    for _ in range(20):
        o, *_ = env.step(np.zeros(env.nj, np.float32))
    assert np.isclose(o[cmd][0], 10 / (env._rows - 1), atol=1e-6)   # 2 steps per row
    # a residual that throws the robot off the route is cut, early
    env.reset(seed=1, options={"family": "floor"})
    cut = None
    for t in range(400):
        _, _, te, tr, info = env.step(np.full(env.nj, 16.0, np.float32))
        if te or tr:
            cut = (te, t)
            break
    assert cut is not None and cut[0] and cut[1] < 150
    assert "route_row" in info and "getup" in info


@needs_route
def test_a_HANDED_route_env_steps_the_finishers_action_not_the_planners():
    """After the hand-off the action is the finisher's: no planner feed-forward
    added, the +/-4 clip, its filter, command slots zero — and the lab's Duck
    is what flips it."""
    import numpy as np
    from types import SimpleNamespace
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv
    from microduck_local.robots import figurobot_walk as W
    from microduck_local.viz_server import Duck
    env = FigurobotRouteEnv(route=str(ROUTE_1008), route_end=120, domain_rand=False, obs_noise=False)
    env.reset(seed=0, options={"family": "mid"})
    duck = SimpleNamespace(env=env, handoff_filter=0.2)
    Duck._set_handoff_filter(duck, True)
    assert env.handed_off and env.action_filter == 0.2
    for _ in range(200):
        o, *_ = env.step(np.zeros(env.nj, np.float32))
    assert np.all(o[slice(*W.OBS_COMMAND)] == 0.0)
    assert env._act_clip == 4.0
    # zero action under the finisher eases the servos to the DEFAULT pose
    tgt = env.data.ctrl[env.ctrl_adr]
    assert np.abs(tgt - env.default_pose).max() < 0.05
    Duck._set_handoff_filter(duck, False)
    assert not env.handed_off and env.action_filter == 0.3
    env.reset(seed=1)
    assert not env.handed_off and env._act_clip > 4.0


@needs_route
def test_once_IDLE_a_handed_route_env_rests_ARMS_DOWN_and_lets_go_if_it_falls():
    """`idle` never looked at the arms, so the finisher's rest stand held
    them bent 18 deg off (0/12 `rest`). The env's third stage drives zero
    action -- the default pose, arms down -- once it first reaches `idle`,
    and hands back to the finisher if it ever stops standing, because zero
    action is passive. A/B: with `route_rest=0` the same action wins."""
    import numpy as np
    import mujoco
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv
    out = {}
    for rest in (0.1, 0.0):
        env = FigurobotRouteEnv(route=str(ROUTE_1008), route_end=120, route_rest=rest,
                                domain_rand=False, obs_noise=False)
        env.reset(seed=0)
        mujoco.mj_resetDataKeyframe(env.model, env.data, 0)   # STAND
        mujoco.mj_forward(env.model, env.data)
        env._prime_here()
        env.handed_off, env.action_filter = True, 0.2
        env.arm_off_deg()
        a = np.zeros(env.nj, np.float32)
        a[env._arm_ix] = 1.0           # a finisher that would lift the arms
        for _ in range(100):
            env.step(a)
        r = env.standing_report()
        assert r["idle"]
        out[rest] = (r["arm_off_deg"], r["rest"], env._resting)
    assert out[0.1][1] and out[0.1][2] and out[0.1][0] < 2.0
    assert not out[0.0][1] and not out[0.0][2] and out[0.0][0] > 15.0
    # knocked flat, it is no longer resting: the finisher's action is back
    env = FigurobotRouteEnv(route=str(ROUTE_1008), route_end=120, domain_rand=False, obs_noise=False)
    env.reset(seed=0, options={"family": "floor"})
    env.handed_off, env._resting = True, True
    env.step(np.zeros(env.nj, np.float32))
    assert not env._resting


@needs_route
def test_route_STYLE_is_full_on_the_route_and_each_term_sees_its_own_fault():
    """On the route every style term pays in full; a bent elbow costs only the
    joints, a sliding planted foot only `style_plant`. Off by default."""
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv

    kw = dict(route=str(ROUTE_1008), route_end=120, domain_rand=False, obs_noise=False)
    assert "style_joint" not in FigurobotRouteEnv(**kw)._compute_reward()[1]
    env = FigurobotRouteEnv(route_style=1.0, **kw)
    env.reset(seed=0)
    i = int(np.nonzero(env._ref_plant.all(1))[0][-1])
    m, d = env.model, env.data

    def at(dx=0.0, elbow=0.0):
        env._r0, env.step_count = i, 0
        d.qpos[:] = env._rq[i]
        mujoco.mj_forward(m, d)
        env._sole_prev = env._soles_now()[1]
        d.qpos[0] += dx
        d.qpos[env.joint_qpos_adr[18]] += elbow
        mujoco.mj_forward(m, d)
        return env._style_terms()

    on = at()
    assert on.pop("style_residual") == 0.0
    assert on == pytest.approx({"style_joint": 0.5, "style_step": 0.25, "style_plant": 0.25,
                                "style_feet": 0.5, "style_chest": 0.5, "style_heading": 0.5})
    slid, bent = at(dx=0.004), at(elbow=0.5)      # 4 mm in 20 ms = 0.2 m/s
    assert slid["style_plant"] < 0.02 and slid["style_joint"] == on["style_joint"]
    assert bent["style_joint"] < 0.49 and bent["style_plant"] == on["style_plant"]
    # far off is still paid MORE for coming closer (a Gaussian was flat here)
    assert at(elbow=1.0)["style_joint"] - at(elbow=1.5)["style_joint"] > 1e-4
    # a leg kicked out sideways is a miss of the FEET, graded, wherever it turns
    kick = m.joint("r_hip_roll_joint").qposadr[0]
    env._r0, env.step_count = i, 0
    assert env._ref_upright[i]
    # a chest leaning over a level pelvis is the chest's miss, and only a lean
    waist = m.joint("chest_roll_joint").qposadr[0]
    d.qpos[:] = env._rq[i]
    d.qpos[waist] += 0.2
    mujoco.mj_forward(m, d)
    assert env._chest_miss() == pytest.approx(0.2, abs=0.02)
    miss = []
    for roll in (0.0, 0.1, 0.4):
        d.qpos[:] = env._rq[i]
        d.qpos[kick] += roll
        yaw = np.array([np.cos(0.5), 0, 0, np.sin(0.5)])
        mujoco.mju_mulQuat(d.qpos[3:7], yaw, d.qpos[3:7].copy())
        mujoco.mj_forward(m, d)
        miss.append(env._feet_miss())
        assert env._chest_miss() < 1e-4              # turned, not leaning
        assert env._heading_miss() == pytest.approx(1.0, abs=1e-6)
    assert miss[0] < 1e-6 < 0.02 < miss[1] < 0.07 < miss[2]
    # a sole on the floor where the route swings it is a drag, and only there
    at()
    assert not env._dragging()
    env._ref_swing[i] = (True, False)
    assert not env._dragging()                       # just due: late, not dragged
    env._ref_swing[i - 2] = (True, False)
    assert env._dragging()
    d.qpos[2] += 0.01
    mujoco.mj_forward(m, d)
    assert not env._dragging()
    # a planted sole may settle, not travel -- and a LIFTED one may do both
    env._ref_swing[i] = False
    for lift, slid in ((0.0, True), (0.01, False)):
        at()
        env._spot = [None, None]
        assert not env._left_spot()
        d.qpos[0] += 0.02
        mujoco.mj_forward(m, d)
        assert not env._left_spot()
        d.qpos[2] += lift
        d.qpos[0] += 0.03
        mujoco.mj_forward(m, d)
        assert env._left_spot() is slid


@needs_route
def test_route_STYLE_fades_its_residual_out_WITH_the_end_of_the_rise():
    """Not after it: a residual held to the last row and dropped there makes
    the ending three moves. A robot that is not standing gets it back."""
    from microduck_local.robots.figurobot_env import FADE_ROWS, FigurobotRouteEnv

    push = np.full(27, 0.5, np.float32)

    def left(at, stands):
        env = FigurobotRouteEnv(route=str(ROUTE_1008), route_end=120, route_style=1.0,
                                domain_rand=False, obs_noise=False)
        env.reset(seed=0)
        assert 0 < env._fade_row < env._rows - 1       # read off the reference
        env._fade_row = env._rows - 30                 # clear of this route's end
        env._r0 = at(env)
        env.step_count = 0
        real = env.standing_report
        env.standing_report = lambda: {**real(), "standing": stands}
        env._res[:] = 0.5
        for _ in range(6):
            env.step(push)
        return float(np.abs(env._res).max())

    assert left(lambda e: e._fade_row - 5, True) == pytest.approx(0.5)
    assert left(lambda e: e._fade_row + FADE_ROWS, False) < 0.3
    assert left(lambda e: e._rows - 1, True) < 0.3
    assert left(lambda e: e._rows - 1, False) == pytest.approx(0.5)


@needs_route
def test_route_LEAD_commands_the_pose_the_servo_will_reach_and_nothing_else():
    """`route_lead` moves the feed-forward only: the phase, the reward's
    reference and the default (0) are untouched, and the end is held."""
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv

    kw = dict(route=str(ROUTE_1008), route_end=120, domain_rand=False, obs_noise=False)
    assert FigurobotRouteEnv(**kw).route_lead == 0.0
    env = FigurobotRouteEnv(route_lead=3.0, **kw)
    env.reset(seed=0)
    env._r0, env.step_count = 40, 0
    np.testing.assert_allclose(env._ref(env._rf, env.route_lead), env._rf[43])
    np.testing.assert_allclose(env._ref(env._rq), env._rq[40])
    env._r0 = env._rows - 1
    np.testing.assert_allclose(env._ref(env._rf, env.route_lead), env._rf[-1])
    sent = {}
    for lead in (0.0, 3.0):
        env.route_lead = lead
        env.reset(seed=0)
        env._r0, env.step_count = 40, 0
        env.step(np.zeros(27, np.float32))
        sent[lead] = env.last_action.copy()
    assert np.abs(sent[3.0] - sent[0.0]).max() > 1e-3


SHIPPED = Path(__file__).resolve().parents[1] / "policies" / "figurobot_getup"


def test_the_SHIPPED_getup_names_no_machines_path_and_finds_its_motion():
    """It is played on machines that never trained it."""
    import json
    from microduck_local.run_record import replay_kwargs

    assert json.loads((SHIPPED / "run.json").read_text())["env_kwargs"]["route"] == "route.json"
    assert b"/home/" not in (SHIPPED / "policy.onnx").read_bytes()
    kw = replay_kwargs(SHIPPED / "policy.onnx")
    assert Path(kw["route"]) == SHIPPED / "route.json"
    assert kw["route_lead"] == 3.0 and kw["route_style"] == 2.0


@needs_model
def test_the_SHIPPED_getup_stands_up_and_ends_at_REST_in_the_labs_own_env():
    import onnxruntime as ort
    from microduck_local import viz_server as vs
    from microduck_local.robots.figurobot_env import FigurobotRouteEnv

    kw = vs.env_kwargs_for_policy_path(str(SHIPPED / "policy.onnx"))
    assert kw.pop("task") == "route"
    assert kw["actuator_force"] == "dc"
    env = FigurobotRouteEnv(**kw, domain_rand=False, obs_noise=False)
    pol = ort.InferenceSession(str(SHIPPED / "policy.onnx"))
    name = pol.get_inputs()[0].name
    obs, _ = env.reset(seed=0, options={"family": "floor"})
    assert not env.standing_report()["standing"]
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(pol.run(None, {name: obs[None].astype(np.float32)})[0][0])
        done = term or trunc
    rep = env.standing_report()
    assert rep["standing"] and rep["rest"]
