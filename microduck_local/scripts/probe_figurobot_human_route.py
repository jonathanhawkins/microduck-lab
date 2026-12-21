"""The Figurobot get-up a PERSON does -- push up, onto hands and knees, plant
one foot, stand -- authored, hold-tested and played OPEN LOOP before anything
is trained (`add-a-robot` 4b-4c). Track 15 of docs/roadmap.md has the numbers.

    uv run python scripts/probe_figurobot_human_route.py hold      # 6 s hold of every keyframe
    uv run python scripts/probe_figurobot_human_route.py prefix    # write the open-loop prefix route
    uv run python scripts/probe_figurobot_human_route.py prefix --to crouch

`prefix` writes `.cache/figurobot_routes/human_prefix_<plant|crouch>.json` in
the route format (`qpos`, `qvel`, `filt` per 2 control steps), which
`mpc_figurobot_route.py --from FILE@T` continues and `--task route` learns.

LEFT-side joint values; the right mirrors through each joint's OWN sign
(`MIR`, asserted against the published default), because a uniform sign is
the trap `add-a-robot` 4b records.
"""
from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

from microduck_local.robots.figurobot_env import FigurobotGetupEnv

MIR = dict(hip_pitch=-1, hip_roll=-1, hip_yaw=-1, knee_pitch=1, ankle_pitch=1, ankle_roll=-1,
           shoulder_pitch=-1, shoulder_roll=-1, upper_arm_yaw=-1, elbow_pitch=-1, wrist_roll=-1)

#: Hands under the shoulders (shoulder 1.0, elbow 1.2): the only placement
#: from which straightening the elbows lifts the chest (65/216 open-loop
#: pushes); with the hands near the head the arms swing instead.
PRONE = dict(hip_pitch=0, knee_pitch=0.1, ankle_pitch=0, shoulder_pitch=1.0, elbow_pitch=1.2)
KNEES = dict(hip_pitch=0.9, knee_pitch=1.5, ankle_pitch=0.3, shoulder_pitch=1.0, elbow_pitch=0.05)
#: LEFT foot planted ~20 cm ahead of the right knee, right hand still down.
PLANT = dict(KNEES, hip_pitch=2.2, knee_pitch=1.4, ankle_pitch=0.0, hip_roll=0.3)

#: name: (LEFT, RIGHT override in left convention, trunk pitch deg at placement)
HOLD = {
    "prone": (PRONE, None, 90),
    "pushup": (dict(hip_pitch=0, knee_pitch=0, ankle_pitch=-0.55, shoulder_pitch=1.2, elbow_pitch=0.1), None, 65),
    "quadruped": (dict(hip_pitch=1.57, knee_pitch=1.57, ankle_pitch=0.4, shoulder_pitch=1.57, elbow_pitch=0.1), None, 90),
    "tall_kneel": (dict(hip_pitch=0.09, knee_pitch=1.75, ankle_pitch=0.5), None, 5),
    "half_kneel": (dict(hip_pitch=1.61, knee_pitch=1.95, ankle_pitch=0.0, hip_roll=0.25),
                   dict(hip_pitch=0.14, knee_pitch=1.8, ankle_pitch=0.5, hip_roll=0.25), 5),
    "stand": ({}, None, 0),
}


class Probe:
    def __init__(self):
        self.env = e = FigurobotGetupEnv(domain_rand=False, obs_noise=False, actuator_force="dc")
        e.reset(seed=0)
        self.m, self.d, self.J = e.model, e.data, e._J
        self.nsub = int(round(0.02 / self.m.opt.timestep))
        for k, s in MIR.items():
            assert abs(e.default_pose[self.J[f"r_{k}_joint"]]
                       - s * e.default_pose[self.J[f"l_{k}_joint"]]) < 1e-6, k

    def pose(self, L=None, R=None):
        e, q = self.env, self.env.default_pose.astype(float).copy()
        L = L or {}
        Rr = dict(L)
        Rr.update(R or {})
        for k, v in L.items():
            q[self.J[f"l_{k}_joint"]] = v
        for k, v in Rr.items():
            q[self.J[f"r_{k}_joint"]] = MIR[k] * v
        return np.clip(q, e._jlo + 0.02, e._jhi - 0.02)

    def place(self, q, pitch_deg):
        e, m, d = self.env, self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[e.joint_qpos_adr] = q
        th = np.radians(pitch_deg)
        d.qpos[e._root_qpos + 3:e._root_qpos + 7] = [np.cos(th / 2), 0, np.sin(th / 2), 0]
        d.qpos[e._root_qpos + 2] = 1.0
        mujoco.mj_forward(m, d)
        d.qpos[e._root_qpos + 2] -= e._lowest_point() - 0.001
        mujoco.mj_forward(m, d)

    def parts(self):
        """Floor contacts by PART, from MuJoCo's contact list."""
        e, m, d, out = self.env, self.m, self.d, set()
        name = {"ankle_roll": "sole", "knee_pitch": "shin", "hip_yaw": "knee", "wrist_roll": "hand",
                "elbow_pitch": "forearm", "head_pitch": "head", "chest_pitch": "chest", "base": "pelvis"}
        for c in d.contact[:d.ncon]:
            if c.dist > 0.002:
                continue
            g = c.geom2 if c.geom1 == e._floor_geom else c.geom1 if c.geom2 == e._floor_geom else None
            if g is None:
                continue
            n = m.body(m.geom_bodyid[g]).name.replace("_link", "")
            side = n[:2] in ("l_", "r_")
            out.add(name.get(n[2:] if side else n, n) + ("." + n[0] if side else ""))
        return sorted(out)

    def state(self):
        e, d = self.env, self.d
        R = d.xmat[e.trunk_body_id]
        return float(d.xpos[e.trunk_body_id][2]), float(R[8]), float(R[6])

    def ramp(self, q0, q1, T, log=None, hold=0.0):
        n = max(1, int(T / 0.02))
        for k in range(n + int(hold / 0.02)):
            w = min((k + 1) / n, 1.0)
            w = 0.5 - 0.5 * np.cos(np.pi * w)
            tgt = (1 - w) * q0 + w * q1
            self.env._write_ctrl(tgt)
            for _ in range(self.nsub):
                self.env._motor.before_step()
                mujoco.mj_step(self.m, self.d)
            if log is not None:
                log.append((self.d.qpos.copy(), self.d.qvel.copy(), tgt.copy()))
        return q1


def hold(p: Probe):
    for name, (L, R, pitch) in HOLD.items():
        q = p.pose(L, R)
        p.place(q, pitch)
        for _ in range(6):
            p.env._settle_held(q, 1.0)
        z, up, chest = p.state()
        print(f"{name:11s} after 6 s: pelvis {z:.3f} m  upright {up:+.2f}  chest {chest:+.2f}  on {p.parts()}")


def prefix(p: Probe, to: str):
    log = []
    q = p.pose(PRONE)
    p.place(q, 90)
    p.env._settle_held(q, 0.8)
    log.append((p.d.qpos.copy(), p.d.qvel.copy(), q.copy()))
    q = p.ramp(q, p.pose(KNEES), 0.8, log, hold=0.4)
    q = p.ramp(q, p.pose(PLANT, KNEES), 0.6, log, hold=0.6)
    if to == "crouch":
        q = p.ramp(q, p.env.crouch_pose(1.4, 0.2, 1.0), 0.4, log, hold=0.5)
    rows = [dict(t=round(0.02 * i, 2), qpos=a.tolist(), qvel=b.tolist(), filt=f.tolist())
            for i, (a, b, f) in enumerate(log) if i % 2 == 0]
    out = f".cache/figurobot_routes/human_prefix_{to}.json"
    json.dump(rows, open(out, "w"))
    z, up, chest = p.state()
    print(f"{len(rows)} rows, {rows[-1]['t']} s -> {out}; ends pelvis {z:.3f} upright {up:+.2f} on {p.parts()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("hold", "prefix"))
    ap.add_argument("--to", default="plant", choices=("plant", "crouch"))
    a = ap.parse_args()
    p = Probe()
    hold(p) if a.what == "hold" else prefix(p, a.to)
