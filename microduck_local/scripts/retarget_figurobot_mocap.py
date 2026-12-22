"""A PERSON getting up, retargeted onto the Figurobot, as a route JSON.

    uv run --with h5py --with scipy python scripts/retarget_figurobot_mocap.py --h5 PATH \
        --out .cache/figurobot_routes/mocap_140_01_rt.json

Source: clips CMU_140_01 and CMU_139_16 (get-ups from lying face down) of the CMU motion
capture database, in the fitted form Google DeepMind publishes with dm_control
(`cmu_2020_dfe3e9e0.h5`; the loader there gives its URL and sha256, checked
here). dm_control's loader states the database "may be copied, modified, or
redistributed without explicit permission" (mocap.cs.cmu.edu/faqs.php). The
file is fetched, never vendored.

One Gauss-Newton solve over the WHOLE motion, not frame-by-frame IK. It asks for
  * the person's limb and trunk DIRECTIONS (never positions: the proportions
    differ, and the clip's own floor height drifts by ~10 cm),
  * the contacts read off the clip (`CONTACTS`), planted: at z = 0, not sliding,
  * nothing through the floor or through the body, joints inside their ranges,
  * the ZMP inside the support polygon, so the balance is this body's own,
  * smooth accelerations, and the default stand at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solveh_banded

from microduck_local.robots.figurobot_env import FigurobotGetupEnv

SHA256 = "dfe3e9e0b08d32960bdafbf89e541339ca8908a9a5e7f4a2c986362890d72863"
CLIP_DT = 0.03
#: Rows of the file's 31-body arrays (checked against dm_control's own FK).
H = dict(root=0, lfemur=1, ltibia=2, lfoot=3, ltoes=4, rfemur=6, rtibia=7, rfoot=8,
         rtoes=9, upperback=12, thorax=13, lowerneck=13, head=15, lhumerus=18,
         lradius=19, lhand=21, rhumerus=25, rradius=26, rhand=28)
#: Per clip: `t` the seconds used, `end` when the blend into the default stand
#: begins, `contacts` the clip seconds each part bears on the floor, `steps`
#: (sole, lift-off, touch-down, peak clearance m), `stance` plants the final two
#: feet at the robot's OWN default width.
#: 140_01 lifts a foot by ~2 % of leg length, which smoothing reduced to 5 mm.
#: Every get-up in the file ENDS with the feet ~60 cm apart, so ending 140_01 in
#: the default stand needs an invented step-in. 139_16 has both feet under them,
#: 32 cm apart, on the way up, and steps wide only after: it is cut before that.
CLIPS = {
    "140_01": dict(
        t=(1.50, 5.70), end=4.6, stance=False,
        contacts={"chest": [(0, 1.72)], "pelvis": [(0, 1.85)],
                  "lhand": [(1.80, 2.95)], "rhand": [(1.80, 2.62)],
                  "lknee": [(0, 2.25)], "rknee": [(0, 3.02)],
                  "lfoot": [(2.62, 99)], "rtoe": [(2.85, 3.50)],
                  "rfoot": [(3.62, 4.74), (5.16, 99)]},
        steps=[("r", 4.76, 5.14, 0.024)]),
    "139_16": dict(
        t=(1.44, 4.00), end=3.0, stance=True,
        contacts={"chest": [(0, 1.56)], "pelvis": [(0, 1.70)],
                  "lhand": [(1.65, 2.10), (2.22, 2.66)], "rhand": [(1.74, 2.36), (2.50, 2.66)],
                  "lknee": [(0, 2.28)], "rknee": [(0, 2.42)],
                  "lfoot": [(2.55, 99)], "rtoe": [(2.40, 2.62)], "rfoot": [(2.94, 99)]},
        steps=[("r", 2.64, 2.92, 0.03)]),
}
W = dict(seg=1.0, hip=1.0, line=0.5, z=120.0, stick=100.0, anchor=16.0, pen=30.0, lim=8.0, zmp=10.0,
         acc=0.35, reg=0.03, end=3.0, shrink=0.7)


def hull_offset(p, pts, shrink=0.75):
    """Vector from the (shrunk) convex hull of `pts` to p; 0 inside."""
    from scipy.spatial import ConvexHull
    c = pts.mean(0)
    pts = c + shrink * (pts - c)
    try:
        poly = pts[ConvexHull(pts).vertices]
    except Exception:
        poly = pts[[0, -1]]
    if len(poly) > 2:
        e = np.roll(poly, -1, 0) - poly
        if np.all(e[:, 0] * (p - poly)[:, 1] - e[:, 1] * (p - poly)[:, 0] >= 0):
            return np.zeros(2)
    best = None
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        s = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        o = p - (a + s * (b - a))
        if best is None or o @ o < best @ best:
            best = o
    return best


class Retarget:
    def __init__(self, h5: str, slow: float, hold: float, clip: str):
        self.clip = c = CLIPS[clip]
        self.T0, self.T1 = T0, T1 = c["t"]
        import h5py
        with h5py.File(h5, "r") as f:
            b = f[f"CMU_{clip}/walkers/walker_0/body_positions"][()].T
        P = b.reshape(len(b), 31, 3)
        i0, i1 = round(T0 / CLIP_DT), round(T1 / CLIP_DT)
        n_hold = round(hold / (CLIP_DT * slow))
        idx = np.minimum(np.arange(i0, i1 + n_hold + 1), i1)
        self.tc = np.arange(i0, i1 + n_hold + 1) * CLIP_DT
        self.P, self.N, self.dt = P[idx], len(idx), CLIP_DT * slow
        # The person's heading is where they end up facing.
        left = P[i1, H["lfemur"], :2] - P[i1, H["rfemur"], :2]
        a = np.arctan2(-left[0], left[1])
        c, s = np.cos(-a), np.sin(-a)
        self.P = self.P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        self.env = e = FigurobotGetupEnv(domain_rand=False, obs_noise=False)
        self.m, self.d = e.model, e.data
        self.nv, self.jadr = self.m.nv, e.joint_qpos_adr
        self.B = {self.m.body(i).name: i for i in range(self.m.nbody)}
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        self.geoms = [g for g in range(1, m.ngeom) if m.geom_contype[g]]
        sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        self.corner = {g: m.geom_pos[g] + (sg * m.geom_size[g]) @ self._mat(m.geom_quat[g]).T
                       for g in self.geoms}
        self.sole = {}
        for s in "lr":
            g = m.geom(f"{s}_sole").id
            k = self.corner[g][np.argsort(self.corner[g][:, 2])[:4]]
            self.sole[s] = k[np.argsort(-k[:, 0])]           # front two first
        d.qpos[3:7], d.qpos[self.jadr] = (1, 0, 0, 0), e.default_pose
        mujoco.mj_forward(m, d)
        self.stance = {f"{s}sole{n}": self.pt(f"{s}_ankle_roll_link", l)[0][:2].copy()
                       for s in "lr" for n, l in enumerate(self.sole[s])}
        by = lambda *names: [g for g in self.geoms if m.body(m.geom_bodyid[g]).name in names]
        self.part = {"chest": by("chest_pitch_link"), "pelvis": by("base_link"),
                     **{f"{s}hand": by(f"{s}_wrist_roll_link") for s in "lr"},
                     **{f"{s}knee": by(f"{s}_hip_yaw_link", f"{s}_knee_pitch_link") for s in "lr"}}

    @staticmethod
    def _mat(q):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, q)
        return r.reshape(3, 3)

    def on(self, part, i):
        return any(a <= self.tc[i] <= b for a, b in self.clip["contacts"][part])

    def pt(self, body, local=(0, 0, 0)):
        """World point and its 3 x nv Jacobian."""
        b = self.B[body] if isinstance(body, str) else body
        p = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local, float)
        J = np.zeros((3, self.nv))
        mujoco.mj_jac(self.m, self.d, J, None, p, b)
        return p, J

    def segments(self, i):
        P = self.P[i]
        out = []
        for s in "lr":
            hand = self.d.geom_xpos[self.part[f"{s}hand"][0]]
            hb = self.B[f"{s}_wrist_roll_link"]
            tip = self.m.geom_pos[self.part[f"{s}hand"][0]]
            foot = (P[H[s + "toes"]] - P[H[s + "foot"]])
            foot = foot + np.array([0, 0, 0.25 * np.linalg.norm(foot)])
            out += [((f"{s}_hip_pitch_link",), (f"{s}_knee_pitch_link",), P[H[s + "tibia"]] - P[H[s + "femur"]], 1.0),
                    ((f"{s}_knee_pitch_link",), (f"{s}_ankle_pitch_link",), P[H[s + "foot"]] - P[H[s + "tibia"]], 1.0),
                    ((f"{s}_ankle_roll_link", self.sole[s][2:].mean(0)), (f"{s}_ankle_roll_link", self.sole[s][:2].mean(0)), foot, 0.4),
                    ((f"{s}_shoulder_roll_link",), (f"{s}_elbow_pitch_link",), P[H[s + "radius"]] - P[H[s + "humerus"]], 0.7),
                    ((f"{s}_elbow_pitch_link",), (hb, tip), P[H[s + "hand"]] - P[H[s + "radius"]], 0.7)]
        out += [(("base_link",), ("base_link", (0, 0, .1)), P[H["upperback"]] - P[H["root"]], 0.8),
                (("chest_pitch_link",), ("chest_pitch_link", (0, 0, .05)), P[H["head"]] - P[H["upperback"]], 0.8),
                (("head_pitch_link",), ("head_pitch_link", (0, 0, .05)), P[H["head"]] - P[H["thorax"]], 0.4),
                (("base_link", (0, -.05, 0)), ("base_link", (0, .05, 0)), P[H["lfemur"]] - P[H["rfemur"]], 0.8),
                (("chest_pitch_link", (0, -.05, 0)), ("chest_pitch_link", (0, .05, 0)), P[H["lhumerus"]] - P[H["rhumerus"]], 0.8)]
        return out

    def seed(self):
        q = np.zeros((self.N, self.m.nq))
        for i in range(self.N):
            P = self.P[i]
            up = P[H["thorax"]] - P[H["root"]]
            up /= np.linalg.norm(up)
            y = P[H["lfemur"]] - P[H["rfemur"]]
            y -= up * (y @ up)
            y /= np.linalg.norm(y)
            R = np.stack([np.cross(y, up), y, up], 1)
            mujoco.mju_mat2Quat(q[i, 3:7], R.ravel())
            q[i, :2] = 0.33 * (P[H["root"], :2] - self.P[-1, H["root"], :2])
            q[i, 2] = max(0.33 * P[H["root"], 2], 0.05)
            q[i, self.jadr] = self.env.default_pose
        return q

    def end_weight(self, i):
        t = self.clip["end"]
        x = np.clip((self.tc[i] - t) / (self.T1 - t), 0, 1)
        return float(x * x * (3 - 2 * x))

    def build(self, q, it, iters):
        m, d, nv, N = self.m, self.d, self.nv, self.N
        full = min(1.0, it / (0.4 * iters))          # contacts/balance ease in
        A, g = np.zeros((3 * nv, N * nv)), np.zeros(N * nv)
        stat = dict(seg=0.0, slide=0.0, pen=0.0, zmp=[], z=0.0)

        rr, cc = np.mgrid[:nv, :nv]
        band = cc - rr

        def add(blocks, r):                           # sum_k J_k dq_k = -r
            for a, Ja in blocks:
                g[a * nv:(a + 1) * nv] -= Ja.T @ r
                for b, Jb in blocks:
                    if b < a:
                        continue
                    off = (b - a) * nv + band
                    ok = off >= 0
                    A[off[ok], (a * nv + rr)[ok]] += (Ja.T @ Jb)[ok]

        seen, spot = {}, getattr(self, "spot", {})
        prev, com, Jcom, sup = {}, np.zeros((N, 3)), np.zeros((N, 3, nv)), []
        self.ncon = {}
        for i in range(N):
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            rows, res = [], []
            def one(J, r, w):
                rows.append(w * np.atleast_2d(J)); res.append(w * np.atleast_1d(r))
            ew = self.end_weight(i)
            for a, b, u, w in self.segments(i):
                pa, Ja = self.pt(*a); pb, Jb = self.pt(*b)
                n = np.linalg.norm(pb - pa)
                r = (pb - pa) / n - u / np.linalg.norm(u)
                stat["seg"] += (1 - ew) * w * (r @ r) / N
                one((Jb - Ja) / n, r, w * W["seg"] * (1 - ew))
            J = np.zeros((self.env.nj, nv))
            dofs = m.jnt_dofadr[1:1 + self.env.nj]
            J[np.arange(self.env.nj), dofs] = 1
            e = q[i, self.jadr] - self.env.default_pose
            one(J, e, W["reg"] + W["end"] * ew)
            if ew > 0:                                 # end upright
                pa, Ja = self.pt("base_link"); pb, Jb = self.pt("base_link", (0, 0, .1))
                one((Jb - Ja)[:2] / .1, ((pb - pa) / .1)[:2], W["end"] * ew)
            lo, hi = self.env._jlo + .03, self.env._jhi - .03
            v = np.minimum(q[i, self.jadr] - lo, 0) + np.maximum(q[i, self.jadr] - hi, 0)
            k = np.nonzero(v)[0]
            if len(k):
                one(J[k], v[k], W["lim"])
            low = {}
            for gg in self.geoms:
                b = m.geom_bodyid[gg]
                w_ = d.xpos[b] + self.corner[gg] @ d.xmat[b].reshape(3, 3).T
                j = int(np.argmin(w_[:, 2]))
                low[gg] = (w_[j, 2], b, self.corner[gg][j], w_)
                if w_[j, 2] < 0:
                    stat["pen"] = max(stat["pen"], -w_[j, 2])
                    for jj in np.nonzero(w_[:, 2] < 0)[0]:
                        one(self.pt(b, self.corner[gg][jj])[1][2], w_[jj, 2], W["pen"])
            for c in d.contact[:d.ncon]:               # the body through itself
                if 0 in (c.geom1, c.geom2) or c.dist >= 0:
                    continue
                n = c.frame[:3]
                J1, J2 = np.zeros((3, nv)), np.zeros((3, nv))
                mujoco.mj_jac(m, d, J1, None, c.pos, m.geom_bodyid[c.geom1])
                mujoco.mj_jac(m, d, J2, None, c.pos, m.geom_bodyid[c.geom2])
                one(n @ (J2 - J1), c.dist, 0.5 * W["pen"])
            for s, t0, t1, h in self.clip["steps"]:
                x = (self.tc[i] - t0) / (t1 - t0)
                if 0 < x < 1:
                    for l in self.sole[s]:             # level, over an arc
                        p, Jp = self.pt(f"{s}_ankle_roll_link", l)
                        one(Jp[2], p[2] - h * np.sin(np.pi * x) ** 2, full * W["z"])
            cur, S = {}, []
            for part in self.clip["contacts"]:
                if not self.on(part, i):
                    continue
                s = part[0]
                if part[1:] in ("foot", "toe"):
                    pts = self.sole[s] if part[1:] == "foot" else self.sole[s][:2]
                    for n, l in enumerate(pts):
                        p, Jp = self.pt(f"{s}_ankle_roll_link", l)
                        one(Jp[2], p[2], full * W["z"]); S.append(p[:2])
                        stat["z"] = max(stat["z"], abs(p[2]))
                        if n < 2 or part[1:] == "foot":
                            cur[f"{s}sole{n}"] = (p, Jp)
                else:
                    gg = min(self.part[part], key=lambda x: low[x][0])
                    z, b, l, w_ = low[gg]
                    p, Jp = self.pt(b, l)
                    one(Jp[2], p[2], full * W["z"])
                    S += list(w_[w_[:, 2] < z + .012][:, :2])
                    stat["z"] = max(stat["z"], abs(z))
                    if "hand" in part or "knee" in part:
                        g0 = self.part[part][0]
                        cur[part] = self.pt(m.geom_bodyid[g0], m.geom_pos[g0])
            for k in cur:
                # ONE spot per contact, not just frame-to-frame stick: slips of
                # a fraction of a mm a frame added up to a 10 cm slide.
                if k not in prev:
                    self.ncon[k] = self.ncon.get(k, -1) + 1
                key = (k, self.ncon[k])
                seen.setdefault(key, []).append(cur[k][0][:2].copy())
                if key in spot and "sole" in k:        # knees and hands roll
                    w = W["anchor"] * np.clip((it / iters - 0.4) / 0.3, 0, 1)
                    add([(i, w * cur[k][1][:2])], w * (cur[k][0][:2] - spot[key]))
                if k in prev:
                    w = full * W["stick"]
                    r = (cur[k][0] - prev[k][0])[:2]
                    if np.linalg.norm(r) > stat["slide"]:
                        stat["slide"], stat["where"] = np.linalg.norm(r), f"{k}@{self.tc[i]:.2f}"
                    add([(i - 1, -w * prev[k][1][:2]), (i, w * cur[k][1][:2])], w * r)
            prev = cur
            sup.append(np.array(S))
            com[i] = d.subtree_com[0]
            mujoco.mj_jacSubtreeCom(m, d, Jcom[i], 0)
            add([(i, np.concatenate(rows))], np.concatenate(res))
        self.spot = {k: np.mean(v, 0) for k, v in seen.items()}
        if self.clip["stance"]:                        # the last plants: the default stand's
            last = {k: (k, self.ncon[k]) for k in self.stance if (k, self.ncon.get(k)) in self.spot}
            mid = np.mean([self.spot[v] - self.stance[k] for k, v in last.items()], 0)
            self.spot.update({v: self.stance[k] + mid for k, v in last.items()})
        stat["drift"] = max(((np.ptp(np.array(v), 0).max(), k) for k, v in seen.items() if "sole" in k[0]), default=(0, None))
        for i in range(N):                             # balance, this body's own
            a, b = max(i - 1, 0), min(i + 1, N - 1)
            if len(sup[i]) < 2:
                continue
            k = com[i, 2] / 9.81 / self.dt ** 2 if 0 < i < N - 1 else 0.0
            zmp = com[i, :2] - k * (com[b] - 2 * com[i] + com[a])[:2]
            stat["zmp"].append(np.linalg.norm(hull_offset(zmp, sup[i], 0.95)))
            # ADMM on "zmp in hull": a one-sided penalty switches off the moment
            # a frame gets inside, and Gauss-Newton then chatters round the edge.
            if full >= 1.0:
                self.u[i] = np.clip(self.u[i], -.05, .05)
                o = hull_offset(zmp + self.u[i], sup[i], W["shrink"])
                target = zmp + self.u[i] - o
                self.u[i] = self.u[i] + zmp - target
                r = zmp - target + self.u[i]
            else:
                r = hull_offset(zmp, sup[i], W["shrink"])
            w = full * W["zmp"]
            bl = [(i, w * (1 + 2 * k) * Jcom[i][:2])]
            if k:
                bl = [(a, -w * k * Jcom[a][:2])] + bl + [(b, -w * k * Jcom[b][:2])]
            add(bl, w * r)
        I = np.eye(nv) * W["acc"] / (self.dt / .02) ** 1
        v = np.zeros((N - 1, nv))
        for i in range(N - 1):
            mujoco.mj_differentiatePos(m, v[i], 1.0, q[i], q[i + 1])
        for i in range(1, N - 1):
            s = 8.0
            add([(i - 1, s * I), (i, -2 * s * I), (i + 1, s * I)], s * I @ (v[i] - v[i - 1]))
        A[0] += 0.02
        return A, g, stat

    def solve(self, iters):
        q = self.seed()
        self.u = np.zeros((self.N, 2))
        for it in range(iters):
            A, g, st = self.build(q, it, iters)
            dq = solveh_banded(A, g, lower=True).reshape(self.N, self.nv)
            dq = np.clip(dq, -.25, .25)
            for i in range(self.N):
                mujoco.mj_integratePos(self.m, q[i], dq[i], 1.0)
            if it % 8 == 0 or it == iters - 1:
                z = np.array(st["zmp"])
                print(f"it {it:3d} step {np.abs(dq).max():.3f} seg {st['seg']:.3f} slide/frame {st['slide']*1e3:.1f} mm ({st.get('where')}) drift {st['drift'][0]*1e3:.0f} mm {st['drift'][1]} "
                      f"pen {st['pen']*1e3:.1f} mm contact z {st['z']*1e3:.1f} mm "
                      f"zmp out: {np.mean(z > .005):.0%} of frames, max {z.max()*1e3:.0f} mm", flush=True)
        self.zmp_out = np.array(st["zmp"])
        print("zmp outside by clip second (mm): " + " ".join(
            f"{t:.2f}:{x*1e3:.0f}" for t, x in zip(self.tc[::3], self.zmp_out[::3])))
        return q

    def rows(self, q, row_dt=0.04):
        """Resample to the route's rows; feed-forward = pose + the servo lead
        that cancels the damper."""
        T = (self.N - 1) * self.dt
        t = np.arange(0, T + 1e-9, row_dt)
        def at(x):
            i = min(int(x / self.dt), self.N - 2)
            v, o = np.zeros(self.nv), q[i].copy()
            mujoco.mj_differentiatePos(self.m, v, 1.0, q[i], q[i + 1])
            mujoco.mj_integratePos(self.m, o, v, x / self.dt - i)
            return o
        Q = [at(x) for x in t]
        V = np.zeros((len(t), self.nv))
        for i in range(len(t)):
            a, b = max(i - 1, 0), min(i + 1, len(t) - 1)
            mujoco.mj_differentiatePos(self.m, V[i], (b - a) * row_dt, Q[a], Q[b])
        return [dict(t=float(x), qpos=Q[i].tolist(), qvel=V[i].tolist(),
                     filt=Q[i][self.jadr].tolist()) for i, x in enumerate(t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", choices=CLIPS, default="140_01")
    ap.add_argument("--slow", type=float, default=1.0, help="robot seconds per clip second (Froude: 0.58)")
    ap.add_argument("--hold", type=float, default=0.5)
    ap.add_argument("--zmp", type=float, default=W["zmp"])
    ap.add_argument("--stick", type=float, default=W["stick"], help="weight of planted contacts")
    ap.add_argument("--anchor", type=float, default=W["anchor"], help="weight of ONE spot per contact")
    ap.add_argument("--acc", type=float, default=W["acc"])
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args()
    W.update(zmp=a.zmp, acc=a.acc, stick=a.stick, anchor=a.anchor, z=1.2 * a.stick)
    h = hashlib.sha256()
    with open(a.h5, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    if h.hexdigest() != SHA256:
        raise SystemExit("not the published file: sha256 " + h.hexdigest())
    r = Retarget(a.h5, a.slow, a.hold, a.clip)
    q = r.solve(a.iters)
    rows = r.rows(q)
    Path(a.out).write_text(json.dumps(rows))
    print(f"{a.out}: {len(rows)} rows, {rows[-1]['t']:.2f} s")


if __name__ == "__main__":
    main()
