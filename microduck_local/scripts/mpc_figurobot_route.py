"""Predictive-sampling MPC on the Figurobot: does ANY closed-loop control get
this body off the floor? Its states become a route bank for a curriculum.

    uv run python scripts/mpc_figurobot_route.py --seed 1001 --seconds 8 \
        --out .cache/figurobot_routes/run1001.json
    uv run python scripts/mpc_figurobot_route.py --seed 9 --seconds 3 \
        --from .cache/figurobot_routes/run1001.json@5.0 \
        --weights '{"head":6,"base":3,"stand":2}' --out .cache/figurobot_routes/top1001b.json
    uv run python scripts/mpc_figurobot_route.py --bank .cache/figurobot_routes/mpc_bank_v1.npz \
        run1001.json@0-5.82:0-0.75 run1005.json@0-5.54:0-0.75 \
        top.json@0-2.90:0.75-1 top1001b.json@0-3.14:0.75-1

WHY (Track 15 of docs/roadmap.md). Every OPEN-LOOP search here, symmetric or
per-leg and from the floor, the pike and the frog split, returned a sit, and
no reward economy got a policy past one. A sampling controller that replans
every 40 ms from the TRUE state (40 candidate knot plans, 0.6 s horizon,
noise on legs, arms and chest) reached a turned-out plie squat ON THE SOLES
from 2 of 11 floor spawns (pelvis 0.23-0.24 m, upright 0.94, 94-100 % of
the weight on the soles) and from that squat stood (pelvis 0.32, head
0.55 m). The body CAN get up; the open-loop searches could not express a
route that needs feedback.

The physics is the env's own: the same model, the same `dc` speed-torque
envelope stepped per substep (`env._motor.before_step()`), servo targets
written through `_write_ctrl`. NOT the deployment's: no action delay, no
action filter, no domain randomisation, no observation noise. It finds
states; the policy has to learn to reach them under the real conditions.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

H_KNOTS, KNOT_S, NS, SIG, EXEC_S = 4, 0.15, 40, 0.35, 0.04
#: EMA weight on the servo targets, as the env's `action_filter` (1 = none).
BETA = [1.0]
#: "argmin" = predictive sampling (pick the best plan), "mppi" = the
#: cost-weighted MEAN of the plans: smooth commands, which a student can
#: clone (`dagger_figurobot_route.py` could not clone the argmin's).
MODE = ["argmin"]


#: Smoothing (all OFF = the original controller): `plan_cost` charges a
#: candidate for its squared departure from the plan it was perturbed from
#: (MPPI's control cost — without it nothing ties one replan to the last);
#: `lam_frac` is the MPPI temperature as a fraction of (median - min) cost;
#: `walk` draws the knot noise as a random walk (correlated across knots).
SMOOTH = dict(plan_cost=0.0, lam_frac=0.2, walk=False)


def perturb(nominal, free, rng, sig=None):
    sig = SIG if sig is None else sig
    n = nominal.copy()
    if SMOOTH["walk"]:
        eps = np.cumsum(rng.normal(0, sig / np.sqrt(H_KNOTS), (H_KNOTS, len(free))), axis=0)
    else:
        eps = rng.normal(0, sig, (H_KNOTS, len(free)))
    n[1:, free] += eps
    return n


def pick(cands, costs, nominal=None):
    c = np.asarray(costs, float)
    if nominal is not None and SMOOTH["plan_cost"] > 0:
        dev = np.array([np.mean((np.asarray(k) - nominal) ** 2) for k in cands])
        c = c + SMOOTH["plan_cost"] * dev
    if MODE[0] == "argmin":
        return cands[int(np.argmin(c))]
    lam = max(SMOOTH["lam_frac"] * (np.median(c) - c.min()), 1e-6)
    w = np.exp(-(c - c.min()) / lam)
    w /= w.sum()
    return np.tensordot(w, np.asarray(cands), axes=1)
#: `flat`: charge for the soles' tilt from level (degrees / 90, both feet
#: summed). 0 = the original cost, under which every route here "stood" on
#: the SIDES of its feet (median 99.7 deg) — 0 of 12 stood flat.
_W = dict(head=3.0, up=2.0, gap=10.0, apart=3.0, base=1.0, stand=0.0, flat=0.0,
          headc=0.0, home=0.0, lat=0.0, slide=0.0, bob=0.0,
          ref=0.0, refup=0.0, refz=0.0, reffz=0.0, refpull=0.5, arms=0.0)

#: `arms`: the mean |q - default| over the ARM joints, rad. The first human
#: route's rise flung both arms out sideways, which nothing charged.

#: `--ref keyframes.json`: an AUTHORED route to follow — `[{"t": s, "q": [27
#: joint targets], "up": trunk uprightness, "z": pelvis height}, ...]`,
#: piecewise-linear (cosine-eased) in time. `ref` charges the mean squared
#: joint error to it, `refup`/`refz` the trunk's; `reffz` the CHEST's
#: direction (`"fz"`, the world z of the trunk's forward axis: -1 face down,
#: 0 upright) — uprightness alone reads ~0 prone AND supine, and the first
#: guided run rolled onto its back in its first second and tracked the
#: joints lying face up; `refpull` blends the
#: nominal plan toward the reference's own targets before sampling, so the
#: planner searches AROUND the authored motion rather than from scratch.
#: The standing terms (head/up/gap/apart/base) are scaled by the reference's
#: progress toward its LAST keyframe, so a robot asked to kneel is not paid
#: for lunging at a stand. Why: the open-loop authored human get-up (prone,
#: push-up, hands and knees, kneel, half-kneel, stand) breaks at the kneel —
#: it pitches over its knees — and the half-kneel holds statically in only 2
#: of 324 authored variants: a person passes through it with feedback.
_REF = dict(t=None, q=None, up=None, z=None, fz=None, t0=0.0)


def _ref_at(t):
    T = _REF["t"]
    t = float(np.clip(t, T[0], T[-1]))
    i = min(int(np.searchsorted(T, t, side="right")) - 1, len(T) - 2)
    w = (t - T[i]) / max(T[i + 1] - T[i], 1e-9)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    lerp = lambda a: (1 - w) * a[i] + w * a[i + 1]
    return lerp(_REF["q"]), lerp(_REF["up"]), lerp(_REF["z"]), t / T[-1], lerp(_REF["fz"])


def _load_ref(path):
    rows = json.load(open(path))
    _REF["t"] = np.array([r["t"] for r in rows], float)
    _REF["q"] = np.array([r["q"] for r in rows], float)
    _REF["up"] = np.array([r.get("up", np.nan) for r in rows], float)
    _REF["z"] = np.array([r.get("z", np.nan) for r in rows], float)
    _REF["fz"] = np.array([r.get("fz", np.nan) for r in rows], float)

#: `lat`: the SIDEWAYS foot separation (across the trunk's heading) the low
#: phase is asked for, and the pelvis height below which it is asked. Why:
#: the head-free route pitches its trunk up over a FRONT split — 0.30-0.55 m
#: of the feet's 0.43-0.55 m separation is fore-aft — so the mass balances
#: on a line one sole WIDE, and no trained policy has learned that balance.
#: (A `stag` weight asking for fore-aft separation was tried first, from the
#: wrong picture of the route; it is kept only as the fore-aft measure.)
LAT_M, LAT_BELOW_Z = 0.12, 0.22


def lateral(e) -> float:
    """|sideways separation of the feet|, m, across the trunk's heading."""
    a, b = (e.data.xpos[i][:2] for i in e._foot_ids)
    return float(np.sqrt(max(np.sum((a - b) ** 2) - fore_aft(e) ** 2, 0.0)))


def fore_aft(e) -> float:
    """|fore-aft separation of the feet|, m, in the trunk's heading."""
    R = e.data.xmat[e.trunk_body_id].reshape(3, 3)
    h = R[:, 0].copy(); h[2] = 0.0
    if np.linalg.norm(h) < 0.3:          # trunk x near vertical: use its z
        h = R[:, 2].copy(); h[2] = 0.0
    h /= max(np.linalg.norm(h), 1e-9)
    a, b = (e.data.xpos[i][:2] for i in e._foot_ids)
    return float(abs(np.dot(a - b, h[:2])))


def off_home(e) -> float:
    """Mean |q - default| over the LEG joints, rad. `home` charges it: the
    deliverable ends in the robot's own idle stand (feet 0.07 m apart), and
    every head-free route that stood ended 0.20-0.36 m wide with the legs
    18-36 deg off it. Zero action cannot finish the job: from those stances
    it reaches the default pose and topples sideways at every filter tried."""
    if not hasattr(e, "_leg_ix"):
        e._leg_ix = np.array([i for i, n in enumerate(e._J)
                              if any(k in n for k in ("hip", "knee", "ankle"))])
    q = e.data.qpos[e.joint_qpos_adr]
    return float(np.mean(np.abs(q - e.default_pose)[e._leg_ix]))


#: `slide` / `bob`: the STEPPING QUALITY of the upright phase (trunk above
#: CLEAN_ABOVE_Z). Measured on `fig-nh8` + the zero-action handoff, the 2/12
#: episodes that stood went on to make 4 and 55 touchdowns, most of them hops
#: under 0.1 s, and skated 40-56 cm while narrowing — the stutter Jonathan
#: saw. `slide` charges a planted foot's horizontal speed (m/s), `bob` any
#: foot's vertical speed: one deliberate step costs one lift and one place,
#: a shuffle pays for every hop.
CLEAN_ABOVE_Z = 0.20


def _foot_sets(e):
    if not hasattr(e, "_foot_sets"):
        m = e.model
        sets = []
        for b in e._foot_ids:
            out = {b}
            for i in range(m.nbody):
                p = i
                while p and p not in out:
                    p = m.body_parentid[p]
                if p in out:
                    out.add(i)
            sets.append(out)
        e._foot_sets = sets
    return e._foot_sets


def foot_contacts(e) -> list[bool]:
    """Per foot: does any geom of that foot's subtree touch the floor."""
    m, d, fl = e.model, e.data, e._floor_geom
    hit = [False, False]
    for c in d.contact[:d.ncon]:
        g = c.geom2 if c.geom1 == fl else c.geom1 if c.geom2 == fl else -1
        if g < 0:
            continue
        b = m.geom_bodyid[g]
        for k, fs in enumerate(_foot_sets(e)):
            if b in fs:
                hit[k] = True
    return hit


def foot_vel(e) -> list[np.ndarray]:
    """Per foot: world-frame linear velocity of the foot body, m/s."""
    out = []
    for b in e._foot_ids:
        v = np.zeros(6)
        mujoco.mj_objectVelocity(e.model, e.data, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        out.append(v[3:].copy())
    return out


def step_cost(e) -> float:
    if not (_W["slide"] or _W["bob"]):
        return 0.0
    if e.data.xpos[e.trunk_body_id][2] < CLEAN_ABOVE_Z:
        return 0.0
    c = 0.0
    for on, v in zip(foot_contacts(e), foot_vel(e)):
        if on:
            c += _W["slide"] * float(np.hypot(v[0], v[1]))
        c += _W["bob"] * abs(float(v[2]))
    return c


def head_touch(e) -> bool:
    """True if either head geom touches the floor. `headc` charges it: the
    flat route's low half (progress 0.25-0.5) rested on the soles AND the
    head in 52 % of its states, a tripod no trained policy finished from."""
    m, d, fl = e.model, e.data, e._floor_geom
    if not hasattr(e, "_head_geoms"):
        e._head_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("head_")}
    for c in d.contact[:d.ncon]:
        g = c.geom2 if c.geom1 == fl else c.geom1 if c.geom2 == fl else -1
        if g in e._head_geoms:
            return True
    return False
_env = None
_nsub = 4


def _mk():
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    return FigurobotGetupEnv(seed=3, domain_rand=False, obs_noise=False,
                             tilt_range=(80.0, 180.0))


def _init(weights, beta=1.0, ref=None, t0=0.0):
    global _env, _nsub
    _W.update(weights)
    if ref:
        _load_ref(ref); _REF["t0"] = t0
    BETA[0] = beta
    _env = _mk()
    _nsub = int(round(0.02 / _env.model.opt.timestep))


def _setstate(e, s):
    d = e.data
    d.qpos[:], d.qvel[:], d.act[:], d.time, f = s
    e._mpc_filt = f.copy()
    mujoco.mj_forward(e.model, d)


def cost(e) -> tuple[float, bool]:
    """Distance from standing, from quantities the env defines."""
    r = e.standing_report()
    rc, sw = 0.0, 1.0
    if _REF["t"] is not None:
        q, u, z, prog, fz = _ref_at(e.data.time - _REF["t0"])
        jq = e.data.qpos[e.joint_qpos_adr]
        rc = _W["ref"] * float(np.mean((jq - q) ** 2))
        if not np.isnan(u):
            rc += _W["refup"] * (r["upright"] - u) ** 2
        if not np.isnan(z):
            rc += _W["refz"] * ((r["base_z"] - z) / 0.1) ** 2
        if not np.isnan(fz):
            rc += _W["reffz"] * (float(e.data.xmat[e.trunk_body_id][6]) - fz) ** 2
        sw = prog ** 4
    c = rc + sw * (_W["head"] * max(0.54 - r["head_z"], 0) / 0.54
         + _W["up"] * (1 - r["upright"]) / 2 + _W["gap"] * e.tuck_gap()
         + _W["apart"] * max(e.feet_apart() - 0.10, 0)
         + _W["base"] * max(0.30 - r["base_z"], 0) / 0.30) \
        + (_W["flat"] * sum(e.foot_tilt_deg()) / 90.0
         + (_W["headc"] * head_touch(e) if _W["headc"] else 0.0)
         + _W["home"] * off_home(e)
         + (_W["arms"] * np.radians(e.arm_off_deg()) if _W["arms"] else 0.0)
         + (_W["lat"] * max(LAT_M - lateral(e), 0.0) / LAT_M
            if _W["lat"] and e.data.xpos[e.trunk_body_id][2] < LAT_BELOW_Z else 0.0)
         + step_cost(e)
         - _W["stand"] * r["standing"])
    return c, bool(r["standing"])


def _ctrl_at(knots, t):
    x = t / KNOT_S
    i = min(int(x), H_KNOTS - 1)
    f = min(x - i, 1.0)
    return knots[i] + (knots[min(i + 1, H_KNOTS)] - knots[i]) * f


def _advance(e, knots, n_ctrl, nsub, score=False):
    m, d, c = e.model, e.data, 0.0
    for k in range(n_ctrl):
        tgt = np.clip(_ctrl_at(knots, k * 0.02), e._jlo, e._jhi)
        e._mpc_filt = e._mpc_filt + BETA[0] * (tgt - e._mpc_filt)
        e._write_ctrl(e._mpc_filt)
        for _ in range(nsub):
            e._motor.before_step()
            mujoco.mj_step(m, d)
        if score:
            ck, _ = cost(e)
            c += ck * (5.0 if k == n_ctrl - 1 else 1.0)
    return c


def _ev(args):
    s, knots = args
    _setstate(_env, s)
    return _advance(_env, knots, int(H_KNOTS * KNOT_S / 0.02), _nsub, score=True)


def run(seed: int, seconds: float, out: Path, weights: dict, start: str | None,
        beta: float = 1.0, real_dr: bool = False, ref: str | None = None):
    _W.update(weights)
    if ref:
        _load_ref(ref)
    BETA[0] = beta
    real = _mk()
    if real_dr:
        # The PLANT is randomised (friction, masses, gains — the env's own DR
        # draw) and the planner is not: a route that survives this is not
        # an artefact of the planner knowing the robot exactly.
        from microduck_local.robots.figurobot_env import FigurobotGetupEnv
        real = FigurobotGetupEnv(seed=seed + 7, domain_rand=True, obs_noise=False,
                                 tilt_range=(80.0, 180.0))
    real.reset(seed=seed)
    if start:
        f, tt = start.split("@")
        row = min(json.load(open(f)), key=lambda r: abs(r["t"] - float(tt)))
        real.data.qpos[:], real.data.qvel[:] = row["qpos"], row["qvel"]
        mujoco.mj_forward(real.model, real.data)
        real._write_ctrl(real.data.qpos[real.joint_qpos_adr].copy())
    nsub = int(round(0.02 / real.model.opt.timestep))
    real._mpc_filt = real.data.qpos[real.joint_qpos_adr].copy()
    free = np.array([i for i, n in enumerate(real._J) if not any(
        k in n for k in ("head", "wrist", "upper_arm", "waist", "chest_roll"))])
    nominal = np.tile(real.data.qpos[real.joint_qpos_adr].copy(), (H_KNOTS + 1, 1))
    rng, log, t0 = np.random.default_rng(seed), [], time.time()
    _REF["t0"] = real.data.time
    with Pool(4, initializer=_init, initargs=(weights, beta, ref, real.data.time)) as pool:
        for step in range(int(seconds / EXEC_S)):
            d = real.data
            if ref and _W["refpull"] > 0:
                tr = d.time - _REF["t0"]
                rk = np.array([_ref_at(tr + i * KNOT_S)[0] for i in range(H_KNOTS + 1)])
                nominal = nominal + _W["refpull"] * (rk - nominal)
            s = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.time,
                 real._mpc_filt.copy())
            cands = [nominal]
            for _ in range(NS):
                n = nominal.copy()
                n[1:, free] += rng.normal(0, SIG, (H_KNOTS, len(free)))
                cands.append(n)
            nominal = pick(cands, pool.map(_ev, [(s, c) for c in cands]))
            _advance(real, nominal, int(EXEC_S / 0.02), nsub)
            sh = EXEC_S / KNOT_S
            nominal = np.array([_ctrl_at(nominal, (i + sh) * KNOT_S) for i in range(H_KNOTS + 1)])
            nominal[-1] = nominal[-2]
            r = real.standing_report()
            c, st = cost(real)
            log.append(dict(tilt=max(real.foot_tilt_deg()), filt=real._mpc_filt.tolist(), t=round(d.time, 2), qpos=d.qpos.tolist(), qvel=d.qvel.tolist(),
                            cost=c, standing=st, base=r["base_z"], head=r["head_z"],
                            up=r["upright"], load=real.sole_load(),
                            apart=real.feet_apart(), gap=real.tuck_gap(),
                            headc=head_touch(real), home=off_home(real),
                            stag=fore_aft(real), lat=lateral(real),
                            feet_on=foot_contacts(real),
                            feet_xy=[real.data.xpos[b][:2].tolist() for b in real._foot_ids]))
            if step % 10 == 0:
                print(f"t {d.time:5.2f} cost {c:6.3f} base {r['base_z']:.3f} "
                      f"head {r['head_z']:.2f} up {r['upright']:+.2f} "
                      f"load {real.sole_load():.2f} apart {real.feet_apart():.2f} "
                      f"tilt {max(real.foot_tilt_deg()):.0f} home {np.degrees(off_home(real)):.0f}d fa {fore_aft(real):.2f} lat {lateral(real):.2f} "
                      f"stand {st} ({time.time() - t0:.0f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(out, "w"))


def bank(out: Path, specs: list[str], root: Path):
    """`file@t0-t1:p0-p1` -> rows of `file` with t in [t0, t1], progress
    spread linearly over [p0, p1]."""
    Q, V, P, S, F = [], [], [], [], []
    for spec in specs:
        f, rest = spec.split("@")
        span, prog = rest.split(":")
        t0, t1 = (float(x) for x in span.split("-"))
        p0, p1 = (float(x) for x in prog.split("-"))
        rows = [r for r in json.load(open(root / f)) if t0 - 1e-6 <= r["t"] <= t1 + 1e-6]
        for i, r in enumerate(rows):
            Q.append(r["qpos"]); V.append(r["qvel"]); F.append(r.get("filt"))
            P.append(p0 + (p1 - p0) * i / max(len(rows) - 1, 1)); S.append(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {"filt": np.array(F)} if all(f is not None for f in F) else {}
    np.savez(out, qpos=np.array(Q), qvel=np.array(V), progress=np.array(P),
             source=np.array(S), **extra)
    print(f"{len(Q)} states -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--weights", default="{}")
    ap.add_argument("--from", dest="start", default=None, metavar="FILE@T")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="EMA on the servo targets, as the env's action_filter")
    ap.add_argument("--mode", default="argmin", choices=("argmin", "mppi"))
    ap.add_argument("--knots", type=int, default=None,
                    help="plan horizon in 0.15 s knots (default 4 = 0.6 s); "
                         "the flat route's unfold takes ~1 s")
    ap.add_argument("--real-dr", action="store_true",
                    help="randomise the controlled robot, not the planner's model")
    ap.add_argument("--bank", type=Path, default=None)
    ap.add_argument("--ref", default=None, metavar="KEYFRAMES.json",
                    help="an authored route to follow (see _REF)")
    ap.add_argument("--root", type=Path, default=Path(".cache/figurobot_routes"))
    a = ap.parse_args()
    MODE[0] = a.mode
    if a.knots:
        globals()["H_KNOTS"] = a.knots   # read at fork by the Pool workers
    if a.bank:
        bank(a.bank, a.specs, a.root)
    else:
        run(a.seed, a.seconds, a.out, json.loads(a.weights), a.start, a.beta,
            a.real_dr, a.ref)


if __name__ == "__main__":
    main()
