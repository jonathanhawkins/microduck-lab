"""The Figurobot get-up FROM THE FLOOR, scored end to end: the ROUTE policy
(`--task route`) from the route's lying pose under DR, obs noise and delay,
handed at the route's end (`FigurobotRouteEnv.route_done`, flat stand) to the
finisher through `handed_off`, exactly as the lab's Duck does, to the buzzer.
Counts rises, idle finishes, lifted steps (air steps, mm), slide, leg speed.

    END=120 TAIL=100 EPS=24 uv run python scripts/score_figurobot_route.py \
        runs/fig-rt2/policy.onnx runs/fig-fin10/policy.onnx \
        .cache/figurobot_routes/lat3_dr_floor1008.json [render_prefix]

env: EPS, SEC (14), F2 (finisher filter, 0.2), RES (residual, 0.5), END, TAIL,
HAND (end|first), JIT (scramble the start joints +/- rad, then settle limp).
REST: the env's third stage (`route_rest`) -- once the finisher reaches
`idle`, zero action (the default pose, arms down) under that filter; default
the env's own, 0 = off. POLICY may be `zero` (the planner's targets alone); FINISHER may be `none`."""
import numpy as np, onnxruntime as ort, mujoco, sys, os
from microduck_local.robots.figurobot_env import FigurobotRouteEnv, FigurobotWalkEnv
pol, fin, route = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = sys.argv[4] if len(sys.argv) > 4 else None
F2 = float(os.environ.get("F2", "0.2")); EPS = int(os.environ.get("EPS", "24")); SEC = float(os.environ.get("SEC", "14"))
RES = float(os.environ.get("RES", "0.5"))
from microduck_local.robots.figurobot_env import REST_FILTER
REST = float(os.environ.get("REST", REST_FILTER))
sr = None if pol == "zero" else ort.InferenceSession(pol)
sf = None if fin == "none" else ort.InferenceSession(fin)
END = os.environ.get("END"); TAIL = int(os.environ.get("TAIL", "50"))
env = FigurobotRouteEnv(route=route, route_residual=RES, route_end=None if END is None else int(END), route_tail=TAIL, route_rest=REST, action_filter=0.3, actuator_force="dc",
                        domain_rand=True, obs_noise=True)
m, d = env.model, env.data
scale = np.asarray(env.robot.action_scale, np.float32)
def subtree(b):
    out = {b}
    for i in range(m.nbody):
        p = i
        while p and p not in out: p = m.body_parentid[p]
        if p in out: out.add(i)
    return out
feet = [subtree(b) for b in env._foot_ids]
def contact(fs):
    return any((m.geom_bodyid[c.geom1] == 0 and m.geom_bodyid[c.geom2] in fs) or (m.geom_bodyid[c.geom2] == 0 and m.geom_bodyid[c.geom1] in fs) for c in d.contact[:d.ncon])
orig_obs = env._get_obs
def fin_obs():
    env.twist_cmd[:] = 0.0
    return FigurobotWalkEnv._get_obs(env)
if OUT:
    import imageio; from PIL import Image, ImageDraw; Rr = mujoco.Renderer(m, 360, 360)
rows = []; rose = 0
for ep in range(EPS):
    env.action_filter = 0.3
    o, _ = env.reset(seed=3000 + ep, options={"family": "floor"})
    JIT = float(os.environ.get("JIT", "0"))
    if JIT > 0:     # a different landing: scramble the joints, let it settle limp, restart the clock
        jr = np.random.default_rng(9000 + ep)
        d.qpos[env.joint_qpos_adr] += jr.uniform(-JIT, JIT, env.nj)
        d.qpos[env.joint_qpos_adr] = np.clip(d.qpos[env.joint_qpos_adr], env._jlo, env._jhi)
        mujoco.mj_forward(m, d); env._settle_limp(1.0); env._prime_here(); env._res[:] = 0
        env.step_count = 0; o = env._get_obs()
    handed = False; fr = []; td = sh = 0; sl = 0.0; air = [0, 0]; z0 = [0.0, 0.0]; zmax = [0.0, 0.0]; lifts = []; qd = []; t_idle = None; t_hand = None
    prev = pp = None; filt = None; ever = False; arms = []
    for t in range(int(SEC * 50)):
        r = env.standing_report()
        ever = ever or r["standing"]
        if not handed and (env.route_done() if os.environ.get("HAND", "end") == "end" else r["standing"]):
            if sf is not None:
                handed = True; t_hand = t
                env.handed_off = True; env.action_filter = F2      # what the lab's Duck does
                o = env._get_obs()
                prev = [contact(f) for f in feet]; pp = [d.xpos[b][:2].copy() for b in env._foot_ids]
        ss = sf if handed else sr
        a = np.zeros(env.nj, np.float32) if ss is None else ss.run(None, {ss.get_inputs()[0].name: o[None].astype(np.float32)})[0][0]
        o, _, te, tr, _ = env.step(a)
        if handed: te = False
        if sf is None: te = False; tr = env.step_count >= SEC * 50
        r = env.standing_report()
        if handed:
            cur = [contact(f) for f in feet]; pc = [d.xpos[b][:2].copy() for b in env._foot_ids]
            for f in range(2):
                if cur[f] and prev[f]: sl += float(np.linalg.norm(pc[f] - pp[f]))
                fz = d.xpos[env._foot_ids[f]][2]
                if prev[f] and not cur[f]: z0[f] = fz; zmax[f] = fz
                if not cur[f]: air[f] += 1; zmax[f] = max(zmax[f], fz)
                if cur[f] and not prev[f]: td += 1; sh += air[f] < 5; lifts.append((air[f], zmax[f] - z0[f])); air[f] = 0
            prev, pp = cur, pc; qd.append(np.abs(d.qvel[6:18]).max())
            if t_idle is None and r["idle"]: t_idle = (t - t_hand) / 50
            arms.append(r["arm_off_deg"])
        if OUT and t % 2 == 0:
            cam = mujoco.MjvCamera(); cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.2]; cam.distance = 1.3; cam.azimuth = 60; cam.elevation = -8
            Rr.update_scene(d, cam); im = Image.fromarray(Rr.render()); dr = ImageDraw.Draw(im)
            dr.text((5, 5), f"t {t/50:.2f}s  base {r['base_z']:.2f} m  feet {r['feet_apart']:.2f} m  legs {r['leg_off_deg']:.0f} deg off", fill=(255, 255, 0))
            dr.text((5, 18), f"{'IDLE' if r['idle'] else ('STANDING' if r['standing'] else '')}  lifted steps {sum(1 for a_, z in lifts if z > 0.01)}", fill=(255, 255, 0))
            dr.text((5, 44), f"arms {r['arm_off_deg']:.0f} deg off default", fill=(255, 255, 0))
            dr.text((5, 31), "driver: " + ("zero action (rest pose)" if env._resting else fin.split('/')[-2] + " finisher" if handed else pol.split('/')[-2] + " route policy (learned, from the floor)"), fill=(255, 255, 0))
            fr.append(np.asarray(im))
        if te or tr: break
    rose += ever
    if sf is None:
        print(f"  ep{ep} ever stood {ever} end standing {r['standing']} row {env._row():.0f}"); rows.append((ever, r["standing"]))
        if OUT and r["standing"]:
            idx = np.linspace(0, len(fr) - 1, 10).astype(int)
            imageio.imwrite(OUT + "_sheet.png", np.concatenate([np.concatenate([fr[i] for i in idx[:5]], 1), np.concatenate([fr[i] for i in idx[5:]], 1)], 0))
            imageio.mimsave(OUT + ".mp4", fr, fps=25); print("rendered episode", ep); break
        continue
    if t_hand is None: print(f"  ep{ep} never stood (row {env._row():.0f})"); continue
    rows.append((r["standing"], r["idle"], td, sh, sl, np.degrees(np.median(qd)) if qd else 0, t_idle, r["feet_apart"], r["rest"], r["arm_off_deg"], max(arms) if arms else 0))
    print(f"  ep{ep} stood {t_hand/50:.1f}s end standing {r['standing']} idle {r['idle']} REST {r['rest']} arms {r['arm_off_deg']:.1f} deg (max {rows[-1][10]:.0f}) slide {sl*100:.0f} cm leg {rows[-1][5]:.0f} deg/s t_idle {t_idle} lifts(steps,mm) {[(a_, round(z*1000)) for a_, z in lifts][:10]}")
    if OUT and (r["rest"] if REST > 0 else r["idle"]):
        idx = np.linspace(0, len(fr) - 1, 10).astype(int)
        imageio.imwrite(OUT + "_sheet.png", np.concatenate([np.concatenate([fr[i] for i in idx[:5]], 1), np.concatenate([fr[i] for i in idx[5:]], 1)], 0))
        imageio.mimsave(OUT + ".mp4", fr, fps=25); print("rendered episode", ep); break
if sf is None:
    print(f"{pol} alone from the floor: ever stood {rose}/{EPS}, standing at {SEC:.0f}s {sum(r[1] for r in rows)}/{EPS}")
elif not OUT:
    ok = rows
    A = np.array([[x if x is not None else np.nan for x in r] for r in ok], float) if ok else np.zeros((0, 11))
    print(f"FROM THE FLOOR: rose {rose}/{EPS}; end standing {int(A[:,0].sum())}, end IDLE {int(A[:,1].sum())}/{EPS}; "
          f"end REST (idle + arms) {int(A[:,8].sum())}/{EPS}, arms med {np.median(A[:,9]) if len(A) else 0:.1f} deg; "
          f"slide med {np.median(A[:,4])*100 if len(A) else 0:.0f} cm, leg speed med {np.median(A[:,5]) if len(A) else 0:.0f} deg/s")
