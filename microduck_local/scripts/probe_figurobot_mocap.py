"""Does the mocap get-up MOVE like the person? Tracking, steps, slide, jerkiness.

    uv run python scripts/probe_figurobot_mocap.py runs/fig-mo1/policy.onnx \
        .cache/figurobot_routes/mocap_140_01.json zero [render_prefix]

After the route, the third argument drives: `zero` (default pose, eased in at
the rest filter), `hold` (the route policy keeps its last row) or a finisher
.onnx. env: EPS (24), SEC (8), JIT (0), AZ (camera azimuth, 60), LEAD (rows of
feed-forward lead: the run's own `route_lead`, 0)."""
import os
import sys

import mujoco
import numpy as np
import onnxruntime as ort

from microduck_local.robots.figurobot_env import REST_FILTER, FigurobotRouteEnv

pol, route, after = sys.argv[1:4]
OUT = sys.argv[4] if len(sys.argv) > 4 else None
E = lambda k, v: float(os.environ.get(k, v))
env = FigurobotRouteEnv(route=route, route_lead=E("LEAD", 0), route_tail=75, route_style=E("STYLE", 2), route_jitter=E("JIT", 0),
                        actuator_force="dc", domain_rand=True, obs_noise=True)
m, d = env.model, env.data
sp = ort.InferenceSession(pol)
sf = ort.InferenceSession(after) if after.endswith(".onnx") else None
soles = [m.geom(f"{s}_sole").id for s in "lr"]
sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def low(g):
    return float((d.geom_xpos[g] + (sg * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())


def flat(g):
    """Every corner of the sole's underside near the floor."""
    c = d.geom_xpos[g] + (sg * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
    return np.sort(c[:, 2])[3] < 0.006


if OUT:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    R = mujoco.Renderer(m, 480, 480)
rows = []
for ep in range(int(E("EPS", 24)) if not OUT else 1):
    env.action_filter = 0.3
    o, _ = env.reset(seed=3000 + ep, options={"family": "floor"})
    handed, fr, err, spd, jerk, slide, post = False, [], [], [], [], [0., 0.], 0.
    steps, prev, pv, peak, t_up = [], None, None, [0., 0.], None
    for t in range(int(E("SEC", 8) * 50)):
        if not handed and after != "hold" and env.route_done():
            handed, env.handed_off = True, True
            env.action_filter = 0.2 if sf else REST_FILTER
            o = env._get_obs()
        s = sf if handed else sp
        a = np.zeros(env.nj, np.float32) if s is None else s.run(None, {s.get_inputs()[0].name: o[None].astype(np.float32)})[0][0]
        o, _, te, tr, _ = env.step(a)
        r = env.standing_report()
        if not handed and env._row() < env._rows - 1:
            err.append(np.sqrt(env._deviation()[0]))
        v = d.qvel[6:].copy()
        spd.append(np.abs(v).max())
        if pv is not None:
            jerk.append(np.sqrt(np.mean((v - pv) ** 2)) / 0.02)
        pv = v
        if t_up is None and r["standing"]:
            t_up = t / 50
        h = [low(g) for g in soles]
        now = [(flat(g), d.geom_xpos[g][:2].copy()) for g in soles]
        for k in range(2):
            if not now[k][0]:
                peak[k] = max(peak[k], h[k])
            if prev and now[k][0] and prev[k][0]:
                q = np.linalg.norm(now[k][1] - prev[k][1])
                slide[k] += q
                post += q if handed else 0
            if prev and now[k][0] and not prev[k][0]:
                steps.append((t / 50, "LR"[k], round(peak[k] * 1e3)))
                peak[k] = 0.
        prev = now
        if OUT:
            c = mujoco.MjvCamera()
            c.lookat[:] = [d.qpos[0], d.qpos[1], .22]
            c.distance, c.azimuth, c.elevation = 1.25, E("AZ", 60), -8
            R.update_scene(d, c)
            fr.append(R.render().copy())
        if (te and not handed and env._row() < env._rows - 1) or (handed and te):
            break
    r = env.standing_report()
    rows.append((r["standing"], r["rest"], np.degrees(np.mean(err)), np.degrees(np.max(spd)), np.mean(jerk), slide[0] + slide[1], post, np.degrees(np.mean(spd[-50:]))))
    if ep < 4 or not r["rest"]:
        print(f"  ep{ep} up {t_up}s rest {r['rest']} track {rows[-1][2]:.1f} deg, flat-foot slide L {slide[0]*100:.1f} R {slide[1]*100:.1f} cm (after the route {post*100:.1f}), foot plants (s, foot, peak mm) {steps}")
A = np.array(rows, float)
print(f"after={after}: standing {int(A[:,0].sum())}/{len(A)} REST {int(A[:,1].sum())}/{len(A)}; off the person's pose {A[:,2].mean():.1f} deg rms; "
      f"joint accel {A[:,4].mean():.0f} rad/s2; slide {np.median(A[:,5])*100:.1f} cm total, {np.median(A[:,6])*100:.1f} after the route; final second {np.median(A[:,7]):.1f} deg/s")
if OUT:
    imageio.mimsave(OUT + ".mp4", fr, fps=50, macro_block_size=1)
    idx = np.linspace(0, 4.6 * 50, 20).astype(int)
    cells = []
    for i in idx:
        im = Image.fromarray(fr[i]).resize((320, 320))
        ImageDraw.Draw(im).text((5, 5), f"{i/50:.2f}s", fill=(255, 255, 0))
        cells.append(np.asarray(im))
    imageio.imwrite(OUT + ".png", np.concatenate([np.concatenate(cells[k:k + 5], 1) for k in range(0, 20, 5)], 0))
