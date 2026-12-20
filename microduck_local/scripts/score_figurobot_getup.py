"""Score a Figurobot get-up policy beside the zero-action floor.

    uv run python scripts/score_figurobot_getup.py runs/<run> [runs/<run2> ...] \
        --episodes 24 --tilt 80,180

Every number comes from `figurobot_env.score_trace` over
`FigurobotGetupEnv.standing_report` — the ONE definition of standing on this
body (AGENTS.md: "one definition of success, in the library, called by every
scorer"). Scored with observation noise, domain randomisation and the action
delay ON, under the `dc` envelope: the deployment's conditions, not the
friendliest ones. Seeds are shared across policies, so two columns are a
PAIRED comparison (same spawns, episode for episode).

Columns:
  rises     reached a stand held >= 0.5 s at some point
  stays     standing on >= 90 % of the last 1 s (the buzzer)
  t_rise    median time to the first held stand, s
  jiggle    mean |joint speed| over the last 1 s, deg/s, standing episodes —
            a contact sheet cannot show this (AGENTS.md), so it is a column
  off-idle  mean |q - default| over the last 1 s, deg, standing episodes
  hop       share of rise frames with NOTHING on the floor (Asimov hopped)
  sat       share of joint-substeps at the speed-torque ceiling
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _policy(path: Path):
    if path is None:
        return None
    import onnxruntime as ort
    onnx = path / "policy.onnx" if path.is_dir() else path
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda obs: sess.run(None, {name: obs[None].astype(np.float32)})[0][0]


def score(policy, episodes: int, tilt, seed0: int = 1000, env_kw=None) -> dict:
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv

    env = FigurobotGetupEnv(seed=seed0, tilt_range=tilt, **(env_kw or {}))
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        qd_tail, err_tail, air, sat = [], [], 0, []
        steps = 0
        while not done:
            act = (np.zeros(env.nj, np.float32) if policy is None
                   else np.asarray(policy(obs), np.float32))
            obs, _r, te, tr, info = env.step(act)
            done = te or tr
            steps += 1
            rep = env.standing_report()
            if rep["other_contacts"] + rep["sole_contacts"] == 0:
                air += 1
            if env._motor is not None:
                sat.append(float(np.mean(env._motor.headroom() > 0.99)))
            if steps > env.max_steps - 50:
                qd_tail.append(np.abs(env._joint_vel()))
                err_tail.append(np.abs(env._joint_pos_rel()))
        g = info["getup"]
        g["jiggle"] = float(np.rad2deg(np.mean(qd_tail)))
        g["off_idle"] = float(np.rad2deg(np.mean(err_tail)))
        g["hop"] = air / steps
        g["sat"] = float(np.mean(sat)) if sat else 0.0
        g["tilt"] = env.spawn_tilt
        rows.append(g)
    up = [r for r in rows if r["stayed"]]
    t = [r["t_rise"] for r in rows if r["rose"]]
    return {
        "n": episodes,
        "rises": sum(r["rose"] for r in rows),
        "stays": sum(r["stayed"] for r in rows),
        "t_rise": float(np.median(t)) if t else float("nan"),
        "jiggle": float(np.mean([r["jiggle"] for r in up])) if up else float("nan"),
        "off_idle": float(np.mean([r["off_idle"] for r in up])) if up else float("nan"),
        "hop": float(np.mean([r["hop"] for r in rows])),
        "sat": float(np.mean([r["sat"] for r in rows])),
        "rows": rows,
    }


def fmt(name: str, s: dict) -> str:
    return (f"{name:<34} rises {s['rises']:>2}/{s['n']}  stays {s['stays']:>2}/{s['n']}"
            f"  t_rise {s['t_rise']:5.2f}s  jiggle {s['jiggle']:6.1f}deg/s"
            f"  off-idle {s['off_idle']:5.1f}deg  hop {100 * s['hop']:4.1f}%"
            f"  sat {100 * s['sat']:4.1f}%")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--tilt", default="80,180")
    ap.add_argument("--crouch", default=None, metavar="p,lo,hi[,klo,khi[,lean_lo,lean_hi]]",
                    help="also spawn from held squats with probability p, "
                         "tilted lo-hi deg (the curriculum's crouch family)")
    ap.add_argument("--filter", type=float, default=None,
                    help="action EMA weight (default: the run's run.json "
                         "action_filter, else 1.0 = off). A policy trained "
                         "behind the filter must be scored behind it")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--episode-s", type=float, default=None,
                    help="episode horizon, s (default: the env's 6 s). Printed, "
                         "because a stand scored at 10 s is not one scored at 6")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--per-episode", action="store_true")
    a = ap.parse_args(argv)
    tilt = tuple(float(x) for x in a.tilt.split(","))
    kw = {}
    if a.crouch:
        v = [float(x) for x in a.crouch.split(",")]
        kw = {"crouch_prob": v[0], "crouch_tilt": (v[1], v[2])}
        if len(v) >= 5:
            kw["crouch_knee"] = (v[3], v[4])
        if len(v) == 7:
            kw["crouch_lean"] = (v[5], v[6])
    if a.episode_s:
        kw["max_episode_s"] = a.episode_s
    print(f"horizon {a.episode_s or 6.0:.1f} s")
    print(f"tilt {tilt[0]:.0f}-{tilt[1]:.0f} deg, {a.episodes} paired episodes, "
          f"noise + DR + delay on, dc envelope{', crouch ' + a.crouch if a.crouch else ''}")
    def _filter_of(run):
        if a.filter is not None:
            return a.filter
        meta = run / "run.json" if run is not None and run.is_dir() else None
        if meta is not None and meta.is_file():
            import json
            return float(json.loads(meta.read_text())["env_kwargs"]
                         .get("action_filter", 1.0))
        return 1.0

    floor_filter = _filter_of(a.runs[0] if a.runs else None)
    if not a.no_floor:
        print(fmt(f"zero action (filter {floor_filter:g})",
                  score(None, a.episodes, tilt, a.seed,
                        {**kw, "action_filter": floor_filter})))
    for run in a.runs:
        s = score(_policy(run), a.episodes, tilt, a.seed,
                  {**kw, "action_filter": _filter_of(run)})
        print(fmt(run.name, s))
        if a.per_episode:
            for i, r in enumerate(s["rows"]):
                print(f"   ep{i:02d} tilt {r['tilt']:5.1f} rose {r['rose']!s:5} "
                      f"stayed {r['stayed']!s:5} t {r['t_rise']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
