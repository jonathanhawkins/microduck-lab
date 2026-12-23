"""Price the do-nothing policy on the Figurobot's squat family, by depth.

    uv run python scripts/probe_figurobot_crouch.py [--episodes 16]

The get-up curriculum's first rung is only an ANCHOR if something already
succeeds there (AGENTS.md: "before choosing a start distribution, score the
do-nothing policy ON IT"). This prints, per knee-depth band, how often zero
action stands up from a held squat — snapping the servo targets straight to
the stance (filter 1.0) and easing them there through the env's action EMA
(filter 0.1). Noise, domain randomisation and the action delay are ON.

What it said on 2026-12-19 (16 episodes, tilt 0-10 deg, arms truly
forward — after the `crouch_pose` arm-sign fix):

    knee      standing at start   snap rises/stays   eased (0.1) rises/stays
    0.4-0.8          6                 5 / 2               5 / 2
    0.8-1.2          4                 1 / 1               1 / 0
    1.2-1.5          6                 9 / 6               9 / 8
    1.5-1.8          0                 8 / 5              13 / 13

The deep band is the anchor: nothing there STARTS standing, and the eased
do-nothing policy stands from 13 of 16.
`t_rise 0.00` in `score_figurobot_getup.py` is the tell that a "rise" was the
starting pose being counted: only the deep band is a squat that has to be
RISEN from, and only the eased controller does it.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def stands(knee, beta, episodes, tilt=(0.0, 10.0), seed0=300):
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv

    env = FigurobotGetupEnv(seed=7, crouch_prob=1.0, crouch_tilt=tilt,
                            crouch_knee=knee, action_filter=beta)
    rises = stays = started = 0
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        started += env.standing_report()["standing"]
        done = False
        while not done:
            _o, _r, te, tr, info = env.step(np.zeros(env.nj, np.float32))
            done = te or tr
        rises += info["getup"]["rose"]
        stays += info["getup"]["stayed"]
    return started, rises, stays


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", type=int, default=16)
    a = ap.parse_args(argv)
    n = a.episodes
    for knee in [(0.4, 0.8), (0.8, 1.2), (1.2, 1.5), (1.5, 1.8)]:
        for beta in (1.0, 0.1):
            s, r, st = stands(knee, beta, n)
            print(f"knee {knee[0]:.1f}-{knee[1]:.1f}  filter {beta:<4}  standing at "
                  f"start {s:>2}/{n}  rises {r:>2}/{n}  stays {st:>2}/{n}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
