"""DAgger a Figurobot get-up policy off the sampling MPC
(`mpc_figurobot_route.py`) — for the stretch of the route PPO cannot find.

    uv run python scripts/dagger_figurobot_route.py --student runs/fig-v4b \
        --bank .cache/figurobot_routes/mpc_bank_b3v4.npz --out runs/fig-dag1 \
        --iters 3 --episodes 10

WHY (Track 15). The controller stands from a straddle sit in this physics
from 7 of 12 tries, and 3 of 3 against a RANDOMISED plant it does not
model — so the launch is not a planner artefact. PPO with the controller's
states as a reverse curriculum learned the top of the route and stopped at
the launch (0/12 below progress 0.4 across five stages): a 0.5 s move
through states where the soles carry nothing is a needle for sigma-0.6
exploration. The Asimov get-up hit the same wall and DAgger bought it
(`distill_getup.py`). Here the expert is the controller itself, queried at
whatever state the student reaches, under the DEPLOYMENT's conditions
(domain randomisation, observation noise, action delay, the run's filter).

MEASURED NULL (2026-12-19, `fig-dag1`): 4 iterations, 4440 labels, BC mse
0.019 — and the student then rose from NO point on the route, not even
t = 2.90 where zero action rises 8/8 and its own init (`fig-v4b`) rose and
stayed 8/8. Predictive sampling picks the argmin of 40 noisy plans, so its
labels jitter from step to step; the regression learns their average, which
is no launch, and overwrites the rungs the student already had. Kept as the
measured negative and as the shape of the loop — an expert worth cloning
here must be SMOOTH (MPPI-weighted, or a trajectory optimiser), not this one.

SECOND NULL (2026-12-19, `fig-dag2`): the smooth expert, as prescribed —
`--mode mppi` (cost-weighted mean, lambda 0.2 x (median - min)), expert
labels only in the launch (`--launch-z 0.21`: not standing, pelvis below
0.21 m), and above it the label is a FROZEN copy of the student's own
action (self-distillation), so the rungs it had are not overwritten. 6
iterations, 7200 labels, BC mse 0.021. With the expert acting (p = 1.0)
7/12 episodes reached standing height; with the student acting alone
(iterations 4-5) 0/12 stood and the best pelvis was 0.25 then 0.14 m. On
the launch subgoal (soles alone, pelvis >= 0.12 m within 1.2 s, 24 bank
spawns from progress 0-0.45) it scores 3/24, the same as zero action and
`fig-v4b`. A smooth expert did not make the launch clonable: the student
cannot reproduce what a planner does from the TRUE state.

THIRD NULL (2026-12-20, `fig-flatdag1`): the expert both SMOOTH and aimed
at the FLAT-FOOTED stand (`--weights '{"head":6,"base":3,"stand":2,"flat":3,
"apart":0}' --smooth '{"ns":80,"sig":0.25,"plan_cost":20}'`, label jitter
0.029/step). 6000 labels, BC mse 0.011 — and the student stands from no band
of `flat_bank_v1`, losing its init's 4/12 at the top. Jitter was not it.

Labels are taken only while NOT standing: the controller's own balance is a
flail, and the hold is the student's (PPO's) to keep. The output is a run
directory `train.py --init-from` takes, with the student's normaliser.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpc_figurobot_route as M  # noqa: E402


def expert_targets(pool, env, nominal, rng, beta):
    """The controller's best plan from `env`'s CURRENT physics state."""
    d = env.data
    scale = np.asarray(env.robot.action_scale)
    filt_tgt = env.default_pose + scale * env._filt
    s = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.time, filt_tgt)
    free = np.array([i for i, n in enumerate(env._J) if not any(
        k in n for k in ("head", "wrist", "upper_arm", "waist", "chest_roll"))])
    cands = [nominal] + [M.perturb(nominal, free, rng) for _ in range(M.NS)]
    return M.pick(cands, pool.map(M._ev, [(s, c) for c in cands]), nominal)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--band", default="0.0,0.7")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="mppi", choices=("argmin", "mppi"))
    ap.add_argument("--launch-z", type=float, default=0.15,
                    help="the expert labels only below this pelvis height; "
                         "above it the label is the ORIGINAL student's own action")
    ap.add_argument("--weights", default='{"head": 6, "base": 3, "stand": 2}',
                    help="the expert's cost weights (JSON). The FLAT route needs "
                         '\'{"head":6,"base":3,"stand":2,"flat":3,"apart":0}\'')
    ap.add_argument("--smooth", default="{}",
                    help="mpc_figurobot_route.SMOOTH overrides plus ns/sig (JSON)")
    a = ap.parse_args()
    sm = json.loads(a.smooth)
    M.NS, M.SIG = int(sm.pop("ns", M.NS)), float(sm.pop("sig", M.SIG))
    M.SMOOTH.update(sm)

    from stable_baselines3 import PPO
    from microduck_local.robots.figurobot_env import FigurobotGetupEnv
    run = json.load(open(a.student / "run.json"))
    beta = float(run["env_kwargs"].get("action_filter", 1.0))
    model = PPO.load(str(a.student / "model.zip"), device="cpu")
    with open(a.student / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)
    mean, var, clip = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs
    norm = lambda o: np.clip((o - mean) / np.sqrt(var + 1e-8), -clip, clip).astype(np.float32)
    pol = model.policy
    import copy
    teacher = copy.deepcopy(pol).eval()
    M.MODE[0] = a.mode

    def student(o, p=None):
        p = p or pol
        with torch.no_grad():
            x = torch.as_tensor(norm(o))[None]
            f = p.extract_features(x, p.features_extractor)
            return p.action_net(p.mlp_extractor.forward_actor(f))[0].numpy()

    lo, hi = (float(x) for x in a.band.split(","))
    env = FigurobotGetupEnv(seed=a.seed, action_filter=beta, state_prob=1.0,
                            state_range=(lo, hi), state_bank=str(a.bank),
                            tilt_range=(80.0, 180.0))
    scale = np.asarray(env.robot.action_scale)
    rng = np.random.default_rng(a.seed)
    X, Y, log = [], [], []
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(4, initializer=M._init, initargs=(json.loads(a.weights), beta)) as pool:
        for it in range(a.iters):
            p_exp = [1.0, 0.7, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0][min(it, 7)]
            stood = labels = 0
            tops = []
            t0 = time.time()
            for ep in range(a.episodes):
                o, _ = env.reset(seed=a.seed * 1000 + it * 100 + ep)
                q = env.data.qpos[env.joint_qpos_adr].copy()
                nominal = np.tile(q, (M.H_KNOTS + 1, 1))
                expert_on = False
                top = 0.0
                for t in range(a.steps):
                    rep = env.standing_report()
                    top = max(top, rep["base_z"])
                    if not rep["standing"] and rep["base_z"] < a.launch_z:
                        if not expert_on:
                            q = env.data.qpos[env.joint_qpos_adr].copy()
                            nominal = np.tile(q, (M.H_KNOTS + 1, 1))
                            expert_on = True
                        nominal = expert_targets(pool, env, nominal, rng, beta)
                        tgt = np.clip(M._ctrl_at(nominal, 0.0), env._jlo, env._jhi)
                        a_star = np.clip((tgt - env.default_pose) / scale,
                                         -env._act_clip, env._act_clip).astype(np.float32)
                        X.append(o.copy()); Y.append(a_star); labels += 1
                        sh = 0.02 / M.KNOT_S
                        nominal = np.array([M._ctrl_at(nominal, (i + sh) * M.KNOT_S)
                                            for i in range(M.H_KNOTS + 1)])
                        nominal[-1] = nominal[-2]
                        act = a_star if rng.uniform() < p_exp else student(o)
                    else:
                        expert_on = False
                        X.append(o.copy()); Y.append(student(o, teacher))
                        act = student(o)
                    o, _, te, tr, info = env.step(act)
                    if te or tr:
                        break
                stood += int(env.standing_report()["standing"])
                tops.append(round(top, 3))
            # ---- fit the actor to every label so far (aggregated, DAgger)
            Xn = torch.as_tensor(np.array([norm(x) for x in X]))
            Yt = torch.as_tensor(np.array(Y))
            params = (list(pol.mlp_extractor.policy_net.parameters())
                      + list(pol.action_net.parameters()))
            opt = torch.optim.Adam(params, lr=3e-4)
            for ep in range(a.epochs):
                perm = torch.randperm(len(Xn))
                for i in range(0, len(Xn), 256):
                    b = perm[i:i + 256]
                    f = pol.extract_features(Xn[b], pol.features_extractor)
                    loss = ((pol.action_net(pol.mlp_extractor.forward_actor(f)) - Yt[b]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            rec = dict(iter=it, p_expert=p_exp, episodes=a.episodes, stood_at_end=stood,
                       labels=labels, dataset=len(X), top_base=tops, bc_mse=float(loss), wall_s=round(time.time() - t0))
            log.append(rec)
            print(json.dumps(rec), flush=True)
            model.save(str(a.out / "model.zip"))
    shutil.copy(a.student / "vecnormalize.pkl", a.out / "vecnormalize.pkl")
    run["run_name"] = a.out.name
    run["init_from"] = str(a.student)
    run["dagger"] = dict(bank=str(a.bank), band=[lo, hi], log=log)
    json.dump(run, open(a.out / "run.json", "w"), indent=1)
    np.savez(a.out / "dagger_data.npz", obs=np.array(X), act=np.array(Y))


if __name__ == "__main__":
    main()
