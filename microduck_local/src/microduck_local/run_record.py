"""What a training run WAS, in the run's own directory: `record.json`.

    uv run describe-run teach-g1_imitate-g1_front_kick-25ac56-s2 \\
        --title "Front kick (G1)" \\
        --note "8/8 seeds hold 20 s, apex 0.62 m (102% of the clip)" --pick

A run's NAME is an identifier — `--init-from` addresses it, the directory is
called it, the docs quote it — so it never changes. What a PERSON reads is
this record: the lab's policy palette shows `title` on the chip and `note` in
its tooltip, and `pick` marks the one stage of a curriculum chain that
actually measured best.

This exists because of a specific failure. Three G1 imitation chains were
trained through the lab, and the panel showed five rows of
`teach-g1_imitate-g1_front_kick-<hash>-sN` with nothing to tell them apart —
while the chain's own "whole trick" button pointed at the FINAL stage, which
in that chain was the worst one (3/8 seeds surviving, against 8/8 two stages
earlier). The measurements existed; they were in a chat log and a roadmap
file, which is exactly where the person looking at the palette is not. A run
that cannot say what it is gets deleted or, worse, shipped.

`brain.json` is the same idea for the navigation brains (`describe-brain`),
but it carries their observation contract and lives under `brains/` — a walk
or task policy is not one, so this is a separate, smaller file rather than a
pretense of being one.

WRITING IT IS NOT OPTIONAL FOR A TRAINER: `train.py` writes a default record
at the end of every run (what task, which clip, which curriculum rung, what
it warm-started from) so the palette is never blank again. The parts a
machine cannot know — whether the run was any good — are left empty for a
person or an eval to fill in with `describe-run` or `write_measurement`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

RECORD_NAME = "record.json"

# Everything `describe-run` may set by hand. `measured` is written by an eval
# (write_measurement) rather than typed, so it is not in this list.
FIELDS = ("title", "description", "note", "group")


#: Env kwargs a run RECORDS that any consumer replaying its policy must apply.
#:
#: One list, in one place, because the same bug has now been found twice in two
#: different consumers and each was fixed alone:
#:
#:   * the lab previewed every Asimov get-up from the env's DEFAULT start (the
#:     `pike`, where those policies score 0/12) instead of the `fold` they were
#:     trained from (12/12, held 7.76 s) — so loading the stages showed nothing
#:     working;
#:   * `render-rollout`, the tool this repo's own doctrine points at ("render it
#:     and look"), built every non-duck env with defaults and ignored the run
#:     entirely. Its docstring already records ONE instance of this being caught
#:     — a G1 kick that held 5/5 in training and 1/5 in a render, "so the render
#:     disagreed with the evaluation and the render was wrong" — and the single
#:     flag was fixed rather than the rule.
#:
#: Training-only knobs are deliberately NOT here: `domain_rand`, `obs_noise` and
#: `random_yaw` make a replay irreproducible, and a look should show the clean
#: motion. Everything else is part of the CONDITIONS the policy learned under,
#: and replaying without them measures a different robot.
REPLAY_KWARGS = (
    "task", "clip_name", "max_episode_s",
    # Asimov's get-up
    "start_phase", "getup_label", "getup_blend", "getup_assist",
    "track_tol", "ref_speed", "history", "force_lag", "free",
    # ...and the five added on 2026-10-06, which were missing from this list
    # for a day. `action_clip` and `start_rung` change the DYNAMICS and the
    # reset distribution: a replay of a 13.0-clip run at the body's inherited
    # 4.0 cannot command 2/3 of the motion, and a replay of a rung-started run
    # from the floor is a different task. The three reward weights do not move
    # the robot, but they decide what a score MEANS, so a verifier that reports
    # a reward budget needs them too.
    "action_clip", "start_rung", "arm_push", "arm_effort", "head_up",
    # ...and the nine added on 2026-10-09, after `prologue` — a SCRIPTED
    # push-up that drives the first 1.56 s of an episode — was recorded by
    # the trainer and dropped by every replay, so the lab and `render-rollout`
    # would have shown a prologue run doing something the trainer never did.
    # `max_span` and `launch_span` TERMINATE and `fall_depth` picks the reset
    # distribution; the five weights do not move the robot but decide what a
    # score means. `test_a_recorded_knob_is_a_REPLAYED_knob` fails the build
    # on the next one that is neither replayed nor deliberately excluded.
    "prologue", "max_span", "launch_span", "fall_depth", "clip_file",
    "span_cost", "span_target", "tuck_pay", "rotate_pay", "roll_pay",
    "fell_cut", "push_every", "rise_vel_cost", "ground_cost",
    "balance_cost", "home_pay", "limit_cost", "push_bw", "calm_cost",
    "joint_vel_cost", "over_clip_cost",
    "swing_pay", "handoff_pay",
    # THE THREE SCAFFOLDING KNOBS, added 2026-10-15. Recording them is only
    # half the loop — this list is the other half, and it is the half that
    # bit: `scripts/score_gap_chain.py` and `getup_acceptance.py` rebuild
    # eval envs from `replay_kwargs`, so while `getup_attitude` was missing
    # here every score of a run that trained WITH the attitude scaffold was a
    # score of a robot without it, and the runs had to be re-scored by setting
    # `MICRODUCK_ASIMOV_GETUP_ATTITUDE` in the shell by hand.
    "getup_attitude", "fold_pay", "arm_unload", "arrival",
    # The span charge's AXIS and BAND. Recorded by the trainer and
    # dropped by every replay until 2026-10-19, so a run trained with a
    # fore-aft charge inside a pelvis band was re-scored with the
    # conflated span and no band — a different experiment.
    "span_axis", "span_band", "cut_back", "arm_work", "tuck_work", "tuck2", "rotate_work", "rise_work",
    # ...and THE ACTUATOR, added 2026-10-13. It belongs in this list more
    # plainly than anything above it: `actuator_force="dc"` clamps every
    # joint inside its published speed-torque envelope, so replaying a dc run
    # under the default "xml" hands the policy a robot with up to 3x the
    # torque it trained against, at every speed it actually uses. That is not
    # a preview of the run; it is a different machine, and the symptom would
    # be a get-up that looks BETTER in the lab than it is.
    "actuator_force",
    # MOSS / MARS rungs and variants
    "pick_rung", "approach_rung", "stow_rung", "prop", "arm_camera_mount",
    "base_lock", "publish_size", "publish_attitude",
    # FIGUROBOT, added 2026-12-21. `action_filter` is the DYNAMICS (the riser
    # trained at 0.3 and jitters 18 deg/s behind any other), and the rest are
    # the reset distribution: without them the lab started `fig-nh8` from the
    # env's default floor spawns, which no Figurobot policy rises from.
    "action_filter", "tilt_range", "crouch_prob", "crouch_tilt",
    "crouch_knee", "state_prob", "state_range", "state_bank",
    "route", "route_residual", "route_end", "route_tail", "route_jitter",
    "route_rest", "route_style", "route_lead",
)


def replay_kwargs(run_dir: Path) -> dict[str, Any]:
    """The recorded kwargs a replay of this run's policy must be built with.

    Accepts a run directory or any path inside one, the way
    `moss_env.obs_env_kwargs` does — callers usually hold `…/policy.onnx`.
    Returns `{}` for a run that recorded nothing, which is the old behaviour
    and the safe one.
    """
    import json as _json

    p = Path(run_dir)
    for cand in (p, p.parent, p.parent.parent):
        meta = cand / "run.json"
        if not meta.is_file():
            continue
        try:
            rj = _json.loads(meta.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(rj, dict):
            return {}
        ekw = rj.get("env_kwargs")
        ekw = ekw if isinstance(ekw, dict) else {}
        out = {k: ekw[k] for k in REPLAY_KWARGS if k in ekw}
        # A SHIPPED run carries its motion beside it, by bare name: the path it
        # trained from is one machine's.
        if isinstance(out.get("route"), str) and (cand / out["route"]).is_file():
            out["route"] = str((cand / out["route"]).resolve())
        task = rj.get("task")
        if task:
            out.setdefault("task", str(task))
        return out
    return {}


def record_path(run_dir: Path) -> Path:
    return Path(run_dir) / RECORD_NAME


def read_record(run_dir: Path) -> dict[str, Any]:
    """The run's record, or {} when it has none or the file is unreadable.

    Unreadable is not fatal on purpose: this is a LABEL. A half-written or
    hand-edited record must never stop the palette from listing the policy
    it belongs to (the same reasoning as `load_clips` skipping a bad clip).
    """
    try:
        data = json.loads(record_path(run_dir).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_record(run_dir: Path, **fields: Any) -> dict[str, Any]:
    """Merge `fields` into the run's record and write it atomically.

    A None value leaves that field alone; `write_record(d, note=None)` is a
    no-op, and `write_record(d, note="")` clears it. Atomic because the lab
    polls `discover_policies` on a timer and a half-written file read at the
    wrong instant would blank a row (see the atomic-write rule in AGENTS.md).
    """
    run_dir = Path(run_dir)
    meta = read_record(run_dir)
    for key, value in fields.items():
        if value is not None:
            meta[key] = value
    path = record_path(run_dir)
    fd, tmp = tempfile.mkstemp(dir=str(run_dir), prefix=RECORD_NAME + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(meta, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return meta


def write_measurement(run_dir: Path, tool: str, numbers: dict[str, Any],
                      note: str | None = None, pick: bool | None = None) -> dict[str, Any]:
    """Record what an evaluation measured, and optionally make this the pick.

    `tool` names the script so the number can be reproduced ("eval_imitate.py
    --seeds 8"); a later run of the same tool REPLACES its entry rather than
    appending, because the honest current reading is the last one taken —
    a growing list of stale numbers is how a run ends up quoted at its best
    ever rather than its present.
    """
    meta = read_record(run_dir)
    measured = dict(meta.get("measured") or {})
    measured[tool] = numbers
    return write_record(run_dir, measured=measured, note=note, pick=pick)


def read_label(run_dir: Path) -> dict[str, Any]:
    """What the POLICY PALETTE should show for this run: title, note, pick.

    Two sources, because two trainers write two files. `record.json` is this
    module's and wins. A duck trick run has no run.json at all — it carries
    `behavior.json`, which has had `title`/`description` fields since the
    teach panel existed but was only ever read by the /train page, so 647
    trick runs sat in the palette as bare directory names while their titles
    were on disk the whole time. Reading both here is what makes the palette
    show everything that has ever been named.
    """
    rec = read_record(run_dir)
    out = {k: rec[k] for k in ("title", "note", "pick") if rec.get(k)}
    if out.get("title"):
        return out
    try:
        beh = json.loads((Path(run_dir) / "behavior.json").read_text())
    except (OSError, ValueError):
        return out
    if not isinstance(beh, dict):
        return out
    title = beh.get("title")
    if not title and beh.get("behavior"):
        clip = beh.get("clip")
        title = f"{beh['behavior']}" + (f" · “{clip}”" if clip else "")
    if title:
        out["title"] = str(title)
    return out


def _contract_id(run_json: dict[str, Any], robot: str) -> str | None:
    """The policy contract this run speaks, by id — or None.

    `run.json`'s own `"contract"` first, because the trainer wrote it from
    the body a moment earlier and reading it costs nothing. The registry is
    the fallback, for a record written from an OLD run.json
    (`describe-run --backfill`) that records only a robot name.

    Never raises, and never guesses. A body whose assets are absent cannot
    be loaded (`registry.get` raises with the fetch command) — and a LABEL
    must not be able to take down the run it labels, which is this module's
    rule from its first line (`read_record` swallowing a corrupt file for
    the same reason). A record with no `contract_id` reads as "not
    recorded", which is exactly what every run before this key says too.
    """
    declared = run_json.get("contract")
    if isinstance(declared, dict) and declared.get("id"):
        return str(declared["id"])
    try:
        from .robots import registry
        return str(registry.get(robot).contract().id)
    except Exception:
        return None


def default_record(run_name: str, run_json: dict[str, Any],
                   behavior_title: str | None = None,
                   stage_env: dict[str, str] | None = None) -> dict[str, Any]:
    """The record a TRAINER writes with no human involved.

    Everything here is a fact the trainer already has — never a judgement
    about how the run went. The title is what the lab called the job, which
    is what the person watching it saw; the description says what was
    trained, on which body, against which clip, from which parent, and at
    which curriculum rung, because those are the four things that make one
    hash in a list of hashes different from the next one.
    """
    robot = str(run_json.get("robot") or "microduck")
    task = str(run_json.get("task") or "walk")
    contract_id = _contract_id(run_json, robot)
    kw = run_json.get("env_kwargs") or {}
    clip = kw.get("clip_name") or run_json.get("clip")
    title = behavior_title or (f"{task} ({robot})" if robot != "microduck" else task)
    # The lab's own job title already names the clip ("Perform “x”"), so
    # appending it there produced `Perform “x” · “x”`.
    if clip and str(clip) not in title:
        title = f"{title} · “{clip}”"
    bits = [f"{task} on the {robot}"]
    if clip:
        bits.append(f"tracking the clip “{clip}”")
    init = run_json.get("init_from")
    if init:
        bits.append(f"warm-started from {Path(str(init)).name}")
    # The clip is reported on its own line above; it is not a curriculum rung.
    rungs = {k: v for k, v in (stage_env or {}).items()
             if k.startswith("MICRODUCK_") and k != "MICRODUCK_CLIP"}
    if rungs:
        bits.append("curriculum rung " + ", ".join(f"{k}={v}" for k, v in sorted(rungs.items())))
    bits.append(f"{int(run_json.get('steps') or 0):,} steps")
    return {
        "title": title,
        "description": "; ".join(bits) + ".",
        "run_name": run_name,
        "robot": robot,
        # The contract ID ONLY, where `run.json` carries the whole record
        # (`robots/policy_contract.py`). Two files, two audiences: `run.json`
        # is what the exporter and the lab read, and this is what a PERSON
        # reads — the id is the part that is legible in a palette tooltip,
        # and a slot table there would be noise. Absent (None) rather than
        # guessed when the body cannot be loaded — see `_contract_id`.
        "contract_id": contract_id,
        "task": task,
        "clip": clip,
        "init_from": Path(str(init)).name if init else None,
        "stage_env": rungs or None,
        # Deliberately absent until something measures it: `note`, `pick`,
        # `measured`. A trainer does not get to say its own run was good.
    }


# The snapshot artefacts a trainer writes atomically. ONE list, shared by the
# writers and the sweeper below — when two copies of a name list drift apart,
# the sweep silently stops covering one and nothing fails.
SNAPSHOT_TMPS = ("live.onnx.tmp", "model.tmp", "vecnormalize.pkl.tmp")


def sweep_snapshot_tmps(run_dir: Path) -> list[str]:
    """Remove a DEAD trainer's half-written snapshot temps; return what went.

    `_snapshot` writes each artefact to a temp name and `os.replace`s it, so a
    trainer killed between the two leaves the temp behind. `POST /teach/stop`
    SIGTERMs the trainer, and **Python runs no cleanup on SIGTERM** — not
    `finally`, not `except`, not `atexit` — so the writer cannot tidy up after
    itself however it is written. Measured 2026-10-06: stopping one stage left
    `runs/teach-asimov_getup-07942a-s4/model.tmp`, 5,018,382 bytes, with no
    `model.zip` beside it, and every stopped job would leave one.

    Only the three fixed names in `SNAPSHOT_TMPS`. A `*.tmp` glob would be a
    race: `write_record` makes its temp with `tempfile.mkstemp`, so the name
    carries a random infix and ANOTHER process may be writing one this
    instant.

    Call it only once the writer is gone — the caller owns that question.
    """
    gone: list[str] = []
    for name in SNAPSHOT_TMPS:
        p = run_dir / name
        try:
            if p.is_file():
                p.unlink()
                gone.append(name)
        except OSError:
            # A permission problem, or a writer that is not as dead as the
            # caller thought. Leaving a stale temp costs disk; deleting one
            # out from under a live save costs the checkpoint.
            pass
    return gone
