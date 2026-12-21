"""Teachable tasks for Figurobot FR-R1 — the small humanoid's get-up.

Shaped like `asimov_tasks.py`: the reward lives in an env subclass
(`robots/figurobot_env.FigurobotGetupEnv`) and `train-walk --robot figurobot
--task getup` runs it, so the `terms` below are the rows the 🎓 panel SHOWS.
The recipe, and which Asimov / Microduck lesson each part carries, is in
that module's docstring.
"""

from .core import *  # noqa: F401,F403 — the package's namespace cascade
from .core import Behavior, CurriculumStage, RewardTerm, _register


def _env_owned(env):  # noqa: ARG001 — the env owns the reward
    """Placeholder: Figurobot rewards live in the env, not in this library."""
    return 0.0


def _figurobot_first_stand(env) -> bool:
    """Hand the riser to the FINISHER the moment it first stands.

    Not at 0.20 m and not once calm: the riser's own upright phase is the
    stutter (legs at 160-220 deg/s, soles scrubbing 43-75 cm), and the
    finisher (`fig-fin7`) was trained from exactly these first-stand states.
    Privileged (`standing_report` reads contacts and trunk height); a robot
    would need a switch built from its own observation, as the Asimov's is.
    """
    rep = getattr(env, "standing_report", None)
    return bool(rep is not None and rep()["standing"])


FIGUROBOT_GETUP = Behavior(
    id="figurobot_getup",
    suggest="get up off the floor",
    emoji="🛌",
    title="Get up (Figurobot FR-R1)",
    description="Stand up from wherever it fell — back, front or side — and stay up.",
    how_it_learns=(
        "It starts in a deep squat, where simply easing its joints back to "
        "its normal stance already stands it up, and learns to do that "
        "reliably; then from squats leaning further and further forward; "
        "then from lying flat. Its commands are smoothed (a 0.2 s ease) so a "
        "light robot's own exploration does not knock it over. It is paid "
        "for raising its head and turning upright — only for the CHANGE, so "
        "wriggling earns nothing — then a salary for every moment it stands "
        "on its feet alone with its head up. From the floor it currently "
        "learns to sit up, not to stand: see Track 15 in docs/roadmap.md."
    ),
    keywords=("get up", "get up off the floor", "stand up", "get back up",
              "recover", "fallen over", "pick itself up", "getup"),
    robot="figurobot",
    # --adaptive-kl: rsl_rl's schedule. Without it every run on this body
    # read a per-update KL of 0.3-2000 and the mean action ran away.
    trainer=("-m", "microduck_local.train", "--robot", "figurobot",
             "--task", "getup", "--adaptive-kl", "0.01"),
    terms=(
        RewardTerm("rise", "paid as its head rises, charged as it sinks", 20.0, _env_owned),
        RewardTerm("rotate", "paid as its chest turns upright, charged as it tips", 10.0, _env_owned),
        RewardTerm("stand", "a salary for standing on its feet alone, head up", 1.0, _env_owned),
        RewardTerm("home", "settling into its normal stance once up", 0.5, _env_owned),
        RewardTerm("joint_vel_penalty", "charged for fidgeting once it is up",
                   0.01, _env_owned, is_penalty=True),
        RewardTerm("action_rate_penalty", "charged for twitchy commands",
                   0.005, _env_owned, is_penalty=True),
        RewardTerm("over_clip_penalty", "charged for commands past what the servos can be sent",
                   1.0, _env_owned, is_penalty=True),
        RewardTerm("flight_penalty", "charged for every moment nothing touches the floor",
                   1.0, _env_owned, is_penalty=True),
    ),
    # The recipe that MEASURED best (Track 15). Two designs were nulls and are
    # not here: squats tipped 0-45 deg (a squat tipped even 10 deg ends lying
    # flat — no intermediate states) and hands-and-feet pikes (0/16 at every
    # lean >= 0.9, the same as doing nothing). From the floor this sits up
    # and stops: standing up from the floor is OPEN on this body.
    curriculum=(
        CurriculumStage(
            "rise from a deep squat", 1_500_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "20,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "1.0,0,10,1.0,1.8"},
            detail="Every episode starts in a held squat, knees 1.0-1.8 rad. "
                   "Easing back to the stance already stands 13 of 16 from "
                   "the deepest band: the anchor."),
        CurriculumStage(
            "lean further out", 1_500_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "80,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "1.0,0,0,1.5,1.8,0.3,1.2"},
            detail="Deep squats leaning 0.3-1.2 rad forward. Doing nothing "
                   "stands 15/16, 2/16 and 0/16 as the lean grows."),
        CurriculumStage(
            "from the floor", 5_000_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "80,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "0.3,0,5,1.0,1.8"},
            detail="70 % lying flat (settled limp), 30 % rehearsing squats. "
                   "Measured: it learns to SIT UP from any side, not to stand."),
    ),
    default_steps=8_000_000,
    episode_s=6.0,
    success_metric="rises AND is still standing at the buzzer (`score_trace`), "
                   "from flat spawns, noise + DR + delay on, dc envelope, "
                   "behind the 0.1 action EMA it trained with",
    # The finish (Track 15, "The stutter"): a separate policy steps the feet
    # under the robot and holds the rest stand at ~1 deg/s. It was trained
    # behind a 0.2 filter; under the riser's 0.3 it jitters at 18 deg/s.
    handoff_fn=_figurobot_first_stand,
    handoff_policy="run:fig-fin7",
    handoff_filter=0.2,
    handoff_recenter=False,
)

_register(FIGUROBOT_GETUP)
