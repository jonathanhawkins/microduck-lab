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


FIGUROBOT_GETUP = Behavior(
    id="figurobot_getup",
    suggest="get up off the floor",
    emoji="🛌",
    title="Get up (Figurobot FR-R1)",
    description="Stand up from wherever it fell — back, front or side — and stay up.",
    how_it_learns=(
        "It starts in a deep squat, where simply easing its joints back to "
        "its normal stance already stands it up, and learns to do that "
        "reliably; then from every squat depth and every lean up to 45 deg; "
        "then from tipping over and from lying flat. Its commands are "
        "smoothed (a 0.2 s ease) so a light robot's own exploration does not "
        "knock it over. It is paid for raising its head and turning upright — "
        "only for the CHANGE, so wriggling earns nothing — then a salary for "
        "every moment it stands on its feet alone with its head up, and "
        "charged for being airborne, and for fidgeting once it is up."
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
    curriculum=(
        CurriculumStage(
            "rise from a deep squat", 1_500_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "20,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "1.0,0,10,1.0,1.8"},
            detail="Every episode starts in a held squat, knees 1.0-1.8 rad. "
                   "Zero action eased through the filter already stands 12 "
                   "of 16 here: the anchor."),
        CurriculumStage(
            "every squat and lean", 2_000_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "20,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "1.0,0,45,0.4,1.8"},
            detail="Any squat depth, tipped up to 45 deg off its feet."),
        CurriculumStage(
            "squats and falls", 3_000_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "20,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "0.5,0,90,0.4,1.8"},
            detail="Half the episodes start falling or fallen (20-180 deg), "
                   "half crouched and tipped up to 90 deg."),
        CurriculumStage(
            "from the floor", 4_000_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.1",
             "MICRODUCK_FIGUROBOT_TILT": "80,180",
             "MICRODUCK_FIGUROBOT_CROUCH": "0.3,0,90,0.4,1.8"},
            detail="The real thing: 70 % lying flat on back, front or side, "
                   "settled limp; 30 % rehearsing the squats."),
    ),
    default_steps=10_500_000,
    episode_s=6.0,
    success_metric="rises AND is still standing at the buzzer (`score_trace`), "
                   "from flat spawns, noise + DR + delay on, dc envelope, "
                   "behind the 0.1 action EMA it trained with",
)

_register(FIGUROBOT_GETUP)
