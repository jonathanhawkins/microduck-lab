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


def _figurobot_route_done(env) -> bool:
    """Hand the ROUTE policy to the finisher when its phase has reached the
    route's end and it is standing on flat soles (`FigurobotRouteEnv.route_done`)."""
    done = getattr(env, "route_done", None)
    return bool(done is not None and done())


FIGUROBOT_ROUTE = Behavior(
    id="figurobot_route",
    # No `suggest`: its route is planned locally (`.cache/`), so a chip would
    # offer a fresh clone a run that cannot start.
    emoji="🧗",
    title="Get up from the floor (Figurobot FR-R1, route)",
    description="Stand up from lying on the floor, flat-footed, then step the "
                "feet in to the rest stand.",
    how_it_learns=(
        "A planner found a way up from the floor in this physics; replaying its "
        "commands blind falls over. The robot is told how far along that route "
        "it is (a clock), gets the planner's commands for that moment, and "
        "learns only the CORRECTION on top of them. It practises from every "
        "point of the route, a quarter of the time from the floor, and an "
        "episode ends the moment it strays from the route. Once it stands, a "
        "second policy steps its feet in to the rest stand."
    ),
    keywords=("get up from the floor", "stand up from the floor", "route", "floor rise"),
    robot="figurobot",
    trainer=("-m", "microduck_local.train", "--robot", "figurobot",
             "--task", "route", "--adaptive-kl", "0.01", "--log-std-init", "-1.0"),
    terms=(
        RewardTerm("route_pose", "paid for matching the route's joint angles", 0.5, _env_owned),
        RewardTerm("route_z", "paid for matching the route's pelvis height", 0.2, _env_owned),
        RewardTerm("route_up", "paid for matching the route's trunk tilt", 0.3, _env_owned),
        RewardTerm("stand_tail", "paid for standing at the route's end", 0.5, _env_owned),
        RewardTerm("residual", "charged for correcting more than it needs",
                   0.02, _env_owned, is_penalty=True),
    ),
    curriculum=(
        CurriculumStage(
            "follow the route, then hold the stand", 4_000_000,
            {"MICRODUCK_FIGUROBOT_FILTER": "0.3",
             "MICRODUCK_FIGUROBOT_ROUTE":
                 ".cache/figurobot_routes/lat3_dr_floor1008.json,0.5,120,100,0.4"},
            detail="Rows 0-120 of route 1008 (floor to its first flat stand), "
                   "then hold that row 2 s; floor starts land with every joint "
                   "up to 0.4 rad off the route's (fig-rt3). The planner's walk-in "
                   "after row 120 SLIDES the feet and is left to the finisher."),
    ),
    default_steps=4_000_000,
    episode_s=8.0,
    success_metric="from the floor (DR + noise + delay, dc): a flat-footed stand "
                   "still held at the end of the hold; then idle after the finisher",
    handoff_fn=_figurobot_route_done,
    # fig-fin11: fig-fin7 -> fin10 (fig-rt2's held stands) -> fin11 (+ fig-rt3's,
    # from scrambled floor starts). With fig-rt3 from the floor every rise
    # ends idle with two lifted steps: 24/24, and 21/24 with the start joints
    # scrambled +/-0.6 rad. A finisher is trained on its riser's OWN stands:
    # fig-fin10 behind fig-rt3 ends idle 1/24.
    handoff_policy="run:fig-fin11",
    handoff_filter=0.2,
    handoff_recenter=False,
)

_register(FIGUROBOT_ROUTE)
