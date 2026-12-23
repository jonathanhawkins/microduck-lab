# figurobot_getup: the FR-R1 gets up like a person

`policy.onnx` is `fig-mo12`, the policy in the README's clip. Play it:

```bash
# from microduck_local/
uv run fetch-robot figurobot                      # the robot's model, once
uv run duck-lab --fresh policies/figurobot_getup    # with duck-viewer: localhost:63317
```

- **`route.json`** is the motion it corrects, and the policy does nothing useful
  without it: clip 139_16 of the CMU motion capture database (mocap.cs.cmu.edu),
  retargeted to this body by `scripts/retarget_figurobot_mocap.py`.
- **`run.json`** holds the settings it trained and must be replayed with.

90-obs / 27-action, normalizer baked in. From lying face down, 24 episodes with
randomised physics, sensor noise and delay: 24/24 stand and end at rest, 23/24
with the starting joints scrambled +/-0.3 rad.

Limits: simulation only, nothing here has run on an FR-R1. One motion, from one
face-down pose. The ONNX is only the correction: the env adds the motion's
targets, sent 3 rows early, and fades the correction out over the end of the
rise (`FigurobotRouteEnv.step`). A runner on hardware would have to do the same.
Trained as a chain of three runs, 13M steps; see Track 15 of `docs/roadmap.md`.
