# Closed-loop block-to-tray simulation

November 29, 2026 · [Replay and scoring in the evaluation chapter](../../../../course/evaluation.html?step=3) · [MuJoCo tool record](../../../../../../tools/mujoco/README.md)

## Learning question

What happens when the whole attempt runs as one loop, observation to command to physics and back, many times? How often does it succeed, where do failures start, and when is one success rate really higher than another?

Until this run the course had no measured end-to-end rollout. Each chapter was a separate exercise. This run is still not a robot: it is a physics simulation with a scripted controller. The section “What is simulated” below lists exactly what stands in for what.

## Reproduce the run

From the repository root:

```sh
./install.sh mujoco
.local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py
```

The second command runs 4 conditions × 200 seeds, prints the results table, writes the browser capture `topics/physical-ai/course/sim-data.js` and writes every record with its event list to the ignored `.local/physical-ai/sim-closed-loop/results.json`. Useful variants:

```sh
# one seed, printed event by event
.local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py --one 143 --speed 30
.local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py --one 5 --speed 20 --supervisor
# rewrite the nominal MJCF for inspection
.local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py --write-xml
```

[Simulation source](sim.py) · [Nominal MJCF](scene.xml) (written by `--write-xml`; the run builds the same string in code and changes only the pad friction per rollout) · [Browser capture](../../../../course/sim-data.js)

## What is simulated and what is abstracted

| Part | In this run |
| --- | --- |
| Physics | MuJoCo 3.17.0 computes the grasp, carry, every contact, friction, slip, release, falling and settling. 1 ms time step, implicit-fast integrator, elliptic friction cones, `impratio` 10, 4 `noslip` iterations. |
| Arm | **Abstracted.** A floating parallel-jaw gripper: a palm on three position-servoed slide joints (x, y, z) with gravity compensation. No arm links, joint limits, inverse kinematics or wrist rotation. The planning chapter’s reachability check is not exercised. |
| Gripper | Two pads (1.6 × 0.3 × 1.8 cm) on slide joints, mechanically coupled by an equality constraint so they close symmetrically, each pushed by a motor with a set squeeze force. |
| Servo | Every 1 ms a critically damped second-order filter (50 rad/s) smooths the piecewise-linear 100 ms waypoints. A PD servo (900 N/m position gain, 30 N·s/m velocity gain with velocity feed-forward) tracks the result. |
| Policy | **Abstracted.** A hand-written waypoint controller ticks every 100 ms. No learned model and no camera images. |
| Perception | **Abstracted.** Each tick reads one observation packet: true block and palm positions from L ms earlier plus Gaussian noise, σ = 0.10 cm per axis for the block (camera stand-in) and 0.02 cm for the palm (encoder stand-in). |
| Scene | Table plane; blue 2 cm cube, 8 g; fixture cylinder r = 1.5 cm, 4 cm tall at (6, 0) cm; tray at (12, 0) cm with a 5 × 5 cm inner floor 0.3 cm thick and 1.2 cm walls. Carry frame from `scene.js`. |

### Controller, one tick every 100 ms

1. Approach: command the palm above the observed block (absolute target, at most 1.5 cm per tick) until the observed palm is within 0.15 cm.
2. Descend to the observed block height, close with the scene’s squeeze force, wait 0.3 s.
3. Lift 2.5 cm along a smoothstep over 0.6 s. The carry clock t = 0 starts when the lift ends, matching `scene.js`.
4. Carry the block center along y = −3.3 sin(πx/12) cm, which passes 3.3 cm from the fixture center on the side away from the shoulder. The progress follows a timed profile: full speed after 0.2 s, braking to stop at the end. The palm target is the reference minus the observed block-to-palm offset, smoothed over two ticks. Both positions come from the same timestamped packet, so the offset stays consistent even when the packet is stale. The detour is 14.00 cm long.
5. Align: hold the observed block over the tray center until two consecutive observations are within 0.25 cm (at most 0.8 s).
6. Lower until the block bottom is 0.3 cm above the tray floor, open, retreat 3 cm.

### Supervisor variant

From the lift until release, it compares the observed block-to-palm offset with its value at the lift, which is averaged over three samples. The lateral axis is ignored because the coupled jaws fix it. The deviation is smoothed with a two-tick exponential average.

- Two consecutive ticks above 0.35 cm trigger a **pause**. The motion stops for 0.3 s, the squeeze force doubles to a re-squeeze, and the offset is re-referenced on the samples taken while paused.
- A deviation above 0.6 cm, or a block more than 1.2 cm from where it should be, triggers a **regrasp**. The block is set down, or found on the table if it already fell. The gripper reopens, re-centers on the observed block and closes at double force. After the lift, the carry resumes from the current point and blends back onto the detour.
- The carry continues at 60% speed after any alarm and at 40% after a second pause. A run is limited to two regrasps.

### Randomized per seed, identical across conditions

| Variable | Range (uniform) |
| --- | --- |
| Block start offset, each axis | −0.5 to 0.5 cm |
| Block start yaw | −8° to 8° |
| Pad–block sliding friction μ | 0.30 to 0.90 |
| Squeeze force per finger | 0.06 to 0.16 N |
| Carry speed factor (× condition speed) | 0.9 to 1.1 |
| Observation age L | 20 to 120 ms (whole ms) |

Seed i draws all six values from `numpy.random.default_rng(i)`. The observation noise uses a second stream, `default_rng([i, 1])`. Conditions therefore share scenes, which makes the comparison paired. The static grip margin is 2μF / (m g), the friction capacity of both pads over the block’s weight. The possible range is 0.46 to 3.67. In seeds 0–199 it spans 0.53 to 3.33, and 30 of the 200 seeds fall below 1. The squeeze forces are small because the block weighs 8 g. The margin, not the absolute force, decides whether the block stays in the pads.

### Conditions

| Id | Nominal carry speed | Supervisor |
| --- | --- | --- |
| v20 | 20 cm/s (`scene.js` nominal) | no |
| v30 | 30 cm/s | no |
| v20s | 20 cm/s | yes |
| v30s | 30 cm/s | yes |

### Scoring (ground truth, after the attempt)

The chapter’s rule applies on both table axes. **Success** requires three conditions. The controller issued the release. The block settled, with speed below 0.5 cm/s and spin below 0.1 rad/s for 0.3 s. It also rests flat on the tray floor, within 0.2 cm of floor height and tilted less than 5°, with its center within **0.5 cm of the tray center along x and along y**. A released block that settles inside the tray walls but outside that tolerance is **off target**. Other released blocks are **outside**. A block that leaves both pads for 30 ms before release and is not recovered is **dropped**. An unfinished attempt is **timeout**. Separate flags record slip of at least 0.2 cm in the grasp, contact between the fixture and the block or gripper, supervisor pauses and regrasps, and false alarms. A false alarm is an alarm raised while the true slip was below 0.1 cm. The simulator cannot add human help, so every success is unassisted in the chapter’s sense. Supervisor actions are automatic parts of the system under test.

## What actually ran

Apple M4 Max, macOS 26.1 arm64, Python 3.13.12, MuJoCo 3.17.0, NumPy 2.4.4, one process. Each condition ran 200 rollouts, 800 in total, simulating 2,976,172 physics steps of 1 ms, or 49.6 simulated minutes. Logged replays sample every 20 ms.

| Capture | Wall time | Notes |
| --- | ---: | --- |
| Development run, same code except logging fields | 63.0 s | About 47,000 steps/s per condition on an otherwise idle machine |
| Final capture, run 1 | 201.7 s | Shared the CPU with other browser work (60.6 / 38.6 / 46.3 / 56.2 s per condition) |
| Final capture, run 2, committed in `sim-data.js` | 245.2 s | Shared the CPU (87.2 / 53.2 / 45.8 / 59.0 s per condition) |

Wall times here measure the machine load, not the model. Simulated outcomes do not depend on wall time. Committed data: `sim-data.js` is 183 KB, holding 800 compact outcome rows and seven replays. The full records are in `.local/physical-ai/sim-closed-loop/results.json`, 0.7 MB, and are not committed.

The capture was run twice. Apart from the wall-clock timings, the two `sim-data.js` files were identical, which shows the rollouts are deterministic on this machine.

## Results (seeds 0–199 per condition)

| Condition | Success | Rate | Wilson 95% | Dropped | Off target / outside / timeout | Slip ≥ 0.2 cm (began mid-carry) | Fixture contact | Runs with an alarm | Pauses | Regrasps | False-alarm runs |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 cm/s | 170/200 | 85.0% | 79.4–89.3% | 30 | 0 / 0 / 0 | 32 (0) | 13 | — | — | — | — |
| 30 cm/s | 168/200 | 84.0% | 78.3–88.4% | 32 | 0 / 0 / 0 | 38 (6) | 37 | — | — | — | — |
| 20 cm/s + supervisor | 200/200 | 100.0% | 98.1–100.0% | 0 | 0 / 0 / 0 | 32 (0) | 15 | 33 | 3 | 30 | 2 |
| 30 cm/s + supervisor | 198/200 | 99.0% | 96.4–99.7% | 2 | 0 / 0 / 0 | 38 (6) | 40 | 38 | 5 | 35 | 2 |

Further measurements from `results.json`:

- **Paired comparisons.** At 20 versus 30 cm/s without the supervisor, 2 seeds succeeded only at 20 cm/s and none only at 30 cm/s. With and without the supervisor, 30 seeds succeeded only with it at each speed, and none succeeded only without it.
- **Where drops begin.** At 20 cm/s all 30 drops began during the lift, before t = 0. At 30 cm/s, 30 began during the lift and 2 began mid-carry right after the gripper hit the fixture, at t ≈ 0.35–0.37 s. With no supervisor at 20 cm/s, every dropped seed had a static grip margin below 1, at most 0.998. Every success had a margin of at least 1.055. These are the same 30 seeds whose margin is below 1.
- **Fixture clearance.** The minimum top-view gap between the fixture and the block or pads during the carry had a median of 0.26 cm at 20 cm/s and 0.14 cm at 30 cm/s. Its 10th percentile was 0.05 and −0.01 cm. Clearance was not computed for runs whose block fell before the carry. The smoothing filter and servo lag cut the curve around the fixture more at higher speed. Fixture hits caused brief impacts. The median peak palm load factor was 5.4 times weight at 20 cm/s and 9.7 at 30 cm/s, with a maximum of 15.
- **Placement.** Successful blocks settled a median 0.06–0.07 cm from the tray center, with a maximum of 0.20 cm. The 0.5 cm tolerance was never the deciding factor in this capture.
- **Supervisor timing.** For supervised runs with a true slip, the time from slip onset (0.1 cm) to the first alarm had a median of 0.36 s at both speeds. Its range was 0.28–0.44 s at 20 cm/s and 0.12–0.44 s at 30 cm/s. The delay correlated with observation age, Pearson r = 0.70 and 0.56.
- **Time cost.** The mean release time after the carry start was 1.76 s without the supervisor and 1.82 s with it at 20 cm/s. Runs with an alarm averaged 2.15 s. At 30 cm/s the values were 1.52, 1.59 and 1.85 s.

### Representative replays in `sim-data.js`

`pick_replays()` chooses them by fixed rules, always taking the lowest seed that matches. Each is logged every 20 ms with palm, finger gap, block pose, slip and contacts. Every 100 ms the log also records the controller’s observation packet and commanded waypoint.

| Replay | Rule |
| --- | --- |
| Clean success · 20 cm/s · seed 2 | Success, slip < 0.05 cm, no fixture contact, observation age 35–75 ms |
| Slip during lift, then a drop · 20 cm/s · seed 5 | Slip begins before t = 0, dropped without supervisor, supervised run succeeds |
| Same scene with the supervisor · seed 5 | The supervised run of seed 5 (drop at −1.67 s, regrasp, success) |
| Brushing the fixture at 30 cm/s · seed 143 | Fixture contact, then slip, while 20 cm/s on the same seed has no contact |
| Same scene at 20 cm/s · seed 143 | The 20 cm/s run of seed 143 (success) |
| Mid-carry pause and re-squeeze · 30 cm/s + supervisor · seed 91 | Pause caused by a true mid-carry slip (after a fixture brush), no regrasp |
| A false alarm · 20 cm/s + supervisor · seed 14 | Alarm with true slip under 0.1 cm, success |

No attempt was released off target or outside the tray, so the off-target replay rule found nothing.

## Agent observations

- The story places its slip mid-carry. In this physics the dominant slip happens at the lift, when the block’s weight first loads the pads. Carry accelerations at 20–30 cm/s raised the pad load by a few percent: in successful runs without contact, the median peak load factor was 1.06 times weight at 20 cm/s and 1.09 at 30 cm/s. Mid-carry slips appeared only after a fixture hit. For this gripper, a grip-margin check at the lift would catch most failures before the carry.
- Speed changed contact, not success. The success intervals at 20 and 30 cm/s overlap almost completely. Fixture contact rose from 13 to 37 per 200, so a placement-only score would hide a real cost, such as wear, a disturbed fixture or a knocked block.
- At N = 10 (seeds 0–9) the four conditions scored 8, 7, 10 and 9 of 10. Every pair of Wilson intervals overlaps. The supervisor’s gain separates from the baseline only at larger N. For example, at N = 200 the baseline interval tops out at 89.3% while the supervised interval starts at 98.1%.
- The supervisor’s gain is partly a force change. Its regrasp doubles the squeeze, and starting with that force would have prevented the same drops. The comparison measures the monitored system, not the value of monitoring alone.
- The progress profile is time-indexed. When the gripper hits the fixture, the commanded waypoint keeps advancing, about 4.6 cm ahead of the palm in seed 8 at 30 cm/s, while the servo pushes into the obstacle. A progress-tracking reference or a contact check would behave differently.

## Failures and limits recorded honestly

- **Two supervised failures (seeds 8 and 143 at 30 cm/s).** The block was knocked out beside the fixture, at about (5.4, −3.5) and (5.9, −3.1) cm. On the regrasp the 4.4 cm wide palm, which has no wrist rotation, came down on top of the 4 cm fixture and could not descend. The pads closed on nothing, a second alarm fired and the two-regrasp limit ended the run.
- **Tuning before the final run.** During development we inspected seeds 0–99 and made four changes. The approach switched from incremental corrections to absolute targets after stale observations caused missed grasps. The alarm threshold rose from 0.30 to 0.35 cm after a 60-seed trial produced false alarms in 8% of runs. The supervisor baseline became an average of three samples. The regrasp and resume re-plan were added. The randomization ranges and conditions were fixed before the final capture. Seeds 0–99 are therefore not held out for the supervisor’s thresholds.
- **Unvalidated against hardware.** Contact parameters (`solref` 0.004, `solimp` 0.95/0.99) and the `noslip` solver make friction nearly rigid. Without `noslip`, MuJoCo’s soft friction lets held objects creep. No physical measurement calibrates the friction, the squeeze or the servo.
- No camera images, occlusion, learned policy, arm kinematics or timing jitter. Observation age is fixed per rollout.

## Learner feedback

Pending. After scrubbing the seed 5 pair and changing N in the interval chart, which helped more in deciding whether the supervisor was worth it: the single replay or the 200-seed intervals? What would you want varied next, such as occlusion near the fixture, a learned policy in place of the scripted controller, or an arm in place of the floating gripper?
