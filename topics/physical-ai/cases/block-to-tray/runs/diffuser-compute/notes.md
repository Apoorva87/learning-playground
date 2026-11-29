# Diffuser-style tabletop planner

November 29, 2026 · [Interactive chapter](../../../../course/diffuser.html) · [PyTorch Profiler guide](../../../../../../tools/pytorch-profiler/index.html)

## Learning question

How can a model plan both states and actions, how do endpoint conditions and reward guidance change its samples, and what computation occurs before the robot can take one action?

## Reproduce the run

From the repository root, run these commands. The second command trains the tiny model, records the intermediate states and writes the capture next to its source.

```sh
./install.sh pytorch-profiler
.local/tools/pytorch-profiler/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/diffuser-compute/replay.py
```

[Runnable source](replay.py) · [Captured trajectories, measurements and tensor shapes](capture.js)

The local model follows the convolutional blocks and sampler structure of Janner et al., commit `7ea422860cc0106e5ca5949d980f04b799d5462c`. It has widths 8, 16 and 32, GroupNorm with four groups, a sinusoidal diffusion-step embedding, and direct clean-trajectory regression. Both downsampling transitions and both upsampling transitions use strided convolutions. Skip features are concatenated at the two matching decoder resolutions. The training and model capacities differ from the published benchmark. [Temporal U-Net source](https://github.com/jannerm/diffuser/blob/7ea422860cc0106e5ca5949d980f04b799d5462c/diffuser/models/temporal.py) · [Reference locomotion configuration](https://github.com/jannerm/diffuser/blob/7ea422860cc0106e5ca5949d980f04b799d5462c/config/locomotion.py).

## Inputs and conditions

Training used 512 analytically generated trajectories at 16 robot-time slots, starting at (0,0) cm and ending at (12,0) cm. Signed amplitudes chosen independently per demonstration generate detours above or below the fixture. Each row contains the next horizontal and lateral displacement in centimeters and the two current position coordinates. The last displacement is zero in the demonstrations. The network receives normalized x as (x − 6)/6 and y as y/4, and learns the actions in centimeters. The viewer converts positions back to centimeters.

The training seed was 27, batch size 16, update count 560 and Adam learning rate 0.0015. Each example receives one of 16 cosine-schedule diffusion indices. The two position endpoints are pinned in training and sampling. Training uses equally weighted squared reconstruction error on the resulting table. The 63,812-parameter model fit these synthetic trajectories locally. No upstream trained weights or physical hardware recordings were used.

For each sampling seed (13 and 0), guided and unguided runs share the same initial noise and noise draws. The optional analytic guide rewards the normalized y position, weighted by sin²(πt/15). It applies one gradient update of size 0.85 times the reverse variance. The released planner can instead use a trained return model. The fixture is a fixed 1.5 cm exclusion disk around (6,0), and the viewer computes clearance over all 15 straight path segments.

## What actually ran

Apple M4 Max, macOS 26.1 arm64, PyTorch 2.11.0, float32, one PyTorch CPU thread. The 560 updates took 3.963 s. Mean training loss across the first and last 20 batches was 0.3119 and 0.0340. Timings are specific to this local capture.

| Operation | Repetitions | Median wall time |
| --- | ---: | ---: |
| One U-Net forward, batch 1 | 50 | 0.435 ms |
| 16-step sample | 15 | 7.568 ms |
| 16-step sample with analytic guidance | 15 | 8.071 ms |

Three warmup calls preceded each measurement. Separate profiler instrumentation recorded 20 additional batch-one forwards with operator shapes. The saved capture includes regional inclusive CPU times, leading operator self times and actual input/output shapes collected by hooks. For example, the first decoder pair received [1, 64, 4] and emitted [1, 16, 4]. The CPU trace showed 700 convolution dispatcher calls across 20 forwards. The chapter visualizes the wall-clock and instrumented measurements separately.

## Agent observations

With seed 13, row 8 of the final unguided plan was at (6.4902, −2.8808) cm. With the guide it was at (6.1026, 2.8112) cm. The two paths cleared the exclusion disk by approximately 1.350 and 0.937 cm. Seed 0 followed the upper lane in both conditions. All 68 captured frames retained their pinned endpoints.

The final unguided seed-13 plan proposed first action (0.6975, −0.1050) cm, while its first two positions implied displacement (1.1388, −0.2549) cm. A centerline passing a geometry check still leaves consistency of the sampled state/action sequence and feasibility on an articulated arm to be tested.

## Learner feedback

Pending. Which view clarified the difference between changing the goal, changing the noise and guiding an intermediate route?
