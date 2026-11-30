# Learned world model (RSSM) for the carry

November 29, 2026 · [Interactive chapter](../../../../course/dreamer.html) · [PyTorch Profiler guide](../../../../../../tools/pytorch-profiler/index.html)

## Learning question

How does a learned world model replace the world chapter’s hand-written equation? What happens inside one tick: memory update, prior, encoder, posterior, KL and decoder? How far can it imagine without frames? And does its surprise at a slipping grasp tell us that the carry is failing?

## Reproduce the run

From the repository root, run these commands. The second command renders the synthetic carries, trains the model, records every captured tick and writes the browser data file `topics/physical-ai/course/dreamer-data.js`.

```sh
./install.sh pytorch-profiler
.local/tools/pytorch-profiler/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/world-model-rssm/train.py
```

Options: `--updates N` shortens training, `--device cpu` trains on the CPU with `torch.use_deterministic_algorithms(True)`, and `--no-write` prints the summary without replacing the capture. The full run took 151.5 s on the machine below, including 138.3 s of training.

[Runnable source](train.py) · [Captured frames, latents, timings and held-out statistics](../../../../course/dreamer-data.js)

The model follows the recurrent state-space model of Hafner et al.

- PlaNet, [arXiv 1811.04551v5](https://arxiv.org/abs/1811.04551): §3 and Eq. 4 define the model, Eq. 3 the one-step bound, and Appendix A the 200/30 widths and 3 free nats.
- Dreamer, [arXiv 1912.01603v3](https://arxiv.org/abs/1912.01603): §4 and Eq. 10 give the reconstruction objective. Appendix A gives the hyperparameters, and Figure 5 shows open-loop predictions.
- The layer order matches the TensorFlow implementation at [danijar/dreamer commit 56d4d444dfd0582b0e79dab80aebbea74c0ce40d](https://github.com/danijar/dreamer/blob/56d4d444dfd0582b0e79dab80aebbea74c0ce40d/models.py#L10-L117). `img_step` computes concat(z, a) → dense + ELU → GRU → dense → (μ, softplus σ + 0.1), and `obs_step` computes concat(h, embedding) → dense → (μ, σ).
- KL balancing with α = 0.8 follows DreamerV2, [arXiv 2010.02193v4](https://arxiv.org/abs/2010.02193), §2.1 and Algorithm 2.
- Model sizes for comparison come from DreamerV3, [arXiv 2301.04104v2](https://arxiv.org/abs/2301.04104v2), Table 3, and [danijar/dreamerv3 commit e01491fad6434b2245a3b8ca201dd7faedcc458c, configs.yaml L120–153](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/configs.yaml#L120-L153).

Differences from the published Dreamer:

- **Size:** 64 deterministic and 16 stochastic numbers, against 200 and 30. Frames are 3 × 32 × 64 rather than 64 × 64. The encoder has three padded stride-2 convolutions with ELU (16, 32 and 32 channels) instead of four valid-padded ones with ReLU.
- **Heads:** there is no reward head, actor or critic.
- **KL:** free nats are 0 rather than 3, and the KL is balanced as in DreamerV2.
- **Training:** sequences have length 10 rather than 50, and batches hold 32 sequences rather than 50. Adam starts at 1e-3 with cosine decay, against 6e-4. Gradients are clipped at norm 100, as in Dreamer.

## Inputs and conditions

**The synthetic world.** `simulate` and `render` in the script produce every frame. The scene follows `course/scene.js` in the carry frame: pickup at x = 0, a fixture of radius 1.5 cm at (6, 0) and the tray at x = 12 cm. One frame is captured per 100 ms tick.

- **Rendering:** each frame is a 32 × 64 RGB top view at 4 pixels per centimeter, covering x from −2 to 14 cm and y from −5 to 3 cm. Exact area coverage keeps sub-pixel positions in the pixel intensities.
- **Objects:** the block is 1.6 cm square and two gray fingers hold it from ±y. When the occlusion flag is set, a dark wrist rectangle covers x ∈ [g − 4.0, g + 1.6] cm and the area from y = g_y − 2.4 cm to the top edge.
- **Commands:** the gripper follows the detour y = −2.6 sin(πx/12). Commands are Δx steps drawn from {1, 1.5, 2, 2, 2, 2.5, 3, 4} cm and capped at the tray. Δy follows the detour.

Each training carry draws its own conditions:

- **Partial travel (30%):** the arm realizes a fraction g ∈ [0.65, 0.9] of every command. Later commands are computed from the true gripper position, so the gripper still approaches the tray.
- **Slip (40%):** from a random frame between 2 and 8, the block keeps only 30–70% of the gripper’s displacement and falls behind the fingers.
- **Occlusion (25%):** the wrist covers the block for 1–3 consecutive frames starting between frames 2 and 7.
- **Outcome:** a carry fails if the final block center lies outside the tray’s inner ±1.5 cm square. Among the 400 held-out carries, 79 of the 153 slipping carries failed, and none of the 247 without a slip did.

The data sizes were 3,000 training carries and 400 held-out carries, with NumPy seed 7 and torch seed 7. The model never received positions, slip labels or failure labels.

**The story carries** use the same simulator. Commands are [2, 2, 2, 4, 1, 1, 0, 0, 0] cm, with full travel, so the gripper passes 0, 2, 4, 6, 10, 11, 12 cm. At x = 6 cm (tick 3, t = 0.30 s) the +4 cm command delivers only +2 cm to the block.

- **Slip:** the block keeps 0.5 of the motion from frame 4, giving 0, 2, 4, 6, 8, 8.5, 9, 9, 9, 9 cm. The final lag is 3 cm, and the carry fails.
- **Secure:** same commands without the slip, so the block ends in the tray.
- **Hidden · fed:** the slip with the wrist covering frames 4–5, and both frames given to the encoder.
- **Hidden · prior only:** the same frames, but the posterior is skipped at ticks 4–5, so z is the prior mean and the KL is 0 there.

The four carries share frames 0–3 bit for bit. The capture stores those ticks once and marks them in `sharedWithSlip`.

**Recording.** Every captured tick uses the posterior mean, not a sample. The GRU gates are recomputed from the cell’s weights, and their reconstruction of h_t is asserted to match `GRUCell` within 1e−5.

- **Block readout:** block positions come from the centroid of strongly blue pixels, with weight clip((B − max(R, G) − 0.15)/0.3, 0, 1). On true frames the readout is off by 0.009 cm on average. It reports no position when the blue mass falls below 15 pixels.
- **Imagination:** open-loop rollouts start from the posterior state at each tick 0–8 and use only the recorded commands. The mean path decodes the prior mean. Eight sampled paths draw z from the prior with generator seed 7 + start tick.
- **Storage:** decoded frames are written as PNG at 5 bits per channel, and readouts and errors are computed before that quantization. Observed frames are lossless 8-bit. The encoder embedding is stored at 8 bits per tick with its minimum and maximum. The capture is 316 KB.

## What actually ran

Apple M4 Max, macOS 26.1 arm64, Python 3.13.12, PyTorch 2.11.0, NumPy 2.4.4.

- **Training:** 4,000 Adam updates on the Apple GPU (MPS), with CPU threads set to 8. Rendering the 3,400 carries took 7.7 s.
- **CPU fallback:** this PyTorch build ran CPU training at about 136–225 ms per update (NNPACK convolution backward), so CPU training remains an option rather than the default.
- **Reproducibility:** two full MPS runs on this machine produced identical losses at every logged update and identical KL per story tick. MPS kernels are not guaranteed to be bit-reproducible across machines or software versions.
- **Capture:** all captures, probes and held-out statistics ran on the CPU.

**Losses.** Each training point averages 20 batches. The reconstruction term (½ squared error summed over 6,144 values) fell from 249.0 per frame to 1.46. The KL fell from 14.7 to 3.8 nats per tick. On 200 held-out carries, the mean squared error per value of the posterior reconstruction was 0.000392.

**Parameters.** The model has 337,283 parameters:

| Module | Parameters | Multiply-accumulates per tick |
| --- | ---: | ---: |
| Encoder | 25,424 | 1,966,080 |
| Memory (Linear + GRU) | 26,176 | 25,728 |
| Prior MLP | 6,240 | 6,144 |
| Posterior MLP | 71,776 | 71,680 |
| Decoder | 207,667 | 2,654,208 |

The multiply-accumulate counts were computed analytically from the shapes recorded by forward hooks.

**Timing.** Median wall time at batch 1 in float32, from 300 timed calls after 30 warmups. MPS timings call `torch.mps.synchronize()` after each call.

| Operation | CPU, 1 thread | CPU, 8 threads | MPS |
| --- | ---: | ---: | ---: |
| Observe one tick (encoder, memory, prior, posterior) | 0.198 ms | 0.240 ms | 0.577 ms |
| Imagine one tick (memory, prior) | 0.032 ms | 0.031 ms | 0.339 ms |
| Decode one frame | 0.136 ms | 0.134 ms | 0.320 ms |

**Dreamer-sized comparison.** The script also rebuilt Dreamer’s published layer shapes with random weights: 64 × 64 RGB input, CNN depth 32, deterministic 200, stochastic 30, hidden 200, actions 6, and the decoder’s 5/5/6/6 transposed kernels. It has 5,043,619 parameters (encoder 690,144, RSSM 557,920, decoder 3,795,555), without the reward, value and actor heads. On one CPU thread it took 0.419 ms to observe a tick, 0.037 ms to imagine one and 0.426 ms to decode a frame. On MPS the same steps took 0.717, 0.327 and 1.299 ms. These timings describe the shapes, not trained behavior.

## Agent observations

**The slip in the story carry.**

- **Before the frame:** after three uneventful ticks, the +4 cm command at x = 6 cm made the prior less certain. Its mean σ rose from 0.48 at tick 3 to 0.78 at tick 4.
- **The prior’s prediction:** decoded, the prior mean put the block at 9.63 cm, between the world chapter’s rigid 10 cm and fitted 9 cm, and visibly blurred.
- **The posterior:** it read 8.01 cm against the camera’s 8.00 cm.
- **The surprise:** KL(q ‖ p) was 13.88 nats at tick 4, against 2.90 at tick 3 and 5.40 at the same tick of the secure carry. Most of it sat in five of the 16 dimensions: z3 3.69, z15 2.95, z0 2.75, z2 2.05 and z1 2.01 nats. For z3, the prior was 𝒩(0.72, 1.63²) and the posterior 𝒩(4.47, 0.35²).
- **After the slip:** surprise then fell (4.74, 4.17, 1.72, …). After one lagging frame the model predicted the continued lag.
- **Memory gates:** the mean keep gate stayed around 0.25–0.42 at every tick, so most memory numbers are rewritten each tick.

**Imagination.**

- **From tick 3:** the mean imagined path carries the block into the tray (9.63, 10.88, 11.72, 11.95, 11.99, 12.00 cm). Frames 0–3 do not distinguish the slip from the secure carry.
- **The samples:** the eight sampled paths covered 7.13–10.14 cm at tick 4, so the lagging outcome lay inside the sampled spread. At tick 5 the mean path read 10.88 cm, while the samples that still showed a block read 8.56–9.82 cm. Decoding the mean latent is not the mean of decoded samples.
- **Held-out error:** starting after frame 1, the mean absolute error of the decoded block was 0.21, 0.33, 0.43, 0.46 and 0.42 cm at horizons 1–5 when no slip occurred inside the horizon. With a slip it was 0.96, 1.45, 1.62, 2.09 and 2.26 cm. A block was found in 99.4% of imagined frames where the true block was visible.

**Surprise on held-out carries.** Median KL, with the 90th percentile in parentheses:

| Event | Median KL in nats (90th percentile) |
| --- | --- |
| Uneventful ticks | 2.87 (5.01) |
| First commanded move | 3.94 (5.75) |
| Slip onset | 8.87 (14.97) |
| Slip continues | 2.52 (8.38) |
| Wrist first covers the block | 24.02 (37.49) |
| Wrist still covers it | 13.04 (16.10) |
| Wrist leaves | 5.64 (11.38) |

The first frame’s KL is 0.04 nats because every carry starts the same way.

**Occlusion.** The occluder, which never caused a failure, was the most surprising event in the data.

- **Frames fed:** in the hidden-slip carry, the KL was 13.92, 15.80 and 25.17 nats at ticks 4–6. The first two come from the wrist appearing and staying, and the third from the wrist leaving and the lagging block reappearing.
- **Prior only:** skipping the posterior at ticks 4–5 kept the decoded prior drawing the block with the fingers, at 9.63 and 10.88 cm. Then the reappearing block cost 145.4 nats, followed by 64.5 and 13.7. The model never trained with skipped updates, so the corrected state was unfamiliar for two more ticks.

**Surprise as a failure score.** Each held-out carry was scored by its largest KL after tick 1. The ROC-AUC was 0.766. At a threshold of 11.49 nats (twice the 95th percentile of uneventful ticks), the alarm flagged 46 of 79 failures and missed 33. It also flagged 86 of 321 successful carries, 79 of them because the wrist covered the block. A monitor that decides whether the attempt is failing needs outcome labels and calibration. That is the subject of the next chapter, SAFE-MLP.

**Note on the chapter’s opening figure.** The guided opening’s illustration (shared `story-figures.js`) labels the imagined block “10 cm.” The trained model’s decoded prior at that tick reads 9.63 cm.

## Learner feedback

Pending. Which view helped most to see what the prior predicts before the frame arrives: the stage diagram, the imagined frames, or the KL chart? Was the difference between surprise and failure clear enough to carry into the SAFE-MLP chapter?
