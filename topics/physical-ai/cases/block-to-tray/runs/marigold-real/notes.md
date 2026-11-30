# Marigold v1.0 on a real robot frame

November 29, 2026 · [Interactive page](../../../../course/marigold.html?step=4) · [Frame source](../../assets/real-frame/SOURCE.md) · [Tool record](../../../../../../tools/marigold/README.md) · [Earlier drawn figure and first-convolution probe](../marigold-visual/notes.md)

## Goal

Replace the drawn depth pictures with the released checkpoint running end to end on one real camera frame. The learner can then scrub the DDIM steps, compare seeds and read measured costs. The frame, [BridgeData V2 episode 16045, frame 0](../../assets/real-frame/SOURCE.md), shows a WidowX gripper above a blue block on an orange cloth, with a steel bowl. It is CC BY 4.0.

## What ran

| Item | Value |
| --- | --- |
| Checkpoint | [`prs-eth/marigold-depth-v1-0`](https://huggingface.co/prs-eth/marigold-depth-v1-0/tree/f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c) at `f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c`, the revision of the earlier probe. FP16 safetensors: U-Net `da9c13e2…`, VAE `3e4c0899…`, text encoder `bc1827c4…` (full sha256 values in `run.json`) |
| Code | `diffusers.MarigoldDepthPipeline`, unchanged, diffusers 0.43.0. Transformers 5.24.1, PyTorch 2.11.0, Python 3.11.14 |
| Device | Apple M4 Max, macOS 26.1, PyTorch MPS backend, FP16 weights and compute |
| Settings | The checkpoint's own defaults from `model_index.json`: 10 DDIM steps (`leading` spacing, timesteps 901 … 1) at a 768 px processing resolution. The 256 × 256 frame was resized bilinearly to 768 × 768, giving a 96 × 96 latent grid. The output was resized back to 256 × 256 (`match_input_resolution`). `v_prediction`, `eta` = 0 |
| Seeds | CPU `torch.Generator` seeds 0–4. Seed 0 is the traced trajectory |

The observation wrappers only record. Wrapping `scheduler.step` keeps `pred_original_sample`, the clean-latent estimate x̂₀, after every step. After the run, the pipeline's own `decode_prediction` decoded each saved latent through the VAE. Wrappers on `unet.forward`, `vae.encode` and `decode_prediction` time each stage with `torch.mps.synchronize()` before and after it.

## Outputs

- [`depth-data.js`](depth-data.js) holds the page data: x̂₀ after each of the 10 steps (seed 0), the five member maps, the official ensemble median and its uncertainty map. All are 128 × 128 uint8 maps, area-downsampled, deflated and base64 encoded. It also holds the scheduler coefficients, probe values and timings.
- [`run.json`](run.json) holds the same record without the packed maps: versions, hashes, scheduler configuration, full-precision probe values and timings.
- [`capture.py`](capture.py) is the capture script. [`check.cjs`](check.cjs) is the browser check.

### Denoising trajectory (seed 0, released checkpoint)

| Step | t | ᾱₜ | a = √ᾱₜ | b = √(1 − ᾱₜ) | Mean change in x̂₀ | r at block pixel (60, 98) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 901 | 0.0140 | 0.1183 | 0.9930 | — | 0.378 |
| 2 | 801 | 0.0365 | 0.1912 | 0.9816 | 0.0178 | 0.397 |
| 3 | 701 | 0.0819 | 0.2862 | 0.9582 | 0.0377 | 0.443 |
| 4 | 601 | 0.1598 | 0.3998 | 0.9166 | 0.0271 | 0.480 |
| 5 | 501 | 0.2750 | 0.5244 | 0.8515 | 0.0070 | 0.481 |
| 6 | 401 | 0.4229 | 0.6503 | 0.7597 | 0.0078 | 0.470 |
| 7 | 301 | 0.5888 | 0.7673 | 0.6412 | 0.0053 | 0.466 |
| 8 | 201 | 0.7521 | 0.8673 | 0.4979 | 0.0026 | 0.466 |
| 9 | 101 | 0.8930 | 0.9450 | 0.3271 | 0.0017 | 0.469 |
| 10 | 1 | 0.9983 | 0.9991 | 0.0413 | 0.0014 | 0.471 |

At the block's latent cell (row 36, column 22, depth channel 0), a·zₜ − b·v̂ reproduces the scheduler's own x̂₀ to within 0.0005 at every step. Step 1, for example, gives 0.1183 × (−0.4526) − 0.9930 × (−0.5562) = 0.4987. The pipeline's final output comes from the last `prev_sample`, not from the last x̂₀. The two decoded maps differ by at most 0.022.

Seed 0's final relative depth, where 0 is nearest, is 0.042 at the gripper (110, 60), 0.305 at the table in front of the bowl (120, 205), 0.395 at the bowl (160, 165) and 0.469 at the block (60, 98).

### Ensemble (released checkpoint)

| Seed | gripper | table | bowl | block |
| --- | --- | --- | --- | --- |
| 0 | 0.042 | 0.305 | 0.395 | 0.469 |
| 1 | 0.032 | 0.307 | 0.397 | 0.458 |
| 2 | 0.036 | 0.374 | 0.459 | 0.470 |
| 3 | 0.049 | 0.331 | 0.462 | 0.576 |
| 4 | 0.038 | 0.290 | 0.345 | 0.337 |

The official call used `ensemble_size=5` and the same five generators, with `pipeline.ensemble_depth` defaults: per-member scale and shift alignment, then the median. It gave 0.050 for the gripper, 0.545 for the table, 0.718 for the bowl and 0.809 for the block, on its own normalized scale. The median absolute deviation of the aligned members is 0.058 at the block and 0.039 at the bowl. Its mean over the image is 0.057, and its maximum, 0.347, falls on edges and the back wall. Four of five seeds put the block farther than the bowl. Seed 4 reverses them. Re-running seed 0 inside one capture reproduced its map exactly. Between two complete captures, individual member maps changed by up to about 0.0003 at the probes. The aligned ensemble moved by up to 0.026 at the table probe, because the alignment solver runs at most two BFGS iterations.

### Constructed metric anchors

This dataset has no depth sensor, camera calibration or known object sizes, so the metric example is **constructed**. We assumed the gripper at 0.35 m and the table at (120, 205) at 0.60 m from the camera. On the ensemble median, s = 0.505 m per unit and b = 0.325 m. That fit places the bowl probe at 0.687 m and the block probe at 0.733 m. The relative depths are model output. The anchor distances, and every metric value derived from them, are constructed.

### Measured cost (Apple M4 Max, MPS, FP16, medians of 5 calls after 2 warm-ups)

| Stage | Time |
| --- | --- |
| VAE encode (768 × 768 image) | 478.6 ms |
| U-Net, per call | 711.0, 644.4, 656.8, 676.4, 671.2, 673.6, 676.4, 656.2, 662.4, 659.7 ms (median of all calls 667.8 ms) |
| VAE decode (depth latent) | 991.0 ms |
| Whole pipeline call, one seed | 8,233.6 ms (min 8,013.9, max 8,302.1) |
| First call, including empty-prompt text encoding and Metal kernel setup | 9,475.6 ms |

The highest Metal driver allocation observed at a stage boundary was 12.06 GB (11.2 GiB). It includes about 2.6 GB of FP16 weights and the allocator's cached blocks. Memory between boundaries was not sampled, so the true peak may be higher. The process's maximum resident set was 2.42 GB. Synchronizing at every boundary adds a little time to each stage.

## What is real and what is not

- **Released checkpoint on a real frame**: every depth map, ensemble value, uncertainty value, scheduler coefficient, latent scalar and timing above.
- **Page copy**: the browser shows 8-bit, 128 × 128 copies, so a hovered value is quantized to about 0.004. Full-precision probe values are in `run.json`.
- **Constructed**: the two metric anchor distances and every metric value derived from them.
- **Not tested**: CPU execution, FP32 compute, other step counts or processing resolutions, the LCM and v1.1 checkpoints, and depth accuracy against ground truth. The frame has no ground-truth depth.

## Reproduce

From the playground root:

```sh
./install.sh marigold
.local/tools/marigold/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/marigold-real/capture.py \
  --checkpoint .local/tools/marigold/checkpoint
node topics/physical-ai/cases/block-to-tray/runs/marigold-real/check.cjs
```

The capture takes about five minutes on the M4 Max. Pass `--device cpu` to run without MPS. Timings and small MPS FP16 differences will vary between runs.

## Learner feedback

Pending. Did scrubbing the steps change how you think about what a single DDIM step contributes? [Comment on the perception section](../../../../index.html#state)
