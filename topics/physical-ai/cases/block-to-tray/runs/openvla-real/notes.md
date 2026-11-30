# OpenVLA-7B on a real robot frame

November 29, 2026 · [Interactive chapter](../../../../course/openvla.html?step=1) · [Attention page](../../../../course/openvla.html?step=4) · [Frame source](../../assets/real-frame/SOURCE.md) · [Tool record](../../../../../../tools/openvla/README.md) · [Earlier seeded projector run](../openvla-projector/notes.md) · [Earlier decoder probe](../2026-11-29-policy/notes.md)

## Goal

Replace the seeded projector activations with the released checkpoint on one real camera frame. The run then answers three questions with real numbers. Which patches do the action tokens attend to? Which seven tokens does the model emit, and what action do they decode to? What does each stage cost on this Mac? The story's teaching token, 31808 → +1.004 cm, is unchanged and stays separate from this run.

## What ran

| Item | Value |
| --- | --- |
| Checkpoint | [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f) at `47a0ec7fc4ec123775a391911046cf33cf9ed83f`, BF16 safetensors, 15.08 GB. Shard sha256: `10d86362…`, `2050b14f…`, `ea65305a…` (full values in `run.json`) |
| Code | The checkpoint's own `modeling_prismatic.py` and `processing_prismatic.py` through `trust_remote_code`, called as in the README: `AutoProcessor`, `AutoModelForVision2Seq` with `low_cpu_mem_usage=True`, then `predict_action(..., unnorm_key="bridge_orig", do_sample=False)`. The course cites the matching GitHub source at `c8f03f48af692657d3060c19588038c7220e9af9` |
| Versions | Python 3.10.19, PyTorch 2.5.1, Transformers 4.40.1, tokenizers 0.19.1, timm 0.9.10, Accelerate 0.30.1, NumPy 1.26.4 |
| Deviation | The README names PyTorch 2.2.0, which fails with `TypeError: BFloat16 is not supported on MPS`. PyTorch 2.5.1 satisfies `requirements-min.txt` (`torch>=2.2.0`). `flash-attn` is CUDA-only and was not installed |
| Device | Apple M4 Max, macOS 26.1, MPS, BF16 |
| Input | [BridgeData V2 episode 16045, frame 0](../../assets/real-frame/SOURCE.md), 256 × 256. The processor resizes it to 224 × 224 (`resize-naive`, bicubic, no crop) for both towers |
| Prompt | `In: What action should the robot take to put the blue block in the bowl?\nOut:`. The instruction is the episode's own task text, lowercased without the period. `predict_action` appends the empty token 29871, giving 23 text positions |
| `unnorm_key` | `bridge_orig`, the statistics for the dataset that the frame comes from |

The capture has two phases.

1. **Default attention.** It loads the model without `attn_implementation`, which resolves to `sdpa`, and runs the official `predict_action`. Forward hooks observe the DINOv2 and SigLIP featurizers, the projector, its three linear layers, the language model and the top-level forward. Each timed stage is synchronized with `torch.mps.synchronize()`.
2. **Eager attention.** It reloads the same weights with `attn_implementation="eager"` so that attention probabilities can be returned. `predict_action` appends token 29871 to `input_ids` but not to `attention_mask`. The SDPA path drops an all-ones mask, so the mismatch has no effect there. Eager attention applies the mask and raises on the length mismatch. This phase therefore appends 29871 to both tensors before calling `predict_action`. It then runs one teacher-forced forward over the prompt plus the first six generated tokens (285 positions) with `output_attentions=True`. Rows 278–284 are the positions whose logits chose action tokens 1–7. For every layer, the capture averages those rows' attention to positions 1–256, the image patches, over the 32 heads.

## Outputs

- [`projection-real.js`](projection-real.js) uses the schema of the seeded `projection-data.js`: the first eight output channels of each projector matrix for all 256 rows, recorded on the real frame. It adds each row's L2 norm and a synchronized single-op time on the device. The seeded file stays unchanged for reproducibility.
- [`attention-data.js`](attention-data.js) holds the page data: head-averaged attention maps (32 layers × 7 tokens × 256 patches, uint8 relative to each map's maximum, with the maxima stored), the attention-mass split, tokens, decoded action, top-5 alternatives and timings. It also holds vision summaries: per-patch feature norms, 3-component PCA colors and the full 256 × 256 cosine-similarity matrix for each tower, in uint8.
- [`run.json`](run.json) is the same record without the packed arrays. [`capture.py`](capture.py) is the script and [`check.cjs`](check.cjs) the browser check.

## Results

### Action

The SDPA run, the eager run and the teacher-forced argmax produced the same seven tokens.

| Coordinate | Token | Bin | Normalized | Model action (`bridge_orig`) | p(token) | Demonstrator at this frame |
| --- | --- | --- | --- | --- | --- | --- |
| Δx | 31871 | 128 | 0.0078 | +0.015 mm | 0.598 (runner-up 31877, 0.386, −1.33 mm) | −1.99 mm |
| Δy | 31863 | 136 | 0.0706 | +2.49 mm | 0.931 | +0.39 mm |
| Δz | 31898 | 101 | −0.2039 | +0.28 mm | 0.999 | −4.58 mm |
| Δroll | 31870 | 129 | 0.0157 | +0.0018 rad (+0.10°) | 1.000 | +0.0142 rad |
| Δpitch | 31868 | 131 | 0.0314 | −0.0048 rad (−0.28°) | 1.000 | +0.0121 rad |
| Δyaw | 31870 | 129 | 0.0157 | +0.0015 rad (+0.09°) | 1.000 | +0.0003 rad |
| gripper | 31744 | 254 | 0.9961 | 0.996 (not rescaled, open) | 1.000 | 1.0 (open) |

Each mapping follows `predict_action`. The bin is 32000 − token − 1, clipped to 0…254. The normalized value is that bin's center on 255 uniform bins over [−1, 1]. The model action is 0.5 (n + 1)(q99 − q01) + q01, where the `mask` allows it. The demonstrator column is the dataset's recorded `action` for this frame. It shows what one teleoperator did, not a unique correct answer.

### Where the action tokens attend (head-averaged)

Averaged over all 32 layers, each action row sends 42–46% of its attention to the start token, about 40% to the prompt text and 7–14% to the 256 image patches. Layer 1 is the exception: the first action row sends 40% of its attention to the image. Within the image share, the gripper region gets 48–64% of the weight while covering 15.6% of the frame (40 patches: columns 4–9, rows 0–6, minus the block). The six block patches (columns 3–4, rows 5–7, 2.3% of the frame) receive 5.6–8.9%. The bowl region (20 patches, 7.8% of the frame) receives 3.9–7.4%. The brightest layer-averaged patches are 38, 53 and 69 on the wrist and fingers, 72 and 102 on the finger tips, and 83 and 99 on the block. We drew these regions by hand on the 16 × 16 grid. Attention weights are descriptive and do not attribute the decision.

### Vision features

Mean per-patch feature norm is 129.1 for DINOv2 and 64.4 for SigLIP. The first three principal components explain 9.8%, 7.6% and 6.7% of DINOv2 patch variance, and 13.7%, 9.0% and 8.0% for SigLIP. Cosine similarity groups the frame by content in both towers. Block patch 83's nearest patches are 99, 100 and 115, all on the block. Gripper patch 53's are 37, 38 and 39, all on the gripper.

### Projector, released weights on the real frame

| Matrix | Width | MACs | Median single-op time (MPS, BF16) |
| --- | --- | --- | --- |
| Expand (fc1) | 2,176 → 8,704 | 4.85 billion | 1.57 ms |
| Compress (fc2) | 8,704 → 4,096 | 9.13 billion | 3.71 ms |
| Align (fc3) | 4,096 → 4,096 | 4.29 billion | 2.07 ms |

Re-running each matrix on the captured input matched the hooked output under `torch.testing.assert_close`.

### Timing (medians of 5 `predict_action` calls after 2 warm-ups, SDPA)

| Stage | Time |
| --- | --- |
| DINOv2 tower | 77.1 ms |
| SigLIP tower | 88.1 ms |
| Projector (3 matrices + 2 GELU) | 7.5 ms |
| Language-model prefill, 279 positions | 822.0 ms |
| Decode steps 2–7, one position each with KV cache | 88.7, 82.4, 82.6, 77.5, 78.6, 79.6 ms |
| First forward call (towers, projector and prefill) | 1,001.2 ms |
| Whole `predict_action` | 1,496.6 ms (min 1,397.7, max 1,857.7) |

Generation overhead outside the seven forward calls was 5.6 ms. Loading the weights to MPS took 5.6 s. The highest Metal driver allocation observed at a stage boundary was 17.10 GB (15.9 GiB) in phase A, against 15.08 GB of weights. In phase B, with all 32 layers' attention tensors returned, it was 30.78 GB. Memory between boundaries was not sampled. The process's maximum resident set was 7.58 GB. Synchronizing at every boundary adds a little time to each stage.

## What is real and what is not

- **Released checkpoint on a real frame**: vision features, projector activations, attention maps, the seven tokens and their probabilities, the decoded action and all timings above.
- **Dataset record**: the demonstrator's action.
- **Analytic**: MAC counts and the KV-cache bytes on the page (279 positions × 0.5 MiB = 139.5 MiB).
- **Teaching illustration, unchanged**: the four-slot attention drawing and the supplied tokens 31808, 31872 and 31936, with their −2 to +2 cm range.
- **Not tested**: CUDA, flash-attention, PyTorch 2.2.0 on CPU, center-crop inference, other `unnorm_key` values, multiple frames and closed-loop execution.

## Reproduce

From the playground root:

```sh
./install.sh openvla
.local/tools/openvla/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/openvla-real/capture.py \
  --checkpoint .local/tools/openvla/checkpoint
node topics/physical-ai/cases/block-to-tray/runs/openvla-real/check.cjs
```

The capture takes about four minutes on the M4 Max and needs about 31 GB of free unified memory at its peak. Pass `--device cpu` to run without MPS.

## Learner feedback

Pending. Did seeing the real attention, mostly on the start token and the gripper, change what you expected the model to read from the image? [Comment on the policy section](../../../../index.html#policy)
