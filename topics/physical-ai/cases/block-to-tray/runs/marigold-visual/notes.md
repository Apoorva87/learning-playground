# Marigold · Generative perception

[Read the chapter](../../../../course/marigold.html) · [Rendered six-stage figure](architecture.html) · [Inspect the figure source](architecture.src.html) · [First-screen visual check](architecture.sheet.png)

**Update, November 29, 2026:** the chapter now also runs the complete released pipeline on a real BridgeData V2 frame. That run records every DDIM step, a five-seed ensemble and measured timings. See the [real-frame run record](../marigold-real/notes.md). The figure and first-convolution probe below are unchanged. Their scene, latent and depth drawings remain teaching illustrations.

## Input and outcome

The visual brief was to trace one RGB frame of a blue block through the original Marigold depth architecture, including what changes when a gripper covers the object. The scene is schematic. The figure uses a worked 512 × 768 RGB input and derives its tensor dimensions from the released v1.0 configuration. The separate scalar DDIM and metric-anchor examples use constructed numbers.

Visual Explainer 0.15.0, revision `9d5f880b7e8e0a9a80c890b8e1bb6918b68481ad`, rendered the agent-authored figure using its installed local Node.js CLI. The output includes the page kit and six clickable architecture stages. The kit’s visual check reported zero problems at 390 and 1280 px. Local system fonts provide the typography. [Visual Explainer release source](https://github.com/nicobailon/visual-explainer/tree/9d5f880b7e8e0a9a80c890b8e1bb6918b68481ad) · [Kit license](../../../../../../tools/visual-explainer/LICENSE)

## What actually ran

The browser draws the input, latent-plane and depth schematics, changes the gripper visibility and solves the constructed affine-anchor exercise. The noise progression illustrates the diffusion trajectory. It does not come from an execution of the full neural network.

A separate CPU probe used PyTorch 2.11.0 to load just the original U-Net's input convolution and bias. It read bounded byte ranges from the FP16 safetensors file at checkpoint revision `f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c`. It converted the two tensors to FP32, applied the convolution to a controlled two-value impulse and checked the result against direct multiplication. Input [1,8,64,96] and weights [320,8,3,3] produced [1,320,64,96]. Output [0,0,32,48] was −0.113616943359375. The volume of contracted elements used for the MAC estimate is calculated from the operator geometry. Latency and peak memory were outside this probe. [Script](probe.py) · [Measured output and tensor hashes](probe.json)

## Sources and reproduction

The original research paper and the authors’ v0.1.4 inference implementation support the architecture explanation. In particular the implementation names an intermediate `noise_pred`, while the released scheduler configuration specifies `v_prediction`. [Marigold paper](https://arxiv.org/html/2312.02145v2) · [Tagged implementation](https://github.com/prs-eth/Marigold/blob/4a6682fb7142718c173eff0742d50eb91031b6fa/marigold/marigold_pipeline.py) · [Checkpoint and configs](https://huggingface.co/prs-eth/marigold-depth-v1-0/tree/f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c)

From the playground root:

```sh
./install.sh visual-explainer
run=topics/physical-ai/cases/block-to-tray/runs/marigold-visual
node .local/tools/visual-explainer/source/plugins/visual-explainer/kit/render.mjs "$run/architecture.src.html"
python3 "$run/offline-fonts.py"
node "$run/check.cjs"
```

The font pass removes the renderer’s optional hosted font links. The generated figure runs offline. The browser test uses the workspace's Playwright Core installation under `topics/looped-transformers/tests/` and local Chrome. It exercised all six stages and compared their drawings, toggled occlusion, checked forward and backward controls and all three anchor choices, and tested both document and iframe fit at 320, 390, 768 and 1280 px. It observed zero external requests and zero page errors.

To rerun the single-layer probe, use a Python environment with CPU PyTorch and network access to the public checkpoint. This retrieves only the file header and two named tensors.

```sh
python "$run/probe.py"
```

## Learner feedback

Pending. Which transition would benefit from seeing additional actual tensor values? [Comment on the perception section](../../../../index.html#state)
