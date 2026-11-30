# Marigold depth v1.0

[Physical AI chapter](../../topics/physical-ai/course/marigold.html?step=4) · [Real-frame run notes](../../topics/physical-ai/cases/block-to-tray/runs/marigold-real/notes.md) · [Earlier first-convolution probe](../../topics/physical-ai/cases/block-to-tray/runs/marigold-visual/notes.md)

Marigold (Ke et al., CVPR 2024) fine-tunes Stable Diffusion v2 into an image-conditioned denoiser of affine-invariant depth. The recipe installs the official Hugging Face `diffusers` implementation, `MarigoldDepthPipeline`, together with the released `prs-eth/marigold-depth-v1-0` checkpoint at revision [`f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c`](https://huggingface.co/prs-eth/marigold-depth-v1-0/tree/f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c). It uses the FP16 safetensors variant, about 2.6 GB. [Paper](https://arxiv.org/abs/2312.02145) · [Authors’ repository](https://github.com/prs-eth/Marigold) · [diffusers pipeline documentation](https://huggingface.co/docs/diffusers/api/pipelines/marigold)

Tested versions: Python 3.11.14, PyTorch 2.11.0 (Apple MPS), diffusers 0.43.0, Transformers 5.24.1, Accelerate 1.16.0, NumPy 2.4.4, SciPy 1.17.1 and huggingface-hub 2.5.0. The checkpoint’s `model_index.json` sets 10 DDIM steps at a 768 px processing resolution.

## Install and verify

Run the recipe from the workspace root. It needs `uv` and network access to PyPI and Hugging Face. The recipe checks the weights' sha256 hashes and loads the pipeline. Re-running it reuses the environment and any complete files.

```sh
./install.sh marigold
.local/tools/marigold/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/marigold-real/capture.py \
  --checkpoint .local/tools/marigold/checkpoint
```

The capture records every denoising step, a five-seed ensemble and stage timings for the shared real frame. It rewrites `depth-data.js` and `run.json` in the run folder.
