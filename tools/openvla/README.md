# OpenVLA-7B

[Physical AI chapter](../../topics/physical-ai/course/openvla.html?step=4) · [Real-frame run notes](../../topics/physical-ai/cases/block-to-tray/runs/openvla-real/notes.md) · [Earlier seeded projector run](../../topics/physical-ai/cases/block-to-tray/runs/openvla-projector/notes.md)

OpenVLA (Kim et al., 2024) is a 7.5-billion-parameter vision-language-action model. Fused DINOv2 and SigLIP patch features pass through an MLP projector into a Llama 2 decoder, which emits seven discretized action tokens. The recipe installs the Hugging Face AutoClasses path from the project README and downloads `openvla/openvla-7b` at revision [`47a0ec7fc4ec123775a391911046cf33cf9ed83f`](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f), about 15.1 GB of BF16 safetensors. [Paper](https://arxiv.org/abs/2406.09246) · [Code at c8f03f48](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) · MIT license for the code and weights

## Version pins

OpenVLA's README and `requirements-min.txt` pin `transformers==4.40.1`, `tokenizers==0.19.1` and `timm==0.9.10`, and recommend Python 3.10. The recipe follows those pins. The README names PyTorch 2.2.0, but that release raises `TypeError: BFloat16 is not supported on MPS` on Apple silicon. The recipe therefore uses PyTorch 2.5.1 with torchvision 0.20.1, which satisfies `requirements-min.txt` (`torch>=2.2.0`). We tested NumPy 1.26.4. `flash-attn` requires CUDA, so the recipe omits it. The run uses the model's default attention for the official `predict_action` call. It uses eager attention for a second pass that returns attention probabilities.

## Install and verify

Run the recipe from the workspace root. It needs `uv` and network access. A separate small environment supplies the Xet-enabled `hf` download client. The recipe checks the three shard sha256 hashes and runs a BF16 matrix multiply on MPS.

```sh
./install.sh openvla
.local/tools/openvla/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/openvla-real/capture.py \
  --checkpoint .local/tools/openvla/checkpoint
```

The capture needs about 16 GB of free unified memory for one copy of the weights. It loads them twice in sequence.
