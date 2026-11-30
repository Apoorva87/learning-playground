#!/bin/sh
# Marigold depth v1.0 through diffusers' MarigoldDepthPipeline (Physical AI real-frame run).
# Creates .local/tools/marigold/.venv and downloads the FP16 checkpoint files at a pinned revision.
set -eu
: "${PLAYGROUND_ROOT:?Run ./install.sh marigold from the repository root}"
: "${TOOL_HOME:?Run ./install.sh marigold from the repository root}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$TOOL_HOME/uv-cache}"
env_dir="$TOOL_HOME/.venv"
ckpt="$TOOL_HOME/checkpoint"
revision=f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c

versions='import accelerate,diffusers,numpy,scipy,torch,transformers,huggingface_hub as h
assert (torch.__version__.split("+")[0], diffusers.__version__, transformers.__version__, accelerate.__version__,
        numpy.__version__, scipy.__version__, h.__version__) == ("2.11.0", "0.43.0", "5.24.1", "1.16.0", "2.4.4", "1.17.1", "2.5.0")'
[ -x "$env_dir/bin/python" ] || uv venv --python 3.11 "$env_dir"
if ! "$env_dir/bin/python" -c "$versions" 2>/dev/null; then
    uv pip install --python "$env_dir/bin/python" "torch==2.11.0" "diffusers==0.43.0" "transformers==5.24.1" \
        "accelerate==1.16.0" "numpy==2.4.4" "scipy==1.17.1" "pillow==13.0.0" "safetensors==0.8.0" \
        "huggingface-hub==2.5.0"
fi

# About 2.6 GB. Re-running skips files that are already complete.
HF_HOME="$TOOL_HOME/hf-home" HF_XET_HIGH_PERFORMANCE=1 "$env_dir/bin/hf" download prs-eth/marigold-depth-v1-0 \
    model_index.json scheduler/scheduler_config.json \
    tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json \
    text_encoder/config.json unet/config.json vae/config.json LICENSE.txt README.md \
    text_encoder/model.fp16.safetensors unet/diffusion_pytorch_model.fp16.safetensors \
    vae/diffusion_pytorch_model.fp16.safetensors \
    --revision "$revision" --local-dir "$ckpt" >/dev/null

check() {
    [ "$(shasum -a 256 "$ckpt/$1" | cut -d' ' -f1)" = "$2" ] || { echo "Checksum mismatch: $1" >&2; exit 1; }
}
check unet/diffusion_pytorch_model.fp16.safetensors da9c13e214461c2cf82e4a0f125d914976522e53806a54d508e30ea5b8cd67f2
check vae/diffusion_pytorch_model.fp16.safetensors 3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a
check text_encoder/model.fp16.safetensors bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f

"$env_dir/bin/python" - "$ckpt" <<'PY'
import sys
import torch
from diffusers import MarigoldDepthPipeline
pipe = MarigoldDepthPipeline.from_pretrained(sys.argv[1], variant="fp16", torch_dtype=torch.float16)
print(f"Marigold v1.0 loaded: {pipe.default_denoising_steps} DDIM steps at {pipe.default_processing_resolution} px; "
      f"MPS available: {torch.backends.mps.is_available()}")
PY
