#!/bin/sh
# OpenVLA-7B through Hugging Face AutoClasses (Physical AI real-frame run).
# Follows the pins in openvla/openvla@c8f03f48 requirements-min.txt and README:
#   transformers 4.40.1, tokenizers 0.19.1, timm 0.9.10, Python 3.10.
# The README's PyTorch 2.2.0 has no BF16 support on Apple MPS, so this recipe uses torch 2.5.1,
# which satisfies requirements-min.txt (torch>=2.2.0). flash-attn is CUDA-only and is omitted.
set -eu
: "${PLAYGROUND_ROOT:?Run ./install.sh openvla from the repository root}"
: "${TOOL_HOME:?Run ./install.sh openvla from the repository root}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$TOOL_HOME/uv-cache}"
env_dir="$TOOL_HOME/.venv"
ckpt="$TOOL_HOME/checkpoint"
revision=47a0ec7fc4ec123775a391911046cf33cf9ed83f

versions='import accelerate,numpy,timm,tokenizers,torch,torchvision,transformers
assert (torch.__version__.split("+")[0], torchvision.__version__.split("+")[0], transformers.__version__,
        tokenizers.__version__, timm.__version__, numpy.__version__, accelerate.__version__) == ("2.5.1", "0.20.1", "4.40.1", "0.19.1", "0.9.10", "1.26.4", "0.30.1")'
[ -x "$env_dir/bin/python" ] || uv venv --python 3.10 "$env_dir"
if ! "$env_dir/bin/python" -c "$versions" 2>/dev/null; then
    uv pip install --python "$env_dir/bin/python" "torch==2.5.1" "torchvision==0.20.1" "transformers==4.40.1" \
        "tokenizers==0.19.1" "timm==0.9.10" "numpy==1.26.4" "accelerate==0.30.1" "pillow==12.3.0" "huggingface-hub==0.36.2"
fi

# About 15.1 GB. A separate small environment provides the Xet-enabled `hf` client for the download.
dl="$TOOL_HOME/hf-client"
[ -x "$dl/bin/hf" ] || { uv venv --python 3.11 "$dl" && uv pip install --python "$dl/bin/python" "huggingface-hub==2.5.0"; }
HF_HOME="$TOOL_HOME/hf-home" HF_XET_HIGH_PERFORMANCE=1 "$dl/bin/hf" download openvla/openvla-7b \
    --revision "$revision" --local-dir "$ckpt" >/dev/null

check() {
    [ "$(shasum -a 256 "$ckpt/$1" | cut -d' ' -f1)" = "$2" ] || { echo "Checksum mismatch: $1" >&2; exit 1; }
}
check model-00001-of-00003.safetensors 10d8636256018712c5e5c823d12e22b5797f99bb721bd123bf6bf2379892be85
check model-00002-of-00003.safetensors 2050b14f21d48904d269f48d5a980fecea87cd7b36641d9b0f015e72d1fe216a
check model-00003-of-00003.safetensors ea65305a1577f36f721965bf84c8caec0a948ce7ce84d754701637376c531fef

"$env_dir/bin/python" - <<'PY'
import torch
x = torch.ones(8, 8, device="mps" if torch.backends.mps.is_available() else "cpu", dtype=torch.bfloat16)
print(f"OpenVLA environment ready: torch {torch.__version__}, BF16 matmul on {x.device}: {float((x @ x).sum())}")
PY
