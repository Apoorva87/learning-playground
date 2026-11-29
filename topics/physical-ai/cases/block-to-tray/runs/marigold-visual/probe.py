"""Run only the released v1.0 U-Net input convolution on an illustrative latent."""
import hashlib
import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen

import torch
import torch.nn.functional as F


REVISION = "f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c"
WEIGHTS = (
    "https://huggingface.co/prs-eth/marigold-depth-v1-0/resolve/"
    + REVISION + "/unet/diffusion_pytorch_model.fp16.safetensors"
)


def read_range(first, last):
    size = last - first + 1
    if size > 2_000_000:
        raise ValueError(f"Unexpected tensor/header size {size}")
    query = f"?download=true&slice={first}-{last}"
    request = Request(WEIGHTS + query, headers={"Range": f"bytes={first}-{last}"})
    with urlopen(request, timeout=18) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {first}-{last}/"):
            raise RuntimeError("Server must honor the exact byte range")
        data = response.read(size + 1)
        if len(data) != size:
            raise RuntimeError("Incomplete range")
        return data


def probe():
    header_len, = struct.unpack("<Q", read_range(0, 7))
    header = json.loads(read_range(8, 7 + header_len))
    start = 8 + header_len
    source_hashes = {}
    def load_tensor(name):
        metadata = header[name]
        if metadata["dtype"] != "F16":
            raise ValueError("Expected FP16 tensor")
        lo, hi = metadata["data_offsets"]
        payload = read_range(start + lo, start + hi - 1)
        source_hashes[name] = hashlib.sha256(payload).hexdigest()
        return torch.frombuffer(bytearray(payload), dtype=torch.float16).reshape(metadata["shape"]).float()

    weight, bias = load_tensor("conv_in.weight"), load_tensor("conv_in.bias")
    if tuple(weight.shape) != (320, 8, 3, 3) or tuple(bias.shape) != (320,):
        raise ValueError("Unexpected convolution shape")
    x = torch.zeros(1, 8, 64, 96)
    x[0, 1, 32, 48] = 1.0
    x[0, 5, 32, 48] = 0.5
    with torch.inference_mode():
        output = F.conv2d(x, weight, bias=bias, padding=1)
    ch = 0
    direct = bias[ch] + weight[ch, 1, 1, 1] + 0.5 * weight[ch, 5, 1, 1]
    torch.testing.assert_close(direct, output[0, ch, 32, 48])
    result = {
        "checkpoint": "prs-eth/marigold-depth-v1-0", "revision": REVISION,
        "operator": "conv_in on CPU with released FP16 weights converted to FP32",
        "torch": str(torch.__version__), "sha256": source_hashes,
        "input": {"shape": list(x.shape), "nonzero": [[0, 1, 32, 48, 1], [0, 5, 32, 48, 0.5]]},
        "weight_shape": list(weight.shape), "output_shape": list(output.shape),
        "center_channel_0": {
            "bias": bias[ch].item(), "rgb_weight": weight[ch,1,1,1].item(),
            "depth_weight": weight[ch,5,1,1].item(), "output": direct.item()
        }
    }
    out = Path(__file__).with_name("probe.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["center_channel_0"]))


if __name__ == "__main__":
    probe()
