"""Profile the original OpenVLA projection module with seeded FP32 inputs and weights."""
import argparse
import importlib.util
import json
import platform
import subprocess
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="OpenVLA checkout at the revision in notes.md")
    args = parser.parse_args()
    rev = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if rev != "c8f03f48af692657d3060c19588038c7220e9af9":
        parser.error("Use the revision in notes.md to reproduce this run.")
    spec = importlib.util.spec_from_file_location("projection", args.source / "prismatic/util/nn_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(19)
    torch.set_num_threads(1)
    net = module.FusedMLPProjector(2176, 4096).eval()
    x = torch.randn(1, 256, 2176)
    layers = []
    with torch.inference_mode():
        net(x)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            net(x)
        ops = [e for e in prof.events() if e.name == "aten::addmm"]
        assert len(ops) == 3
        y = x
        for layer in net.projector:
            z = layer(y)
            if isinstance(layer, torch.nn.Linear):
                op = ops[len(layers)]
                assert op.input_shapes[1] == [256, y.shape[-1]]
                assert op.input_shapes[2] == [y.shape[-1], z.shape[-1]]
                layers.append(dict(width_in=y.shape[-1], width_out=z.shape[-1], cpu_us=op.cpu_time_total,
                                   macs=256 * y.shape[-1] * z.shape[-1],
                                   channels=[[round(value, 5) for value in row] for row in z[0, :, :8].tolist()]))
            y = z
        torch.testing.assert_close(net(x), y)
    result = dict(torch=str(torch.__version__), device=platform.machine(), revision=rev, seed=19, threads=1,
                  dtype="float32", patches=256, parameters=sum(p.numel() for p in net.parameters()), layers=layers)
    Path(__file__).with_name("projection-data.js").write_text("window.projectorTrace = "+json.dumps(result,separators=(",",":"))+";\n")
    print(result["parameters"], "parameters;", [(p["width_in"],p["width_out"],round(p["cpu_us"])) for p in layers])


if __name__=="__main__":
    main()
