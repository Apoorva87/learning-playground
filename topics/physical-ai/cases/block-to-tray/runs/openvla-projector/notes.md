# Follow one OpenVLA patch through its projector

[Interactive model chapter](../../../../course/openvla.html?step=2) · [Tool guide](../../../../../../tools/pytorch-profiler/index.html)

The learner asked for an illustrated architecture with detailed treatment of compute. The shared task is one blue block going into a tray. The visual interface lets the learner select a patch, compare the three matrices, inspect measured activation channels and decode one supplied action token.

**Update, November 29, 2026:** by default the projector page now shows the released OpenVLA-7B weights running on a real BridgeData V2 frame. See the [real-frame run record](../openvla-real/notes.md). This seeded capture stays unchanged for reproducibility and remains selectable on the page as “Seeded random · earlier run”.

## Reproduce

Use the playground’s PyTorch Profiler environment and the pinned [OpenVLA checkout](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9). From the repository root run the following with the path to that checkout.

```sh
.local/tools/pytorch-profiler/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/openvla-projector/capture.py /path/to/openvla
```

The script imports the original FusedMLPProjector, uses seed 19, FP32, batch size one, 256 patch rows, width 2,176 and output width 4,096. It uses one CPU thread, one warm-up and one profiled pass. Timings are an observed sample of the three aten::addmm operations, including bias. MAC counts are analytic for the dense multiplies. GELU, setup, the language model and the vision towers are outside the timed operations. The separate activation pass checks its result against the original complete module. The file keeps the first eight preactivation channels of every row in each linear output. Numerical patterns come from seeded random inputs and initialized weights. The course uses the measured token mapping from the earlier [decoder trial](../2026-11-29-policy/notes.md).

[Capture source](capture.py) · [Portable data, version and recorded times](projection-data.js) · [Original projection module](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/prismatic/util/nn_utils.py) · [Checkpoint configuration](https://huggingface.co/openvla/openvla-7b/blob/main/config.json)

**Learner feedback** is pending in the private course notebook.
