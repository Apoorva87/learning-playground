"""Run the released OpenVLA-7B checkpoint on the shared real Bridge frame and record what it computes.

Phase A loads the model with its default attention implementation and calls the official
`predict_action` (the README path). Forward hooks observe, without changing, the two vision towers,
the projector, and every language-model call, and time each one with the device synchronised.

Phase B reloads the same weights with eager attention, which can return attention probabilities.
It repeats `predict_action` to confirm the same seven tokens, then runs one teacher-forced forward over
the prompt plus the first six generated tokens. Row k of that pass is the position whose logits chose
action token k. For every layer it keeps head-averaged attention from those seven rows to the 256 image
patches.

Writes projection-real.js (same schema as ../openvla-projector/projection-data.js), attention-data.js
for the page, and run.json (everything except the packed arrays).
"""
import argparse
import base64
import gc
import hashlib
import json
import platform
import resource
import statistics
import time
import zlib
from pathlib import Path

import numpy as np
import timm
import tokenizers
import torch
import transformers
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

REPO = "openvla/openvla-7b"
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
HERE = Path(__file__).resolve().parent
FRAME = HERE.parents[1] / "assets" / "real-frame" / "bridge-ep016045-f000.png"
INSTRUCTION = "put the blue block in the bowl"
PROMPT = f"In: What action should the robot take to {INSTRUCTION}?\nOut:"
UNNORM_KEY = "bridge_orig"
# Demonstrator's command stored with this frame (episode 16045, frame 0) in the source dataset.
RECORDED_ACTION = [-0.001991, 0.000386, -0.004576, 0.01416, 0.012114, 0.000304, 1.0]
DIMS = ["Δx", "Δy", "Δz", "Δroll", "Δpitch", "Δyaw", "gripper"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack_u8(values):
    q = np.clip(np.rint(np.asarray(values, dtype=np.float64) * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(zlib.compress(q.tobytes(), 9)).decode()


class Clock:
    def __init__(self, device):
        self.device, self.on, self.rows, self.peak, self.t0 = device, False, [], 0, {}

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())

    def watch(self, module, name):
        def pre(_m, _a):
            if self.on:
                self.sync(); self.t0[name] = time.perf_counter()
        def post(_m, _a, _o):
            if self.on:
                self.sync(); self.rows.append((name, (time.perf_counter() - self.t0[name]) * 1000))
        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)


def load(path, device, attn=None):
    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, local_files_only=True)
    if attn:
        kwargs["attn_implementation"] = attn
    model = AutoModelForVision2Seq.from_pretrained(path, **kwargs).to(device).eval()
    return model


def decode_tokens(model, tokens, dim=None):
    """predict_action's de-tokenization. With `dim`, decode alternatives for that one coordinate."""
    stats = model.get_action_stats(UNNORM_KEY)
    discretized = np.clip(model.vocab_size - np.asarray(tokens) - 1, 0, model.bin_centers.shape[0] - 1)
    normalized = model.bin_centers[discretized]
    mask = np.asarray(stats.get("mask", np.ones_like(stats["q01"], dtype=bool)))
    hi, lo = np.asarray(stats["q99"]), np.asarray(stats["q01"])
    if dim is not None:
        mask, hi, lo = mask[dim], hi[dim], lo[dim]
    return discretized, normalized, np.where(mask, 0.5 * (normalized + 1) * (hi - lo) + lo, normalized), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Snapshot of openvla/openvla-7b at REVISION")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    device = args.device
    torch.set_grad_enabled(False)
    image = Image.open(FRAME).convert("RGB")
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    inputs = processor(PROMPT, image).to(device, dtype=torch.bfloat16)

    # ---------------- Phase A: default attention, official predict_action, timings ----------------
    t_load = time.perf_counter()
    model = load(args.checkpoint, device)
    clock = Clock(device); clock.sync()
    load_s = time.perf_counter() - t_load
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    attn_default = model.language_model.config._attn_implementation
    vb = model.vision_backbone
    clock.watch(vb.featurizer, "dinov2"); clock.watch(vb.fused_featurizer, "siglip")
    clock.watch(model.projector, "projector"); clock.watch(model.language_model, "llm")
    clock.watch(model, "vla_forward")

    captured = {}
    def keep(name):
        def hook(_m, _a, out):
            if name not in captured:
                captured[name] = out.detach().float().cpu()
        return hook
    handles = [vb.featurizer.register_forward_hook(keep("dinov2")), vb.fused_featurizer.register_forward_hook(keep("siglip"))]
    for i, fc in enumerate([model.projector.fc1, model.projector.fc2, model.projector.fc3]):
        handles.append(fc.register_forward_hook(keep(f"fc{i + 1}")))
    action_a = model.predict_action(**inputs, unnorm_key=UNNORM_KEY, do_sample=False)
    for h in handles:
        h.remove()

    gen = {}
    plain_generate = model.generate
    def generate(*a, **k):
        out = plain_generate(*a, **k)
        gen["ids"] = out.detach().cpu()
        return out
    model.generate = generate
    for _ in range(args.warmups):
        model.predict_action(**inputs, unnorm_key=UNNORM_KEY, do_sample=False)
    runs = []
    for _ in range(args.repeats):
        clock.rows, clock.on = [], True
        clock.sync(); t0 = time.perf_counter()
        act = model.predict_action(**inputs, unnorm_key=UNNORM_KEY, do_sample=False)
        clock.sync(); total = (time.perf_counter() - t0) * 1000
        clock.on = False
        runs.append(dict(total=total, rows=list(clock.rows)))
        assert np.allclose(act, action_a)
    tokens = gen["ids"][0, -7:].tolist()
    prompt_ids = gen["ids"][0, :-7].tolist()

    med = statistics.median
    def stage(name):
        return round(med([sum(ms for n, ms in r["rows"] if n == name) for r in runs]), 2)
    llm_calls = [[ms for n, ms in r["rows"] if n == "llm"] for r in runs]
    outer_calls = [[ms for n, ms in r["rows"] if n == "vla_forward"] for r in runs]
    assert all(len(c) == 7 for c in llm_calls), [len(c) for c in llm_calls]
    timing = {
        "warmups": args.warmups, "repeats": args.repeats, "attn_implementation": attn_default,
        "dinov2_ms": stage("dinov2"), "siglip_ms": stage("siglip"), "projector_ms": stage("projector"),
        "llm_prefill_ms": round(med([c[0] for c in llm_calls]), 2),
        "llm_decode_ms": [round(med([c[k] for c in llm_calls]), 2) for k in range(1, 7)],
        "forward_call_ms": [round(med([c[k] for c in outer_calls]), 2) for k in range(7)],
        "total_predict_action_ms": round(med([r["total"] for r in runs]), 1),
        "total_min_max_ms": [round(min(r["total"] for r in runs), 1), round(max(r["total"] for r in runs), 1)],
        "load_seconds": round(load_s, 1),
        "note": "Device synchronised at every hook boundary; medians over repeats. forward_call_ms[0] contains "
                "both vision towers, the projector and the language-model prefill.",
    }
    timing["generate_overhead_ms"] = round(timing["total_predict_action_ms"] - sum(timing["forward_call_ms"]), 1)

    # Projector rows, in the schema used by ../openvla-projector/projection-data.js
    proj_times = []
    feats = torch.cat([captured["dinov2"], captured["siglip"]], dim=2).to(device, torch.bfloat16)
    fcs = [model.projector.fc1, model.projector.fc2, model.projector.fc3]
    layer_inputs = [feats, model.projector.act_fn1(fcs[0](feats)), None]
    layer_inputs[2] = model.projector.act_fn2(fcs[1](layer_inputs[1]))
    for i, fc in enumerate(fcs):
        samples = []
        for r in range(args.warmups + args.repeats):
            clock.sync(); t0 = time.perf_counter(); fc(layer_inputs[i]); clock.sync()
            if r >= args.warmups:
                samples.append((time.perf_counter() - t0) * 1e6)
        proj_times.append(med(samples))
        torch.testing.assert_close(fc(layer_inputs[i]).float().cpu(), captured[f"fc{i + 1}"])
    layers = []
    for i, fc in enumerate(fcs):
        out = captured[f"fc{i + 1}"][0]
        layers.append(dict(width_in=fc.in_features, width_out=fc.out_features, time_us=round(proj_times[i], 1),
                           macs=256 * fc.in_features * fc.out_features,
                           channels=[[round(v, 5) for v in row] for row in out[:, :8].tolist()],
                           row_norm=[round(v, 3) for v in out.norm(dim=1).tolist()]))
    projector = dict(source="released checkpoint on the real frame", checkpoint=REPO, hf_revision=REVISION,
                     revision="c8f03f48af692657d3060c19588038c7220e9af9", torch=torch.__version__,
                     device=device, dtype="bfloat16", patches=256, frame=FRAME.name, instruction=INSTRUCTION,
                     parameters=sum(p.numel() for p in model.projector.parameters()), layers=layers,
                     timing="median single-op wall time on the device, synchronised, " + str(args.repeats) + " repeats")

    # Vision summaries: per-patch norms, 3-component PCA colours, cosine similarity to every patch.
    vision = {}
    for name in ["dinov2", "siglip"]:
        f = captured[name][0]                                       # [256, C]
        norms = f.norm(dim=1)
        centred = f - f.mean(0, keepdim=True)
        u, s, v = torch.linalg.svd(centred, full_matrices=False)
        pcs = centred @ v[:3].T
        lo, hi = pcs.quantile(0.02, dim=0), pcs.quantile(0.98, dim=0)
        rgb = ((pcs - lo) / (hi - lo)).clamp(0, 1)
        unit = f / norms[:, None]
        cos = unit @ unit.T                                          # [256, 256]
        vision[name] = dict(width=f.shape[1], norm=[round(x, 3) for x in norms.tolist()],
                            norm_mean=float(norms.mean()), pca_rgb=pack_u8(rgb.reshape(-1)),
                            pca_explained=[round(float(x), 4) for x in (s[:3] ** 2 / (s ** 2).sum())],
                            cosine=pack_u8(((cos + 1) / 2).reshape(-1)),
                            mean=float(f.mean()), std=float(f.std()))
    peak_a = clock.peak
    del model; gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    # ---------------- Phase B: eager attention, attention maps ----------------
    model = load(args.checkpoint, device, attn="eager")
    clock_b = Clock(device)
    gen_b = {}
    plain_generate = model.generate
    def generate_b(*a, **k):
        out = plain_generate(*a, **k)
        gen_b["ids"] = out.detach().cpu()
        return out
    model.generate = generate_b
    # predict_action appends the empty token 29871 to input_ids but not to attention_mask. The default SDPA path
    # drops an all-ones mask and attends causally over every position; eager attention applies the mask and fails
    # on the length mismatch. Appending the token to both tensors gives eager attention that same sequence.
    ids_b = torch.cat([inputs["input_ids"], torch.tensor([[29871]], device=device)], dim=1)
    action_b = model.predict_action(input_ids=ids_b, attention_mask=torch.ones_like(ids_b),
                                    pixel_values=inputs["pixel_values"], unnorm_key=UNNORM_KEY, do_sample=False)
    tokens_b = gen_b["ids"][0, -7:].tolist()
    full = torch.tensor([prompt_ids + tokens[:6]], device=device)
    out = model(input_ids=full, attention_mask=torch.ones_like(full), pixel_values=inputs["pixel_values"],
                output_attentions=True, use_cache=False)
    clock_b.sync()
    n_prefix = 256 + len(prompt_ids)                               # multimodal positions before the first action token
    rows = [n_prefix - 1 + k for k in range(7)]
    logits = out.logits[0, rows].float()
    probs = logits.softmax(-1)
    teacher_tokens = logits.argmax(-1).tolist()
    top = []
    for k in range(7):
        p, idx = probs[k].topk(5)
        d, nrm, unn, _ = decode_tokens(model, idx.cpu().numpy(), dim=k)
        top.append([dict(token=int(t), p=round(float(q), 4), normalized=round(float(n), 5), value=round(float(u), 6))
                    for t, q, n, u in zip(idx.tolist(), p.tolist(), nrm, unn)])
    attn_layers, mass = [], []
    L = full.shape[1] + 256
    for layer, a in enumerate(out.attentions):                    # each [1, heads, L, L]
        h = a[0, :, rows, :].float().mean(0)                       # [7, L], averaged over heads
        img = h[:, 1:257]
        attn_layers.append(img.cpu())
        mass.append(dict(bos=[round(float(x), 4) for x in h[:, 0]], image=[round(float(x), 4) for x in img.sum(1)],
                         text=[round(float(x), 4) for x in h[:, 257:n_prefix].sum(1)],
                         actions=[round(float(x), 4) for x in h[:, n_prefix:].sum(1)]))
    stack = torch.stack(attn_layers)                               # [32 layers, 7 tokens, 256]
    maxes = stack.amax(-1)                                         # [32, 7]
    attention = dict(layers=stack.shape[0], heads=out.attentions[0].shape[1], sequence_length=L, prefix_length=n_prefix,
                     image_positions=[1, 256], query_rows=rows,
                     maps=pack_u8((stack / maxes[..., None]).reshape(-1)), map_max=[[float(x) for x in r] for r in maxes],
                     mass=mass,
                     top_patches_all_layers=[torch.topk(stack[:, k].mean(0), 8).indices.tolist() for k in range(7)],
                     mean_all_layers=pack_u8((stack.mean(0) / stack.mean(0).amax(-1, keepdim=True)).reshape(-1)),
                     mean_all_layers_max=[float(x) for x in stack.mean(0).amax(-1)])
    peak_b = clock_b.peak

    discretized, normalized, unnorm, stats = decode_tokens(model, tokens)
    assert np.allclose(unnorm, action_a)
    meta = dict(checkpoint=REPO, hf_revision=REVISION, code_revision="c8f03f48af692657d3060c19588038c7220e9af9",
                torch=torch.__version__, transformers=transformers.__version__, timm=timm.__version__,
                tokenizers=tokenizers.__version__, numpy=np.__version__, python=platform.python_version(),
                machine=platform.machine(), device=device, dtype="bfloat16",
                frame=str(FRAME.relative_to(HERE.parents[1])), frame_sha256=sha256(FRAME),
                prompt=PROMPT, instruction=INSTRUCTION, unnorm_key=UNNORM_KEY, do_sample=False,
                image_input="processor default: resize-naive 256 -> 224, no crop; DINOv2 and SigLIP transforms",
                prompt_token_count=len(prompt_ids), weights_bytes=weights_bytes,
                safetensors_sha256={p.name: sha256(p) for p in sorted(args.checkpoint.glob("*.safetensors"))},
                peak_mps_driver_bytes_phase_a=peak_a or None, peak_mps_driver_bytes_phase_b=peak_b or None,
                process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    action = dict(dims=DIMS, tokens=tokens, tokens_eager=tokens_b, tokens_teacher_forced=teacher_tokens,
                  discretized_bin=[int(x) for x in discretized], normalized=[round(float(x), 6) for x in normalized],
                  unnormalized=[round(float(x), 6) for x in unnorm],
                  eager_unnormalized=[round(float(x), 6) for x in action_b],
                  q01=[round(float(x), 6) for x in stats["q01"]], q99=[round(float(x), 6) for x in stats["q99"]],
                  mask=[bool(x) for x in stats.get("mask", [True] * 7)],
                  recorded_demo_action=RECORDED_ACTION, top5=top)
    data = dict(meta=meta, timing=timing, action=action, attention=attention, vision=vision)
    (HERE / "projection-real.js").write_text("window.projectorTraceReal = " + json.dumps(projector, separators=(",", ":")) + ";\n")
    (HERE / "attention-data.js").write_text("window.openvlaRealRun = " + json.dumps(data, separators=(",", ":")) + ";\n")
    strip = lambda o: {k: strip(v) for k, v in o.items() if k not in ("maps", "pca_rgb", "cosine", "mean_all_layers", "norm")} \
        if isinstance(o, dict) else [strip(v) for v in o] if isinstance(o, list) else o
    (HERE / "run.json").write_text(json.dumps(strip(data), indent=1) + "\n")
    print(json.dumps(dict(tokens=tokens, tokens_eager=tokens_b, teacher=teacher_tokens, action=action["unnormalized"],
                          timing=timing, top_patches=attention["top_patches_all_layers"],
                          peak=[peak_a, peak_b]), indent=1))


if __name__ == "__main__":
    main()
