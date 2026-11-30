"""Run the released Marigold depth v1.0 pipeline on the shared real Bridge frame.

The official diffusers MarigoldDepthPipeline runs unchanged. Light wrappers only observe it:
  * scheduler.step  -> keeps the DDIM clean-latent estimate (pred_original_sample) after every step
  * unet forward    -> wall time of each U-Net call (device synchronised before and after)
  * vae.encode / decode_prediction -> wall time of the VAE passes
The x0 latent saved at each step is decoded afterwards with the pipeline's own decode_prediction,
outside the timed runs.

Writes depth-data.js (8-bit page copies, deflated and base64 encoded) and run.json (full record).
"""
import argparse
import base64
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import diffusers
import transformers
from diffusers import MarigoldDepthPipeline

REPO = "prs-eth/marigold-depth-v1-0"
REVISION = "f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c"
HERE = Path(__file__).resolve().parent
FRAME = HERE.parents[1] / "assets" / "real-frame" / "bridge-ep016045-f000.png"
GRID = 128            # page copy resolution (the frame is 256 x 256)
SEEDS = [0, 1, 2, 3, 4]
# Pixel probes in the 256 x 256 frame, chosen by eye on the saved PNG (x, y).
PROBES = {"block": (60, 98), "bowl": (160, 165), "table": (120, 205), "gripper": (110, 60)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack_u8(array01):
    """[H,W] float in [0,1] -> deflated base64 of round(255*v)."""
    q = np.clip(np.rint(np.asarray(array01, dtype=np.float64) * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(zlib.compress(q.tobytes(), 9)).decode()


def to_grid(t):
    """[1,1,H,W] tensor -> [GRID,GRID] numpy using area averaging."""
    return F.interpolate(t.float().cpu(), size=(GRID, GRID), mode="area")[0, 0].numpy()


class Recorder:
    def __init__(self, device):
        self.device, self.on, self.rows, self.peak = device, False, [], 0

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())

    def timed(self, name, fn):
        def wrapper(*args, **kwargs):
            if not self.on:
                return fn(*args, **kwargs)
            self.sync(); t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            self.sync(); self.rows.append((name, (time.perf_counter() - t0) * 1000))
            return out
        return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Local copy of prs-eth/marigold-depth-v1-0 at the pinned revision")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    device, dtype = args.device, torch.float16
    torch.set_grad_enabled(False)

    pipe = MarigoldDepthPipeline.from_pretrained(args.checkpoint, variant="fp16", torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    steps, resolution = pipe.default_denoising_steps, pipe.default_processing_resolution
    image = Image.open(FRAME).convert("RGB")
    call = dict(num_inference_steps=steps, processing_resolution=resolution, output_type="pt",
                match_input_resolution=True, resample_method_input="bilinear", resample_method_output="bilinear")

    rec = Recorder(device)
    pipe.unet.forward = rec.timed("unet", pipe.unet.forward)
    pipe.vae.encode = rec.timed("vae_encode", pipe.vae.encode)
    decode = pipe.decode_prediction
    pipe.decode_prediction = rec.timed("vae_decode", decode)
    trace = None
    plain_step = pipe.scheduler.step

    def step(model_output, timestep, sample, **kw):
        out = plain_step(model_output, timestep, sample, **kw)
        if trace is not None:
            trace.append(dict(t=int(timestep), z=sample.detach().float().cpu(), v=model_output.detach().float().cpu(),
                              x0=out.pred_original_sample.detach().clone()))
        return out
    pipe.scheduler.step = step
    gen = lambda s: torch.Generator("cpu").manual_seed(s)

    # Text encoder: the pipeline encodes the empty prompt once and caches it.
    rec.sync(); t0 = time.perf_counter()
    pipe(image, generator=gen(0), **call)
    rec.sync(); first_call_ms = (time.perf_counter() - t0) * 1000

    # 1. Timing: warm-ups, then repeated full calls with stage hooks.
    for _ in range(args.warmups):
        pipe(image, generator=gen(0), **call)
    runs = []
    for _ in range(args.repeats):
        rec.rows, rec.on = [], True
        rec.sync(); t0 = time.perf_counter()
        pipe(image, generator=gen(0), **call)
        rec.sync(); total = (time.perf_counter() - t0) * 1000
        rec.on = False
        runs.append(dict(total=total, rows=list(rec.rows)))
    med = lambda xs: statistics.median(xs)
    unet_ms = [[ms for name, ms in r["rows"] if name == "unet"] for r in runs]
    assert all(len(u) == steps for u in unet_ms)
    timing = {
        "warmups": args.warmups, "repeats": args.repeats,
        "first_call_ms_including_text_encoder_and_graph_setup": round(first_call_ms, 1),
        "vae_encode_ms": round(med([ms for r in runs for n, ms in r["rows"] if n == "vae_encode"]), 2),
        "unet_ms_per_step": [round(med([u[k] for u in unet_ms]), 2) for k in range(steps)],
        "unet_ms_median_all_calls": round(med([x for u in unet_ms for x in u]), 2),
        "vae_decode_ms": round(med([ms for r in runs for n, ms in r["rows"] if n == "vae_decode"]), 2),
        "total_ms": round(med([r["total"] for r in runs]), 1),
        "total_ms_min_max": [round(min(r["total"] for r in runs), 1), round(max(r["total"] for r in runs), 1)],
        "note": "Device synchronised at every hook boundary; medians over repeats.",
    }

    # 2. Traced run (seed 0): every DDIM step's clean-latent estimate.
    trace = []
    out0 = pipe(image, generator=gen(0), **call).prediction  # [1,1,256,256]
    captured, trace = trace, None
    sched = pipe.scheduler
    alphas = sched.alphas_cumprod
    ratio = sched.config.num_train_timesteps // steps
    H, W = out0.shape[-2:]
    lat_h, lat_w = captured[0]["z"].shape[-2:]
    step_rows, prev = [], None
    probe_lat = {k: (round(y * lat_h / H - 0.5), round(x * lat_w / W - 0.5)) for k, (x, y) in PROBES.items()}
    for k, c in enumerate(captured):
        depth = decode(c["x0"])                                   # [1,1,768,768] in [0,1]
        depth = pipe.image_processor.resize_antialias(depth, (H, W), "bilinear", is_aa=False).float().cpu()
        grid = to_grid(depth)
        t, t_prev = c["t"], c["t"] - ratio
        ab, ab_prev = float(alphas[t]), float(alphas[t_prev]) if t_prev >= 0 else float(sched.final_alpha_cumprod)
        row = dict(step=k + 1, t=t, t_prev=max(t_prev, -1), alpha_bar=ab, a=ab ** .5, b=(1 - ab) ** .5,
                   alpha_bar_prev=ab_prev, a_prev=ab_prev ** .5, b_prev=(1 - ab_prev) ** .5,
                   probes={n: round(float(depth[0, 0, y, x]), 5) for n, (x, y) in PROBES.items()},
                   change=None if prev is None else round(float(np.abs(grid - prev).mean()), 5),
                   depth=pack_u8(grid))
        cy, cx = probe_lat["block"]
        z, v = float(c["z"][0, 0, cy, cx]), float(c["v"][0, 0, cy, cx])
        row["latent_block_ch0"] = dict(z_t=round(z, 5), v_hat=round(v, 5),
                                       x0_hat=round(float(c["x0"][0, 0, cy, cx]), 5),
                                       check=round(row["a"] * z - row["b"] * v, 5))
        step_rows.append(row); prev = grid
    final_from_trace = decode(captured[-1]["x0"])  # x0 at the last step is not the pipeline's output latent
    final = out0.float().cpu()

    # 3. Ensemble: members with ensemble_size=1, and the official ensemble call with the same generators.
    members = [pipe(image, generator=gen(s), **call).prediction.float().cpu() for s in SEEDS]
    official = pipe(image, generator=[gen(s) for s in SEEDS], ensemble_size=len(SEEDS),
                    output_uncertainty=True, **call)
    ens, mad = official.prediction.float().cpu(), official.uncertainty.float().cpu()
    stack = torch.cat(members)  # [E,1,H,W]
    raw_spread = (stack.max(0).values - stack.min(0).values)[None]  # [1,1,H,W]
    seed0_repeat_max_abs = float((members[0] - final).abs().max())  # same seed, deterministic DDIM (eta = 0)

    # 4. Constructed metric anchors (no depth or calibration exists for this frame).
    r = {n: float(ens[0, 0, y, x]) for n, (x, y) in PROBES.items()}
    # Constructed distances (metres) along the camera axis. In a calibrated cell the gripper's distance would come
    # from forward kinematics and the camera extrinsics, and the table's from the mounting geometry. Bridge records
    # neither, so these two numbers are constructed. The block's distance is then a result, not an anchor.
    near, far = sorted(["gripper", "table"], key=lambda n: r[n])
    anchors = {near: 0.35, far: 0.60}
    s = (anchors[far] - anchors[near]) / (r[far] - r[near])
    b = anchors[near] - s * r[near]

    meta = {
        "checkpoint": REPO, "revision": REVISION, "pipeline": "diffusers.MarigoldDepthPipeline",
        "diffusers": diffusers.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
        "python": platform.python_version(), "machine": platform.machine(), "device": device, "dtype": str(dtype),
        "weights": "fp16 variant safetensors",
        "weight_sha256": {p: sha256(args.checkpoint / p) for p in ["unet/diffusion_pytorch_model.fp16.safetensors",
                                                                    "vae/diffusion_pytorch_model.fp16.safetensors",
                                                                    "text_encoder/model.fp16.safetensors"]},
        "frame": str(FRAME.relative_to(HERE.parents[1])), "frame_sha256": sha256(FRAME),
        "frame_size": [W, H], "processing_resolution": resolution, "latent_grid": [int(lat_h), int(lat_w)],
        "denoising_steps": steps, "scheduler": dict(sched.config), "timesteps": [c["t"] for c in captured],
        "seeds": SEEDS, "page_grid": GRID, "probes_xy": PROBES, "probe_latent_yx": probe_lat,
        "peak_mps_driver_bytes_at_hook_boundaries": rec.peak if device == "mps" else None,
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    data = {
        "meta": meta, "timing": timing, "steps": step_rows,
        "final": {"depth": pack_u8(to_grid(final)), "probes": {n: round(float(final[0, 0, y, x]), 5) for n, (x, y) in PROBES.items()},
                  "min": float(final.min()), "max": float(final.max()),
                  "last_x0_vs_output_max_abs": round(float((pipe.image_processor.resize_antialias(final_from_trace, (H, W), "bilinear", is_aa=False).float().cpu() - final).abs().max()), 5)},
        "seed0_repeat_max_abs": seed0_repeat_max_abs,
        "members": [{"seed": s, "depth": pack_u8(to_grid(m)),
                     "probes": {n: round(float(m[0, 0, y, x]), 5) for n, (x, y) in PROBES.items()}} for s, m in zip(SEEDS, members)],
        "ensemble": {"depth": pack_u8(to_grid(ens)), "probes": {n: round(v, 5) for n, v in r.items()},
                     "mad": pack_u8(to_grid(mad) / max(float(mad.max()), 1e-6)), "mad_max": float(mad.max()),
                     "mad_mean": float(mad.mean()), "mad_probes": {n: round(float(mad[0, 0, y, x]), 5) for n, (x, y) in PROBES.items()},
                     "raw_range": pack_u8(to_grid(raw_spread) / max(float(raw_spread.max()), 1e-6)),
                     "raw_range_max": float(raw_spread.max()), "raw_range_mean": float(raw_spread.mean()),
                     "reduction": "median after per-member scale and shift alignment (pipeline.ensemble_depth)",
                     "uncertainty": "median absolute deviation of aligned members"},
        "metric": {"label": "constructed anchors", "anchors_m": anchors, "r": {k: round(r[k], 5) for k in anchors},
                   "s": s, "b": b, "probe_m": {n: round(s * v + b, 4) for n, v in r.items()}},
    }
    strip = lambda o: {k: strip(v) for k, v in o.items() if k not in ("depth", "mad", "raw_range")} if isinstance(o, dict) \
        else [strip(v) for v in o] if isinstance(o, list) else o
    (HERE / "run.json").write_text(json.dumps(strip(data), indent=1) + "\n")
    (HERE / "depth-data.js").write_text("window.marigoldRealRun = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(json.dumps({"timing": timing, "final_probes": data["final"]["probes"], "ensemble_probes": data["ensemble"]["probes"],
                      "mad_mean": data["ensemble"]["mad_mean"], "metric": data["metric"],
                      "peak_mps": meta["peak_mps_driver_bytes_at_hook_boundaries"]}, indent=1))


if __name__ == "__main__":
    main()
