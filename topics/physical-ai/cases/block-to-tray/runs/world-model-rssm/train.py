"""Train a compact PlaNet/Dreamer-style recurrent state-space model (RSSM) on synthetic
top-view carry frames, then capture its internals for the browser chapter.

Reproduce from the repository root:
  ./install.sh pytorch-profiler
  .local/tools/pytorch-profiler/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/world-model-rssm/train.py

Writes topics/physical-ai/course/dreamer-data.js (window.dreamerCapture) and prints a summary.
Everything here is synthetic: the frames are rendered by `render` below, the model is trained
from scratch on this machine, and no upstream weights are loaded.

Model structure follows Hafner et al., PlaNet (arXiv 1811.04551, Section 3, Eq. 4) and Dreamer
(arXiv 1912.01603, Sections 2 and 4, Eq. 10, Appendix A): a deterministic GRU path h, a diagonal-Gaussian
stochastic path z, a transition prior p(z_t | h_t), a representation posterior
q(z_t | h_t, e_t), and an image decoder p(o_t | h_t, z_t). The KL is balanced as in
DreamerV2 (arXiv 2010.02193, Section 2.1, alpha = 0.8). There is no reward head and no actor or critic.
Training runs on MPS by default (pass --device cpu for deterministic CPU kernels); every capture runs on CPU.
"""
import argparse
import base64
import json
import math
import platform
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[3] / "course" / "dreamer-data.js"

SEED = 7
IMG_H, IMG_W, PX = 32, 64, 4          # frame size in pixels, pixels per centimeter
X_LEFT, Y_TOP = -2.0, 3.0             # carry-frame cm at the left and top image edges
T = 10                                # frames per episode, one per 100 ms decision tick
Z, HDIM, HID, A = 16, 64, 64, 2       # stochastic, deterministic, hidden widths; action size
ACTION_SCALE = 4.0                    # actions enter the network as cm / 4
TRAIN_EPISODES, HELDOUT = 3000, 400
BATCH, LR, CLIP = 32, 1e-3, 100.0
BETA, BALANCE, FREE_NATS = 1.0, 0.8, 0.0
STEP_CHOICES = [1.0, 1.5, 2.0, 2.0, 2.0, 2.5, 3.0, 4.0]
BLOCK_HALF = 0.8                      # a 1.6 cm block
FINGER = (0.8, 1.1, 1.1)              # finger inner and outer offset in y, half-length in x (cm)
TRAY = (12.0, 0.0, 1.9, 1.5)          # center x, y, outer and inner half-size in cm
FIXTURE = (6.0, 0.0, 1.5)
COLORS = {"table": (0.87, 0.89, 0.86), "fixture": (0.66, 0.42, 0.25), "tray": (0.85, 0.63, 0.24),
          "block": (0.15, 0.38, 0.86), "finger": (0.35, 0.39, 0.43), "wrist": (0.22, 0.27, 0.32)}

# The story episodes. Commands are carry-frame Δx in cm per tick; Δy follows the detour.
STORY_COMMANDS = [2, 2, 2, 4, 1, 1, 0, 0, 0]
STORY_SLIP_FRAME, STORY_KEEP = 4, 0.5  # first frame that shows the lag; fraction of motion the block keeps
STORY_OCCLUDED = [4, 5]


def path_y(x):
    """Lateral offset of the planned detour around the fixture (−2.6 cm at x = 6)."""
    return -2.6 * math.sin(math.pi * min(max(x, 0.0), 12.0) / 12.0)


def simulate(rng=None, commands=None, gain=1.0, slip_frame=None, keep=0.5, occluded=()):
    """One carry. The arm realizes gain × command. After slip onset the block keeps only
    `keep` of the gripper's displacement, so it falls behind the fingers."""
    if rng is not None:
        gain = 1.0 if rng.random() < 0.7 else float(rng.uniform(0.65, 0.9))
        slip_frame = int(rng.integers(2, 9)) if rng.random() < 0.4 else None
        keep = float(rng.uniform(0.3, 0.7))
        occluded = ()
        if rng.random() < 0.25:
            start = int(rng.integers(2, 8))
            occluded = tuple(range(start, min(T, start + int(rng.integers(1, 4)))))
    grip, block = np.zeros(2), np.zeros(2)
    states, actions = [], []
    for t in range(T):
        states.append([grip[0], grip[1], block[0], block[1], float(t in occluded)])
        if t == T - 1:
            actions.append([0.0, 0.0])
            break
        if commands is not None:
            dx = float(commands[t])
        else:
            dx = min(float(rng.choice(STEP_CHOICES)), 12.0 - grip[0])
            dx = dx if dx >= 0.05 else 0.0
        dy = path_y(grip[0] + dx) - grip[1] if dx > 0 else 0.0
        move = gain * np.array([dx, dy])
        slipping = slip_frame is not None and t + 1 >= slip_frame
        grip = grip + move
        block = block + (keep * move if slipping else move)
        actions.append([dx, dy])
    final = states[-1]
    success = abs(final[2] - TRAY[0]) <= TRAY[3] and abs(final[3] - TRAY[1]) <= TRAY[3]
    return {"states": np.array(states, np.float32), "actions": np.array(actions, np.float32),
            "gain": gain, "slip_frame": slip_frame, "keep": keep, "occluded": list(occluded),
            "success": bool(success)}


# ---------------------------------------------------------------- rendering
COL_EDGES = X_LEFT + np.arange(IMG_W + 1) / PX
ROW_TOP = Y_TOP - np.arange(IMG_H) / PX
ROW_BOTTOM = ROW_TOP - 1 / PX


def rect_cover(x0, x1, y0, y1):
    """Exact area fraction of each pixel covered by axis-aligned rectangles, (N, H, W)."""
    cx = np.clip(np.minimum(x1[:, None], COL_EDGES[None, 1:]) - np.maximum(x0[:, None], COL_EDGES[None, :-1]), 0, None) * PX
    cy = np.clip(np.minimum(y1[:, None], ROW_TOP[None]) - np.maximum(y0[:, None], ROW_BOTTOM[None]), 0, None) * PX
    return cy[:, :, None] * cx[:, None, :]


def static_layers():
    sub = 8
    xs = X_LEFT + (np.arange(IMG_W * sub) + 0.5) / (PX * sub)
    ys = Y_TOP - (np.arange(IMG_H * sub) + 0.5) / (PX * sub)
    inside = (xs[None] - FIXTURE[0]) ** 2 + (ys[:, None] - FIXTURE[1]) ** 2 <= FIXTURE[2] ** 2
    disk = inside.reshape(IMG_H, sub, IMG_W, sub).mean((1, 3))
    cx, cy, outer, inner = TRAY
    one = np.ones(1)
    tray = rect_cover(one * (cx - outer), one * (cx + outer), one * (cy - outer), one * (cy + outer))[0]
    tray -= rect_cover(one * (cx - inner), one * (cx + inner), one * (cy - inner), one * (cy + inner))[0]
    return disk, tray


DISK, TRAY_MASK = static_layers()


def render(states):
    """states (N, 5): gripper x, y, block x, y, occluded flag → uint8 frames (N, 3, H, W)."""
    s = np.asarray(states, np.float64)
    n = len(s)
    img = np.empty((n, IMG_H, IMG_W, 3))
    img[:] = COLORS["table"]

    def paint(alpha, color):
        img[:] = img * (1 - alpha[..., None]) + np.asarray(color) * alpha[..., None]

    paint(np.broadcast_to(DISK, (n, IMG_H, IMG_W)), COLORS["fixture"])
    paint(np.broadcast_to(TRAY_MASK, (n, IMG_H, IMG_W)), COLORS["tray"])
    gx, gy, bx, by, occ = s.T
    paint(rect_cover(bx - BLOCK_HALF, bx + BLOCK_HALF, by - BLOCK_HALF, by + BLOCK_HALF), COLORS["block"])
    for side in (1, -1):
        a, b = gy + side * FINGER[0], gy + side * FINGER[1]
        paint(rect_cover(gx - FINGER[2], gx + FINGER[2], np.minimum(a, b), np.maximum(a, b)), COLORS["finger"])
    wrist = rect_cover(gx - 4.0, gx + 1.6, gy - 2.4, np.full(n, Y_TOP + 1)) * occ[:, None, None]
    paint(wrist, COLORS["wrist"])
    return np.round(img.transpose(0, 3, 1, 2) * 255).clip(0, 255).astype(np.uint8)


def to_input(frames_u8):
    return torch.as_tensor(frames_u8, dtype=torch.float32) / 255.0 - 0.5


# ---------------------------------------------------------------- model
class Encoder(nn.Module):
    """3 × 32 × 64 frame → 32 × 4 × 8 feature map → embedding e of 1,024 numbers."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 4, 2, 1)
        self.conv2 = nn.Conv2d(16, 32, 4, 2, 1)
        self.conv3 = nn.Conv2d(32, 32, 4, 2, 1)

    def forward(self, x):
        x = F.elu(self.conv1(x))
        x = F.elu(self.conv2(x))
        return F.elu(self.conv3(x)).flatten(1)


class Decoder(nn.Module):
    """(h, z) of 80 numbers → 64 × 4 × 8 → three transposed convolutions → 3 × 32 × 64 frame."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(HDIM + Z, 64 * 4 * 8)
        self.up1 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.up2 = nn.ConvTranspose2d(32, 16, 4, 2, 1)
        self.up3 = nn.ConvTranspose2d(16, 3, 4, 2, 1)

    def forward(self, s):
        x = self.fc(s).view(-1, 64, 4, 8)
        x = F.elu(self.up1(x))
        x = F.elu(self.up2(x))
        return self.up3(x)


class RSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(Z + A, HID), nn.ELU())
        self.gru = nn.GRUCell(HID, HDIM)
        self.prior = nn.Sequential(nn.Linear(HDIM, HID), nn.ELU(), nn.Linear(HID, 2 * Z))
        self.post = nn.Sequential(nn.Linear(HDIM + 1024, HID), nn.ELU(), nn.Linear(HID, 2 * Z))

    @staticmethod
    def gaussian(raw):
        mean, std = raw.chunk(2, -1)
        return mean, F.softplus(std) + 0.1

    def memory(self, h, z, a):
        return self.gru(self.pre(torch.cat([z, a / ACTION_SCALE], -1)), h)


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.rssm, self.decoder = Encoder(), RSSM(), Decoder()


def kl_gauss(qm, qs, pm, ps):
    """KL(q ‖ p) for diagonal Gaussians, per dimension, in nats."""
    return torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5


def observe(model, frames, actions, sample=True):
    """Filter a batch of sequences. frames (B, T, 3, H, W) centered floats, actions (B, T, 2)."""
    b = frames.shape[0]
    emb = model.encoder(frames.flatten(0, 1)).view(b, T, -1)
    h = frames.new_zeros(b, HDIM)
    z = frames.new_zeros(b, Z)
    a = frames.new_zeros(b, A)
    out = {k: [] for k in ("h", "z", "pm", "ps", "qm", "qs")}
    for t in range(T):
        h = model.rssm.memory(h, z, a)
        pm, ps = model.rssm.gaussian(model.rssm.prior(h))
        qm, qs = model.rssm.gaussian(model.rssm.post(torch.cat([h, emb[:, t]], -1)))
        z = qm + qs * torch.randn_like(qs) if sample else qm
        for k, v in zip(out, (h, z, pm, ps, qm, qs)):
            out[k].append(v)
        a = actions[:, t]
    return {k: torch.stack(v, 1) for k, v in out.items()}


def loss_terms(model, frames, actions):
    post = observe(model, frames, actions)
    feat = torch.cat([post["h"], post["z"]], -1).flatten(0, 1)
    recon = model.decoder(feat)
    target = frames.flatten(0, 1)
    rec = 0.5 * (recon - target).square().sum((1, 2, 3)).mean()
    qm, qs, pm, ps = post["qm"], post["qs"], post["pm"], post["ps"]
    kl_value = kl_gauss(qm, qs, pm, ps).sum(-1)                        # (B, T)
    to_prior = kl_gauss(qm.detach(), qs.detach(), pm, ps).sum(-1)       # trains the prior
    to_post = kl_gauss(qm, qs, pm.detach(), ps.detach()).sum(-1)        # regularizes the posterior
    balanced = BALANCE * to_prior.clamp(min=FREE_NATS) + (1 - BALANCE) * to_post.clamp(min=FREE_NATS)
    return rec + BETA * balanced.mean(), rec, kl_value.mean()


# ---------------------------------------------------------------- data
def make_dataset(rng, n):
    episodes = [simulate(rng) for _ in range(n)]
    states = np.stack([e["states"] for e in episodes])
    frames = render(states.reshape(-1, 5)).reshape(n, T, 3, IMG_H, IMG_W)
    actions = np.stack([e["actions"] for e in episodes])
    return episodes, torch.from_numpy(frames), torch.from_numpy(actions)


def train(model, frames, actions, updates, device):
    """Adam on random whole episodes. Batches are drawn on the CPU generator, then moved to `device`."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=LR * 0.05)
    gen = torch.Generator().manual_seed(SEED)
    curve, window = [], []
    start = time.perf_counter()
    for step in range(updates):
        idx = torch.randint(len(frames), (BATCH,), generator=gen)
        loss, rec, kl = loss_terms(model, to_input(frames[idx]).to(device), actions[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        window.append((rec.item(), kl.item()))
        if len(window) == 20:
            r, k = np.mean(window, 0)
            curve.append([step + 1, round(float(r), 3), round(float(k), 3)])
            window = []
            if (step + 1) % 500 == 0:
                print(f"update {step + 1}: recon {r:.2f}  KL {k:.2f}  ({time.perf_counter() - start:.0f} s)", flush=True)
    model.to("cpu")
    return {"updates": updates, "device": device, "wall_s": round(time.perf_counter() - start, 2), "curve": curve}


# ---------------------------------------------------------------- inspection helpers
COL_CENTERS = X_LEFT + (np.arange(IMG_W) + 0.5) / PX
ROW_CENTERS = Y_TOP - (np.arange(IMG_H) + 0.5) / PX


def blue_centroid(img01):
    """Read the block's center from a frame: weighted centroid of strongly blue pixels (cm)."""
    r, g, b = img01
    w = np.clip((b - np.maximum(r, g) - 0.15) / 0.3, 0, 1)
    mass = w.sum()
    if mass < 15:   # a fully visible block contributes about 41 pixels
        return None
    return [float((w.sum(0) @ COL_CENTERS) / mass), float((w.sum(1) @ ROW_CENTERS) / mass)]


def decode01(model, h, z):
    with torch.no_grad():
        x = model.decoder(torch.cat([h, z], -1)) + 0.5
    return x.clamp(0, 1).numpy()


def png_uri(img01, step=1):
    """Minimal RGB PNG encoder (no Pillow in the profiler venv). Decoded frames are stored with
    step=8 (5 bits per channel, as in PlaNet's image preprocessing) to keep the browser file small."""
    rgb = np.minimum(np.round(np.asarray(img01).transpose(1, 2, 0) * 255 / step) * step, 255).astype(np.uint8)
    h, w, _ = rgb.shape
    rows = []
    prev = np.zeros(w * 3, np.int16)
    for i in range(h):
        row = rgb[i].reshape(-1).astype(np.int16)
        left = np.concatenate([np.zeros(3, np.int16), row[:-3]])
        options = [(0, row), (1, row - left), (2, row - prev)]
        kind, data = min(options, key=lambda o: np.abs(((o[1] + 128) % 256) - 128).sum())
        rows.append(bytes([kind]) + (data % 256).astype(np.uint8).tobytes())
        prev = row

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def r4(x, d=4):
    return [round(float(v), d) for v in np.asarray(x).reshape(-1)]


@torch.no_grad()
def trace_episode(model, episode, skip=()):
    """Filter one episode with posterior means and record every stage the chapter draws."""
    frames = render(episode["states"])
    x_in = to_input(frames)
    acts = torch.as_tensor(episode["actions"])
    rssm = model.rssm
    w_ih, w_hh, b_ih, b_hh = rssm.gru.weight_ih, rssm.gru.weight_hh, rssm.gru.bias_ih, rssm.gru.bias_hh
    h = torch.zeros(1, HDIM)
    z = torch.zeros(1, Z)
    a = torch.zeros(1, A)
    ticks, states = [], []
    for t in range(T):
        x = rssm.pre(torch.cat([z, a / ACTION_SCALE], -1))
        gi, gh = x @ w_ih.T + b_ih, h @ w_hh.T + b_hh
        reset = torch.sigmoid(gi[:, :HDIM] + gh[:, :HDIM])
        keep = torch.sigmoid(gi[:, HDIM:2 * HDIM] + gh[:, HDIM:2 * HDIM])
        cand = torch.tanh(gi[:, 2 * HDIM:] + reset * gh[:, 2 * HDIM:])
        h_new = rssm.gru(x, h)
        assert torch.allclose(h_new, (1 - keep) * cand + keep * h, atol=1e-5)
        h_prev, h = h, h_new
        pm, ps = rssm.gaussian(rssm.prior(h))
        if t in skip:
            emb, qm, qs = None, pm, ps
        else:
            emb = model.encoder(x_in[t:t + 1])
            qm, qs = rssm.gaussian(rssm.post(torch.cat([h, emb], -1)))
        kl = kl_gauss(qm, qs, pm, ps)[0]
        post_img, prior_img = decode01(model, h, qm)[0], decode01(model, h, pm)[0]
        obs01 = frames[t] / 255.0
        st = episode["states"][t]
        tick = {
            "t": t, "grip": r4(st[:2], 3), "block": r4(st[2:4], 3), "occluded": bool(st[4]),
            "skipped": t in skip, "action": r4(episode["actions"][t], 3),
            "kl": round(float(kl.sum()), 4), "klDims": r4(kl, 4),
            "h": r4(h, 3), "reset": round(float(reset.mean()), 4), "keep": r4(keep, 2),
            "keepMean": round(float(keep.mean()), 4),
            "hChange": round(float((h - h_prev).norm()), 4),
            "prior": {"mean": r4(pm, 4), "std": r4(ps, 4)},
            "post": {"mean": r4(qm, 4), "std": r4(qs, 4)},
            "frames": {"obs": png_uri(obs01), "post": None if t in skip else png_uri(post_img, 8), "prior": png_uri(prior_img, 8)},
            "read": {k: None if v is None else r4(v, 3) for k, v in
                     (("obs", blue_centroid(obs01)), ("post", blue_centroid(post_img)), ("prior", blue_centroid(prior_img)))},
            # Reconstruction term in training units: 0.5 × squared error summed over 6,144 values.
            "err": {"post": round(float(0.5 * ((post_img - obs01) ** 2).sum()), 3),
                    "prior": round(float(0.5 * ((prior_img - obs01) ** 2).sum()), 3)},
        }
        if emb is not None:
            e = emb[0].numpy()
            lo, hi = float(e.min()), float(e.max())
            q = np.round((e - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)
            tick["embed"] = {"lo": round(lo, 4), "hi": round(hi, 4), "u8": base64.b64encode(q.tobytes()).decode(),
                             "norm": round(float(np.linalg.norm(e)), 3)}
        ticks.append(tick)
        states.append((h.clone(), qm.clone()))
        z = qm
        a = acts[t:t + 1]
    return ticks, states


@torch.no_grad()
def imagine(model, episode, states, start, samples=8):
    """Open-loop rollout from the posterior state at `start`, using recorded actions only."""
    acts = torch.as_tensor(episode["actions"])
    h, z = states[start]
    gen = torch.Generator().manual_seed(SEED + start)
    hs, zs = h.repeat(samples, 1), z.repeat(samples, 1)
    out = []
    for t in range(start + 1, T):
        a = acts[t - 1:t]
        h = model.rssm.memory(h, z, a)
        pm, ps = model.rssm.gaussian(model.rssm.prior(h))
        z = pm
        hs = model.rssm.memory(hs, zs, a.repeat(samples, 1))
        sm, ss = model.rssm.gaussian(model.rssm.prior(hs))
        zs = sm + ss * torch.randn(sm.shape, generator=gen)
        img = decode01(model, h, z)[0]
        sample_imgs = decode01(model, hs, zs)
        sample_x = [blue_centroid(im) for im in sample_imgs]
        read = blue_centroid(img)
        out.append({"t": t, "frame": png_uri(img, 8), "read": None if read is None else r4(read, 3),
                    "samples": [None if p is None else round(p[0], 3) for p in sample_x],
                    "std": round(float(ps.mean()), 4)})
    return out


def latent_features(model, frames, actions, chunk=200):
    feats_post, feats_prior, kls = [], [], []
    with torch.no_grad():
        for i in range(0, len(frames), chunk):
            o = observe(model, to_input(frames[i:i + chunk]), actions[i:i + chunk], sample=False)
            feats_post.append(torch.cat([o["h"], o["qm"]], -1))
            feats_prior.append(torch.cat([o["h"], o["pm"]], -1))
            kls.append(kl_gauss(o["qm"], o["qs"], o["pm"], o["ps"]).sum(-1))
    return torch.cat(feats_post).numpy(), torch.cat(feats_prior).numpy(), torch.cat(kls).numpy()


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


@torch.no_grad()
def heldout_report(model, episodes, frames, actions):
    _, _, kls = latent_features(model, frames, actions)
    # Surprise by event type.
    cats = {"first frame": [], "first motion": [], "quiet": [], "slip onset": [], "slip continues": [],
            "occlusion begins": [], "during occlusion": [], "occlusion ends": []}
    for i, e in enumerate(episodes):
        occl = set(e["occluded"])
        for t in range(T):
            k = kls[i, t]
            if t == 0:
                cats["first frame"].append(k)
            elif t == 1:
                cats["first motion"].append(k)
            elif t in occl and t - 1 not in occl:
                cats["occlusion begins"].append(k)
            elif t in occl:
                cats["during occlusion"].append(k)
            elif occl and t - 1 in occl:
                cats["occlusion ends"].append(k)
            elif e["slip_frame"] == t:
                cats["slip onset"].append(k)
            elif e["slip_frame"] is not None and t > e["slip_frame"]:
                cats["slip continues"].append(k)
            else:
                cats["quiet"].append(k)
    kl_stats = {k: {"n": len(v), "median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3)}
                for k, v in cats.items() if v}
    # Open-loop imagination error by horizon, from the posterior state at tick 1.
    start = 1
    err_by_h = {"quiet": [[] for _ in range(T - 1 - start)], "slip": [[] for _ in range(T - 1 - start)]}
    vis_ratio = []
    for i, e in enumerate(episodes):
        st = e["states"]
        _, states = trace_lite(model, frames[i], actions[i])
        h, z = states[start]
        slip_seen = False
        for j, t in enumerate(range(start + 1, T)):
            h = model.rssm.memory(h, z, actions[i, t - 1:t])
            z, _ = model.rssm.gaussian(model.rssm.prior(h))
            if e["slip_frame"] is not None and e["slip_frame"] <= t:
                slip_seen = True
            img = decode01(model, h, z)[0]
            read = blue_centroid(img)
            truth_visible = st[t, 4] == 0
            if truth_visible:
                vis_ratio.append(read is not None)
            if read is not None and truth_visible:
                err_by_h["slip" if slip_seen else "quiet"][j].append(abs(read[0] - st[t, 2]))
    horizon = {k: [round(float(np.mean(v)), 3) if v else None for v in rows] for k, rows in err_by_h.items()}
    counts = {k: [len(v) for v in rows] for k, rows in err_by_h.items()}
    # Surprise as a failure score.
    max_kl = kls[:, 2:].max(1)
    fail = np.array([not e["success"] for e in episodes])
    groups = {}
    for i, e in enumerate(episodes):
        kind = ("slip" if e["slip_frame"] is not None else "no slip") + (" · occluded" if e["occluded"] else "") + \
               (" · partial travel" if e["gain"] < 1 else "")
        groups.setdefault(kind, []).append(i)
    # One row per held-out episode: [max KL after tick 1, failed, slipped, occluded, partial travel].
    points = [[round(float(max_kl[i]), 2), int(fail[i]), int(e["slip_frame"] is not None), int(bool(e["occluded"])),
               int(e["gain"] < 1)] for i, e in enumerate(episodes)]
    quiet_p95 = float(np.percentile(cats["quiet"], 95))
    flagged = max_kl > quiet_p95 * 2
    return {
        "episodes": len(episodes),
        "kl": kl_stats,
        "imagination": {"start_tick": start, "mean_abs_err_cm": horizon, "counts": counts,
                        "decoded_block_found": round(float(np.mean(vis_ratio)), 3)},
        "surprise_vs_failure": {"auc": round(auc(max_kl, fail), 3), "failures": int(fail.sum()),
                                "threshold": round(quiet_p95 * 2, 3),
                                "flagged_success": int((flagged & ~fail).sum()), "flagged_failure": int((flagged & fail).sum()),
                                "missed_failure": int((~flagged & fail).sum()), "quiet_success": int((~flagged & ~fail).sum()),
                                "points": points,
                                "groups": {k: {"n": len(v), "fail": int(fail[v].sum()),
                                               "median_max_kl": round(float(np.median(max_kl[v])), 3)} for k, v in groups.items()}},
    }


@torch.no_grad()
def trace_lite(model, frames_u8, actions):
    x_in = to_input(frames_u8)
    h, z, a = torch.zeros(1, HDIM), torch.zeros(1, Z), torch.zeros(1, A)
    states = []
    emb = model.encoder(x_in)
    for t in range(T):
        h = model.rssm.memory(h, z, a)
        qm, _ = model.rssm.gaussian(model.rssm.post(torch.cat([h, emb[t:t + 1]], -1)))
        states.append((h, qm))
        z, a = qm, actions[t:t + 1]
    return None, states


# ---------------------------------------------------------------- measurement
def benchmark(fn, sync=lambda: None, warmups=30, repeats=300):
    for _ in range(warmups):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        begin = time.perf_counter_ns()
        fn()
        sync()
        times.append((time.perf_counter_ns() - begin) / 1e6)
    times.sort()
    return {"median_ms": round(median(times), 4), "p10_ms": round(times[len(times) // 10], 4),
            "p90_ms": round(times[9 * len(times) // 10], 4), "repeats": repeats, "warmups": warmups}


def step_functions(enc, rssm, dec, frame, h, z, a):
    def imagine_step():
        hh = rssm.memory(h, z, a)
        return rssm.gaussian(rssm.prior(hh))

    def observe_step():
        hh = rssm.memory(h, z, a)
        rssm.gaussian(rssm.prior(hh))
        return rssm.gaussian(rssm.post(torch.cat([hh, enc(frame)], -1)))

    def decode_step():
        return dec(torch.cat([h, z], -1))
    return {"observe": observe_step, "imagine": imagine_step, "decode": decode_step}


class DreamerV1Sized(nn.Module):
    """Layer shapes reconstructed from Dreamer's published configuration (64 × 64 RGB, CNN depth 32,
    deterministic 200, stochastic 30, hidden 200). Random weights: used only to count and time."""
    def __init__(self, actions=6, depth=32, deter=200, stoch=30, hidden=200):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, depth, 4, 2), nn.ReLU(), nn.Conv2d(depth, 2 * depth, 4, 2), nn.ReLU(),
                                 nn.Conv2d(2 * depth, 4 * depth, 4, 2), nn.ReLU(), nn.Conv2d(4 * depth, 8 * depth, 4, 2),
                                 nn.ReLU(), nn.Flatten())
        self.pre = nn.Sequential(nn.Linear(stoch + actions, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior = nn.Sequential(nn.Linear(deter, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))
        self.post = nn.Sequential(nn.Linear(deter + 1024, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))
        self.fc = nn.Linear(deter + stoch, 32 * depth)
        self.dec = nn.Sequential(nn.ConvTranspose2d(32 * depth, 4 * depth, 5, 2), nn.ReLU(),
                                 nn.ConvTranspose2d(4 * depth, 2 * depth, 5, 2), nn.ReLU(),
                                 nn.ConvTranspose2d(2 * depth, depth, 6, 2), nn.ReLU(),
                                 nn.ConvTranspose2d(depth, 3, 6, 2))
        self.deter, self.stoch, self.actions = deter, stoch, actions

    def memory(self, h, z, a):
        return self.gru(self.pre(torch.cat([z, a], -1)), h)

    gaussian = staticmethod(RSSM.gaussian)

    def decode(self, s):
        return self.dec(self.fc(s).view(-1, self.fc.out_features, 1, 1))


def measure(model, device, threads=None):
    if threads:
        torch.set_num_threads(threads)
    m = model.to(device).eval()
    frame = torch.zeros(1, 3, IMG_H, IMG_W, device=device)
    h, z, a = torch.zeros(1, HDIM, device=device), torch.zeros(1, Z, device=device), torch.zeros(1, A, device=device)
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
    fns = step_functions(m.encoder, m.rssm, m.decoder, frame, h, z, a)
    with torch.no_grad():
        result = {k: benchmark(fn, sync) for k, fn in fns.items()}
    model.to("cpu")
    return result


def measure_dreamer_sized(device, threads=None):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    m = DreamerV1Sized().to(device).eval()
    frame = torch.zeros(1, 3, 64, 64, device=device)
    h, z, a = torch.zeros(1, m.deter, device=device), torch.zeros(1, m.stoch, device=device), torch.zeros(1, m.actions, device=device)
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)

    class Shim:
        pass
    rssm = Shim()
    rssm.memory, rssm.gaussian, rssm.prior, rssm.post = m.memory, m.gaussian, m.prior, m.post
    fns = step_functions(m.enc, rssm, m.decode, frame, h, z, a)
    with torch.no_grad():
        result = {k: benchmark(fn, sync) for k, fn in fns.items()}
        shapes = {"embed": list(m.enc(frame).shape), "decoded": list(m.decode(torch.cat([h, z], -1)).shape)}
    params = {"encoder": count(m.enc), "rssm": count(m.pre) + count(m.gru) + count(m.prior) + count(m.post),
              "decoder": count(m.fc) + count(m.dec)}
    params["total"] = sum(params.values())
    return result, params, shapes


def count(module):
    return sum(p.numel() for p in module.parameters())


def hook_shapes(model):
    """Record actual input/output shapes for one observed tick (batch 1) with forward hooks."""
    shapes, handles = {}, []
    named = {"conv1": model.encoder.conv1, "conv2": model.encoder.conv2, "conv3": model.encoder.conv3,
             "pre": model.rssm.pre, "gru": model.rssm.gru, "prior": model.rssm.prior, "post": model.rssm.post,
             "fc": model.decoder.fc, "up1": model.decoder.up1, "up2": model.decoder.up2, "up3": model.decoder.up3}
    for name, mod in named.items():
        def save(module, inputs, output, name=name):
            shapes[name] = {"in": [list(x.shape) for x in inputs if torch.is_tensor(x)], "out": list(output.shape)}
        handles.append(mod.register_forward_hook(save))
    with torch.no_grad():
        frame = torch.zeros(1, 3, IMG_H, IMG_W)
        h, z, a = torch.zeros(1, HDIM), torch.zeros(1, Z), torch.zeros(1, A)
        hh = model.rssm.memory(h, z, a)
        model.rssm.prior(hh)
        qm, _ = model.rssm.gaussian(model.rssm.post(torch.cat([hh, model.encoder(frame)], -1)))
        model.decoder(torch.cat([hh, qm], -1))
    for hd in handles:
        hd.remove()
    return shapes


def macs(shapes):
    """Multiply-accumulates per tick computed from the hooked shapes (analytic)."""
    def conv(name, k):
        cin, cout = shapes[name]["in"][0][1], shapes[name]["out"][1]
        return cout * shapes[name]["out"][2] * shapes[name]["out"][3] * cin * k * k
    def deconv(name, k):
        cin, cout = shapes[name]["in"][0][1], shapes[name]["out"][1]
        return cin * shapes[name]["in"][0][2] * shapes[name]["in"][0][3] * cout * k * k
    lin = lambda i, o: i * o
    return {"encoder": conv("conv1", 4) + conv("conv2", 4) + conv("conv3", 4),
            "memory": lin(Z + A, HID) + 3 * (HID * HDIM + HDIM * HDIM),
            "prior": lin(HDIM, HID) + lin(HID, 2 * Z),
            "posterior": lin(HDIM + 1024, HID) + lin(HID, 2 * Z),
            "decoder": lin(HDIM + Z, 2048) + deconv("up1", 4) + deconv("up2", 4) + deconv("up3", 4)}


def machine():
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        chip = platform.processor()
    return {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "os": platform.platform(), "chip": chip, "mps": torch.backends.mps.is_available()}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(args.device == "cpu")
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    began = time.perf_counter()
    train_eps, train_frames, train_actions = make_dataset(rng, TRAIN_EPISODES)
    held_eps, held_frames, held_actions = make_dataset(rng, HELDOUT)
    data_s = time.perf_counter() - began
    print(f"rendered {TRAIN_EPISODES + HELDOUT} episodes in {data_s:.1f} s", flush=True)

    model = WorldModel()
    training = train(model, train_frames, train_actions, args.updates, args.device)
    model.eval()

    with torch.no_grad():
        o = observe(model, to_input(held_frames[:200]), held_actions[:200], sample=False)
        rec = model.decoder(torch.cat([o["h"], o["qm"]], -1).flatten(0, 1)) + 0.5
        tgt = held_frames[:200].flatten(0, 1).float() / 255
        held_mse = float((rec.clamp(0, 1) - tgt).square().mean())
    report = heldout_report(model, held_eps, held_frames, held_actions)
    report["recon_mse_per_value"] = round(held_mse, 6)
    # Readout check on true frames.
    true_err = []
    for e in held_eps[:200]:
        frames = render(e["states"])
        for t in range(T):
            if e["states"][t, 4] == 0:
                c = blue_centroid(frames[t] / 255)
                if c is not None:
                    true_err.append(abs(c[0] - e["states"][t, 2]))
    report["centroid_on_true_frames_mean_abs_cm"] = round(float(np.mean(true_err)), 4)

    story = {
        "slip": ("Slip at x = 6 cm", dict(commands=STORY_COMMANDS, slip_frame=STORY_SLIP_FRAME, keep=STORY_KEEP), ()),
        "secure": ("Secure grasp", dict(commands=STORY_COMMANDS), ()),
        "hidden": ("Slip behind the wrist · frames fed", dict(commands=STORY_COMMANDS, slip_frame=STORY_SLIP_FRAME,
                                                             keep=STORY_KEEP, occluded=STORY_OCCLUDED), ()),
        "hiddenSkip": ("Slip behind the wrist · prior only", dict(commands=STORY_COMMANDS, slip_frame=STORY_SLIP_FRAME,
                                                                 keep=STORY_KEEP, occluded=STORY_OCCLUDED), tuple(STORY_OCCLUDED)),
    }
    episodes = {}
    for key, (label, spec, skip) in story.items():
        ep = simulate(**spec)
        ticks, states = trace_episode(model, ep, skip)
        entry = {"label": label, "commands": STORY_COMMANDS, "slipFrame": spec.get("slip_frame"),
                 "keep": spec.get("keep") if spec.get("slip_frame") else None, "occluded": list(spec.get("occluded", ())),
                 "skip": list(skip), "success": ep["success"], "ticks": ticks}
        if key in ("slip", "secure"):
            entry["imagine"] = {str(k): imagine(model, ep, states, k) for k in range(T - 1)}
        episodes[key] = entry
    # The four story episodes share frames and commands through tick 3, so those ticks (and the
    # secure episode's imagination from ticks 0–3) are identical. Store them once; the page reuses slip's.
    shared = {"ticks": [], "imagine": []}
    for key, ep in episodes.items():
        if key == "slip":
            continue
        for t in range(T):
            if json.dumps(ep["ticks"][t]) == json.dumps(episodes["slip"]["ticks"][t]):
                ep["ticks"][t] = None
                shared["ticks"].append([key, t])
        for k, rollout in ep.get("imagine", {}).items():
            if json.dumps(rollout) == json.dumps(episodes["slip"]["imagine"][k]):
                ep["imagine"][k] = None
                shared["imagine"].append([key, int(k)])

    shapes = hook_shapes(model)
    params = {"encoder": count(model.encoder), "memory": count(model.rssm.pre) + count(model.rssm.gru),
              "prior": count(model.rssm.prior), "posterior": count(model.rssm.post), "decoder": count(model.decoder)}
    params["total"] = sum(params.values())

    timing = {"cpu_1_thread": measure(model, "cpu", 1), "cpu_8_threads": measure(model, "cpu", 8)}
    dreamer_timing = {"cpu_1_thread": None, "mps": None}
    dreamer_timing["cpu_1_thread"], dreamer_params, dreamer_shapes = measure_dreamer_sized("cpu", 1)
    if torch.backends.mps.is_available():
        timing["mps"] = measure(model, "mps")
        dreamer_timing["mps"], _, _ = measure_dreamer_sized("mps")
    torch.set_num_threads(8)

    capture = {
        "machine": machine(), "created": time.strftime("%Y-%m-%d"),
        "config": {"seed": SEED, "image": [3, IMG_H, IMG_W], "pxPerCm": PX, "xLeft": X_LEFT, "yTop": Y_TOP, "T": T,
                   "tick_s": 0.1, "z": Z, "h": HDIM, "hidden": HID, "embed": 1024, "actionScale": ACTION_SCALE,
                   "trainEpisodes": TRAIN_EPISODES, "heldoutEpisodes": HELDOUT, "batch": BATCH, "seqLen": T,
                   "lr": LR, "beta": BETA, "balance": BALANCE, "freeNats": FREE_NATS, "clip": CLIP,
                   "stepChoices": STEP_CHOICES, "trainDevice": args.device, "cpuThreads": 8,
                   "mixture": {"partialTravel": 0.3, "gainRange": [0.65, 0.9], "slip": 0.4, "slipFrames": [2, 8],
                               "keepRange": [0.3, 0.7], "occlusion": 0.25, "occlusionLength": [1, 3]},
                   "colors": COLORS, "tray": TRAY, "fixture": FIXTURE, "blockHalf": BLOCK_HALF},
        "training": training, "heldout": report, "params": params, "shapes": shapes, "macs": macs(shapes),
        "timing": timing, "dreamerV1Sized": {"timing": dreamer_timing, "params": dreamer_params, "shapes": dreamer_shapes},
        "episodes": episodes, "sharedWithSlip": shared, "runtime_s": None,
    }
    capture["runtime_s"] = round(time.perf_counter() - began, 1)
    summary = {k: v for k, v in capture.items() if k not in ("episodes",)}
    summary["training"] = {k: v for k, v in training.items() if k != "curve"}
    summary["heldout"] = {k: v for k, v in report.items() if k != "surprise_vs_failure"}
    summary["heldout"]["surprise_vs_failure"] = {k: v for k, v in report["surprise_vs_failure"].items() if k != "points"}
    print(json.dumps(summary, indent=1))
    for key, ep in episodes.items():
        ticks = [t or episodes["slip"]["ticks"][i] for i, t in enumerate(ep["ticks"])]
        print(key, "KL", [t["kl"] for t in ticks])
        print("   block", [t["block"][0] for t in ticks])
        for kind in ("post", "prior"):
            print(f"   {kind} read", [None if t["read"][kind] is None else round(t["read"][kind][0], 2) for t in ticks])
            print(f"   {kind} err", [t["err"][kind] for t in ticks])
        if ep.get("imagine") and ep["imagine"].get("3"):
            print("   imagine from 3", [(s["t"], None if s["read"] is None else round(s["read"][0], 2)) for s in ep["imagine"]["3"]])
    if not args.no_write:
        text = "// Generated by cases/block-to-tray/runs/world-model-rssm/train.py. Do not edit by hand.\n"
        text += "window.dreamerCapture = " + json.dumps(capture, separators=(",", ":")) + ";\n"
        TARGET.write_text(text)
        print(f"wrote {TARGET} ({len(text) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
