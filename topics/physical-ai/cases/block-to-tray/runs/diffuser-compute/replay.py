"""Train a compact Diffuser-style temporal U-Net and save its actual trajectories and CPU measurements."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import platform
from statistics import median
import time

import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity, record_function

torch.set_num_threads(1)
torch.manual_seed(27)
HORIZON, STEPS, UPDATES, BATCH = 16, 16, 560, 16
G = torch.linspace(0, 1, HORIZON)
SCHEDULE = torch.arange(STEPS + 1, dtype=torch.float64) / STEPS
COSINE = torch.cos((SCHEDULE + 0.008) / 1.008 * math.pi / 2) ** 2
BETAS = (1 - COSINE[1:] / COSINE[:-1]).clamp(max=0.999).float()
ALPHAS = 1 - BETAS
ABAR = ALPHAS.cumprod(0)

def trajectories(n):
    """Positive and negative smooth detours, in [dx, dy, x, y] feature order."""
    amplitude = (2.1 + 1.4 * torch.rand(n, 1)) * (2 * torch.randint(2, (n, 1)) - 1)
    stretch = (torch.rand(n, 1) - 0.5) * 0.10
    phase = G + stretch * torch.sin(math.pi * G)
    x = phase * 12
    y = amplitude * torch.sin(math.pi * phase).square()
    dx, dy = torch.diff(x, append=x[:, -1:]), torch.diff(y, append=y[:, -1:])
    return torch.stack([dx, dy, (x - 6) / 6, y / 4], dim=-1)

def pin(x):
    x[:, 0, 2:] = x.new_tensor([-1., 0.])
    x[:, -1, 2:] = x.new_tensor([1., 0.])
    return x

def conv_block(cin, cout):
    return nn.Sequential(nn.Conv1d(cin, cout, 5, padding=2), nn.GroupNorm(4, cout), nn.Mish())

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = conv_block(cin, cout)
        self.conv2 = conv_block(cout, cout)
        self.step = nn.Sequential(nn.Mish(), nn.Linear(8, cout))
        self.shortcut = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, t):
        return self.conv2(self.conv1(x) + self.step(t).unsqueeze(-1)) + self.shortcut(x)

class Pair(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.first = ResidualBlock(cin, cout)
        self.second = ResidualBlock(cout, cout)
    def forward(self, x, t):
        return self.second(self.first(x, t), t)

class TemporalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.exp(-math.log(10000) * torch.arange(4) / 3))
        self.time = nn.Sequential(nn.Linear(8, 32), nn.Mish(), nn.Linear(32, 8))
        self.encode = nn.ModuleList([Pair(4, 8), Pair(8, 16), Pair(16, 32)])
        self.down = nn.ModuleList([nn.Conv1d(c, c, 3, stride=2, padding=1) for c in (8, 16)])
        self.middle = Pair(32, 32)
        self.decode = nn.ModuleList([Pair(64, 16), Pair(32, 8)])
        self.up = nn.ModuleList([nn.ConvTranspose1d(c, c, 4, stride=2, padding=1) for c in (16, 8)])
        self.out = nn.Sequential(conv_block(8, 8), nn.Conv1d(8, 4, 1))
        self.tracing = False
    def region(self, name):
        return record_function(name) if self.tracing else nullcontext()
    def forward(self, trajectory, index):
        with self.region("01 embed"):
            phase = index[:, None] * self.freq
            t = self.time(torch.cat([phase.sin(), phase.cos()], 1))
            x = trajectory.transpose(1, 2)
        with self.region("02 encode"):
            skips = []
            for i, layer in enumerate(self.encode):
                x = layer(x, t)
                if i > 0:
                    skips.append(x)
                if i < len(self.down):
                    x = self.down[i](x)
        with self.region("03 middle"):
            x = self.middle(x, t)
        with self.region("04 decode"):
            for layer, up in zip(self.decode, self.up):
                x = up(layer(torch.cat([x, skips.pop()], dim=1), t))
        with self.region("05 project"):
            return self.out(x).transpose(1, 2)

def train(net):
    data = trajectories(512)
    opt = torch.optim.Adam(net.parameters(), lr=0.0015)
    losses = []
    start = time.perf_counter()
    for _ in range(UPDATES):
        clean = data[torch.randint(len(data), (BATCH,))]
        index = torch.randint(STEPS, (BATCH,))
        a = ABAR[index, None, None]
        noisy = pin(a.sqrt() * clean + (1 - a).sqrt() * torch.randn_like(clean))
        prediction = pin(net(noisy, index))
        loss = (prediction - clean).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"updates":UPDATES, "batch":BATCH, "paths":len(data),
            "wall_s":time.perf_counter()-start,
            "first_20_loss":sum(losses[:20])/20, "last_20_loss":sum(losses[-20:])/20}

def guide(x, var):
    """Demonstrate value-gradient guidance with an analytic upper-lane preference."""
    with torch.enable_grad():
        state = x.detach().requires_grad_()
        score = (state[:, :, 3] * torch.sin(math.pi * G).square()).sum()
        grad, = torch.autograd.grad(score, state)
    return pin(x + 0.85 * var * grad)

def sample(net, seed, guided=False, save=False):
    gen = torch.Generator().manual_seed(seed)
    x = pin(torch.randn((1, HORIZON, 4), generator=gen))
    history = [x.clone()] if save else []
    with torch.no_grad():
        for i in reversed(range(STEPS)):
            prev = ABAR[i-1] if i else torch.tensor(1.)
            a = ABAR[i]
            var = BETAS[i] * (1 - prev) / (1 - a)
            if guided:
                x = guide(x, var)
            clean = net(x, torch.tensor([i]))
            mu = BETAS[i] * prev.sqrt() / (1-a) * clean + (1-prev) * ALPHAS[i].sqrt() / (1-a) * x
            x = pin(mu + var.sqrt() * torch.randn(x.shape, generator=gen)) if i else pin(mu)
            if save:
                history.append(x.clone())
    return history

def benchmark(fn, repeats):
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        begin = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - begin)/1e6)
    return {"repeats":repeats, "median_ms":median(times)}

def decode(history):
    rows = torch.stack(history)[:,0].clone()
    rows[:,:,2] = rows[:,:,2] * 6 + 6
    rows[:,:,3] *= 4
    return [[[round(v, 4) for v in transition] for transition in frame] for frame in rows.tolist()]

def main():
    net = TemporalNet()
    training = train(net)
    net.eval()
    test = trajectories(1)
    index = torch.tensor([8])
    shapes = {}
    watched = {"encode0":net.encode[0], "down0":net.down[0], "encode1":net.encode[1], "down1":net.down[1],
               "encode2":net.encode[2], "middle":net.middle, "decode0":net.decode[0], "up0":net.up[0],
               "decode1":net.decode[1], "up1":net.up[1], "project":net.out}
    def hook(name):
        def save_shape(module, inputs, output):
            shapes[name] = [list(inputs[0].shape), list(output.shape)]
        return save_shape
    handles = [mod.register_forward_hook(hook(name)) for name, mod in watched.items()]
    with torch.no_grad():
        net(test, index)
        for handle in handles:
            handle.remove()
        single = benchmark(lambda: net(test, index), 50)
        # Same model, inputs and batch size as the inference capture.
        net.tracing = True
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            for _ in range(20):
                net(test, index)
        net.tracing = False
    parts = [{"name":e.key, "calls":e.count, "mean_us":e.cpu_time_total/e.count}
             for e in prof.key_averages() if e.key[:2] in ("01", "02", "03", "04", "05")]
    operators = [{"name":e.key, "calls":e.count, "self_us":e.self_cpu_time_total}
                 for e in sorted(prof.key_averages(), key=lambda e:-e.self_cpu_time_total)
                 if e.key.startswith("aten::")][:8]
    captures = {}
    for seed in [13, 0]:
        for guided in [False, True]:
            captures[f"{seed}-{'on' if guided else 'off'}"] = decode(sample(net, seed, guided, True))
    record = {"torch":torch.__version__, "os":platform.platform(), "cpu":platform.machine(), "threads":torch.get_num_threads(),
              "parameters":sum(p.numel() for p in net.parameters()), "training":training, "single":single,
              "plain":benchmark(lambda:sample(net,13),15), "guided":benchmark(lambda:sample(net,13,True),15),
              "shapes":shapes, "regions":parts, "operators":operators, "captures":captures}
    target = Path(__file__).with_name("capture.js")
    target.write_text("window.diffuserCapture = " + json.dumps(record,separators=(",",":")) + ";\n")
    print(json.dumps({k:v for k,v in record.items() if k!="captures"},indent=2))
    for key, chain in captures.items():
        final = chain[-1]
        print(key, "midpoint", final[8], "first action", final[0][:2])
if __name__ == "__main__":
    main()
