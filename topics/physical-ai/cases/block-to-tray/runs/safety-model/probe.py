"""Train and inspect SAFE-MLP on generated activations. CPU only. Pass a clean SAFE checkout."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import types

import numpy as np
import torch

REVISION = "b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78"
repo = Path(sys.argv[1]).resolve()
if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != REVISION:
    raise ValueError("Checkout must match " + REVISION)
if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"]):
    raise ValueError("Use a clean checkout")
sys.path.insert(0, str(repo))
# Upstream's Python 3.10 Hydra registry uses a mutable dataclass default.
# The isolated head accepts a config object with attributes. No registries are needed.
config_module = types.ModuleType("failure_prob.conf")
config_module.Config = types.SimpleNamespace
sys.modules["failure_prob.conf"] = config_module
from failure_prob.data.utils import process_tensor_idx_rel
from failure_prob.model.indep import IndepModel
from failure_prob.utils.conformal.functional_predictor import FunctionalPredictor, ModulationType, RegressionType

cfg = types.SimpleNamespace(model=types.SimpleNamespace(
    n_history_steps=1, hidden_dim=5, n_layers=2, final_act_layer="sigmoid", cumsum=True,
    rmean=False, use_time_weighting=False, threshold=50, use_threshold=False,
))
torch.set_num_threads(1)
torch.manual_seed(61)
rng = np.random.default_rng(61)
T, N, D = 10, 7, 4
direction = np.array([1, -.72, .55, .28])
token_offsets = rng.normal(0, .09, (N, D))
token_offsets -= token_offsets.mean(axis=0)

def make_tokens(signal, noise=.12):
    vector = np.asarray(signal)[:, None] * direction + rng.normal(0, noise, (T,D))
    return torch.tensor(vector[:,None,:] + token_offsets[None,:,:] + rng.normal(0, .035, (T,N,D)), dtype=torch.float32)

def episode(failed):
    signal = rng.normal(-.42,.12,T)
    if failed:
        k = rng.integers(2,7)
        signal[k:] += rng.uniform(.85,1.65)
    elif rng.random() < .7:
        j = rng.integers(2,8)
        signal[j] += rng.uniform(.25,1.2)
    return make_tokens(signal)

def pool(arr): return process_tensor_idx_rel(arr, "mean")
def rounded(x): return np.asarray(x).round(7).tolist()

examples = torch.stack([episode(i>=64) for i in range(128)])
batch = dict(features=pool(examples), success_labels=torch.tensor([1]*64+[0]*64),
             valid_masks=torch.ones(128,T))
head = IndepModel(cfg, D)
opt = torch.optim.Adam(head.parameters(), lr=.025)
for _ in range(45):
    opt.zero_grad()
    loss, logs = head.forward_compute_loss(batch, weights=[1.,1.])
    loss.backward()
    opt.step()

def compute(tokens): return head(dict(features=pool(tokens))).squeeze(-1).detach().numpy()
def successes(num): return torch.stack([episode(False) for _ in range(num)])
head.eval()
with torch.no_grad():
    reference, calibration = compute(successes(64)), compute(successes(64))
    predictor = FunctionalPredictor(ModulationType.Tfunc, RegressionType.Mean)
    bands = {str(p):rounded(predictor.get_one_sided_prediction_band(reference,calibration,p/100,False)[0]) for p in [5,15,35]}
    scenarios = [
        ("secure","Secure grasp",True,None,[-.60]*T),
        ("slip","Visible slip",False,4,[-.58,-.56,-.54,-.55,.19,.64,.93,1.05,1.07,1.02]),
        ("glare","Visual distraction",True,None,[-.58,-.56,-.55,-.55,1.05,-.52,-.53,-.54,-.55,-.56]),
        ("hidden","Occluded slip",False,4,[-.59,-.57,-.55,-.55,-.53,-.51,-.50,-.50,-.51,-.52]),
    ]
    clips = {}
    for key,name,successful,onset,signal in scenarios:
        tokens = make_tokens(signal, .022).unsqueeze(0)
        f = pool(tokens)
        hidden = head.projector[:2](f)
        logits = head.projector[2](hidden)
        increments = head.projector(f)
        scores = head(dict(features=f))
        clips[key] = dict(name=name,success=successful,onset=onset,tokens=rounded(tokens[0].numpy()),
            features=rounded(f[0].numpy()),hidden=rounded(hidden[0].numpy()),
            logits=rounded(logits[0,:,0].numpy()),increments=rounded(increments[0,:,0].numpy()),
            scores=rounded(scores[0,:,0].numpy()))
    trace = dict(safe_revision=REVISION,py=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        seed=61,training_episodes=128,reference_successes=64,calibration_successes=64,tick_ms=200,
        weights={k:rounded(v.detach().numpy()) for k,v in head.projector.named_parameters()},
        reference_mean=rounded(reference.mean(axis=0)),bands=bands,clips=clips)
output = Path(__file__).parent / "trace.json"
output.write_text(json.dumps(trace, separators=(",",":"),allow_nan=False)+"\n")
# The page also works directly from disk without a local fetch.
course = Path(__file__).resolve().parents[4] / "course"
(course/"safety-data.js").write_text("window.SAFE_TRACE="+output.read_text().rstrip()+";\n")
for key,clip in clips.items():
    score = np.asarray(clip["scores"])
    times = {p:np.flatnonzero(score>=band).tolist() for p,band in bands.items()}
    print(key, {p:(t[0] if t else None) for p,t in times.items()})
