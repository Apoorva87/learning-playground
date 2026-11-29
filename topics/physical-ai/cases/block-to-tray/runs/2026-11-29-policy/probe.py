"""Run OpenVLA's original token-to-action decoder on supplied one-axis examples."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

revision = "c8f03f48af692657d3060c19588038c7220e9af9"
repo = Path(sys.argv[1]).resolve()
head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
if head != revision or subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"]):
    raise ValueError("Use a clean checkout at " + revision)

source = repo / "prismatic/vla/action_tokenizer.py"
spec = importlib.util.spec_from_file_location("openvla_token_probe", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# This method reads only vocab_size from the language tokenizer.
decoder = module.ActionTokenizer(SimpleNamespace(vocab_size=32000))
ids = np.array([31808, 31872, 31936])
normalized = decoder.decode_token_ids_to_actions(ids)
samples = []
for token, value in zip(ids.tolist(), normalized.tolist()):
    # Authored example: first and 99th percentiles of x displacement in cm.
    low_cm, high_cm = -2, 2
    delta_cm = 0.5 * (value + 1) * (high_cm - low_cm) + low_cm
    samples.append(dict(token=token, normalized=value, delta_cm=delta_cm,
                        next_x_cm=10 + delta_cm))

print(json.dumps(dict(revision=revision, vocab_size=32000, start_x_cm=10,
                      example_percentiles_cm=[-2, 2], samples=samples), indent=2))
