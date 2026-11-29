# SAFE-MLP on an illustrated slipping grasp

November 29, 2026 · [Interactive chapter](../../../../course/safety-model.html) · [Recorded activations and thresholds](trace.json) · [Reproduction script](probe.py)

## Question

“Follow the safety model stage by stage. What did the policy already compute, what does a learned failure monitor add, how is its threshold chosen, and when could it warn that the blue block is slipping?”

## What ran

We checked out the SAFE authors’ repository at `b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78`. The CPU probe imported and ran four upstream paths: mean reduction of token features, the two-layer SAFE-MLP forward pass, its rollout-labeled training loss, and the functional predictor’s one-sided upper band. Derivation of the crossing uses the released evaluator’s inclusive ≥ rule. The source checkout was clean. [Token reduction](https://github.com/vla-safe/SAFE/blob/b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78/failure_prob/data/utils.py) · [MLP and loss](https://github.com/vla-safe/SAFE/blob/b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78/failure_prob/model/indep.py) · [Calibration code](https://github.com/vla-safe/SAFE/blob/b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78/failure_prob/utils/conformal/functional_predictor.py) · [Metrics implementation](https://github.com/vla-safe/SAFE/blob/b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78/failure_prob/utils/metrics.py#L550-L566)

The host used Python 3.13.12, PyTorch 2.11.0 and NumPy 2.5.5. The upstream training CLI targets Python 3.10. Its Hydra registry creates a dataclass with a mutable default that Python 3.13 rejects during import. The probe passes a plain configuration object for the fields the model reads, bypassing that registry. It imports the actual head, pooling, loss and calibration without modifying them. Adam ran locally for 45 full-batch updates at learning rate 0.025 with a fixed seed of 61.

## Inputs and provenance

The paper uses cached, final-layer VLA activations and successful and failed robot rollouts. Its MLP has a hidden width of 256. The released OpenVLA/LIBERO archive is listed at 21.17 GB compressed. The compact worked example generates its own activation sequences and learns fresh weights. No robot rollout, VLA forward pass or inference benchmark was performed. [Authors’ dataset inventory](https://github.com/vla-safe/SAFE/blob/b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78/README.md#download-pre-collected-simulation-rollouts)

Each rollout contains ten ticks, seven synthetic token positions per tick and four latent coordinates. A five-unit hidden layer makes the 31 parameters and their activations inspectable. The generator gives failed training rollouts persistent feature shifts after variable onset times. Some successful clips include a temporary disturbance. Only the whole-rollout success label enters the training loss. The fit uses 64 successful and 64 failed rollouts with equal class weights. Two further disjoint groups of 64 synthetic successes define the typical curve and calibrate its upper band. All groups share a deterministic random stream. The four named explanatory clips were chosen to illustrate different failure outcomes. Their outcomes cannot estimate deployment accuracy.

The browser replays the resulting JSON rounded to seven decimals. The visual gripper, scene semantics, 200 ms control interval and example supervisor are authored. The illustration of an occluded slip assigns features similar to a secure grasp to show the limit of information available to the head. It does not establish that a real camera or VLA produces those same features.

| Clip | α = 0.05 | α = 0.15 | α = 0.35 |
| --- | --- | --- | --- |
| Successful secure grasp | No alarm | No alarm | No alarm |
| Slip beginning at tick 4 | Tick 5 | Tick 5 | Tick 4 |
| Successful visual distraction | No alarm | No alarm | Tick 4 |
| Occluded slip beginning at tick 4 | No alarm | No alarm | No alarm |

## Reproduce

From the playground root, choose a clean checkout path and a Python environment with the packages below. The script writes the trace and its browser copy. Git and Node are used for revision and script checks.

```sh
repo=.local/tools/vla-safe
git clone https://github.com/vla-safe/SAFE.git "$repo"
git -C "$repo" checkout --detach b8e31dfe4ea27d238f8f7b92f0c0f998a7179f78
python3 -m pip install torch==2.11.0 numpy==2.5.5 pandas==2.3.3 wandb==0.23.1
PYTHONDONTWRITEBYTECODE=1 python3 topics/physical-ai/cases/block-to-tray/runs/safety-model/probe.py "$repo"
node --check topics/physical-ai/course/safety-figure.js
```

The temporary test environment also contained hydra-core 1.3.2. The probe’s isolated config object removes the dependency on a Hydra run or Weights & Biases login. See the authors’ full training CLI and dataset instructions to fit a VLA-backed detector.

## Published evidence

The authors’ NeurIPS 2025 study evaluates generalization to held-out tasks for multiple VLA backbones in simulation and on physical robots. With OpenVLA on LIBERO-10, the unseen-task SAFE-MLP ROC-AUC is 73.47% in Table 1. The authors’ measured latency example in section 6.4 refers to SAFE-LSTM. They use weak rollout-level outcome labels for training and evaluate the perceived onset of some failures separately. An object slipping out of a gripper appears among the authors’ real failure examples. [Conference paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/392d0d05e2f514063e6ce6f8b370834c-Abstract-Conference.html) · [Project and demonstrations](https://vla-safe.github.io/)

## Verification

Chrome 158.0.8127.88 replayed all five distinct visual stages, 120 tick/clip/sensitivity combinations, the displayed pooling and cumulative scores, replay/pause and local links. The page fit 360, 768 and 1160 pixel viewports with remote requests blocked. The phone view stacks both panels. We inspected the scene, token matrix and score chart visually. A separate scalar calculation reconstructed all 40 forward passes from the stored weights and token features. Maximum discrepancy from the saved PyTorch activations and scores was 6.1 × 10⁻⁷ after rounding the JSON.

## Learner feedback

Pending. Which view helped you tell apart a change in the monitor’s input and a change in alarm sensitivity? [Leave a comment](../../../../index.html#evaluation)
