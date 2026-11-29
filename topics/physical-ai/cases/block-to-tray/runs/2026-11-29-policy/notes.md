# Physical AI policy lab

November 29, 2026 · [Interactive lab](index.html) · [Source walkthrough](walkthrough.html) · [Coursework](../../../../index.html#coursework)

## Learning goal and prompt

“Use the blue block and tray to explain how an image, a language instruction and the robot’s own state can lead to an action. Compare the original OpenVLA with a published visually conditioned Diffusion Policy. Show a concrete horizontal reach, let me predict what changes if I switch the instruction, and distinguish the measured values from the teaching examples.”

The goal is to identify which inputs each interface can use, what one model call emits and when new observations can affect the next command. The two papers implement different tasks. The teaching scene borrows the reach toward an object that both tasks involve. It covers the approach phase.

## What ran

- The original OpenVLA action decoder ran locally on three supplied test IDs. The probe directly imports the original Python module from a clean checkout. The only tokenizer property the method reads is the vocabulary size, which the harness supplies as 32,000. Python 3 with NumPy 2.4.4 and Transformers 5.25.0.dev0 ran the probe. [Probe](probe.py) · [Recorded output](probe.json) · [Original decoder](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/prismatic/vla/action_tokenizer.py#L49-L68)
- Teachable Code `e74598d4b0d2a13cf67182ec897ad8f308894495` classified the checkout as tensor-flow and LLM-call code. We chose its 2D interface walkthrough to show the path through the public prediction method. Its lesson builder checked four source excerpts across two original Python files, pinned the revision and wrote the standalone HTML. The supplied token, computed value and file citations appear in the native walkthrough. [Lesson source](lesson.js) · [Builder](https://github.com/ywEdAi/teachable-code/tree/e74598d4b0d2a13cf67182ec897ad8f308894495) · [OpenVLA’s MIT license for the excerpts](OpenVLA-LICENSE.txt)
- The browser companion draws the illustrative scene and calculates horizontal displacements. Its three token choices reproduce the recorded decoder values to the displayed precision. The probe rescales each real decoder output using an illustrative [−2, +2] cm displacement range. Neither checkpoint ran inference. The drawn paths, action targets, example task wording and ideal movement are supplied teaching data.
- The Diffusion Policy chart interpolates between a hand-perturbed curve and a hand-authored row of 16 horizontal targets. Its four frames illustrate the joint action update. The deployed algorithm uses a learned denoiser and a diffusion scheduler. The published configuration specifies 100 inference steps. [Policy code](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/policy/diffusion_unet_image_policy.py#L83-L109) · [Workspace configuration](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml#L46-L51)

## Sources for the model comparison

The original OpenVLA model combines DINOv2 and SigLIP visual features with language. In the action interface shown here, the input image and task instruction condition the prediction of one token per action coordinate. Selected dataset percentiles restore physical units for the dimensions marked for scaling. [Kim et al., 2024](https://arxiv.org/abs/2406.09246) · [Inputs, generation and scaling](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/prismatic/models/vlas/openvla.py#L35-L103)

Chi and colleagues train a conditional distribution over action sequences by denoising corrupted demonstrations. The repository’s image-based Lift setup uses two RGB cameras, gripper position and orientation, and finger joint positions, with a 10-dimensional absolute action representation. Its task-specific training provides the goal. The default vision workspace conditions on two observation times, predicts a 16-slot window and returns eight action slots starting at zero-based index 1. The diagram isolates horizontal position. [Chi et al., RSS 2023 and IJRR 2024](https://diffusion-policy.cs.columbia.edu/) · [Lift observation and action specification](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/task/lift_image_abs.yaml#L3-L24) · [Horizon settings](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml#L10-L20) · [Executable action slice](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/policy/diffusion_unet_image_policy.py#L159-L172)

## Reproduce the run

From the playground root, install Teachable Code using the catalog recipe. Clone OpenVLA once into an empty directory and check out the recorded revision. Set `probe_python` to a Python interpreter with NumPy and Transformers installed. The builder needs Python 3 and Node. The tested builder used Python 3.9.6 and Node 25.8.1.

```sh
./install.sh teachable-code
run=topics/physical-ai/cases/block-to-tray/runs/2026-11-29-policy
tool=.local/tools/teachable-code/source
model=.local/tools/teachable-code/openvla
git clone https://github.com/openvla/openvla.git "$model"
git -C "$model" checkout --detach c8f03f48af692657d3060c19588038c7220e9af9
probe_python=python3
"$probe_python" "$run/probe.py" "$model" > "$run/probe.json"
python3 "$tool/scripts/classify_repo.py" "$model"
python3 "$tool/scripts/build_lesson.py" "$run" --repo "$model" --standalone --out "$run/walkthrough.html"
```

## Checks and observations

Chrome 158.0.8127.88 opened the static lab with remote requests blocked. The test selected all eight policy/step combinations and checked eight distinct canvas images. It compared all three tokens against the Python output, exercised the four diffusion refinement positions, checked the three prediction choices, and opened the native source walkthrough and file inspector. The lab fit viewport widths of 360, 768 and 1280 pixels. Both links back to the course resolved. A desktop screenshot was inspected for readability.

One concrete result was token 31808 decoding to 0.5019607843. Using the supplied motion range, that yields +1.0039215686 cm and an 11.0039215686 cm target from a 10 cm start. Token 31872 yields exactly zero. The controller would need fresh observations to verify where an actual gripper arrived.

## Learner feedback

Pending. Did stepping between the two Observe views help you predict which policy could respond to a different object name? [Leave a note in the policy section](../../../../index.html#policy)
