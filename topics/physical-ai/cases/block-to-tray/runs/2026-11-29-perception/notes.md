# Where is the blue block?

November 29, 2026 · Body, sensors and perception · [Open the visual lab](index.html) · [Return to the physical AI course](../../../../index.html#coursework)

## Tool and input

Visual Explainer 0.15.0, commit `9d5f880b7e8e0a9a80c890b8e1bb6918b68481ad`, rendered the authored HTML source with its local Node.js CLI. The run used Node.js 25.8.1. [Upstream at tested revision](https://github.com/nicobailon/visual-explainer/tree/9d5f880b7e8e0a9a80c890b8e1bb6918b68481ad) · [Local tool guide](../../../../../../tools/visual-explainer/index.html)

The reproducible learning prompt for this example is “Show how an overhead camera pixel and two encoder readings give a blue block’s lateral position relative to a gripper. Keep the camera image still, let me change the assumed depth, and ask me to predict where the estimate lands at half depth.”

The input scene uses a 640 × 480 px rectified image with principal point (320, 240) px, focal lengths of 600 px, and a detection at (440, 180) px with bounded pixel error of ±2 px per axis. The camera is 640 mm above the table and the block is 40 mm tall. Synchronized planar encoder readings of 0° and +90° place the tip of the 100 mm and 40 mm links at (100, 40) mm. All these inputs are illustrative. [Calibration equations](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)

## Reproduce and inspect

From the repository root, run the following commands.

```sh
./install.sh visual-explainer
run=topics/physical-ai/cases/block-to-tray/runs/2026-11-29-perception
node .local/tools/visual-explainer/source/plugins/visual-explainer/kit/render.mjs "$run/index.src.html"
```

The version guard reported 0.15.0. The renderer inlined the kit and produced one captioned figure. Its browser check found zero layout problems at 390 and 1280 px. [Figure source, equations and interaction code](index.src.html) · [Rendered page](index.html) · [Desktop and mobile preview](index.sheet.png) · [Figure preview](index.sheet-2.png)

## Agent observations

The source page includes the renderer’s stylesheet for offline inspection. [Visual Explainer license](../../../../../../tools/visual-explainer/LICENSE)

The agent authored the two linked map views, the estimator, the error bounds and the prediction exercise. Visual Explainer supplied the page kit, renderer and layout checks. This run exercised its HTML rendering workflow. Its other presentation and export workflows were outside this trial.

At 600 mm depth, the page calculated a block position of (120, 60) mm, an offset from the gripper of (+20, +20) mm and a per-axis pixel-error bound of ±2 mm. At 300 mm depth, the estimate became (60, 30) mm. These are browser calculations using the stated inputs. No robot or camera measurements were collected.

A headless Chrome check blocked HTTP requests and opened the saved page locally. It exercised the keyboard slider, confirmed the upper-depth estimate and its conservatively rounded error bound, opened the calculation, submitted each quiz choice, checked the empty choice prompt and reset, and followed the link back to the course. The page fit viewport widths of 320, 390, 768 and 1280 px.

## Learner feedback

Pending. Which helped you locate the block, the two maps or the signed calculation? [Leave feedback on perception](../../../../index.html#state)
