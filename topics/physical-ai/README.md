# Physical AI field guide

Start at the [HTML learning map and course notebook](index.html). The running example is a tabletop arm moving a blue block into a tray. The goal is to trace one decision from observation to motion, explain what each component contributes, and pick the subjects that warrant a deeper course.

## Course status

At the learner’s request on November 29, 2026, the connected-story revision was merged into `main` and published on [GitHub Pages](https://apoorva87.github.io/learning-playground/topics/physical-ai/index.html). Learner review is pending. Pushes to `main` redeploy the site, so develop later revisions on a branch and merge them when the learner asks.

The [illustrated reading route](course/body.html?step=0) follows one attempt in the order it happens, in thirteen chapters and 99 pages:

- **Act I · Before the carry:** the first frame, Marigold depth, choosing a move, inside OpenVLA, the blocked crossing, inside Diffuser.
- **Act II · During the carry:** runtime clocks, the uncertain grasp, two possible futures, a learned world model, inside SAFE-MLP.
- **Act III · After the carry:** scoring after release, then rewinding to the training data.

Every chapter opens with the act and moment, a top-view track of where the block is, a recap of the previous chapter, and what the chapter receives and hands on. Its last page names the next chapter and the result it passes along. The canonical scene (two 8 cm links; pickup, low fixture and tray at (12, −6), (12, 0) and (12, 6) cm in the base frame) lives in `course/scene.js`, and the per-chapter story data in `course/story-data.js`. Next and Previous move between pages, Contents groups chapters by act, and the homepage offers Resume. Comments from the guided reader include their chapter and page. Course notes belong in the private HTML notebook.

## Illustrated model studies

| Study | Learner action and evidence |
| --- | --- |
| [Marigold](course/marigold.html?step=4) | Watch the released v1.0 pipeline find depth on a real BridgeData V2 frame, step by step, with a five-seed ensemble and timings. The architecture figure remains a teaching illustration. [Real-frame run](cases/block-to-tray/runs/marigold-real/notes.md) · [Figure run](cases/block-to-tray/runs/marigold-visual/notes.md) |
| [OpenVLA](course/openvla.html?step=4) | The released 7B checkpoint read the same frame: real patch features, projector activations with released weights, attention from each action token to the image, and stage timings. The story’s first command still uses the teaching token 31808. [Real-frame run](cases/block-to-tray/runs/openvla-real/notes.md) · [Seeded projector run](cases/block-to-tray/runs/openvla-projector/notes.md) |
| [Diffuser](course/diffuser.html?step=1) | Scrub a sampled path through denoising. A locally trained compact temporal U-Net produced the trajectories. [Training and profiling run](cases/block-to-tray/runs/diffuser-compute/notes.md) |
| [Learned world model](course/dreamer.html?step=1) | Follow one tick through a Dreamer-style recurrent state-space model trained here on synthetic carry frames, imagine ahead without looking, and watch its KL surprise rise from 2.90 to 13.88 nats when the block starts to lag. [Training run](cases/block-to-tray/runs/world-model-rssm/notes.md) |
| [SAFE-MLP](course/safety-model.html?step=1) | Compare warnings on visible slip, distraction and a hidden failure. The upstream head and calibration code ran on synthetic policy features. [Recorded trial](cases/block-to-tray/runs/safety-model/notes.md) |

The evaluation chapter adds a closed loop: 800 MuJoCo carries under four conditions, replayable one at a time and scored with Wilson intervals. The gripper is a floating parallel-jaw gripper and the controller is hand-written. [Simulation run](cases/block-to-tray/runs/sim-closed-loop/notes.md)

## Visual labs

| Question | Playable result | Run record |
| --- | --- | --- |
| How does a camera pixel locate a block on a known plane? | [Perception lab](cases/block-to-tray/runs/2026-11-29-perception/index.html) | [Visual Explainer](cases/block-to-tray/runs/2026-11-29-perception/notes.md) |
| How does a vision policy produce an action? | [Policy lab](cases/block-to-tray/runs/2026-11-29-policy/index.html) | [Teachable Code](cases/block-to-tray/runs/2026-11-29-policy/notes.md) |
| When does feedback correct a disturbed reach in time? | [Control lab](cases/block-to-tray/runs/2026-11-29-control/index.html) | [Browser simulation](cases/block-to-tray/runs/2026-11-29-control/notes.md) |

See the [shared case brief](cases/block-to-tray/brief.md). The diagrams, sources and HTML notebook scripts are in `assets/`. The illustrative tasks run in the browser.

## Workspace notebook

Run `python3 scripts/physical-ai-notebook.py serve` from the repository root and open [the notebook on this computer](http://127.0.0.1:8764/topics/physical-ai/). Depth choices and comments append to the private SQLite journal at `.local/physical-ai/notebook.sqlite3`. Later choices supersede earlier ones while keeping the conversation in order. The public and file editions save on the reader’s device and offer a shareable HTML export.

At the start of the next course pass, run `python3 scripts/physical-ai-notebook.py read` and use the latest direction on each section. Reply with `python3 scripts/physical-ai-notebook.py reply SECTION "Message"`, update the visible milestones and lesson links in `index.html`, and record the learner’s tool feedback in the relevant run. An open workspace page checks for replies and course updates. Saving a comment records it for the next active course session.

**Learner directions received.** The private notebook contains a direction for each of the eight sections. On November 29 the learner also asked for a well-connected story from one lesson to the next; the act structure and story thread answer that. Feedback on the revised lessons is pending.
