# Physical AI field guide

Start at the [HTML learning map and course notebook](index.html). The running example is a tabletop arm moving a blue block into a tray. The goal is to trace one decision from observation to motion, explain what each component contributes, and pick the subjects that warrant a deeper course.

## Local course draft

The revised course is being developed locally at the learner’s request. The earlier map and three starter labs had already been published. Continue editing and reviewing this revision in the local notebook until the learner considers it ready for release.

The [illustrated reading route](course/body.html?step=0) follows the attempt through twelve chapters. Next and Previous move between scenes, Contents opens any chapter or scene, and the local homepage offers Resume. Comments from the guided reader include their chapter and page. The [course index](index.html#coursework) also links to each model directly. The take-home question is how a timestamped observation becomes a state, a prediction or action, a timed command and eventually an independently scored outcome. Course notes belong in the private HTML notebook.

## Illustrated model studies

| Study | Learner action and evidence |
| --- | --- |
| [Marigold](course/marigold.html?step=1) | Follow a conditioned depth sample through the architecture, then check how a depth anchor changes the output units. [Visual Explainer run](cases/block-to-tray/runs/marigold-visual/notes.md) |
| [OpenVLA](course/openvla.html?step=2) | Pick a projector layer, patch and output channel. PyTorch Profiler captured the original projector at full width with seeded inputs and weights. [Capture](cases/block-to-tray/runs/openvla-projector/notes.md) |
| [Diffuser](course/diffuser.html?step=1) | Scrub a sampled path through denoising. A locally trained compact temporal U-Net produced the trajectories. [Training and profiling run](cases/block-to-tray/runs/diffuser-compute/notes.md) |
| [SAFE-MLP](course/safety-model.html?step=1) | Compare warnings on visible slip, distraction and a hidden failure. The upstream head and calibration code ran on synthetic policy features. [Recorded trial](cases/block-to-tray/runs/safety-model/notes.md) |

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

**Learner directions received.** The private notebook contains a direction for each of the eight sections. Feedback on the revised lessons is pending.
