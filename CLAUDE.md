# Learning playground

This repository is a local learning playground. It combines interactive browser lessons with reproducible tool trials, source notes, and learner feedback so a topic can be explored through concrete examples.

## Before working

- Read `AGENTS.md` and `CODEX.md` for the repository workflow and learner feedback rules.
- Check `topics/README.md`, `tools/README.md`, and `preferences.md` before extending a topic or tool trial.
- Keep learner-facing materials in English. Preserve traceable sources, versions, inputs, outputs, and reproducible commands for tool trials.
- Do not publish local drafts without the learner’s explicit request.

## Physical AI · published, review pending

The active Physical AI course is in `topics/physical-ai/`. It follows a tabletop robot moving a blue block into a tray. The landing page provides the progress record, the local HTML notebook, a switchable model-flow overview, and direct lesson links. The guided reader spans thirteen chapters and 99 pages in story order (Act I before the carry, Act II during it, Act III after release), with Previous/Next navigation, a contents menu grouped by act, a resume point, and feedback attached to the chapter and page. Each chapter opens with where the block is, a recap of the previous chapter and what it receives and hands on. The canonical scene is `topics/physical-ai/course/scene.js`; chapter order, moments and handoffs are in `course/story-data.js`. Keep them consistent with the prose.

Five deeper interactive model studies are ready for review:

- **Marigold** · generative relative-depth perception, an interactive six-stage figure, a first-convolution probe, and the released v1.0 pipeline run on a real BridgeData V2 frame.
- **OpenVLA** · visual-patch projection and action decoding, with the released 7B checkpoint run in BF16 on the same frame: features, projector activations, action-token attention and stage timings.
- **Diffuser** · conditional trajectory denoising, with a locally trained temporal U-Net, measured compute, and adjustable routes.
- **Learned world model** · a Dreamer-style recurrent state-space model trained locally on synthetic carry frames, with imagined frames and a KL surprise signal.
- **SAFE-MLP** · learned failure detection, calibration, false alarms, misses, and detection delay from synthetic policy features.

The evaluation chapter scores 800 closed-loop MuJoCo carries. Shared case assets and run records live in `topics/physical-ai/cases/block-to-tray/`. The reader regression check is `topics/physical-ai/tests/reader.cjs`. Some visuals are teaching illustrations and some measurements use seeded, synthetic or simulated inputs. Use each run record to distinguish these from computations on released weights or a locally trained model.

On 2026-11-29 the learner asked to merge the connected-story revision into `main`, and it is live on GitHub Pages at https://apoorva87.github.io/learning-playground/topics/physical-ai/index.html. Every push to `main` redeploys the site, so develop later revisions on a branch and merge them only when the learner asks. Continue from the private notebook at `.local/physical-ai/` using the workflow in `topics/physical-ai/README.md`. Read the learner’s latest section directions before revising lessons, update the progress timeline, and leave review status pending until the learner responds.

The published revision is commit `30b9f1a` (on `main` and `physical-ai-local-course`). Comments left on the public site stay in the reader’s browser, so the learner’s review arrives through the conversation or the local notebook. The learner has not yet reviewed the published coursework.
