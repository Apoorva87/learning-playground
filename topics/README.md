# Topics

- [Physical AI field guide](physical-ai/index.html) — Follow one blue block through thirteen connected chapters, before, during and after the carry. Run Marigold and OpenVLA on a real robot frame, inspect a world model trained here, score 800 simulated carries, and set the depth of each topic in the HTML notebook.
- [Inside one Qwen forward pass](qwen-forward-pass/index.html) — Start with the 3D code walkthrough of the recurrent and full-attention blocks, then explore measured execution, storage and dependencies, and finish with the [whole-pass dependency graph](qwen-forward-pass/claude-graph/index.html).
- [Looped transformers, stage by stage](looped-transformers/index.html) — Start with [One sentence through a modern transformer](looped-transformers/transformer-walkthrough.html), a real small model followed token by token with recorded numbers (GQA, RoPE, KV cache, decode, MLA), plus how each design choice evolved, with hover-and-click diagrams. Then, why run the same layers again? Two illustrated articles whose 3D scene moves with the text: [Why loop a transformer?](looped-transformers/why-loop.html) and [Inside Inkling 2 Mini](looped-transformers/inside-inkling.html). In our real BF16 run, each pass picked mostly different experts, and two- and three-hop questions went from 2 of 8 correct at one pass to 8 of 8 at three.
- [How Transformers Remember](how-transformers-remember/README.md) — What is a KV cache, and how did we get from multi-head attention to DeepSeek‑V4.1‑Flash’s 890 bytes of global cache per token?
- [Inside Prism · From screen to Swift](inside-prism/README.md) — Which Swift creates each visible Apple TV element, and what happens when you use the remote?

## Inside a topic

```text
<topic>/
  README.md                         Learning goal and links to cases
  assets/                           Shared readings, data, images, or other inputs
  cases/<case>/
    brief.md                        Question, prompt, inputs, and desired outcome
    runs/<date>-<tool>/              Notes and outputs from one attempt
```

Keep a copy of the exact prompt in the brief and link to the inputs in the topic’s assets. Give repeat attempts distinct folders, for example by appending `-2`. Link the runs in the topic README so the same example can be reviewed across tools.

In each run’s `notes.md`, record the tool and version, how it was invoked, any input changes, and links to the output. Keep the agent’s observations and the learner’s feedback under separate headings. Mark feedback as pending until the learner responds.

[Workspace guide](../README.md) · [Tool catalog](../tools/README.md) · [Preferences](../preferences.md)
