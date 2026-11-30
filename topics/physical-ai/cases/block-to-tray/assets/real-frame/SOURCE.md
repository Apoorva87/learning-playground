# Real camera frame · BridgeData V2, episode 16045, frame 0

![Frame](bridge-ep016045-f000.png)

`bridge-ep016045-f000.png` is one real frame from a WidowX 250 robot's primary (over-the-shoulder) camera. A blue foam block rests on an orange cloth at the left. A steel bowl sits in the middle of the table, beside a yellow-handled toy knife. The open gripper is above the block. The task recorded for the episode is **"Put the blue block in the bowl."** In the course story the bowl stands in for the tray.

Both real-model studies use exactly this file: [Marigold](../../runs/marigold-real/notes.md) and [OpenVLA-7B](../../runs/openvla-real/notes.md).

## Source

| Field | Value |
| --- | --- |
| Original dataset | BridgeData V2 (Walke et al., CoRL 2023), [project page](https://rail-berkeley.github.io/bridgedata/) |
| Original license | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The project page states “All data is provided under the Creative Commons Attribution 4.0 International License.” |
| Copy we read | Hugging Face dataset [`IPEC-COMMUNITY/bridge_orig_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/tree/0e9d76d07e9df3ea3eba257b2520d4913833fad2) at revision `0e9d76d07e9df3ea3eba257b2520d4913833fad2`. This is a LeRobot v2.0 conversion of the Open X-Embodiment `bridge_orig` RLDS release. The repository card declares `apache-2.0` for the conversion. The images remain BridgeData V2 material under CC BY 4.0. |
| Episode | `episode_index` 16045, `task_index` 6569, 46 frames at 5 fps |
| Frame | `frame_index` 0 (timestamp 0.0 s, global `index` 571367) |
| Camera | `observation.images.image_0`, the primary view that OpenVLA reads for `bridge_orig` |
| Video file | [`videos/chunk-016/observation.images.image_0/episode_016045.mp4`](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/0e9d76d07e9df3ea3eba257b2520d4913833fad2/videos/chunk-016/observation.images.image_0/episode_016045.mp4), AV1, yuv420p, 256 × 256, sha256 `d3062fecfef819576cacfd54284af9f63526e17d1d571dfa9eb437bcbc6662a3` |
| Saved frame | 256 × 256 RGB PNG, 104,012 bytes, sha256 `c4dce794d4acc11719706366116e99761fbad489ae3370941f562fd2618f8fd1` |

## Processing

There is no resizing or cropping. FFmpeg 8.0.1 decoded the AV1 stream and wrote its first frame as a lossless PNG. The 256 × 256 resolution matches the `bridge_orig` RLDS images that OpenVLA was trained on. Those images were JPEG-encoded, and the conversion re-encoded them with AV1, so these pixels differ slightly from the training copy.

```sh
base=https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/0e9d76d07e9df3ea3eba257b2520d4913833fad2
curl -L -o episode_016045.mp4 "$base/videos/chunk-016/observation.images.image_0/episode_016045.mp4"
ffmpeg -i episode_016045.mp4 -frames:v 1 bridge-ep016045-f000.png
```

## Recorded demonstration at this frame

The episode parquet, [`data/chunk-016/episode_016045.parquet`](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/0e9d76d07e9df3ea3eba257b2520d4913833fad2/data/chunk-016/episode_016045.parquet), stores the teleoperator's command for frame 0. We compare it with OpenVLA's prediction.

| Field | Values at frame 0 |
| --- | --- |
| `action` (Δx, Δy, Δz m; Δroll, Δpitch, Δyaw rad; gripper) | −0.001991, 0.000386, −0.004576, 0.014160, 0.012114, 0.000304, 1.0 |
| `observation.state` (x, y, z m; roll, pitch, yaw rad; pad; gripper) | 0.240011, −0.006182, 0.144398, −0.261367, −0.194444, 0.868892, 0.0, 1.001477 |

The dataset does not include depth or camera calibration. Any metric scale in the Marigold study is therefore a labelled construction, not a measurement.

## Attribution

Frame from BridgeData V2, H. Walke, K. Black, A. Lee, M. J. Kim, M. Du, C. Zheng, T. Zhao, P. Hansen-Estruch, Q. Vuong, A. He, V. Myers, K. Fang, C. Finn and S. Levine, “BridgeData V2: A Dataset for Robot Learning at Scale,” CoRL 2023. Licensed CC BY 4.0. Retrieved through the `IPEC-COMMUNITY/bridge_orig_lerobot` conversion and decoded unchanged to PNG.
