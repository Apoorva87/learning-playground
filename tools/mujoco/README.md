# MuJoCo

[Upstream repository](https://github.com/google-deepmind/mujoco) · [Documentation](https://mujoco.readthedocs.io/) · [Physical AI closed-loop run](../../topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/notes.md) · [Interactive evaluation chapter](../../topics/physical-ai/course/evaluation.html?step=3)

MuJoCo is a rigid-body physics engine for robotics and control research. A model is written in MJCF (XML) or built in code. The engine steps joints, actuators and soft contacts with friction cones, and its Python bindings expose the full simulation state at every step. We used it to run the course’s block-to-tray attempt as a closed loop many times: grasp, carry around the fixture, release, settle, then score.

## Tested version

| Component | Version |
| --- | --- |
| `mujoco` (PyPI wheel, cp313 macOS arm64) | 3.17.0 |
| NumPy | 2.4.4 |
| Python | 3.13.12 (uv-managed) |
| Host | Apple M4 Max, macOS 26.1 |

MuJoCo 4.0.x was also on PyPI in November 2026, published as a pure-Python wheel. The trial pins 3.17.0, the newest release with a native wheel for this platform.

## Install and verify

Run from the workspace root. The recipe creates `.local/tools/mujoco/.venv` with uv, installs the pinned packages, then builds a one-box MJCF model, drops a 2 cm box onto a plane for one simulated second and checks that it rests. Rerunning reuses a matching environment.

```sh
./install.sh mujoco
```

Expected last line: `MuJoCo 3.17.0: a 2 cm box settled at z = 0.989 cm after 1 s.` The 0.11 mm penetration is MuJoCo’s soft contact.

## Used in

- [Physical AI · closed-loop block-to-tray simulation](../../topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/notes.md): 800 rollouts across four conditions, with replays and Wilson intervals in the [evaluation chapter](../../topics/physical-ai/course/evaluation.html?step=3).

## What we used and what remains untested

Used: MJCF built from a Python string, free and slide joints, position, velocity and motor actuators, a joint equality constraint coupling two fingers, body gravity compensation, elliptic friction cones with `impratio` and the `noslip` solver, contact queries and `mj_objectVelocity`. No rendering, no MJX/JAX, no Warp backend, no muscle or tendon models, no viewer.
