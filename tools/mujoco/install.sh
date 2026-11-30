#!/bin/sh
# MuJoCo physics engine (Python bindings) for the Physical AI closed-loop simulation.
set -eu
: "${PLAYGROUND_ROOT:?Run ./install.sh mujoco from the repository root}"
: "${TOOL_HOME:?Run ./install.sh mujoco from the repository root}"
env_dir="$TOOL_HOME/.venv"
versions='import mujoco, numpy; assert mujoco.__version__ == "3.17.0" and numpy.__version__ == "2.4.4"'
export UV_CACHE_DIR="${UV_CACHE_DIR:-$TOOL_HOME/uv-cache}"
if [ ! -x "$env_dir/bin/python" ]; then
    uv venv --python 3.13 "$env_dir"
fi
if ! "$env_dir/bin/python" -c "$versions" 2>/dev/null; then
    uv pip install --python "$env_dir/bin/python" "mujoco==3.17.0" "numpy==2.4.4"
fi
# Verify the normal entry point: build a model from MJCF, drop a box onto a plane and check it rests.
"$env_dir/bin/python" - <<'PY'
import mujoco
xml = """<mujoco><option timestep="0.001"/><worldbody><geom type="plane" size="1 1 .1"/>
<body pos="0 0 .05"><freejoint/><geom type="box" size=".01 .01 .01" mass=".008"/></body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(1000):
    mujoco.mj_step(m, d)
z = float(d.qpos[2])
assert abs(z - 0.01) < 5e-4, z
print(f"MuJoCo {mujoco.__version__}: a 2 cm box settled at z = {z * 100:.3f} cm after 1 s.")
PY
