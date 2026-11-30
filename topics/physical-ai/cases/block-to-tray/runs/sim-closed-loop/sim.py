"""Closed-loop MuJoCo rollouts of the block-to-tray carry.

The scene follows topics/physical-ai/course/scene.js in the carry frame: pickup at (0, 0) cm,
tray center at (12, 0) cm, a 1.5 cm radius fixture at (6, 0) cm, one controller tick every
100 ms. The arm is abstracted as a floating parallel-jaw gripper: three position-servoed slide
joints carry the palm, and two mechanically coupled fingers squeeze the block with a set force.
Grasp, carry, contact, slip, release and settling are simulated by MuJoCo.

Run from the repository root:
  .local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py
Debug one rollout:
  ... sim.py --one 7 --speed 30 --supervisor
"""
import argparse
import json
import math
import os
import platform
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..', '..'))
COURSE = os.path.join(ROOT, 'topics', 'physical-ai', 'course')
LOCAL = os.path.join(ROOT, '.local', 'physical-ai', 'sim-closed-loop')

CM = 0.01
DT = 0.001                      # physics and servo step, s (scene.js servoHz = 1000)
TICK = 0.1                      # controller decision period, s (scene.js decisionPeriod)
STEPS_PER_TICK = int(round(TICK / DT))

# Geometry, cm. Teaching assumptions shared with scene.js where it defines them.
BLOCK_HALF = 1.0                # 2 cm cube
BLOCK_MASS = 0.008              # kg (a 2 cm cube at 1 g/cm^3)
PICKUP = np.array([0.0, 0.0])
TRAY = np.array([12.0, 0.0])
FIXTURE = np.array([6.0, 0.0])
FIXTURE_R = 1.5
FIXTURE_H = 4.0
TRAY_INNER = 2.5                # inner half-width of the tray walls
TRAY_WALL_T = 0.3
TRAY_WALL_H = 1.2
TRAY_FLOOR = 0.3                # floor top height
PAD_HALF = (0.8, 0.15, 0.9)     # finger pad half-sizes x, y, z
PAD_OPEN_GAP = 0.8              # clearance between pad and a centered block face when fully open
PALM_HALF = (0.9, 2.2, 0.4)
PALM_Z = 1.4                    # palm center height above the grasp point
CARRY_LIFT = 2.5                # block bottom height above the table during the carry
DETOUR = 3.3                    # peak lateral offset of the block-center reference at x = 6
SUCCESS_TOL = 0.5               # block center within 0.5 cm of the tray center on each axis
SERVO_W = 50.0                  # setpoint smoothing filter natural frequency, rad/s
KP, KV = 900.0, 30.0            # palm servo gains, N/m and N s/m
OBS_SIGMA_BLOCK = 0.10          # camera block-position noise, cm per axis
OBS_SIGMA_PALM = 0.02           # encoder gripper-position noise, cm per axis

# Randomization ranges (uniform), shared by every condition so that seed i is the same scene.
RANGES = {
    'start_offset_cm': [-0.5, 0.5],      # block start offset, each axis
    'start_yaw_deg': [-8.0, 8.0],
    'friction': [0.30, 0.90],            # finger-pad / block sliding friction
    'grip_force_N': [0.06, 0.16],        # squeeze force per finger
    'speed_factor': [0.9, 1.1],          # multiplies the condition's nominal carry speed
    'latency_ms': [20, 120],             # observation age when the controller reads it
}

CONDITIONS = [
    {'id': 'v20', 'label': '20 cm/s · no supervisor', 'speed': 20.0, 'supervisor': False},
    {'id': 'v30', 'label': '30 cm/s · no supervisor', 'speed': 30.0, 'supervisor': False},
    {'id': 'v20s', 'label': '20 cm/s · supervisor', 'speed': 20.0, 'supervisor': True},
    {'id': 'v30s', 'label': '30 cm/s · supervisor', 'speed': 30.0, 'supervisor': True},
]

OUTCOMES = ['success', 'off_target', 'outside', 'dropped', 'timeout']
PHASES = ['approach', 'descend', 'close', 'lift', 'carry', 'place', 'lower', 'release', 'retreat', 'wait',
          'setdown', 'reopen']
HELD_PHASES = ('lift', 'carry', 'place', 'lower')
OPEN_FORCE = -0.3               # N per finger while opening
GRIP_MAX = 0.45                 # N per finger, upper limit for a supervisor re-squeeze
ALARM_CM = 0.35                 # supervisor alarm threshold on the smoothed observed offset change
REGRASP_CM = 0.6                # above this observed offset change the supervisor regrasps instead of pausing
MAX_SIM_S = 12.0


def mjcf():
    m = lambda v: f'{v * CM:.5f}'
    pad_y0 = BLOCK_HALF + PAD_OPEN_GAP + PAD_HALF[1]
    tray_x, tray_y = TRAY
    walls = []
    span = TRAY_INNER + TRAY_WALL_T
    for name, (wx, wy, hx, hy) in {
        'tray_n': (tray_x, tray_y + TRAY_INNER + TRAY_WALL_T / 2, span, TRAY_WALL_T / 2),
        'tray_s': (tray_x, tray_y - TRAY_INNER - TRAY_WALL_T / 2, span, TRAY_WALL_T / 2),
        'tray_e': (tray_x + TRAY_INNER + TRAY_WALL_T / 2, tray_y, TRAY_WALL_T / 2, TRAY_INNER),
        'tray_w': (tray_x - TRAY_INNER - TRAY_WALL_T / 2, tray_y, TRAY_WALL_T / 2, TRAY_INNER),
    }.items():
        walls.append(f'<geom name="{name}" class="tray" type="box" pos="{m(wx)} {m(wy)} {m(TRAY_WALL_H / 2)}" '
                     f'size="{m(hx)} {m(hy)} {m(TRAY_WALL_H / 2)}"/>')
    return f"""<mujoco model="block-to-tray">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="4"/>
  <default>
    <geom condim="3" solref="0.004 1" solimp="0.95 0.99 0.0005" friction="0.5 0.005 0.0001"/>
    <default class="tray"><geom rgba="0.95 0.78 0.42 1"/></default>
  </default>
  <worldbody>
    <light pos="0.06 0 0.5" dir="0 0 -1"/>
    <geom name="table" type="plane" size="0.3 0.3 0.01" rgba="0.2 0.3 0.33 1"/>
    <geom name="fixture" type="cylinder" pos="{m(FIXTURE[0])} {m(FIXTURE[1])} {m(FIXTURE_H / 2)}" size="{m(FIXTURE_R)} {m(FIXTURE_H / 2)}" rgba="0.6 0.68 0.7 1"/>
    <geom name="tray_floor" class="tray" type="box" pos="{m(tray_x)} {m(tray_y)} {m(TRAY_FLOOR / 2)}" size="{m(TRAY_INNER)} {m(TRAY_INNER)} {m(TRAY_FLOOR / 2)}"/>
    {' '.join(walls)}
    <body name="block" pos="0 0 {m(BLOCK_HALF)}">
      <freejoint name="block"/>
      <geom name="block" type="box" size="{m(BLOCK_HALF)} {m(BLOCK_HALF)} {m(BLOCK_HALF)}" mass="{BLOCK_MASS}" friction="0.1 0.005 0.0001" rgba="0.3 0.5 0.95 1"/>
    </body>
    <body name="palm" pos="0 0 0" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" damping="0.5"/>
      <joint name="gy" type="slide" axis="0 1 0" damping="0.5"/>
      <joint name="gz" type="slide" axis="0 0 1" damping="0.5"/>
      <geom name="palm" type="box" pos="0 0 {m(PALM_Z)}" size="{m(PALM_HALF[0])} {m(PALM_HALF[1])} {m(PALM_HALF[2])}" mass="0.2" rgba="0.75 0.82 0.83 1"/>
      <body name="finger_l" gravcomp="1">
        <joint name="fl" type="slide" axis="0 -1 0" range="0 {m(BLOCK_HALF + PAD_OPEN_GAP - 0.05)}" damping="1.0"/>
        <geom name="pad_l" type="box" pos="0 {m(pad_y0)} 0" size="{m(PAD_HALF[0])} {m(PAD_HALF[1])} {m(PAD_HALF[2])}" mass="0.02" rgba="0.85 0.9 0.9 1"/>
      </body>
      <body name="finger_r" gravcomp="1">
        <joint name="fr" type="slide" axis="0 1 0" range="0 {m(BLOCK_HALF + PAD_OPEN_GAP - 0.05)}" damping="1.0"/>
        <geom name="pad_r" type="box" pos="0 {m(-pad_y0)} 0" size="{m(PAD_HALF[0])} {m(PAD_HALF[1])} {m(PAD_HALF[2])}" mass="0.02" rgba="0.85 0.9 0.9 1"/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="finger_l" body2="finger_r"/></contact>
  <equality><joint joint1="fl" joint2="fr" polycoef="0 1 0 0 0" solref="0.004 1"/></equality>
  <actuator>
    <position name="px" joint="gx" kp="{KP}"/><velocity name="vx" joint="gx" kv="{KV}"/>
    <position name="py" joint="gy" kp="{KP}"/><velocity name="vy" joint="gy" kv="{KV}"/>
    <position name="pz" joint="gz" kp="{KP}"/><velocity name="vz" joint="gz" kv="{KV}"/>
    <motor name="grip_l" joint="fl" ctrlrange="-1 1"/>
    <motor name="grip_r" joint="fr" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


# ---------------------------------------------------------------- reference path (block center, cm)
def detour_path():
    xs = np.linspace(0.0, 12.0, 601)
    ys = -DETOUR * np.sin(np.pi * xs / 12.0)     # passes the fixture on the side away from the shoulder
    pts = np.stack([xs, ys], 1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return pts, s


PATH_PTS, PATH_S = detour_path()
PATH_LEN = float(PATH_S[-1])


def path_at(s):
    s = min(max(s, 0.0), PATH_LEN)
    return np.array([np.interp(s, PATH_S, PATH_PTS[:, 0]), np.interp(s, PATH_S, PATH_PTS[:, 1])])


def fixture_clearance_of_path():
    d = np.linalg.norm(PATH_PTS - FIXTURE, axis=1)
    return float(d.min())


# ---------------------------------------------------------------- helpers
def sample_scene(seed):
    rng = np.random.default_rng(seed)
    u = lambda key: float(rng.uniform(*RANGES[key]))
    return {
        'seed': seed,
        'dx': u('start_offset_cm'), 'dy': u('start_offset_cm'),
        'yaw': u('start_yaw_deg'),
        'friction': u('friction'),
        'grip': u('grip_force_N'),
        'speed_factor': u('speed_factor'),
        'latency_ms': int(round(u('latency_ms'))),
    }


def margin(scene):
    """Static grip margin: friction capacity of both pads over the block's weight."""
    return 2 * scene['friction'] * scene['grip'] / (BLOCK_MASS * 9.81)


def quat_tilt_yaw_pitch(q):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    # tilt: smallest angle between any face normal and vertical (a cube has no preferred "up")
    tilt = math.degrees(math.acos(min(1.0, float(np.max(np.abs(R[2, :]))))))
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pitch = math.degrees(math.atan2(-R[2, 0], R[2, 2]))
    return tilt, yaw, pitch


class SetpointFilter:
    """Critically damped second-order smoothing of the piecewise-linear tick reference (1 kHz)."""

    def __init__(self, p):
        self.p = np.array(p, float)
        self.v = np.zeros(3)

    def step(self, r):
        w = SERVO_W
        a = w * w * (r - self.p) - 2 * w * self.v
        self.v += a * DT
        self.p += self.v * DT


# ---------------------------------------------------------------- one rollout
class Sim:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(mjcf())
        self.data = mujoco.MjData(self.model)
        g = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.gid = {n: g(n) for n in ['table', 'fixture', 'tray_floor', 'tray_n', 'tray_s', 'tray_e', 'tray_w',
                                       'block', 'palm', 'pad_l', 'pad_r']}
        self.tray_ids = {self.gid[n] for n in ['tray_floor', 'tray_n', 'tray_s', 'tray_e', 'tray_w']}
        self.grip_ids = {self.gid['palm'], self.gid['pad_l'], self.gid['pad_r']}
        self.block_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'block')
        self.palm_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'palm')
        self.block_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'block')]
        self.palm_qadr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]
                          for j in ['gx', 'gy', 'gz']]
        self.finger_qadr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'fl')]
        self.palm_dof = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                         for j in ['gx', 'gy', 'gz']]

    def contacts(self):
        d = self.data
        n = d.ncon
        flags = {'pad_l': False, 'pad_r': False, 'fixture': False, 'tray': False, 'table': False,
                 'fixture_by': set(), 'gripper_tray': False}
        if n == 0:
            return flags
        g1 = d.contact.geom1[:n]
        g2 = d.contact.geom2[:n]
        b, gid = self.gid['block'], self.gid
        for a, c in zip(g1, g2):
            a, c = int(a), int(c)
            other = c if a == b else a if c == b else None
            if other is not None:
                if other == gid['pad_l']:
                    flags['pad_l'] = True
                elif other == gid['pad_r']:
                    flags['pad_r'] = True
                elif other == gid['fixture']:
                    flags['fixture'] = True
                    flags['fixture_by'].add('block')
                elif other in self.tray_ids:
                    flags['tray'] = True
                elif other == gid['table']:
                    flags['table'] = True
            if gid['fixture'] in (a, c):
                o = c if a == gid['fixture'] else a
                if o in self.grip_ids:
                    flags['fixture'] = True
                    flags['fixture_by'].add('gripper')
            if (a in self.tray_ids and c in self.grip_ids) or (c in self.tray_ids and a in self.grip_ids):
                flags['gripper_tray'] = True
        return flags

    def rel_block(self):
        d = self.data
        return (d.xpos[self.block_body] - d.xpos[self.palm_body]) / CM

    def run(self, scene, cond, log_every=20):
        """Simulate one attempt. Returns (record, frames, ticks).

        The controller runs every 100 ms on an observation packet that is `latency_ms` old and noisy.
        Ground truth (contacts, slip, settled pose) is used only for logging and scoring."""
        mdl, d = self.model, self.data
        mujoco.mj_resetData(mdl, d)
        for gname in ['pad_l', 'pad_r']:
            mdl.geom_friction[self.gid[gname]] = [scene['friction'], 0.005, 0.0001]
        obs_rng = np.random.default_rng([scene['seed'], 1])
        speed = cond['speed'] * scene['speed_factor']           # cm/s
        lat_steps = int(round(scene['latency_ms'] / 1000.0 / DT))
        sup = cond['supervisor']

        # Initial state: block on the table at the randomized offset, gripper open 3 cm above pickup.
        bq = self.block_qadr
        d.qpos[bq:bq + 3] = [scene['dx'] * CM, scene['dy'] * CM, BLOCK_HALF * CM]
        yaw = math.radians(scene['yaw'])
        d.qpos[bq + 3:bq + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        palm0 = np.array([PICKUP[0], PICKUP[1], BLOCK_HALF + 3.0])
        for i, a in enumerate(self.palm_qadr):
            d.qpos[a] = palm0[i] * CM
        mujoco.mj_forward(mdl, d)
        filt = SetpointFilter(palm0)
        wp_prev, wp_next = palm0.copy(), palm0.copy()
        grip_cmd = OPEN_FORCE

        max_steps = int(MAX_SIM_S / DT)
        hist_palm = np.zeros((max_steps + 2, 3))
        hist_block = np.zeros((max_steps + 2, 3))
        hist_palm[0] = palm0
        hist_block[0] = [scene['dx'], scene['dy'], BLOCK_HALF]

        st = {
            'phase': 'approach', 'pt': 0, 'sub': 0,           # phase, ticks in phase, sub-step counter
            's': 0.0, 'v': 0.0, 'scale': 1.0,              # carry progress (cm), speed (cm/s), speed scale
            'grip': scene['grip'], 'baseline': None, 'slip_f': None, 'over': 0,
            'pause': 0, 'pauses': 0, 'regrasps': 0, 'alarms': 0, 'false_alarms': 0,
            'offset': None, 'place_ok': 0, 'z_from': 0.0, 'z_to': 0.0, 'grasped': False,
            'close_offs': [], 'pause_offs': [], 'dropped': False, 'resume': None,
        }
        events = []
        t0 = None
        carry_xy0 = None
        rel_base = None
        max_slip, slip_onset, slip_logged = 0.0, None, False
        first_detect = None
        lost_steps, drops, last_drop = 0, 0, None
        released_at, settle_start, settled_at = None, None, None
        fixture_first, fixture_by = None, set()
        gripper_tray = False
        peak_load, peak_acc = 1.0, 0.0
        min_clear = 99.0
        frames, ticks = [], []
        step, end_step = 0, None
        dof = self.palm_dof

        def now():
            return step * DT

        def event(name, t=None, **kw):
            e = {'t': round(now() if t is None else t, 3), 'name': name}
            e.update(kw)
            events.append(e)

        def to(phase):
            st['phase'], st['pt'], st['sub'] = phase, 0, 0

        while step < max_steps:
            # ------------------------------------------------ controller tick (every 100 ms)
            if step % STEPS_PER_TICK == 0 and end_step is None:
                k = max(0, step - lat_steps)
                palm_obs = hist_palm[k] + obs_rng.normal(0, OBS_SIGMA_PALM, 3)
                block_obs = hist_block[k] + obs_rng.normal(0, OBS_SIGMA_BLOCK, 3)
                off = block_obs - palm_obs                      # both from the same timestamped packet
                wp_prev = wp_next.copy()
                cmd = wp_next.copy()
                note = ''
                st['pt'] += 1
                ph = st['phase']

                # ---- supervisor: watch the block-to-finger offset while the block should be held
                if sup and ph in HELD_PHASES and st['baseline'] is not None:
                    dev = off - st['baseline']
                    dev[1] = 0.0                                 # coupled jaws fix the lateral offset
                    st['slip_f'] = 0.5 * dev if st['slip_f'] is None else 0.5 * st['slip_f'] + 0.5 * dev
                    mag = float(np.linalg.norm(st['slip_f']))
                    lost = float(np.linalg.norm(dev)) > 1.2
                    st['over'] = st['over'] + 1 if mag > ALARM_CM else 0
                    if (st['over'] >= 2 or lost) and st['pause'] == 0:
                        true_slip = (99.0 if st['dropped'] or rel_base is None
                                     else float(np.linalg.norm(self.rel_block() - rel_base)))
                        st['alarms'] += 1
                        st['over'] = 0
                        if true_slip < 0.1:
                            st['false_alarms'] += 1
                        if first_detect is None:
                            first_detect = now()
                        if (lost or mag >= REGRASP_CM) and st['regrasps'] < 2:
                            st['regrasps'] += 1
                            st['grip'] = min(GRIP_MAX, st['grip'] * 2.0)
                            st['scale'] = 0.6
                            st['baseline'], st['slip_f'] = None, None
                            on_table = block_obs[2] < BLOCK_HALF + 0.4
                            event('supervisor_regrasp', obs_slip=round(mag, 3), true_slip=round(true_slip, 3),
                                  lost=bool(lost), grip=round(st['grip'], 3))
                            note = 'regrasp'
                            to('reopen' if on_table else 'setdown')
                            st['z_from'] = wp_next[2]
                            st['z_to'] = BLOCK_HALF - 0.1 - off[2]
                            ph = st['phase']
                        elif st['pauses'] < 3 and not lost:
                            st['pauses'] += 1
                            st['grip'] = min(GRIP_MAX, st['grip'] * 2.0)
                            st['pause'] = 3
                            st['pause_offs'] = []
                            st['scale'] = 0.6 if st['pauses'] == 1 else 0.4
                            event('supervisor_pause', obs_slip=round(mag, 3), true_slip=round(true_slip, 3),
                                  grip=round(st['grip'], 3))
                            note = 'pause'

                if st['pause'] > 0 and ph in HELD_PHASES:
                    # Hold position (the carry decelerates), keep squeezing at the raised force.
                    st['pause'] -= 1
                    st['pause_offs'].append(off.copy())
                    if ph == 'carry':
                        st['v'] = max(0.0, st['v'] - speed / 0.2 * TICK)
                        st['s'] = min(PATH_LEN, st['s'] + st['v'] * TICK)
                        cmd[:2] = self.carry_target(st['s'], carry_xy0, st['resume']) - st['offset'][:2]
                    if st['pause'] == 0:
                        # re-reference the offset on the samples taken while holding still
                        st['baseline'], st['slip_f'] = np.mean(st['pause_offs'], axis=0), None
                        event('supervisor_resume', speed_scale=st['scale'])
                elif ph == 'approach':
                    target = block_obs[:2]
                    cmd[:2] = wp_next[:2] + np.clip(target - wp_next[:2], -1.5, 1.5)
                    if np.linalg.norm(target - palm_obs[:2]) < 0.15 or st['pt'] >= 8:
                        to('descend')
                        st['z_from'], st['z_to'] = wp_next[2], block_obs[2]
                elif ph == 'descend':
                    st['sub'] += 1
                    n = max(2, int(math.ceil(abs(st['z_to'] - st['z_from']) / 0.75)))
                    cmd[2] = st['z_from'] + (st['z_to'] - st['z_from']) * min(1.0, st['sub'] / n)
                    if st['sub'] >= n:
                        to('close')
                        grip_cmd = st['grip']
                        st['grasped'] = False
                        event('close', grip=round(st['grip'], 3))
                elif ph == 'close':
                    if st['pt'] >= 2:
                        st['close_offs'].append(off.copy())
                    if st['pt'] >= 3:
                        to('lift')
                        st['z_from'] = wp_next[2]
                        rel_base = self.rel_block()
                        # reference offset: mean of the last close-phase samples and this one
                        st['baseline'] = np.mean(st['close_offs'][-2:] + [off], axis=0)
                        st['slip_f'], st['over'], st['dropped'], st['close_offs'] = None, 0, False, []
                        event('lift')
                elif ph == 'lift':
                    st['sub'] += 1
                    frac = min(1.0, st['sub'] / 6)
                    cmd[2] = st['z_from'] + CARRY_LIFT * frac * frac * (3 - 2 * frac)
                    if frac >= 1.0:
                        to('carry')
                        st['offset'] = off.copy()
                        if t0 is None:
                            t0 = now()
                            carry_xy0 = block_obs[:2].copy()
                            event('carry_start')
                        else:
                            # re-plan: start from where the regrasped block is, blend back onto the detour
                            st['resume'] = (block_obs[:2] - self.carry_target(st['s'], carry_xy0), st['s'])
                            st['v'] = 0.0
                            event('carry_resume', speed_scale=st['scale'])
                elif ph == 'carry':
                    st['offset'] = 0.5 * st['offset'] + 0.5 * off
                    accel = speed / 0.2                          # full speed within 0.2 s
                    v_goal = min(speed * st['scale'], math.sqrt(max(0.0, 2 * accel * (PATH_LEN - st['s']))))
                    st['v'] += float(np.clip(v_goal - st['v'], -accel * TICK, accel * TICK))
                    st['s'] = min(PATH_LEN, st['s'] + st['v'] * TICK)
                    cmd[:2] = self.carry_target(st['s'], carry_xy0, st['resume']) - st['offset'][:2]
                    if st['s'] >= PATH_LEN - 1e-6:
                        to('place')
                        st['place_ok'] = 0
                        event('carry_end')
                elif ph == 'place':
                    st['offset'] = 0.5 * st['offset'] + 0.5 * off
                    err = TRAY - block_obs[:2]
                    cmd[:2] = TRAY - st['offset'][:2]
                    st['place_ok'] = st['place_ok'] + 1 if np.linalg.norm(err) < 0.25 else 0
                    if st['place_ok'] >= 2 or st['pt'] >= 8:
                        to('lower')
                        st['z_from'] = wp_next[2]
                        st['z_to'] = TRAY_FLOOR + BLOCK_HALF + 0.3 - st['offset'][2]
                        event('lower', obs_err=round(float(np.linalg.norm(err)), 3))
                elif ph == 'lower':
                    st['sub'] += 1
                    n = max(2, int(math.ceil(abs(st['z_from'] - st['z_to']) / 0.4)))
                    cmd[2] = st['z_from'] + (st['z_to'] - st['z_from']) * min(1.0, st['sub'] / n)
                    if st['sub'] >= n:
                        to('release')
                elif ph == 'release':
                    if st['pt'] == 1:
                        grip_cmd = OPEN_FORCE
                        released_at = now()
                        st['baseline'] = None
                        event('release')
                    if st['pt'] >= 3:
                        to('retreat')
                        st['z_from'] = wp_next[2]
                elif ph == 'retreat':
                    cmd[2] = st['z_from'] + min(1.0, st['pt'] / 3) * 3.0
                    if st['pt'] >= 3:
                        to('wait')
                elif ph == 'setdown':
                    # Supervisor: lower until the block rests on the table, then let go and regrasp it.
                    st['sub'] += 1
                    n = max(2, int(math.ceil(abs(st['z_from'] - st['z_to']) / 0.4)))
                    cmd[2] = st['z_from'] + (st['z_to'] - st['z_from']) * min(1.0, st['sub'] / n)
                    if st['sub'] >= n:
                        to('reopen')
                elif ph == 'reopen':
                    grip_cmd = OPEN_FORCE
                    if st['pt'] >= 2:
                        to('approach')
                        rel_base = None
                if st['phase'] in HELD_PHASES or st['phase'] == 'close':
                    grip_cmd = st['grip']
                wp_next = cmd
                if log_every:
                    ticks.append([round(now(), 3), *np.round(block_obs, 2), *np.round(palm_obs, 2),
                                  *np.round(cmd, 2), PHASES.index(st['phase']), note])

            # ------------------------------------------------ 1 kHz servo and physics
            frac = (step % STEPS_PER_TICK + 1) / STEPS_PER_TICK
            filt.step(wp_prev + (wp_next - wp_prev) * frac)
            d.ctrl[0:6] = [filt.p[0] * CM, filt.v[0] * CM, filt.p[1] * CM, filt.v[1] * CM,
                           filt.p[2] * CM, filt.v[2] * CM]
            d.ctrl[6] = d.ctrl[7] = grip_cmd
            mujoco.mj_step(mdl, d)
            step += 1

            palm = d.xpos[self.palm_body] / CM
            block = d.xpos[self.block_body] / CM
            hist_palm[step] = palm
            hist_block[step] = block
            fl = self.contacts()
            if fl['fixture']:
                if fixture_first is None:
                    fixture_first = now()
                    event('fixture_contact', by=sorted(fl['fixture_by']))
                fixture_by |= fl['fixture_by']
            gripper_tray |= fl['gripper_tray']
            held = fl['pad_l'] and fl['pad_r']
            ph = st['phase']
            if held and not st['grasped'] and ph in ('close', 'lift'):
                st['grasped'] = True
                event('grasp')
            if ph in HELD_PHASES and rel_base is not None:
                a = d.qacc[dof]
                peak_acc = max(peak_acc, float(math.hypot(a[0], a[2])))
                peak_load = max(peak_load, float(math.hypot(a[0], a[2] + 9.81) / 9.81))
                if ph == 'carry':
                    min_clear = min(min_clear, self.clearance(palm, block))
                slip = float(np.linalg.norm(block - palm - rel_base))
                max_slip = max(max_slip, slip)
                if slip_onset is None and slip >= 0.1:
                    slip_onset = now()
                if not slip_logged and slip >= 0.2:
                    slip_logged = True
                    event('slip', slip=round(slip, 3))
                if not (fl['pad_l'] or fl['pad_r']):
                    lost_steps += 1
                    if lost_steps == 30:
                        drops += 1
                        st['dropped'] = True
                        last_drop = now() - 0.03
                        event('drop' if st['grasped'] else 'missed_grasp', t=last_drop,
                              x=round(float(block[0]), 2), y=round(float(block[1]), 2))
                        rel_base = None
                else:
                    lost_steps = 0

            # ---- settle detection after the final release, or after an unrecovered drop
            recover = sup and st['regrasps'] < 2
            if released_at is not None or (last_drop is not None and not recover):
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(mdl, d, mujoco.mjtObj.mjOBJ_BODY, self.block_body, vel, 0)
                still = np.linalg.norm(vel[:3]) < 0.005 and np.linalg.norm(vel[3:]) < 0.1 and not held
                if still:
                    if settle_start is None:
                        settle_start = now()
                    elif now() - settle_start >= 0.3 and settled_at is None:
                        settled_at = settle_start
                        event('settle', t=settled_at)
                        end_step = step + 100
                else:
                    settle_start = None
                ref = released_at if released_at is not None else last_drop
                if end_step is None and now() - ref > 2.5:
                    end_step = step
            if end_step is not None and step >= end_step:
                break
            if log_every and step % log_every == 0:
                q = d.qpos[bq + 3:bq + 7]
                _, yawd, pitch = quat_tilt_yaw_pitch(q)
                gap = 2 * (BLOCK_HALF + PAD_OPEN_GAP - d.qpos[self.finger_qadr] / CM)
                slip_now = 0.0 if rel_base is None else float(np.linalg.norm(block - palm - rel_base))
                frames.append([round(now(), 3), *np.round(palm, 2), round(gap, 2), *np.round(block, 2),
                               round(yawd, 1), round(pitch, 1), round(slip_now, 2),
                               int(fl['pad_l']) + 2 * int(fl['pad_r']) + 4 * int(fl['fixture'])
                               + 8 * int(fl['tray']) + 16 * int(fl['table']), PHASES.index(st['phase'])])

        # ------------------------------------------------ score from ground truth after the attempt
        block = d.xpos[self.block_body] / CM
        tilt, _, _ = quat_tilt_yaw_pitch(d.qpos[bq + 3:bq + 7])
        dx, dy = block[0] - TRAY[0], block[1] - TRAY[1]
        on_floor = abs(block[2] - (TRAY_FLOOR + BLOCK_HALF)) < 0.2 and tilt < 5
        inside_walls = abs(dx) <= TRAY_INNER and abs(dy) <= TRAY_INNER and block[2] > TRAY_FLOOR
        if released_at is None:
            outcome = 'dropped' if last_drop is not None else 'timeout'
        elif settled_at is None:
            outcome = 'timeout'
        elif on_floor and abs(dx) <= SUCCESS_TOL and abs(dy) <= SUCCESS_TOL:
            outcome = 'success'
        elif inside_walls:
            outcome = 'off_target'
        else:
            outcome = 'outside'
        rt = lambda t: None if t is None or t0 is None else round(t - t0, 3)
        rec = {
            'seed': scene['seed'], 'condition': cond['id'], 'outcome': outcome,
            'friction': round(scene['friction'], 3), 'grip_N': round(scene['grip'], 4),
            'margin': round(margin(scene), 3), 'speed': round(speed, 2), 'latency_ms': scene['latency_ms'],
            'start': [round(scene['dx'], 3), round(scene['dy'], 3), round(scene['yaw'], 2)],
            'max_slip_cm': round(max_slip, 3), 'slipped': max_slip >= 0.2,
            'slip_onset_t': rt(slip_onset), 'detect_t': rt(first_detect),
            'alarms': st['alarms'], 'pauses': st['pauses'], 'regrasps': st['regrasps'],
            'false_alarms': st['false_alarms'], 'drops': drops,
            'fixture_contact': fixture_first is not None, 'fixture_t': rt(fixture_first),
            'fixture_by': sorted(fixture_by), 'gripper_tray_contact': gripper_tray,
            'peak_load': round(peak_load, 3), 'peak_acc': round(peak_acc, 2),
            'min_clearance_cm': round(min_clear, 3) if min_clear < 99 else None,
            'released_t': rt(released_at), 'settle_t': rt(settled_at),
            'final': [round(float(block[0]), 3), round(float(block[1]), 3), round(float(block[2]), 3), round(tilt, 1)],
            't0': None if t0 is None else round(t0, 3), 'sim_seconds': round(now(), 3), 'steps': step,
            'events': [dict(e, t=rt(e['t']), t_sim=e['t']) for e in sorted(events, key=lambda e: e['t'])],
        }
        if t0 is None:
            rec['note'] = 'The carry never started; event times are only given on the simulator clock (t_sim).'
        return rec, frames, ticks

    @staticmethod
    def clearance(palm, block):
        """Top-view gap (cm) from the fixture surface to the nearer of the block and the two pads.
        Pads are taken closed on a 2 cm block; negative values mean overlap."""
        def rect_gap(cx, cy, hx, hy):
            dx = max(abs(FIXTURE[0] - cx) - hx, 0.0)
            dy = max(abs(FIXTURE[1] - cy) - hy, 0.0)
            return math.hypot(dx, dy) - FIXTURE_R
        pad_c = BLOCK_HALF + PAD_HALF[1]
        return min(rect_gap(block[0], block[1], BLOCK_HALF, BLOCK_HALF),
                   rect_gap(palm[0], palm[1] + pad_c, PAD_HALF[0], PAD_HALF[1]),
                   rect_gap(palm[0], palm[1] - pad_c, PAD_HALF[0], PAD_HALF[1]))

    def carry_target(self, s, xy0, resume=None):
        """Block-center reference on the detour, blended from the observed lift point to the tray.
        After a mid-carry regrasp, `resume` = (offset, s0) blends the new start back onto the path."""
        p = path_at(s) + (1.0 - s / PATH_LEN) * (xy0 - PICKUP)
        if resume is not None:
            delta, s0 = resume
            p = p + delta * max(0.0, (PATH_LEN - s) / max(1e-6, PATH_LEN - s0))
        return p


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


# ---------------------------------------------------------------- batch, selection and capture
FRAME_COLS = ['t', 'palm_x', 'palm_y', 'palm_z', 'gap', 'block_x', 'block_y', 'block_z', 'yaw', 'pitch',
              'slip', 'contacts', 'phase']
TICK_COLS = ['t', 'obs_block_x', 'obs_block_y', 'obs_block_z', 'obs_palm_x', 'obs_palm_y', 'obs_palm_z',
             'cmd_x', 'cmd_y', 'cmd_z', 'phase', 'note']
ROW_COLS = ['seed', 'outcome', 'margin', 'friction', 'grip_N', 'speed', 'latency_ms', 'max_slip_cm',
            'slip_onset_t', 'fixture_t', 'alarms', 'pauses', 'regrasps', 'false_alarms', 'drops',
            'final_x', 'final_y', 'settle_t', 'released_t', 'detect_t', 'peak_load', 'min_clearance_cm']


def row_of(r):
    vals = dict(r, final_x=r['final'][0], final_y=r['final'][1])
    out = []
    for c in ROW_COLS:
        v = vals[c]
        if c == 'outcome':
            v = OUTCOMES.index(v)
        elif isinstance(v, float):
            v = round(v, 3)
        out.append(v)
    return out


def rel_frames(frames, ticks, t0):
    fr = [[round(f[0] - t0, 2)] + f[1:] for f in frames]
    tk = [[round(t[0] - t0, 2)] + t[1:] for t in ticks]
    return fr, tk


def pick_replays(recs):
    """Deterministic rules for the representative rollouts shown in the browser."""
    by = {c['id']: {r['seed']: r for r in recs[c['id']]} for c in CONDITIONS}
    seeds = sorted(by['v20'])
    chosen = []

    def add(cid, seed, title, why):
        if seed is not None and (cid, seed) not in [(c, s) for c, s, _, _ in chosen]:
            chosen.append((cid, seed, title, why))

    def first(cid, test):
        return next((s for s in seeds if test(by[cid][s])), None)

    lat = lambda r: 35 <= r['latency_ms'] <= 75
    clean = first('v20', lambda r: r['outcome'] == 'success' and not r['slipped'] and not r['fixture_contact']
                  and lat(r) and r['max_slip_cm'] < 0.05)
    add('v20', clean, 'Clean success', 'Lowest seed at 20 cm/s with success, no slip above 0.05 cm, no fixture '
        'contact and an observation age between 35 and 75 ms.')
    lift = first('v20', lambda r: r['outcome'] == 'dropped' and r['slip_onset_t'] is not None and r['slip_onset_t'] < 0
                 and by['v20s'][r['seed']]['outcome'] == 'success')
    add('v20', lift, 'Slip during lift, then a drop', 'Lowest seed whose block slips before the carry starts and '
        'falls without a supervisor, while the supervised run of the same seed succeeds.')
    add('v20s', lift, 'Same scene with the supervisor', 'The supervised run of the previous seed.')
    brush = first('v30', lambda r: r['fixture_contact'] and r['slip_onset_t'] is not None and r['fixture_t'] is not None
                  and r['slip_onset_t'] >= r['fixture_t'] >= 0 and not by['v20'][r['seed']]['fixture_contact'])
    add('v30', brush, 'Brushing the fixture at 30 cm/s', 'Lowest seed where the faster carry touches the fixture '
        'and the block then slips, while the 20 cm/s run of the same seed does not touch it.')
    add('v20', brush, 'Same scene at 20 cm/s', 'The 20 cm/s run of the previous seed.')
    pause = first('v30s', lambda r: r['pauses'] > 0 and r['regrasps'] == 0 and r['false_alarms'] == 0
                  and r['outcome'] == 'success' and (r['slip_onset_t'] or -1) >= 0)
    add('v30s', pause, 'Mid-carry pause and re-squeeze', 'Lowest supervised 30 cm/s seed with a pause triggered '
        'by a true mid-carry slip and no regrasp.')
    false = first('v20s', lambda r: r['false_alarms'] > 0 and r['outcome'] == 'success')
    add('v20s', false, 'A false alarm', 'Lowest supervised 20 cm/s seed whose supervisor paused although the true '
        'slip was under 0.1 cm.')
    for cid in ['v20', 'v30', 'v20s', 'v30s']:
        miss = first(cid, lambda r: r['outcome'] in ('off_target', 'outside'))
        if miss is not None:
            add(cid, miss, 'Released, but outside the 0.5 cm target', f'Lowest seed in {cid} whose block settled '
                'outside the success tolerance.')
            break
    return chosen


def batch(sim, n, write=True):
    t_start = time.time()
    recs, logs, timing = {}, {}, {}
    for cond in CONDITIONS:
        t = time.time()
        steps = 0
        recs[cond['id']] = []
        for seed in range(n):
            rec, frames, ticks = sim.run(sample_scene(seed), cond)
            recs[cond['id']].append(rec)
            logs[(cond['id'], seed)] = (frames, ticks)
            steps += rec['steps']
        wall = time.time() - t
        timing[cond['id']] = {'wall_s': round(wall, 2), 'sim_steps': steps,
                              'steps_per_s': int(steps / wall), 'sim_seconds': round(steps * DT, 1)}
        print(f"{cond['id']}: {n} rollouts in {wall:.1f} s ({steps} steps)", flush=True)
    total_wall = time.time() - t_start

    summary = []
    for cond in CONDITIONS:
        rs = recs[cond['id']]
        k = sum(r['outcome'] == 'success' for r in rs)
        lo, hi = wilson(k, len(rs))
        counts = {o: sum(r['outcome'] == o for r in rs) for o in OUTCOMES}
        summary.append({
            'condition': cond['id'], 'label': cond['label'], 'n': len(rs), 'success': k,
            'rate': round(k / len(rs), 4), 'wilson95': [round(lo, 4), round(hi, 4)], 'outcomes': counts,
            'slipped': sum(r['slipped'] for r in rs),
            'slip_during_carry': sum(r['slipped'] and r['slip_onset_t'] is not None and r['slip_onset_t'] >= 0 for r in rs),
            'fixture_contact': sum(r['fixture_contact'] for r in rs),
            'drops': sum(r['drops'] > 0 for r in rs),
            'with_alarm': sum(r['alarms'] > 0 for r in rs), 'pauses': sum(r['pauses'] for r in rs),
            'regrasps': sum(r['regrasps'] for r in rs), 'false_alarm_runs': sum(r['false_alarms'] > 0 for r in rs),
            'median_release_t': float(np.median([r['released_t'] for r in rs if r['released_t'] is not None] or [0])),
        })
    print('\n| Condition | Success | Rate | Wilson 95% | Dropped | Off target | Outside | Timeout | Slip ≥ 0.2 cm '
          '(mid-carry) | Fixture contact | Alarm runs | Pauses | Regrasps | False-alarm runs |')
    print('|' + ' --- |' * 15)
    for s in summary:
        o = s['outcomes']
        print(f"| {s['label']} | {s['success']}/{s['n']} | {s['rate']:.1%} | {s['wilson95'][0]:.1%}–{s['wilson95'][1]:.1%} "
              f"| {o['dropped']} | {o['off_target']} | {o['outside']} | {o['timeout']} | {s['slipped']} ({s['slip_during_carry']}) "
              f"| {s['fixture_contact']} | {s['with_alarm']} | {s['pauses']} | {s['regrasps']} | {s['false_alarm_runs']} |")
    for s in summary:
        print(f"{s['label']}: median release time {s['median_release_t']:.2f} s after carry start")
    print(f'\nTotal wall time {total_wall:.1f} s')
    if not write:
        return recs, summary

    replays = []
    for cid, seed, title, why in pick_replays(recs):
        rec = next(r for r in recs[cid] if r['seed'] == seed)
        frames, ticks = logs[(cid, seed)]
        if rec['t0'] is None:
            continue
        fr, tk = rel_frames(frames, ticks, rec['t0'])
        replays.append({'condition': cid, 'seed': seed, 'title': title, 'why': why,
                        'record': {k: v for k, v in rec.items() if k not in ('events',)},
                        'events': rec['events'], 'frames': fr, 'ticks': tk})
    print('Replays:', [(r['condition'], r['seed'], r['title']) for r in replays])

    meta = {
        'simulator': f'MuJoCo {mujoco.__version__}', 'mujoco': mujoco.__version__, 'numpy': np.__version__,
        'python': platform.python_version(), 'machine': f'{platform.machine()} · {platform.system()} {platform.release()}',
        'cpu': cpu_name(), 'date': time.strftime('%Y-%m-%d'),
        'command': '.local/tools/mujoco/.venv/bin/python topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py'
                   + ('' if n == 200 else f' --rollouts {n}'),
        'seeds': [0, n - 1], 'rollouts_per_condition': n, 'timing': timing, 'total_wall_s': round(total_wall, 1),
        'timestep_s': DT, 'tick_s': TICK, 'ranges': RANGES,
        'obs_sigma_cm': {'block': OBS_SIGMA_BLOCK, 'gripper': OBS_SIGMA_PALM},
        'success_rule': f'Released by the controller, settled (speed < 0.5 cm/s and spin < 0.1 rad/s for 0.3 s), '
                        f'flat on the tray floor, and block center within {SUCCESS_TOL} cm of the tray center on both axes.',
        'abstraction': 'Floating parallel-jaw gripper: three position-servoed slide joints (no arm links or joint limits), '
                       'two mechanically coupled fingers with a set squeeze force. Block, tray, fixture and table contacts, '
                       'friction, slip and settling are simulated by MuJoCo. Observations come from simulator state plus '
                       'Gaussian noise and a fixed per-rollout delay; no camera images are rendered.',
        'supervisor': f'Every tick from lift to release, compare the observed block-to-gripper offset with its value at '
                      f'lift (smoothed, lateral axis ignored). Two consecutive ticks above {ALARM_CM} cm pause the motion '
                      f'for 0.3 s and double the squeeze force (re-squeeze). An offset above {REGRASP_CM} cm, or a lost '
                      f'block, sets the block down (or finds it on the table), reopens and regrasps it at double force. '
                      f'After any alarm the carry resumes at 60% speed (40% after a second pause).',
    }
    scene = {
        'block_half': BLOCK_HALF, 'tray': TRAY.tolist(), 'tray_inner': TRAY_INNER, 'tray_wall': TRAY_WALL_T,
        'tray_wall_h': TRAY_WALL_H, 'tray_floor': TRAY_FLOOR, 'fixture': FIXTURE.tolist(), 'fixture_r': FIXTURE_R,
        'fixture_h': FIXTURE_H, 'pad_half': PAD_HALF, 'palm_half': PALM_HALF, 'palm_z': PALM_Z,
        'carry_lift': CARRY_LIFT, 'detour': DETOUR, 'tolerance': SUCCESS_TOL, 'path_length': round(PATH_LEN, 3),
        'path_center_to_fixture_center': round(fixture_clearance_of_path(), 3),
        'path': np.round(PATH_PTS[::25], 3).tolist(),
    }
    data = {'meta': meta, 'scene': scene, 'conditions': CONDITIONS, 'outcomes': OUTCOMES, 'phases': PHASES,
            'columns': ROW_COLS, 'frame_columns': FRAME_COLS, 'tick_columns': TICK_COLS, 'summary': summary,
            'rows': {c['id']: [row_of(r) for r in recs[c['id']]] for c in CONDITIONS}, 'replays': replays}
    os.makedirs(LOCAL, exist_ok=True)
    with open(os.path.join(LOCAL, 'results.json'), 'w') as f:
        json.dump({'meta': meta, 'summary': summary, 'records': recs}, f)
    out = os.path.join(COURSE, 'sim-data.js')
    with open(out, 'w') as f:
        f.write('// Captured by topics/physical-ai/cases/block-to-tray/runs/sim-closed-loop/sim.py. Do not edit by hand.\n')
        f.write('window.physicalSim = ' + json.dumps(data, separators=(',', ':')) + ';\n')
    print(f'Wrote {os.path.relpath(out, ROOT)} ({os.path.getsize(out) / 1024:.0f} KB) and '
          f'{os.path.relpath(os.path.join(LOCAL, "results.json"), ROOT)}')
    return recs, summary


def cpu_name():
    try:
        import subprocess
        return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    except Exception:
        return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rollouts', type=int, default=200, help='rollouts per condition (seeds 0..N-1)')
    ap.add_argument('--one', type=int, help='debug: run one seed and print its events')
    ap.add_argument('--speed', type=float, default=20.0)
    ap.add_argument('--supervisor', action='store_true')
    ap.add_argument('--write-xml', action='store_true', help='write the nominal MJCF to scene.xml')
    ap.add_argument('--no-write', action='store_true', help='batch run without writing outputs')
    args = ap.parse_args()
    if args.write_xml:
        with open(os.path.join(HERE, 'scene.xml'), 'w') as f:
            f.write(mjcf())
        print('Wrote scene.xml')
        return
    sim = Sim()
    if args.one is not None:
        cond = {'id': 'debug', 'speed': args.speed, 'supervisor': args.supervisor}
        rec, frames, ticks = sim.run(sample_scene(args.one), cond)
        print(json.dumps({k: v for k, v in rec.items() if k != 'events'}))
        for e in rec['events']:
            print(e)
        return
    batch(sim, args.rollouts, write=not args.no_write)


if __name__ == '__main__':
    main()
