"use strict";
// Kinematics, collision checks, RRT-Connect, shortcut smoothing and trapezoidal timing
// for the course's two-link arm. Every result is computed in the browser from the
// canonical scene (scene.js). Link width, block footprint and joint limits are teaching
// assumptions stated in the chapter. Usable in Node for checks: module.exports below.
(function (root) {
  const scene = (root && root.physicalScene) || {
    arm: {links: [8, 8], reach: 16},
    base: {pickup: [12, -6], tray: [12, 6], fixture: {center: [12, 0], radius: 1.5}}
  };
  const DEG = Math.PI / 180;
  const [L1, L2] = scene.arm.links;
  const post = scene.base.fixture.center, postR = scene.base.fixture.radius;
  // Teaching assumptions.
  const model = {
    linkHalfWidth: 0.8,      // links drawn and checked as 1.6 cm-wide capsules
    blockHalf: 1.0,          // the held 2 cm block, centered at the gripper, aligned with link 2
    q1Limit: 180,            // hard stops at ±180°: the shoulder does not wrap around
    q2Limit: 160,            // beyond ±160° the folded links would overlap
    singularMargin: 5        // optional keep-out band |q₂| < 5° around the straight arm
  };

  function fk(q1, q2) {      // degrees in, cm out (base frame)
    const a = q1 * DEG, b = (q1 + q2) * DEG;
    const elbow = [L1 * Math.cos(a), L1 * Math.sin(a)];
    const tip = [elbow[0] + L2 * Math.cos(b), elbow[1] + L2 * Math.sin(b)];
    return {elbow, tip, heading: q1 + q2};
  }
  // Both closed-form solutions for a gripper point. sign = +1 gives q₂ > 0 (elbow A).
  function ik(x, y, sign) {
    const r2 = x * x + y * y;
    const c = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    if (c > 1 || c < -1) return null;
    const q2 = sign * Math.acos(c);
    const q1 = Math.atan2(y, x) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
    return [q1 / DEG, q2 / DEG];
  }
  function segmentDistance(a, b, p) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    let u = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
    u = Math.max(0, Math.min(1, u));
    return Math.hypot(a[0] + u * dx - p[0], a[1] + u * dy - p[1]);
  }
  function blockDistance(tip, heading, p) {
    const c = Math.cos(heading * DEG), s = Math.sin(heading * DEG), h = model.blockHalf;
    const dx = p[0] - tip[0], dy = p[1] - tip[1];
    const lx = c * dx + s * dy, ly = -s * dx + c * dy;
    return Math.hypot(lx - Math.max(-h, Math.min(h, lx)), ly - Math.max(-h, Math.min(h, ly)));
  }
  // What touches the post? 0 free · 1 link 1 · 2 link 2 · 3 held block · 4 joint limit · 5 singular band.
  // mode 'tall': links and block can hit the post. mode 'short': links pass above, only the block hits.
  function classify(q1, q2, opt) {
    if (Math.abs(q1) > model.q1Limit || Math.abs(q2) > model.q2Limit) return 4;
    if (opt.margin && Math.abs(q2) < model.singularMargin) return 5;
    const {elbow, tip, heading} = fk(q1, q2);
    if (opt.mode !== 'short') {
      if (segmentDistance([0, 0], elbow, post) < postR + model.linkHalfWidth) return 1;
      if (segmentDistance(elbow, tip, post) < postR + model.linkHalfWidth) return 2;
    }
    if (blockDistance(tip, heading, post) < postR) return 3;
    return 0;
  }
  const free = (q, opt) => classify(q[0], q[1], opt) === 0;
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  // Straight joint-space segment, checked every 1° of travel.
  function edgeFree(a, b, opt) {
    const n = Math.max(1, Math.ceil(dist(a, b) / 1));
    for (let i = 1; i <= n; i++) {
      const u = i / n;
      if (!free([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])], opt)) return false;
    }
    return true;
  }
  function grid(opt, step = 2) {
    const n = Math.round(360 / step), cells = new Uint8Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++)
      cells[j * n + i] = classify(-180 + (i + .5) * step, -180 + (j + .5) * step, opt);
    return {n, step, cells};
  }
  // Small deterministic generator so one seed always grows the same trees.
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  // RRT-Connect (Kuffner and LaValle, 2000). Two trees take turns: one extends one
  // step toward a random sample, then the other greedily connects toward the new node.
  function rrtConnect(start, goal, opt) {
    const random = rng(opt.seed), eps = opt.step || 8;
    const lim1 = model.q1Limit, lim2 = model.q2Limit;
    const trees = [
      {name: 'start', nodes: [{q: start, parent: -1}]},
      {name: 'goal', nodes: [{q: goal, parent: -1}]}
    ];
    const state = {trees, iterations: 0, samples: [], done: false, path: null, lastEdges: []};
    function nearest(tree, q) {
      let best = 0, bd = Infinity;
      tree.nodes.forEach((node, i) => { const d = dist(node.q, q); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    function extend(tree, target) {
      const i = nearest(tree, target), from = tree.nodes[i].q, d = dist(from, target);
      const reached = d <= eps;
      const q = reached ? target.slice() : [from[0] + (target[0] - from[0]) * eps / d, from[1] + (target[1] - from[1]) * eps / d];
      if (!edgeFree(from, q, opt)) return {status: 'trapped'};
      tree.nodes.push({q, parent: i});
      state.lastEdges.push([from, q, tree.name]);
      return {status: reached ? 'reached' : 'advanced', index: tree.nodes.length - 1};
    }
    function trace(tree, index) {
      const out = [];
      for (let i = index; i >= 0; i = tree.nodes[i].parent) out.push(tree.nodes[i].q);
      return out;
    }
    let a = 0;
    state.step = () => {
      if (state.done) return state;
      state.iterations++;
      state.lastEdges = [];
      const sample = [(random() * 2 - 1) * lim1, (random() * 2 - 1) * lim2];
      state.samples.push(sample);
      const ta = trees[a], tb = trees[1 - a];
      const grow = extend(ta, sample);
      if (grow.status !== 'trapped') {
        const target = ta.nodes[grow.index].q;
        let link;
        do { link = extend(tb, target); } while (link.status === 'advanced');
        if (link.status === 'reached') {
          const fromA = trace(ta, grow.index).reverse(), fromB = trace(tb, link.index);
          const joined = fromA.concat(fromB.slice(1));
          state.path = ta.name === 'start' ? joined : joined.reverse();
          state.done = true;
          return state;
        }
      }
      a = 1 - a;
      if (state.iterations >= (opt.maxIterations || 3000)) state.done = true;
      return state;
    };
    return state;
  }
  // Random shortcutting: pick two points on the path; if the straight joint-space
  // segment between them is free, cut out everything in between.
  function shortcut(path, opt, attempts = 200) {
    const random = rng((opt.seed || 1) * 7919 + 17);
    let p = path.map(q => q.slice());
    for (let k = 0; k < attempts && p.length > 2; k++) {
      const i = Math.floor(random() * (p.length - 2));
      const j = i + 2 + Math.floor(random() * (p.length - i - 2));
      if (j <= i + 1 || j >= p.length) continue;
      if (edgeFree(p[i], p[j], opt)) p = p.slice(0, i + 1).concat(p.slice(j));
    }
    return p;
  }
  const pathLength = path => path.reduce((s, q, i) => i ? s + dist(path[i - 1], q) : 0, 0);
  function along(path, u) {      // u ∈ [0, 1] by joint-space arc length
    const total = pathLength(path);
    let goal = u * total;
    for (let i = 1; i < path.length; i++) {
      const d = dist(path[i - 1], path[i]);
      if (goal <= d || i === path.length - 1) {
        const v = d ? Math.min(1, goal / d) : 0;
        return [path[i - 1][0] + v * (path[i][0] - path[i - 1][0]), path[i - 1][1] + v * (path[i][1] - path[i - 1][1])];
      }
      goal -= d;
    }
    return path[0].slice();
  }
  // Rest-to-rest synchronized trapezoids on each straight segment. The joint with the
  // larger displacement uses the full limits; the other joint is scaled to finish together.
  function timeParameterize(path, vmax, amax) {
    const segments = [];
    let t0 = 0;
    for (let i = 1; i < path.length; i++) {
      const delta = [path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]];
      const D = Math.max(Math.abs(delta[0]), Math.abs(delta[1]));
      if (D < 1e-9) continue;
      let ta, tc, vp;
      if (D >= vmax * vmax / amax) { ta = vmax / amax; tc = (D - vmax * vmax / amax) / vmax; vp = vmax; }
      else { ta = Math.sqrt(D / amax); tc = 0; vp = amax * ta; }
      const T = 2 * ta + tc;
      segments.push({t0, T, ta, tc, vp, D, from: path[i - 1], delta, triangular: tc === 0});
      t0 += T;
    }
    function sample(t) {
      t = Math.max(0, Math.min(t0, t));
      let seg = segments[segments.length - 1];
      for (const s of segments) if (t <= s.t0 + s.T) { seg = s; break; }
      if (!seg) return {q: path[0].slice(), qd: [0, 0], acc: [0, 0]};
      const r = t - seg.t0, a = seg.vp / seg.ta;
      let s, sd, sdd;
      if (r < seg.ta) { s = .5 * a * r * r; sd = a * r; sdd = a; }
      else if (r < seg.ta + seg.tc) { s = .5 * a * seg.ta * seg.ta + seg.vp * (r - seg.ta); sd = seg.vp; sdd = 0; }
      else { const back = Math.max(0, seg.T - r); s = seg.D - .5 * a * back * back; sd = a * back; sdd = -a; }
      const k = 1 / seg.D;
      return {
        q: [seg.from[0] + seg.delta[0] * s * k, seg.from[1] + seg.delta[1] * s * k],
        qd: [seg.delta[0] * sd * k, seg.delta[1] * sd * k],
        acc: [seg.delta[0] * sdd * k, seg.delta[1] * sdd * k]
      };
    }
    return {segments, duration: t0, sample};
  }
  const api = {DEG, scene, model, fk, ik, classify, free, edgeFree, grid, rng, rrtConnect, shortcut, pathLength, along, timeParameterize,
    targets: {
      pickup: scene.base.pickup, tray: scene.base.tray, moved: [12, 11]
    }};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PlanningGeometry = api;
})(typeof window !== 'undefined' ? window : globalThis);
