"use strict";
// Interactive arm figures for the planning chapter: inverse kinematics, the
// configuration-space obstacle, seeded RRT-Connect with shortcutting, and a
// trapezoidal time parameterization. All numbers are computed in this browser by
// planning-geometry.js from the canonical scene.
(() => {
  const G = window.PlanningGeometry;
  if (!G) return;
  const $ = id => document.getElementById(id);
  const C = {
    ink: '#17343d', muted: '#5b787d', faint: '#c8d7d6', free: '#f6faf9', link: '#e8ad86', block: '#b23b25',
    limit: '#d9e2e2', band: '#efdfa6', teal: '#087e77', goal: '#6a4c93', blue: '#15508c', orange: '#c47f12',
    post: '#e9c9ae', postEdge: '#a7653e', tray: '#c9932d', armA: '#1b6f64', armB: '#3f7f9b', red: '#b23b25'
  };
  // Redraw on width changes only, so setting a canvas height cannot loop.
  function watch(el, fn) {
    let last = -1;
    new ResizeObserver(entries => {
      const w = entries[0].contentRect.width;
      if (Math.abs(w - last) > .5) { last = w; fn(); }
    }).observe(el);
  }
  const fmt = (v, d = 1) => (Math.abs(v) < 0.05 && d === 1 ? 0 : v).toFixed(d).replace('-', '−');
  const signed = (v, d = 1) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
  // Exact IK angles keep two decimals (6.45°, not a misleading 6.5°); slider values keep one.
  const angle = v => Math.abs(v * 2 - Math.round(v * 2)) < 1e-6 ? signed(v, 1) : signed(v, 2);
  const ikA = p => G.ik(p[0], p[1], 1), ikB = p => G.ik(p[0], p[1], -1);
  const T = G.targets;
  const solutions = {
    pickup: {A: ikA(T.pickup), B: ikB(T.pickup)},
    tray: {A: ikA(T.tray), B: ikB(T.tray)}
  };
  const shared = {mode: 'short', margin: false};   // collision model shared by the C-space pages
  const listeners = [];
  const onModel = fn => listeners.push(fn);
  function setModel(patch) {
    Object.assign(shared, patch);
    document.querySelectorAll('[data-pa-mode]').forEach(s => { s.value = shared.mode; });
    document.querySelectorAll('[data-pa-margin]').forEach(c => { c.checked = shared.margin; });
    listeners.forEach(fn => fn());
  }

  function fit(canvas, aspect, maxH) {
    const w = canvas.getBoundingClientRect().width;
    if (w < 2) return null;
    let h = Math.round(w * aspect);
    if (maxH) h = Math.min(h, maxH);
    canvas.style.height = h + 'px';
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return {ctx, w, h};
  }
  // Top view drawn like the carry strip: pickup on the left, tray on the right,
  // shoulder above. Screen right = base +y, screen down = base +x.
  function workspaceView(w, h, box) {
    const pad = 16;
    const s = Math.min((w - 2 * pad) / (box.y1 - box.y0), (h - 2 * pad) / (box.x1 - box.x0));
    const ox = w / 2 - s * (box.y0 + box.y1) / 2, oy = h / 2 - s * (box.x0 + box.x1) / 2;
    return {s, P: ([bx, by]) => [ox + s * by, oy + s * bx], B: ([sx, sy]) => [(sy - oy) / s, (sx - ox) / s]};
  }
  function text(ctx, value, x, y, opt = {}) {
    ctx.font = (opt.weight || 600) + ' ' + (opt.size || 12) + 'px system-ui, sans-serif';
    ctx.fillStyle = opt.color || C.ink; ctx.textAlign = opt.align || 'left'; ctx.textBaseline = opt.base || 'alphabetic';
    if (opt.halo) { ctx.lineWidth = 3; ctx.strokeStyle = '#fbfdfcdd'; ctx.strokeText(value, x, y); }
    ctx.fillText(value, x, y);
  }
  function drawScene(ctx, v, opt = {}) {
    const {s, P} = v;
    const sh = P([0, 0]);
    ctx.setLineDash([4, 5]); ctx.strokeStyle = '#9fb6b6'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(sh[0], sh[1], 16 * s, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
    if (opt.reachLabel !== false) {
      const at = opt.reachAt || [-11.3, -11.3], r = P(at);
      text(ctx, '16 cm reach', r[0] + 6, r[1] + 4, {color: C.muted, size: 11, weight: 500, halo: true});
    }
    const tr = P(T.tray), pk = P(T.pickup), po = P(G.scene.base.fixture.center);
    ctx.strokeStyle = C.tray; ctx.lineWidth = 2.5; ctx.strokeRect(tr[0] - 2.2 * s, tr[1] - 2.2 * s, 4.4 * s, 4.4 * s);
    ctx.setLineDash([3, 3]); ctx.strokeStyle = '#6f8f93'; ctx.lineWidth = 1.5;
    ctx.strokeRect(pk[0] - s, pk[1] - s, 2 * s, 2 * s); ctx.setLineDash([]);
    ctx.fillStyle = C.post; ctx.strokeStyle = C.postEdge; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(po[0], po[1], G.scene.base.fixture.radius * s, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    if (opt.labels !== false) {
      const below = 2.2 * s + 14, full = s >= 19;
      text(ctx, full ? 'pickup (12, −6)' : 'pickup', pk[0], pk[1] + below, {align: 'center', size: 11, color: '#40636a', halo: true});
      text(ctx, full ? 'post (12, 0)' : 'post', po[0], po[1] + below, {align: 'center', size: 11, color: C.postEdge, halo: true});
      text(ctx, full ? 'tray (12, 6)' : 'tray', tr[0], tr[1] + below, {align: 'center', size: 11, color: '#8d6315', halo: true});
    }
    ctx.fillStyle = '#254c57'; ctx.beginPath(); ctx.arc(sh[0], sh[1], Math.max(4, .9 * s), 0, 2 * Math.PI); ctx.fill();
    if (opt.labels !== false) text(ctx, 'shoulder', sh[0] + 9, sh[1] - 7, {size: 11, color: '#254c57', halo: true});
  }
  function drawArm(ctx, v, q, opt = {}) {
    const {s, P} = v, k = G.fk(q[0], q[1]);
    const hit = opt.hit || 0;
    const a = P([0, 0]), e = P(k.elbow), t = P(k.tip);
    ctx.save(); ctx.globalAlpha = opt.alpha ?? 1; ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(4, 2 * G.model.linkHalfWidth * s);
    ctx.strokeStyle = hit === 1 ? C.red : (opt.color || C.armA);
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...e); ctx.stroke();
    ctx.strokeStyle = hit === 2 ? C.red : (opt.color2 || opt.color || '#4f8f86');
    ctx.beginPath(); ctx.moveTo(...e); ctx.lineTo(...t); ctx.stroke();
    // Held 2 cm block, aligned with link 2.
    const h = G.model.blockHalf, c = Math.cos(k.heading * G.DEG), sn = Math.sin(k.heading * G.DEG);
    const corners = [[h, h], [h, -h], [-h, -h], [-h, h]].map(([u, w]) => P([k.tip[0] + c * u - sn * w, k.tip[1] + sn * u + c * w]));
    ctx.fillStyle = hit === 3 ? C.red : '#15508c'; ctx.beginPath();
    corners.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(...e, Math.max(2.5, .45 * s), 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
    return {elbow: e, tip: t};
  }
  // ---------- Configuration-space map ----------
  const gridCache = new Map();
  function cspaceImage(opt) {
    const key = opt.mode + (opt.margin ? '+m' : '');
    if (gridCache.has(key)) return gridCache.get(key);
    const g = G.grid(opt, 2), n = g.n;
    const off = document.createElement('canvas'); off.width = n; off.height = n;
    const ctx = off.getContext('2d'), img = ctx.createImageData(n, n);
    const col = {0: [246, 250, 249], 1: [232, 173, 134], 2: [232, 173, 134], 3: [178, 59, 37], 4: [217, 226, 226], 5: [239, 223, 166]};
    let counts = [0, 0, 0, 0, 0, 0];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const v = g.cells[j * n + i]; counts[v]++;
      const row = n - 1 - j, p = (row * n + i) * 4, [r, gg, b] = col[v];
      img.data[p] = r; img.data[p + 1] = gg; img.data[p + 2] = b; img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const out = {canvas: off, counts, total: n * n, n};
    gridCache.set(key, out);
    return out;
  }
  function cspaceFrame(w, h) {
    const left = 40, bottom = 30, top = 24, right = 18;
    const size = Math.min(w - left - right, h - top - bottom);
    const x0 = left + (w - left - right - size) / 2;
    return {
      x0, y0: top, size,
      X: q1 => x0 + (q1 + 180) / 360 * size,
      Y: q2 => top + (180 - q2) / 360 * size,
      Q: (sx, sy) => [Math.max(-180, Math.min(180, (sx - x0) / size * 360 - 180)), Math.max(-180, Math.min(180, 180 - (sy - top) / size * 360))]
    };
  }
  function drawCspace(ctx, w, h, opt) {
    const f = cspaceFrame(w, h), img = cspaceImage(opt);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img.canvas, f.x0, f.y0, f.size, f.size);
    ctx.strokeStyle = '#7f9a9c'; ctx.lineWidth = 1; ctx.strokeRect(f.x0, f.y0, f.size, f.size);
    for (const v of [-90, 0, 90]) {
      ctx.strokeStyle = v === 0 ? '#9ab0b1' : '#d5e0df'; ctx.setLineDash(v === 0 ? [5, 4] : []);
      ctx.beginPath(); ctx.moveTo(f.X(v), f.y0); ctx.lineTo(f.X(v), f.y0 + f.size); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(f.x0, f.Y(v)); ctx.lineTo(f.x0 + f.size, f.Y(v)); ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const v of [-180, -90, 0, 90, 180]) {
      text(ctx, String(v).replace('-', '−') + '°', f.X(v), f.y0 + f.size + 14, {align: 'center', size: 10.5, color: C.muted, weight: 500});
      text(ctx, String(v).replace('-', '−') + '°', f.x0 - 5, f.Y(v) + 4, {align: 'right', size: 10.5, color: C.muted, weight: 500});
    }
    text(ctx, 'shoulder q₁', f.x0 + f.size / 2, f.y0 + f.size + 27, {align: 'center', size: 11.5});
    text(ctx, '↑ elbow q₂', f.x0 - 34, f.y0 - 9, {size: 11.5});
    text(ctx, 'q₂ = 0 · straight arm', f.x0 + 4, f.Y(0) - 4, {size: 10, color: '#56777b', weight: 500, halo: true});
    return f;
  }
  function marker(ctx, f, q, label, shape, color) {
    const x = f.X(q[0]), y = f.Y(q[1]);
    ctx.fillStyle = color; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (shape === 'square') ctx.rect(x - 5, y - 5, 10, 10); else ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
    ctx.fill(); ctx.stroke();
    text(ctx, label, x + 8, y + (q[1] > 0 ? -7 : 15), {size: 11, color, halo: true, weight: 700});
  }
  function drawMarkers(ctx, f, which) {
    const all = {pA: ['P·A', solutions.pickup.A, 'circle', C.teal], pB: ['P·B', solutions.pickup.B, 'circle', C.teal],
      tA: ['T·A', solutions.tray.A, 'square', C.goal], tB: ['T·B', solutions.tray.B, 'square', C.goal]};
    for (const k of which || Object.keys(all)) { const [l, q, sh, c] = all[k]; marker(ctx, f, q, l, sh, c); }
  }
  const hitName = h => ['the arm is clear of the post', 'link 1 touches the post', 'link 2 touches the post',
    'the held block touches the post', 'beyond a joint limit', 'inside the 5° straight-arm margin'][h];
  const legendModel = () => shared.mode === 'short'
    ? 'Low fixture: the links pass above it; only the held block can touch it.'
    : 'Tall post: the links and the held block can both touch it.';

  // ---------- 1. Inverse kinematics figure ----------
  (function ikFigure() {
    const canvas = $('pa-ik'); if (!canvas) return;
    const out = $('pa-ik-out');
    const state = {target: T.tray.slice(), elbow: 'both', preset: 'tray'};
    let view;
    function draw() {
      // Phones zoom to the task area; wider screens also show the full reach circle.
      const narrow = canvas.getBoundingClientRect().width < 520;
      const box = narrow ? {x0: -1.5, x1: 16.5, y0: -11, y1: 11} : {x0: -2.5, x1: 18.5, y0: -17, y1: 17};
      const r = fit(canvas, narrow ? .85 : .58, 420); if (!r) return;
      const {ctx, w, h} = r; view = workspaceView(w, h, box);
      ctx.fillStyle = '#fbfdfc'; ctx.fillRect(0, 0, w, h);
      drawScene(ctx, view, {reachAt: [3, -15.7], reachLabel: !narrow});
      const [x, y] = state.target, dist = Math.hypot(x, y);
      const A = G.ik(x, y, 1), B = G.ik(x, y, -1);
      const sp = view.P(state.target);
      if (A) {
        const show = state.elbow;
        if (show !== 'B') drawArm(ctx, view, A, {color: C.armA, color2: '#3f9488', alpha: show === 'both' || show === 'A' ? 1 : .25, hit: G.classify(A[0], A[1], {mode: 'tall'})});
        if (show !== 'A') drawArm(ctx, view, B, {color: C.armB, color2: '#6aa0b8', alpha: show === 'both' || show === 'B' ? (show === 'both' ? .85 : 1) : .25, hit: G.classify(B[0], B[1], {mode: 'tall'})});
        const ka = G.fk(...A), kb = G.fk(...B);
        if (show !== 'B') { const e = view.P(ka.elbow); text(ctx, 'elbow A', e[0] - 8, e[1] + 4, {align: 'right', size: 11.5, color: C.armA, halo: true, weight: 700}); }
        if (show !== 'A') { const e = view.P(kb.elbow); text(ctx, 'elbow B', e[0] + 8, e[1] + 4, {size: 11.5, color: C.armB, halo: true, weight: 700}); }
      } else {
        const a = Math.atan2(y, x), stretched = [16 * Math.cos(a), 16 * Math.sin(a)];
        const q = [a / G.DEG, 0];
        drawArm(ctx, view, q, {color: '#7a8f92', alpha: .9});
        const tp = view.P(stretched);
        ctx.strokeStyle = C.red; ctx.lineWidth = 2; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(...tp); ctx.lineTo(...sp); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.strokeStyle = A ? C.orange : C.red; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(sp[0], sp[1], 7, 0, 2 * Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(sp[0] - 10, sp[1]); ctx.lineTo(sp[0] + 10, sp[1]); ctx.moveTo(sp[0], sp[1] - 10); ctx.lineTo(sp[0], sp[1] + 10); ctx.stroke();
      text(ctx, 'base x ↓  ·  base y →', 10, h - 8, {size: 10.5, color: C.muted, weight: 500});
      const cos2 = (dist * dist - 128) / 128;
      const where = 'Gripper target (' + fmt(x) + ', ' + fmt(y) + ') cm, ' + dist.toFixed(2) + ' cm from the shoulder. cos q₂ = (r² − 8² − 8²) / (2 · 8 · 8) = ' + cos2.toFixed(3).replace('-', '−') + '. ';
      if (!A) {
        out.textContent = where + 'That exceeds 1, so no real elbow angle exists: the target lies ' + (dist - 16).toFixed(2) + ' cm beyond the 16 cm reach. The gray arm shows the closest pose, fully stretched toward it.';
      } else {
        const clear = q => G.classify(q[0], q[1], {mode: 'tall'}) === 0 ? 'clear of the post' : hitName(G.classify(q[0], q[1], {mode: 'tall'}));
        out.textContent = where + 'Elbow A: q₂ = ' + angle(A[1]) + '°, q₁ = ' + angle(A[0]) + '° (' + clear(A) + '). Elbow B: q₂ = ' + angle(B[1]) + '°, q₁ = ' + angle(B[0]) + '° (' + clear(B) + ').';
      }
      canvas.setAttribute('aria-label', 'Top view of the two-link arm. ' + out.textContent);
    }
    function press(group, value) {
      document.querySelectorAll('[data-ik-' + group + ']').forEach(b => b.setAttribute('aria-pressed', String(b.dataset['ik' + group[0].toUpperCase() + group.slice(1)] === value)));
    }
    document.querySelectorAll('[data-ik-target]').forEach(b => b.addEventListener('click', () => {
      state.preset = b.dataset.ikTarget; state.target = T[state.preset].slice(); press('target', state.preset); draw();
    }));
    document.querySelectorAll('[data-ik-elbow]').forEach(b => b.addEventListener('click', () => {
      state.elbow = b.dataset.ikElbow; press('elbow', state.elbow); draw();
    }));
    let dragging = false;
    function moveTo(e) {
      if (!view) return;
      const rect = canvas.getBoundingClientRect();
      const p = view.B([e.clientX - rect.left, e.clientY - rect.top]);
      state.target = [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10];
      press('target', ''); draw();
    }
    canvas.addEventListener('pointerdown', e => { dragging = true; canvas.setPointerCapture(e.pointerId); moveTo(e); });
    canvas.addEventListener('pointermove', e => { if (dragging) moveTo(e); });
    canvas.addEventListener('pointerup', () => { dragging = false; });
    watch(canvas, draw);
    window.addEventListener('resize', draw);
    draw();
  })();

  // ---------- 2. Configuration-space explorer ----------
  (function cspaceExplorer() {
    const map = $('pa-cs-map'), arm = $('pa-cs-arm'); if (!map || !arm) return;
    const s1 = $('pa-q1'), s2 = $('pa-q2'), out = $('pa-cs-out'), share = $('pa-cs-share');
    const state = {q: solutions.pickup.A.slice()};
    let frame;
    const direct = [solutions.pickup.A, solutions.tray.A];
    function draw() {
      const opt = {mode: shared.mode, margin: shared.margin};
      const r = fit(map, 1, 520);
      if (r) {
        frame = drawCspace(r.ctx, r.w, r.h, opt);
        const ctx = r.ctx;
        // Direct joint move pickup A → tray A, painted where it collides.
        const n = 120;
        for (let i = 0; i < n; i++) {
          const u0 = i / n, u1 = (i + 1) / n, um = (u0 + u1) / 2;
          const q = [direct[0][0] + um * (direct[1][0] - direct[0][0]), direct[0][1] + um * (direct[1][1] - direct[0][1])];
          const bad = G.classify(q[0], q[1], opt) !== 0;
          ctx.strokeStyle = bad ? C.red : '#2f5f66'; ctx.lineWidth = bad ? 3 : 1.6; ctx.setLineDash(bad ? [] : [4, 3]);
          ctx.beginPath();
          ctx.moveTo(frame.X(direct[0][0] + u0 * (direct[1][0] - direct[0][0])), frame.Y(direct[0][1] + u0 * (direct[1][1] - direct[0][1])));
          ctx.lineTo(frame.X(direct[0][0] + u1 * (direct[1][0] - direct[0][0])), frame.Y(direct[0][1] + u1 * (direct[1][1] - direct[0][1])));
          ctx.stroke();
        }
        ctx.setLineDash([]);
        drawMarkers(ctx, frame);
        const x = frame.X(state.q[0]), y = frame.Y(state.q[1]);
        ctx.strokeStyle = '#0d2c33'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(x, y, 7, 0, 2 * Math.PI); ctx.moveTo(x - 11, y); ctx.lineTo(x + 11, y); ctx.moveTo(x, y - 11); ctx.lineTo(x, y + 11); ctx.stroke();
      }
      const a = fit(arm, 1, 520);
      const hit = G.classify(state.q[0], state.q[1], opt);
      if (a) {
        const v = workspaceView(a.w, a.h, {x0: -16.8, x1: 16.8, y0: -16.8, y1: 16.8});
        a.ctx.fillStyle = '#fbfdfc'; a.ctx.fillRect(0, 0, a.w, a.h);
        drawScene(a.ctx, v, {labels: a.w > 300});
        drawArm(a.ctx, v, state.q, {hit: hit >= 1 && hit <= 3 ? hit : 0, alpha: hit >= 4 ? .45 : 1});
      }
      const img = cspaceImage(opt), pct = k => (100 * img.counts[k] / img.total).toFixed(1);
      const tip = G.fk(...state.q).tip;
      out.textContent = 'q = (' + angle(state.q[0]) + '°, ' + angle(state.q[1]) + '°) puts the gripper at (' + fmt(tip[0]) + ', ' + fmt(tip[1]) + ') cm: ' + hitName(hit) + '.';
      share.textContent = legendModel() + ' Of 32,400 configurations at 2° spacing, ' + pct(2) + '% put link 2 on the post, ' + pct(3) + '% put only the block on it, and ' + pct(4) + '% lie beyond the joint limits.' + (shared.margin ? ' The straight-arm margin removes another ' + pct(5) + '%.' : '');
      s1.value = state.q[0]; s2.value = state.q[1];
      $('pa-q1-out').textContent = angle(state.q[0]) + '°'; $('pa-q2-out').textContent = angle(state.q[1]) + '°';
      map.setAttribute('aria-label', 'Configuration-space map with the cursor at ' + out.textContent);
      arm.setAttribute('aria-label', 'Arm drawn at the cursor configuration. ' + out.textContent);
    }
    function fromPointer(e) {
      if (!frame) return;
      const rect = map.getBoundingClientRect();
      state.q = frame.Q(e.clientX - rect.left, e.clientY - rect.top).map(v => Math.round(v * 2) / 2);
      draw();
    }
    let dragging = false;
    map.addEventListener('pointerdown', e => { dragging = true; map.setPointerCapture(e.pointerId); fromPointer(e); });
    map.addEventListener('pointermove', e => { if (dragging) fromPointer(e); });
    map.addEventListener('pointerup', () => { dragging = false; });
    s1.addEventListener('input', () => { state.q[0] = Number(s1.value); draw(); });
    s2.addEventListener('input', () => { state.q[1] = Number(s2.value); draw(); });
    document.querySelectorAll('[data-cs-pose]').forEach(b => b.addEventListener('click', () => {
      const k = b.dataset.csPose;
      state.q = k === 'straight' ? [0, 0] : k === 'mid' ? [-33, 66] : solutions[k[0] === 'p' ? 'pickup' : 'tray'][k.slice(-1)].slice();
      draw();
    }));
    onModel(draw);
    watch(map, draw);
    window.addEventListener('resize', draw);
    draw();
  })();

  // ---------- 3. RRT-Connect ----------
  const plan = {path: null, smooth: null, seed: 1, listeners: []};
  function solveDefault() {
    const opt = {mode: shared.mode, margin: shared.margin, seed: 1};
    const st = G.rrtConnect(solutions.pickup.A, solutions.tray.A, opt);
    while (!st.done) st.step();
    plan.path = st.path; plan.smooth = G.shortcut(st.path, opt);
    plan.label = 'seed 1, pickup elbow A → tray elbow A';
  }
  (function rrtFigure() {
    const map = $('pa-rrt-map'), arm = $('pa-rrt-arm'); if (!map || !arm) return;
    const seedInput = $('pa-seed'), status = $('pa-rrt-status'), scrub = $('pa-scrub'), scrubOut = $('pa-scrub-out');
    const startSel = $('pa-start'), goalSel = $('pa-goal'), showSel = $('pa-show');
    const play = $('pa-play'), stepBtn = $('pa-step'), finish = $('pa-finish'), reset = $('pa-reset');
    let st, smooth = null, timer = null;
    function build() {
      stop();
      const seed = Math.max(1, Math.floor(Number(seedInput.value) || 1));
      seedInput.value = seed;
      st = G.rrtConnect(solutions.pickup[startSel.value], solutions.tray[goalSel.value], {mode: shared.mode, margin: shared.margin, seed});
      st.seed = seed; smooth = null; scrub.disabled = true; scrub.value = 0;
      draw();
    }
    function settle() {
      if (st.path && !smooth) {
        smooth = G.shortcut(st.path, {mode: shared.mode, margin: shared.margin, seed: st.seed});
        plan.path = st.path; plan.smooth = smooth;
        plan.label = 'seed ' + st.seed + ', pickup elbow ' + startSel.value + ' → tray elbow ' + goalSel.value;
        plan.listeners.forEach(fn => fn());
        scrub.disabled = false;
      }
    }
    function stop() { if (timer) { cancelAnimationFrame(timer); timer = null; } play.textContent = 'Grow'; play.setAttribute('aria-pressed', 'false'); }
    function tick() {
      for (let i = 0; i < 2 && !st.done; i++) st.step();
      settle(); draw();
      if (st.done) { stop(); return; }
      timer = requestAnimationFrame(tick);
    }
    function current() {
      const path = showSel.value === 'raw' ? st.path : smooth;
      return path || st.path;
    }
    function draw() {
      if (!st) return;
      const opt = {mode: shared.mode, margin: shared.margin};
      const r = fit(map, 1, 520);
      const path = current(), u = Number(scrub.value) / 1000;
      const q = path ? G.along(path, u) : solutions.pickup[startSel.value];
      if (r) {
        const ctx = r.ctx, f = drawCspace(ctx, r.w, r.h, opt);
        ctx.lineWidth = 1.1;
        for (const tree of st.trees) {
          ctx.strokeStyle = tree.name === 'start' ? C.teal : C.goal;
          ctx.beginPath();
          for (const node of tree.nodes) if (node.parent >= 0) {
            const p = tree.nodes[node.parent].q;
            ctx.moveTo(f.X(p[0]), f.Y(p[1])); ctx.lineTo(f.X(node.q[0]), f.Y(node.q[1]));
          }
          ctx.stroke();
          ctx.fillStyle = ctx.strokeStyle;
          for (const node of tree.nodes) { ctx.fillRect(f.X(node.q[0]) - 1.3, f.Y(node.q[1]) - 1.3, 2.6, 2.6); }
        }
        const last = st.samples[st.samples.length - 1];
        if (last && !st.path) {
          ctx.strokeStyle = '#c47f12'; ctx.lineWidth = 1.6; const x = f.X(last[0]), y = f.Y(last[1]);
          ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5); ctx.moveTo(x - 5, y + 5); ctx.lineTo(x + 5, y - 5); ctx.stroke();
        }
        const line = (p, color, width, dash) => {
          if (!p) return; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
          ctx.beginPath(); p.forEach((qq, i) => i ? ctx.lineTo(f.X(qq[0]), f.Y(qq[1])) : ctx.moveTo(f.X(qq[0]), f.Y(qq[1]))); ctx.stroke(); ctx.setLineDash([]);
        };
        line(st.path, '#1c3a40', 2.2, smooth && showSel.value !== 'raw' ? [4, 3] : null);
        line(smooth, C.orange, showSel.value === 'raw' ? 2 : 3.6, showSel.value === 'raw' ? [4, 3] : null);
        drawMarkers(ctx, f, ['p' + startSel.value, 't' + goalSel.value]);
        if (path) {
          ctx.fillStyle = '#0d2c33'; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(f.X(q[0]), f.Y(q[1]), 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        }
      }
      const a = fit(arm, 1, 520);
      if (a) {
        const v = workspaceView(a.w, a.h, {x0: -16.8, x1: 16.8, y0: -16.8, y1: 16.8});
        a.ctx.fillStyle = '#fbfdfc'; a.ctx.fillRect(0, 0, a.w, a.h);
        drawScene(a.ctx, v, {labels: a.w > 300});
        if (path) {
          const ctx = a.ctx; ctx.strokeStyle = C.orange; ctx.lineWidth = 2.2; ctx.setLineDash([5, 4]); ctx.beginPath();
          for (let i = 0; i <= 200; i++) { const p = v.P(G.fk(...G.along(path, i / 200)).tip); i ? ctx.lineTo(...p) : ctx.moveTo(...p); }
          ctx.stroke(); ctx.setLineDash([]);
          drawArm(ctx, v, solutions.tray[goalSel.value], {alpha: .18, color: '#5c7a80'});
        }
        const hq = G.classify(q[0], q[1], opt);
        drawArm(a.ctx, v, q, {hit: hq >= 1 && hq <= 3 ? hq : 0});
      }
      const nodes = st.trees[0].nodes.length + st.trees[1].nodes.length;
      let msg = 'Seed ' + st.seed + ' · iteration ' + st.iterations + ' · start tree ' + st.trees[0].nodes.length + ' nodes · goal tree ' + st.trees[1].nodes.length + ' nodes. ';
      if (st.path) {
        msg += 'Connected after ' + st.iterations + ' iterations. Raw path ' + G.pathLength(st.path).toFixed(0) + '° of joint travel through ' + st.path.length + ' nodes; shortcut ' + G.pathLength(smooth).toFixed(0) + '° through ' + smooth.length + ' waypoints.';
      } else if (st.done) {
        msg += 'No connection after ' + st.iterations + ' iterations and ' + nodes + ' nodes. A finite budget cannot prove that no path exists; the map shows why here.';
      } else if (!st.iterations) msg += 'Press Step or Grow.';
      status.textContent = msg;
      const tip = G.fk(...q).tip;
      scrubOut.textContent = path ? Math.round(u * 100) + '% · q = (' + signed(q[0]) + '°, ' + signed(q[1]) + '°) · gripper (' + fmt(tip[0]) + ', ' + fmt(tip[1]) + ') cm' : 'available after the trees connect';
      map.setAttribute('aria-label', 'Configuration space with two search trees. ' + msg);
      arm.setAttribute('aria-label', 'Arm at the scrubbed point on the planned path. ' + scrubOut.textContent);
      stepBtn.disabled = finish.disabled = st.done; play.disabled = st.done;
    }
    play.addEventListener('click', () => { if (timer) stop(); else { play.textContent = 'Pause'; play.setAttribute('aria-pressed', 'true'); timer = requestAnimationFrame(tick); } });
    stepBtn.addEventListener('click', () => { stop(); st.step(); settle(); draw(); });
    finish.addEventListener('click', () => { stop(); while (!st.done) st.step(); settle(); draw(); });
    reset.addEventListener('click', build);
    $('pa-next-seed').addEventListener('click', () => { seedInput.value = (Number(seedInput.value) || 1) + 1; build(); });
    seedInput.addEventListener('change', build);
    startSel.addEventListener('change', build); goalSel.addEventListener('change', build);
    showSel.addEventListener('change', draw);
    scrub.addEventListener('input', draw);
    onModel(build);
    watch(map, draw);
    window.addEventListener('resize', draw);
    build();
  })();

  // ---------- 4. Time parameterization ----------
  (function timing() {
    const canvas = $('pa-time-plot'), arm = $('pa-time-arm'); if (!canvas || !arm) return;
    const vIn = $('pa-vmax'), aIn = $('pa-amax'), tIn = $('pa-t'), out = $('pa-time-out'), body = $('pa-ticks'), src = $('pa-time-source');
    let traj, path;
    function jac(q, qd) {
      const a = q[0] * G.DEG, b = (q[0] + q[1]) * G.DEG, w1 = qd[0] * G.DEG, w2 = qd[1] * G.DEG;
      return [-8 * Math.sin(a) * w1 - 8 * Math.sin(b) * (w1 + w2), 8 * Math.cos(a) * w1 + 8 * Math.cos(b) * (w1 + w2)];
    }
    function rebuild() {
      if (!plan.smooth) solveDefault();
      path = plan.smooth;
      traj = G.timeParameterize(path, Number(vIn.value), Number(aIn.value));
      $('pa-vmax-out').textContent = vIn.value + '°/s'; $('pa-amax-out').textContent = aIn.value + '°/s²';
      src.textContent = 'Path: the shortcut-smoothed RRT-Connect result (' + plan.label + ', ' + legendModel().split(':')[0].toLowerCase() + ' model). Finish a new search on the tree page to replace it.';
      body.replaceChildren();
      for (let t = 0; t <= traj.duration + 1e-9; t += 0.1) {
        const s = traj.sample(t), tip = G.fk(...s.q).tip, row = body.insertRow();
        [t.toFixed(1), fmt(s.q[0]), fmt(s.q[1]), fmt(s.qd[0], 0), fmt(s.qd[1], 0), '(' + fmt(tip[0]) + ', ' + fmt(tip[1]) + ')'].forEach(v => { row.insertCell().textContent = v; });
      }
      draw();
    }
    function draw() {
      if (!traj) return;
      const t = Number(tIn.value) / 1000 * traj.duration, s = traj.sample(t);
      const r = fit(canvas, .78, 430);
      if (r) {
        const {ctx, w, h} = r, left = 46, right = 10, gap = 26, top = 16, bottom = 30;
        const ph = (h - top - bottom - gap) / 2, pw = w - left - right;
        const X = tt => left + tt / traj.duration * pw;
        const N = 300, samples = [];
        for (let i = 0; i <= N; i++) samples.push(traj.sample(i / N * traj.duration));
        const panel = (y0, key, unit, title) => {
          let lo = Infinity, hi = -Infinity;
          for (const sm of samples) for (const v of sm[key]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
          if (key === 'qd') { const m = Math.max(Math.abs(lo), Math.abs(hi), 1); lo = -m; hi = m; }
          const padv = (hi - lo) * .08 || 1; lo -= padv; hi += padv;
          const Y = v => y0 + (hi - v) / (hi - lo) * ph;
          ctx.strokeStyle = '#c3d3d2'; ctx.lineWidth = 1; ctx.strokeRect(left, y0, pw, ph);
          for (const sg of traj.segments) { ctx.strokeStyle = '#e1eaea'; ctx.beginPath(); ctx.moveTo(X(sg.t0), y0); ctx.lineTo(X(sg.t0), y0 + ph); ctx.stroke(); }
          if (lo < 0 && hi > 0) { ctx.strokeStyle = '#a9bcbc'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(left, Y(0)); ctx.lineTo(left + pw, Y(0)); ctx.stroke(); ctx.setLineDash([]); }
          [[0, C.teal, 'q₁'], [1, C.orange, 'q₂']].forEach(([j, col]) => {
            ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
            samples.forEach((sm, i) => { const x = X(i / N * traj.duration), y = Y(sm[key][j]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
            ctx.stroke();
          });
          text(ctx, title, left + 6, y0 + 13, {size: 11.5, halo: true});
          text(ctx, Math.round(hi) + unit, left - 4, y0 + 9, {align: 'right', size: 10, color: C.muted, weight: 500});
          text(ctx, Math.round(lo) + unit, left - 4, y0 + ph, {align: 'right', size: 10, color: C.muted, weight: 500});
          const cx = X(t);
          ctx.strokeStyle = '#0d2c33'; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(cx, y0); ctx.lineTo(cx, y0 + ph); ctx.stroke();
          [[0, C.teal], [1, C.orange]].forEach(([j, col]) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(cx, Y(s[key][j]), 4, 0, 2 * Math.PI); ctx.fill(); });
        };
        panel(top, 'q', '°', 'q*(t) · joint angle');
        panel(top + ph + gap, 'qd', '°/s', 'q̇*(t) · joint velocity');
        for (let k = 0; k <= 4; k++) {
          const tt = k / 4 * traj.duration;
          text(ctx, tt.toFixed(2) + ' s', X(tt), h - bottom + 15, {align: k === 0 ? 'left' : k === 4 ? 'right' : 'center', size: 10.5, color: C.muted, weight: 500});
        }
        text(ctx, '— q₁ shoulder', left, h - 3, {size: 11, color: C.teal, weight: 700});
        text(ctx, '— q₂ elbow', left + 104, h - 3, {size: 11, color: C.orange, weight: 700});
      }
      const a = fit(arm, 1, 360);
      if (a) {
        const v = workspaceView(a.w, a.h, {x0: -3, x1: 17.5, y0: -12, y1: 12});
        a.ctx.fillStyle = '#fbfdfc'; a.ctx.fillRect(0, 0, a.w, a.h);
        drawScene(a.ctx, v, {labels: false, reachLabel: false});
        a.ctx.strokeStyle = C.orange; a.ctx.lineWidth = 2; a.ctx.setLineDash([5, 4]); a.ctx.beginPath();
        for (let i = 0; i <= 160; i++) { const p = v.P(G.fk(...traj.sample(i / 160 * traj.duration).q).tip); i ? a.ctx.lineTo(...p) : a.ctx.moveTo(...p); }
        a.ctx.stroke(); a.ctx.setLineDash([]);
        drawArm(a.ctx, v, s.q, {});
      }
      let peakTip = 0, peak = [0, 0];
      for (let i = 0; i <= 2000; i++) {
        const sm = traj.sample(i / 2000 * traj.duration), vt = jac(sm.q, sm.qd);
        peakTip = Math.max(peakTip, Math.hypot(...vt)); peak = [Math.max(peak[0], Math.abs(sm.qd[0])), Math.max(peak[1], Math.abs(sm.qd[1]))];
      }
      const tipNow = Math.hypot(...jac(s.q, s.qd));
      $('pa-t-out').textContent = t.toFixed(3) + ' s';
      const fits = traj.duration <= 0.6 ? 'fits inside' : 'runs past';
      out.textContent = 'At t = ' + t.toFixed(3) + ' s: q* = (' + signed(s.q[0]) + '°, ' + signed(s.q[1]) + '°), q̇* = (' + signed(s.qd[0], 0) + ', ' + signed(s.qd[1], 0) + ')°/s, gripper speed ' + tipNow.toFixed(1) + ' cm/s. ' +
        'The whole reference lasts ' + traj.duration.toFixed(3) + ' s over ' + traj.segments.length + ' segments, so a 1 kHz servo reads ' + Math.round(traj.duration * 1000).toLocaleString('en-US') + ' setpoints. Peak joint speeds ' + peak[0].toFixed(0) + ' and ' + peak[1].toFixed(0) + '°/s; peak gripper speed ' + peakTip.toFixed(1) + ' cm/s. It ' + fits + ' the story’s 0.6 s carry budget.';
      canvas.setAttribute('aria-label', 'Plots of the timed joint reference. ' + out.textContent);
      arm.setAttribute('aria-label', 'Arm at the selected time on the reference.');
    }
    vIn.addEventListener('input', rebuild); aIn.addEventListener('input', rebuild); tIn.addEventListener('input', draw);
    plan.listeners.push(rebuild);
    // A changed collision model invalidates the old path: fall back to the default plan for the new model.
    onModel(() => { plan.smooth = null; rebuild(); });
    watch(canvas, draw);
    window.addEventListener('resize', draw);
    rebuild();
  })();

  document.querySelectorAll('[data-pa-mode]').forEach(s => s.addEventListener('change', () => setModel({mode: s.value})));
  document.querySelectorAll('[data-pa-margin]').forEach(c => c.addEventListener('change', () => setModel({margin: c.checked})));
})();
