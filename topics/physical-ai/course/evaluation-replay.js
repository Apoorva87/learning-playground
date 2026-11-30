// Replays logged MuJoCo rollouts (sim-data.js) as a top view and a side view.
// Every pose comes from the simulator log; nothing here is computed physics.
(() => {
  const sim = window.physicalSim, root = document.querySelector('#sim-run');
  if (!sim || !root) return;
  const S = sim.scene, F = sim.frame_columns, T = sim.tick_columns;
  const col = name => F.indexOf(name), tcol = name => T.indexOf(name);
  const $ = sel => root.querySelector(sel);
  const canvas = $('#sim-canvas'), pick = $('#sim-pick'), play = $('#sim-play'), rate = $('#sim-rate');
  const scrub = $('#sim-time'), clock = $('#sim-clock'), readout = $('#sim-readout'), list = $('#sim-events');
  const track = $('#sim-track'), why = $('#sim-why'), status = $('#sim-status');
  const condLabel = id => sim.conditions.find(c => c.id === id).label;
  const LABEL = {close:'Fingers close',grasp:'Grasp',lift:'Lift',carry_start:'Carry starts',slip:'Slip ≥ 0.2 cm',
    fixture_contact:'Fixture contact',drop:'Drop',supervisor_pause:'Supervisor pause',supervisor_resume:'Resume',
    supervisor_regrasp:'Supervisor regrasp',carry_resume:'Carry resumes',carry_end:'Carry ends',lower:'Lower',
    release:'Release',settle:'Settled',missed_grasp:'Missed grasp'};
  const KEY = new Set(['grasp','carry_start','slip','fixture_contact','drop','supervisor_pause','supervisor_regrasp','release','settle']);
  const OUT = {success:'Success',off_target:'Released, off target',outside:'Released outside the tray',dropped:'Dropped before release',timeout:'Not finished'};
  const PH = {approach:'Approach',descend:'Descend',close:'Close',lift:'Lift',carry:'Carry',place:'Align over tray',
    lower:'Lower',release:'Release',retreat:'Retreat',wait:'Wait to settle',setdown:'Set down',reopen:'Reopen'};
  let replay = null, t = 0, playing = false, last = 0, events = [];

  sim.replays.forEach((r, i) => {
    const o = document.createElement('option');
    o.value = i; o.textContent = r.title + ' · ' + condLabel(r.condition) + ' · seed ' + r.seed;
    pick.append(o);
  });

  const lerp = (a, b, f) => a + (b - a) * f;
  function frameAt(time) {
    const fr = replay.frames, t0 = fr[0][0], dt = fr[1][0] - fr[0][0];
    const x = Math.max(0, Math.min(fr.length - 1.001, (time - t0) / dt));
    const i = Math.floor(x), f = x - i, a = fr[i], b = fr[i + 1] || a;
    return F.map((name, k) => (name === 'contacts' || name === 'phase') ? (f < .5 ? a[k] : b[k]) : lerp(a[k], b[k], f));
  }
  function tickAt(time) {
    let best = null;
    for (const k of replay.ticks) { if (k[0] <= time + 1e-6) best = k; else break; }
    return best;
  }

  // ---------------------------------------------------------------- drawing
  const C = {bg:'#183542', grid:'#2c4c58', text:'#e7f4f4', muted:'#adc7cb', block:'#77adff', blockEdge:'#c9dcff',
    tray:'#ffd188', fixture:'#8fa7ad', hit:'#ff9b6b', pad:'#e7f4f4', palm:'#b5cccd', seen:'#7fe0ce', path:'#6f8f97'};
  function draw() {
    if (!replay) return;
    const w = canvas.clientWidth; if (!w) return;
    // Wide figures put the two views side by side; narrow ones stack them at full width.
    const xr = [-2.5, 15.5], yr = [-5.2, 3.2], zr = [0, 5.6], wide = w >= 700;
    const padTop = 22, padBottom = 20, gapPx = wide ? 28 : 26;
    const sc = wide ? (w - 16 - gapPx) / 2 / (xr[1] - xr[0]) : (w - 16) / (xr[1] - xr[0]);
    const topH = sc * (yr[1] - yr[0]), sideH = sc * (zr[1] - zr[0]);
    const h = Math.round(wide ? padTop + topH + padBottom : padTop + topH + gapPx + 16 + sideH + padBottom);
    const ratio = Math.min(2, devicePixelRatio || 1);
    canvas.width = w * ratio; canvas.height = h * ratio; canvas.style.height = h + 'px';
    const g = canvas.getContext('2d'); g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.fillStyle = C.bg; g.fillRect(0, 0, w, h);
    const ox = 8, sideX0 = wide ? ox + sc * (xr[1] - xr[0]) + gapPx : ox;
    const sideY0 = wide ? padTop + topH - sideH : padTop + topH + gapPx + 16;
    let shift = 0;                                        // x offset of the panel being drawn
    const X = x => shift + (x - xr[0]) * sc;
    const TY = y => padTop + (yr[1] - y) * sc;           // +y (toward the shoulder) is up
    const SZ = z => sideY0 + (zr[1] - z) * sc;
    const fs = Math.max(11, Math.min(13, w / 48));
    const text = (s, x, y, color = C.muted, align = 'left') => {
      g.fillStyle = color; g.font = '600 ' + fs + 'px system-ui, sans-serif'; g.textAlign = align; g.fillText(s, x, y); g.textAlign = 'left';
    };
    const fr = frameAt(t), v = n => fr[col(n)], tk = tickAt(t);
    const bits = v('contacts'), touchingFixture = bits & 4;

    // panel frames and grid
    for (const [x0, y0, y1] of [[ox, TY(yr[1]), TY(yr[0])], [sideX0, SZ(zr[1]), SZ(zr[0])]]) {
      shift = x0; g.strokeStyle = C.grid; g.lineWidth = 1;
      for (let x = 0; x <= 15; x += 3) { g.beginPath(); g.moveTo(X(x), y0); g.lineTo(X(x), y1); g.stroke(); }
      for (const x of [0, 6, 12]) text(x + ' cm', X(x), y1 + 15, C.muted, 'center');
    }
    shift = ox; text('Top view (from above)', X(xr[0]) + 2, padTop - 7);
    shift = sideX0; text('Side view', X(xr[0]) + 2, sideY0 - 7);
    shift = ox;

    // ---- top view
    g.save(); g.beginPath(); g.rect(X(xr[0]), TY(yr[1]), sc * (xr[1] - xr[0]), topH); g.clip();
    g.strokeStyle = C.path; g.lineWidth = 1.5; g.setLineDash([5, 5]); g.beginPath();
    S.path.forEach(([x, y], i) => i ? g.lineTo(X(x), TY(y)) : g.moveTo(X(x), TY(y))); g.stroke(); g.setLineDash([]);
    const [tx, ty] = S.tray, ti = S.tray_inner, tw = S.tray_wall;
    g.strokeStyle = C.tray; g.lineWidth = Math.max(2, tw * sc);
    g.strokeRect(X(tx - ti - tw / 2), TY(ty + ti + tw / 2), (2 * ti + tw) * sc, (2 * ti + tw) * sc);
    g.lineWidth = 1; g.setLineDash([2, 3]); g.strokeRect(X(tx - S.tolerance), TY(ty + S.tolerance), 2 * S.tolerance * sc, 2 * S.tolerance * sc); g.setLineDash([]);
    g.fillStyle = touchingFixture ? C.hit : C.fixture; g.beginPath(); g.arc(X(S.fixture[0]), TY(S.fixture[1]), S.fixture_r * sc, 0, 7); g.fill();
    // trails up to now
    const upto = replay.frames.filter(f => f[0] <= t);
    g.lineWidth = 1.5; g.strokeStyle = '#77adff88'; g.beginPath();
    upto.forEach((f, i) => i ? g.lineTo(X(f[col('block_x')]), TY(f[col('block_y')])) : g.moveTo(X(f[col('block_x')]), TY(f[col('block_y')]))); g.stroke();
    // observed (stale, noisy) block from the controller's latest packet
    if (tk) {
      const bx = tk[tcol('obs_block_x')], by = tk[tcol('obs_block_y')];
      g.strokeStyle = C.seen; g.lineWidth = 1.5; g.setLineDash([3, 2]);
      g.strokeRect(X(bx - S.block_half), TY(by + S.block_half), 2 * S.block_half * sc, 2 * S.block_half * sc); g.setLineDash([]);
      const cx = tk[tcol('cmd_x')], cy = tk[tcol('cmd_y')];
      g.strokeStyle = C.text; g.lineWidth = 1.5; g.beginPath();
      g.moveTo(X(cx) - 4, TY(cy)); g.lineTo(X(cx) + 4, TY(cy)); g.moveTo(X(cx), TY(cy) - 4); g.lineTo(X(cx), TY(cy) + 4); g.stroke();
    }
    // block (yaw) and gripper
    g.save(); g.translate(X(v('block_x')), TY(v('block_y'))); g.rotate(-v('yaw') * Math.PI / 180);
    g.fillStyle = C.block; g.fillRect(-S.block_half * sc, -S.block_half * sc, 2 * S.block_half * sc, 2 * S.block_half * sc);
    g.strokeStyle = C.blockEdge; g.lineWidth = 1; g.strokeRect(-S.block_half * sc, -S.block_half * sc, 2 * S.block_half * sc, 2 * S.block_half * sc); g.restore();
    const px = v('palm_x'), py = v('palm_y'), pz = v('palm_z'), half = v('gap') / 2 + S.pad_half[1];
    g.strokeStyle = C.palm; g.lineWidth = 1; g.setLineDash([2, 2]);
    g.strokeRect(X(px - S.palm_half[0]), TY(py + S.palm_half[1]), 2 * S.palm_half[0] * sc, 2 * S.palm_half[1] * sc); g.setLineDash([]);
    g.fillStyle = C.pad;
    for (const s of [1, -1]) g.fillRect(X(px - S.pad_half[0]), TY(py + s * half + S.pad_half[1]), 2 * S.pad_half[0] * sc, Math.max(2, 2 * S.pad_half[1] * sc));
    g.restore();

    // ---- side view
    shift = sideX0;
    g.save(); g.beginPath(); g.rect(X(xr[0]), SZ(zr[1]), sc * (xr[1] - xr[0]), sc * (zr[1] - zr[0])); g.clip();
    g.strokeStyle = C.muted; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(xr[0]), SZ(0)); g.lineTo(X(xr[1]), SZ(0)); g.stroke();
    g.fillStyle = C.tray;
    g.fillRect(X(tx - ti - tw), SZ(S.tray_wall_h), tw * sc, S.tray_wall_h * sc);
    g.fillRect(X(tx + ti), SZ(S.tray_wall_h), tw * sc, S.tray_wall_h * sc);
    g.fillRect(X(tx - ti), SZ(S.tray_floor), 2 * ti * sc, S.tray_floor * sc);
    g.fillStyle = touchingFixture ? C.hit : C.fixture; g.fillRect(X(S.fixture[0] - S.fixture_r), SZ(S.fixture_h), 2 * S.fixture_r * sc, S.fixture_h * sc);
    g.save(); g.translate(X(v('block_x')), SZ(v('block_z'))); g.rotate(v('pitch') * Math.PI / 180);
    g.fillStyle = C.block; g.fillRect(-S.block_half * sc, -S.block_half * sc, 2 * S.block_half * sc, 2 * S.block_half * sc); g.restore();
    g.fillStyle = '#e7f4f4cc'; g.fillRect(X(px - S.pad_half[0]), SZ(pz + S.pad_half[2]), 2 * S.pad_half[0] * sc, 2 * S.pad_half[2] * sc);
    g.fillStyle = C.palm; g.fillRect(X(px - S.palm_half[0]), SZ(pz + S.palm_z + S.palm_half[2]), 2 * S.palm_half[0] * sc, 2 * S.palm_half[2] * sc);
    g.restore();

    // legend line inside the top panel
    shift = ox;
    const ly = TY(yr[0]) - 6;
    g.fillStyle = C.block; g.fillRect(X(xr[0]) + 4, ly - 8, 9, 9); text('true block', X(xr[0]) + 17, ly);
    g.strokeStyle = C.seen; g.setLineDash([3, 2]); g.strokeRect(X(xr[0]) + 92, ly - 8, 9, 9); g.setLineDash([]);
    text('what the controller saw', X(xr[0]) + 105, ly, C.seen);
    if (w >= 520) {
      g.strokeStyle = C.tray; g.lineWidth = 1; g.setLineDash([2, 3]); g.strokeRect(X(xr[0]) + 262, ly - 8, 9, 9); g.setLineDash([]);
      text('0.5 cm target', X(xr[0]) + 275, ly, C.tray);
    }
  }

  // ---------------------------------------------------------------- readouts and timeline
  function describe() {
    const fr = frameAt(t), v = n => fr[col(n)], tk = tickAt(t), bits = v('contacts');
    const pads = (bits & 1 ? 1 : 0) + (bits & 2 ? 1 : 0);
    const ph = sim.phases[v('phase')];
    const rows = [
      ['Phase', PH[ph] || ph],
      ['Pads touching the block', pads === 2 ? 'Both' : pads === 1 ? 'One' : 'None'],
      ['Block slip in the grasp', bits & 3 ? v('slip').toFixed(2) + ' cm' : '—'],
      ['Fixture contact', bits & 4 ? 'Yes, now' : 'No'],
      ['Observation age', replay.record.latency_ms + ' ms'],
      ['Seen block − true block', tk ? Math.hypot(tk[tcol('obs_block_x')] - v('block_x'), tk[tcol('obs_block_y')] - v('block_y')).toFixed(2) + ' cm (top view)' : '—']
    ];
    readout.replaceChildren(...rows.map(([k, val]) => {
      const d = document.createElement('div'), a = document.createElement('dt'), b = document.createElement('dd');
      a.textContent = k; b.textContent = val; d.append(a, b); return d;
    }));
    clock.textContent = (t >= 0 ? 't = +' : 't = ') + t.toFixed(2) + ' s';
    scrub.value = String(Math.round(t * 100));
    scrub.setAttribute('aria-valuetext', clock.textContent + ', ' + (PH[ph] || ph));
    list.querySelectorAll('button').forEach(b => b.setAttribute('aria-current', String(Math.abs(Number(b.dataset.t) - t) < .011)));
  }
  function render() { draw(); describe(); }

  function select(i) {
    replay = sim.replays[i]; pick.value = String(i);
    const r = replay.record, fr = replay.frames;
    scrub.min = String(Math.ceil(fr[0][0] * 100)); scrub.max = String(Math.floor(fr.at(-1)[0] * 100));
    events = replay.events.filter(e => e.t !== null).sort((a, b) => a.t - b.t);
    why.textContent = replay.why + ' Grip margin ' + r.margin.toFixed(2) + ' (friction ' + r.friction.toFixed(2) + ' × 2 pads × ' +
      r.grip_N.toFixed(3) + ' N ÷ weight), carry speed ' + r.speed.toFixed(1) + ' cm/s, observation age ' + r.latency_ms + ' ms. Scored outcome: ' +
      OUT[r.outcome] + (r.outcome === 'success' || r.outcome === 'off_target' ? ', settled at (' + r.final[0].toFixed(2) + ', ' + r.final[1].toFixed(2) + ') cm.' : '.');
    list.replaceChildren(...events.map(e => {
      const b = document.createElement('button'); b.type = 'button'; b.dataset.t = e.t;
      b.className = 'ev-' + e.name;
      b.textContent = (e.t >= 0 ? '+' : '') + e.t.toFixed(2) + ' s · ' + (LABEL[e.name] || e.name) +
        (e.by ? ' (' + e.by.join(', ') + ')' : '') + (e.slip ? ' (' + e.slip.toFixed(2) + ' cm)' : '');
      b.addEventListener('click', () => { stop(); t = e.t; render(); });
      return b;
    }));
    // marks on the track
    const t0 = fr[0][0], t1 = fr.at(-1)[0];
    track.replaceChildren(...events.filter(e => KEY.has(e.name)).map(e => {
      const m = document.createElement('i'); m.className = 'ev-' + e.name;
      m.style.left = (100 * (e.t - t0) / (t1 - t0)) + '%'; m.title = LABEL[e.name] + ' at ' + e.t.toFixed(2) + ' s';
      return m;
    }));
    const zero = document.createElement('b'); zero.style.left = (100 * (0 - t0) / (t1 - t0)) + '%'; zero.title = 'Carry starts, t = 0'; track.append(zero);
    t = fr[0][0];
    status.textContent = 'Showing ' + pick.selectedOptions[0].textContent + '.';
    render();
  }
  function stop() { playing = false; play.textContent = 'Play'; play.setAttribute('aria-pressed', 'false'); }
  function loop(now) {
    if (!playing) return;
    const dt = Math.min(.05, (now - last) / 1000); last = now;
    t += dt * Number(rate.value);
    const end = replay.frames.at(-1)[0];
    if (t >= end) { t = end; stop(); }
    render();
    if (playing) requestAnimationFrame(loop);
  }
  play.addEventListener('click', () => {
    if (playing) { stop(); return; }
    if (t >= replay.frames.at(-1)[0] - .01) t = replay.frames[0][0];
    playing = true; play.textContent = 'Pause'; play.setAttribute('aria-pressed', 'true'); last = performance.now(); requestAnimationFrame(loop);
  });
  scrub.addEventListener('input', () => { stop(); t = Number(scrub.value) / 100; render(); });
  pick.addEventListener('change', () => { stop(); select(Number(pick.value)); });
  window.addEventListener('resize', draw);
  new ResizeObserver(draw).observe(canvas);
  // Other figures (the outcome table) can ask for a logged rollout by condition and seed.
  window.physicalSimReplay = (condition, seed) => {
    const i = sim.replays.findIndex(r => r.condition === condition && r.seed === seed);
    if (i >= 0) { stop(); select(i); }
    return i >= 0;
  };
  const prov = $('#sim-run-provenance');
  if (prov) prov.textContent = sim.meta.simulator + ' (Python ' + sim.meta.python + ', NumPy ' + sim.meta.numpy + '), captured ' + sim.meta.date +
    ' on ' + sim.meta.cpu + '. Poses logged every 20 ms from real rollouts with fixed seeds; the controller ticks every 100 ms. ' + sim.meta.abstraction;
  select(0);
})();
