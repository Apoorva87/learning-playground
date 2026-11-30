// Scores the captured MuJoCo rollouts (sim-data.js): outcome strip, paired table and Wilson intervals.
(() => {
  const sim = window.physicalSim, root = document.querySelector('#sim-score');
  if (!sim || !root) return;
  const $ = sel => root.querySelector(sel);
  const ci = Object.fromEntries(sim.columns.map((c, i) => [c, i]));
  const conds = sim.conditions, OUT = sim.outcomes;
  const runs = Object.fromEntries(conds.map(c => [c.id, sim.rows[c.id].map(row => {
    const r = {}; sim.columns.forEach((k, i) => r[k] = row[i]); r.outcome = OUT[r.outcome]; r.condition = c.id; return r;
  })]));
  const total = runs[conds[0].id].length;
  const COLOR = {success:'#1f8a70', dropped:'#d4622a', off_target:'#6a4ce2', outside:'#257de0', timeout:'#5d6f75'};
  const NAME = {success:'Success', dropped:'Dropped', off_target:'Off target', outside:'Outside tray', timeout:'Not finished'};
  const SHORT = {v20:'20 cm/s', v30:'30 cm/s', v20s:'20 cm/s + sup.', v30s:'30 cm/s + sup.', ref8:'8 of 10 (hypothetical)', ref6:'6 of 10 (hypothetical)'};
  const A_COLOR = '#257de0', B_COLOR = '#9a3fb5', INK = '#17343d', MUTED = '#45616b', OTHER = '#7e9399', GRID = '#dbe6e8';
  const nSel = $('#rate-n'), start = $('#rate-start'), startOut = $('#rate-start-out'), aSel = $('#rate-a'), bSel = $('#rate-b');
  const filter = $('#rate-filter'), chart = $('#rate-chart'), verdict = $('#rate-verdict'), strip = $('#rate-strip');
  const tbody = $('#rate-rows'), detail = $('#rate-detail'), countOut = $('#rate-count');
  let selected = null;

  for (const sel of [aSel, bSel]) conds.forEach(c => { const o = document.createElement('option'); o.value = c.id; o.textContent = c.label; sel.append(o); });
  aSel.value = 'v20'; bSel.value = 'v20s';

  function wilson(k, n, z = 1.959964) {
    if (!n) return [0, 1];
    const p = k / n, den = 1 + z * z / n, c = (p + z * z / (2 * n)) / den;
    const h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
    return [Math.max(0, c - h), Math.min(1, c + h)];
  }
  const pct = x => (100 * x).toFixed(x === 1 || x === 0 ? 0 : 1).replace(/\.0$/, '') + '%';
  const windowRuns = id => { const n = Number(nSel.value), s = Number(start.value); return runs[id].slice(s, s + n); };
  const tags = r => [r.fixture_t !== null && 'fixture contact', r.max_slip_cm >= .2 && 'slip ' + r.max_slip_cm.toFixed(1) + ' cm',
    r.pauses && (r.pauses > 1 ? r.pauses + ' pauses' : 'pause'), r.regrasps && (r.regrasps > 1 ? r.regrasps + ' regrasps' : 'regrasp'),
    r.false_alarms && 'false alarm'].filter(Boolean);
  function matches(r, seedRuns) {
    switch (filter.value) {
      case 'differ': return seedRuns[aSel.value].outcome !== seedRuns[bSel.value].outcome && (r.condition === aSel.value || r.condition === bSel.value);
      case 'dropped': return r.outcome === 'dropped';
      case 'fixture': return r.fixture_t !== null;
      case 'slip': return r.max_slip_cm >= .2;
      case 'alarm': return r.alarms > 0;
      case 'false': return r.false_alarms > 0;
      default: return true;
    }
  }
  const svg = (tag, attrs = {}, text) => {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text; return n;
  };

  // ---------------------------------------------------------------- interval chart
  function drawChart() {
    const w = chart.clientWidth; if (!w) return;
    const n = Number(nSel.value), s = Number(start.value), narrow = w < 560;
    const fmt = x => narrow ? Math.round(100 * x) + '%' : pct(x);
    const rows = conds.map(c => {
      const rs = windowRuns(c.id), k = rs.filter(r => r.outcome === 'success').length;
      return {id: c.id, label: c.label, k, n: rs.length, role: c.id === aSel.value ? 'A' : c.id === bSel.value ? 'B' : ''};
    });
    rows.push({id: 'ref8', label: 'Hypothetical: 8 of 10', k: 8, n: 10, ref: true}, {id: 'ref6', label: 'Hypothetical: 6 of 10', k: 6, n: 10, ref: true});
    const rowH = 44, top = 8, axisH = 26, left = 6, right = 10, gapRef = 14;
    const h = top + rows.length * rowH + gapRef + axisH;
    const X = p => left + p * (w - left - right);
    const g = svg('svg', {width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: 'img',
      'aria-label': 'Success rate with Wilson 95% interval for each condition in the selected seeds, plus two hypothetical ten-attempt results.'});
    for (const p of [0, .25, .5, .75, 1]) {
      g.append(svg('line', {x1: X(p), x2: X(p), y1: top, y2: h - axisH + 4, stroke: GRID, 'stroke-width': 1}));
      g.append(svg('text', {x: X(p), y: h - 8, 'text-anchor': p === 0 ? 'start' : p === 1 ? 'end' : 'middle', fill: MUTED, 'font-size': 12}, pct(p)));
    }
    rows.forEach((r, i) => {
      const y = top + i * rowH + (r.ref ? gapRef : 0), [lo, hi] = wilson(r.k, r.n), p = r.k / r.n;
      const color = r.role === 'A' ? A_COLOR : r.role === 'B' ? B_COLOR : OTHER;
      const grp = svg('g'); grp.append(svg('title', {}, `${r.label}: ${r.k} of ${r.n} successes, ${pct(p)}; Wilson 95% interval ${pct(lo)} to ${pct(hi)}`));
      const label = svg('text', {x: left, y: y + 14, fill: INK, 'font-size': 13, 'font-weight': r.role ? 700 : 500});
      if (r.role) label.append(svg('tspan', {fill: color, 'font-weight': 800}, r.role + '  '));
      label.append(svg('tspan', {}, narrow ? SHORT[r.id] : r.label));
      const value = svg('text', {x: w - right, y: y + 14, fill: r.ref ? MUTED : INK, 'font-size': narrow ? 12 : 12.5, 'text-anchor': 'end'},
        `${r.k}/${r.n} · ${fmt(p)} (${fmt(lo)}–${fmt(hi)})`);
      const line = svg('line', {x1: X(lo), x2: X(hi), y1: y + 28, y2: y + 28, stroke: color, 'stroke-width': r.role ? 3 : 2, 'stroke-linecap': 'round'});
      const caps = [lo, hi].map(q => svg('line', {x1: X(q), x2: X(q), y1: y + 23, y2: y + 33, stroke: color, 'stroke-width': 2}));
      const dot = svg('circle', {cx: X(p), cy: y + 28, r: r.role ? 5.5 : 4.5, fill: r.ref ? '#fff' : color, stroke: r.ref ? color : '#fff', 'stroke-width': 2});
      grp.append(label, value, line, ...caps, dot); g.append(grp);
    });
    chart.replaceChildren(g);
    countOut.textContent = `Seeds ${s}–${s + n - 1} · N = ${n} per condition`;
    // verdict for A versus B
    const A = rows.find(r => r.role === 'A'), B = rows.find(r => r.role === 'B');
    if (!A || !B) { verdict.textContent = 'Pick two different conditions to compare.'; return; }
    const [alo, ahi] = wilson(A.k, A.n), [blo, bhi] = wilson(B.k, B.n);
    const overlap = alo <= bhi && blo <= ahi;
    const ra = windowRuns(A.id), rb = windowRuns(B.id);
    let onlyA = 0, onlyB = 0;
    ra.forEach((r, i) => { const sa = r.outcome === 'success', sb = rb[i].outcome === 'success'; if (sa && !sb) onlyA++; if (sb && !sa) onlyB++; });
    verdict.textContent = `A succeeded ${A.k}/${A.n} (${pct(alo)}–${pct(ahi)}); B succeeded ${B.k}/${B.n} (${pct(blo)}–${pct(bhi)}). ` +
      (overlap ? 'The intervals overlap, so these seeds cannot separate the two conditions. ' : 'The intervals do not overlap: the gap is larger than these attempts would plausibly show by chance. ') +
      `Paired by seed, ${onlyA} ${onlyA === 1 ? 'scene' : 'scenes'} succeeded only under A and ${onlyB} only under B; the other ${A.n - onlyA - onlyB} had the same result in both.`;
  }

  // ---------------------------------------------------------------- outcome strip
  function drawStrip() {
    const w = strip.clientWidth; if (!w) return;
    const n = Number(nSel.value), s = Number(start.value);
    const per = Math.min(n, w < 520 ? 25 : 50), cell = Math.max(5, Math.min(16, Math.floor(w / per) - 2)), gap = 2;
    const lines = Math.ceil(n / per), blockH = 22 + lines * (cell + gap) + 10;
    const h = conds.length * blockH;
    const g = svg('svg', {width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: 'img',
      'aria-label': 'One cell per simulated attempt, grouped by condition and ordered by seed. Color shows the scored outcome. The table below lists the same attempts.'});
    conds.forEach((c, ci) => {
      const y0 = ci * blockH, rs = windowRuns(c.id);
      const counts = {}; rs.forEach(r => counts[r.outcome] = (counts[r.outcome] || 0) + 1);
      const summary = Object.entries(counts).map(([o, k]) => k + ' ' + NAME[o].toLowerCase()).join(', ');
      g.append(svg('text', {x: 0, y: y0 + 15, fill: INK, 'font-size': w < 560 ? 12 : 13, 'font-weight': 650},
        (c.id === aSel.value ? 'A · ' : c.id === bSel.value ? 'B · ' : '') + (w < 560 ? SHORT[c.id] : c.label) + ' — ' + summary));
      rs.forEach((r, i) => {
        const seedRuns = Object.fromEntries(conds.map(k => [k.id, runs[k.id][r.seed]]));
        const x = (i % per) * (cell + gap), y = y0 + 22 + Math.floor(i / per) * (cell + gap);
        const rect = svg('rect', {x, y, width: cell, height: cell, rx: Math.min(2, cell / 4), fill: COLOR[r.outcome],
          opacity: matches(r, seedRuns) ? 1 : .16, 'data-seed': r.seed, 'data-cond': c.id});
        rect.append(svg('title', {}, `Seed ${r.seed} · ${c.label} · ${NAME[r.outcome]}${tags(r).length ? ' · ' + tags(r).join(', ') : ''}`));
        g.append(rect);
        if (r.seed === selected) g.append(svg('rect', {x: x - 1.5, y: y - 1.5, width: cell + 3, height: cell + 3, fill: 'none', stroke: INK, 'stroke-width': 1.5, rx: 2}));
      });
    });
    strip.replaceChildren(g);
  }
  strip.addEventListener('click', e => {
    const seed = e.target.getAttribute && e.target.getAttribute('data-seed');
    if (seed !== null && seed !== undefined) choose(Number(seed));
  });

  // ---------------------------------------------------------------- paired table and detail
  function drawTable() {
    const rows = [];
    for (const r0 of windowRuns(conds[0].id)) {
      const seedRuns = Object.fromEntries(conds.map(c => [c.id, runs[c.id][r0.seed]]));
      if (!conds.some(c => matches(seedRuns[c.id], seedRuns))) continue;
      const tr = document.createElement('tr'); if (r0.seed === selected) tr.className = 'chosen';
      const th = document.createElement('th'); th.scope = 'row';
      const b = document.createElement('button'); b.type = 'button'; b.textContent = 'Seed ' + r0.seed; b.addEventListener('click', () => choose(r0.seed));
      th.append(b); tr.append(th);
      for (const v of [r0.margin.toFixed(2), r0.latency_ms + ' ms']) { const td = document.createElement('td'); td.textContent = v; tr.append(td); }
      for (const c of conds) {
        const r = seedRuns[c.id], td = document.createElement('td'), dot = document.createElement('i');
        dot.style.background = COLOR[r.outcome]; td.append(dot, NAME[r.outcome]);
        const t = tags(r); if (t.length) { const sm = document.createElement('small'); sm.textContent = ' · ' + t.join(', '); td.append(sm); }
        if (!matches(r, seedRuns)) td.className = 'dim';
        tr.append(td);
      }
      rows.push(tr);
    }
    tbody.replaceChildren(...rows);
    $('#rate-table-count').textContent = rows.length + ' of ' + nSel.value + ' seeds match the filter.';
  }
  function choose(seed) {
    selected = seed; drawStrip(); drawTable();
    const r0 = runs[conds[0].id][seed];
    const box = [];
    const h = document.createElement('p');
    h.innerHTML = '';
    h.textContent = `Seed ${seed}: grip margin ${r0.margin.toFixed(2)} (friction ${r0.friction.toFixed(2)}, squeeze ${r0.grip_N.toFixed(3)} N per finger), observation age ${r0.latency_ms} ms. Speeds differ by condition.`;
    box.push(h);
    const ul = document.createElement('ul');
    for (const c of conds) {
      const r = runs[c.id][seed], li = document.createElement('li');
      li.append(c.label + ': ' + NAME[r.outcome] + (tags(r).length ? ' · ' + tags(r).join(', ') : '') +
        (r.outcome === 'success' ? ` · settled at (${r.final_x.toFixed(2)}, ${r.final_y.toFixed(2)}) cm` : '') + ' ');
      if (sim.replays.some(p => p.condition === c.id && p.seed === seed)) {
        const a = document.createElement('a'); a.href = '#sim-run'; a.textContent = 'Replay this attempt';
        a.addEventListener('click', () => window.physicalSimReplay && window.physicalSimReplay(c.id, seed));
        li.append(a);
      }
      ul.append(li);
    }
    box.push(ul);
    detail.replaceChildren(...box);
  }

  function render() {
    const n = Number(nSel.value);
    start.max = String(total - n); start.step = String(Math.min(n, 10));
    if (Number(start.value) > total - n) start.value = String(total - n);
    startOut.textContent = start.value;
    drawChart(); drawStrip(); drawTable();
  }
  [nSel, start, aSel, bSel, filter].forEach(x => x.addEventListener('input', render));
  window.addEventListener('resize', () => { drawChart(); drawStrip(); });
  new ResizeObserver(() => { drawChart(); drawStrip(); }).observe(chart);
  const prov = $('#sim-score-provenance');
  if (prov) prov.textContent = `${sim.meta.simulator}, seeds ${sim.meta.seeds[0]}–${sim.meta.seeds[1]}, ${sim.meta.rollouts_per_condition} rollouts per condition, ` +
    `the same ${sim.meta.rollouts_per_condition} randomized scenes in every condition. Success rule: ${sim.meta.success_rule} The hypothetical rows are not simulated.`;
  render();
})();
