"use strict";
// Published robot-policy models, with the source for each cell. Values are as reported
// by the authors (paper, official repository or model card) and were read on 2026-11-29.
// Where a paper states no number, the cell says so; nothing is estimated silently.
// "≈" marks arithmetic we did on reported parts (labelled in the note).
(() => {
  const OV = 'https://arxiv.org/html/2406.09246', OFT = 'https://arxiv.org/html/2502.19645',
    DP = 'https://arxiv.org/html/2303.04137', ACT = 'https://arxiv.org/html/2304.13705',
    PI0 = 'https://arxiv.org/html/2410.24164', FAST = 'https://arxiv.org/html/2501.09747',
    PI05 = 'https://arxiv.org/html/2504.16054', GR = 'https://arxiv.org/html/2503.14734v2',
    SMOL = 'https://arxiv.org/html/2506.01844v1';
  const models = [
    {id: 'vla', name: 'OpenVLA', year: 2024, kind: 'tokens', params: 7.5e9, paramText: '7.5B (named “7B”)',
      paramSrc: [OFT + '#S6.SS4', 'OFT paper §VI-D'],
      views: '1 third-person RGB, 224 × 224', language: true, state: false, inputSrc: [OV + '#S6', 'OpenVLA §6 and §3.4'],
      action: 'Discrete tokens: 7 per step, 256 bins per dimension, decoded one after another', actionSrc: [OV + '#S3.SS2', 'OpenVLA §3.2'],
      chunk: 1, chunkText: '1 step (no chunking)', chunkSrc: [OFT + '#S6.T3', 'OFT Table III caption'],
      steps: '7 sequential decoder passes, no denoising', stepsSrc: [OFT + '#S3', 'OFT §III'],
      rate: [5, 15], rateText: '5 Hz and 15 Hz controllers in its fine-tuning tests', rateSrc: [OV + '#S5.SS2', 'OpenVLA §5.2'],
      latency: 239.6, latencyText: '≈ 6 Hz on one RTX 4090 in bf16 (authors). 239.6 ms per action on an A100, measured by the OFT authors.',
      latencySrc: [[OV + '#S3.SS5', 'OpenVLA §3.5'], [OFT + '#S5.T2', 'OFT Table II']],
      clock: 'vla'},
    {id: 'oft', name: 'OpenVLA-OFT', year: 2025, kind: 'regression', params: 7.5e9 + 0.279e9, paramText: '7.5B base + 279M added (LIBERO) or 853M (ALOHA)',
      paramSrc: [OFT + '#A1.T4', 'OFT Tables IV–V'], paramNote: 'Plotted at ≈ 7.8B, our sum of the reported parts. The paper gives no single deployed total.',
      views: 'LIBERO: third-person + wrist, 224 × 224. ALOHA: 3 views.', language: true, state: true, inputSrc: [OFT + '#A1.T4', 'OFT Tables IV–V'],
      action: 'Continuous chunk from one parallel forward pass, trained with L1 regression', actionSrc: [OFT + '#S4.SS2', 'OFT §IV-B'],
      chunk: 25, chunkText: '8 (LIBERO) or 25 (ALOHA), all executed open-loop', chunkSrc: [OFT + '#A1.T5', 'OFT Tables IV–V'],
      steps: '1 forward pass per chunk', stepsSrc: [OFT + '#S6.SS4', 'OFT §VI-D'],
      rate: 25, rateText: '25 Hz on ALOHA', rateSrc: [OFT + '#S6.SS1', 'OFT §VI-A'],
      latency: 112, latencyRange: [72.9, 321], latencyText: 'A100: 72.9 ms per 8-step chunk (1 image), 112 ms with wrist view and state, 321 ms per 25-step chunk on ALOHA (3 images).',
      latencySrc: [[OFT + '#S5.T2', 'OFT Table II'], [OFT + '#S6.T3', 'Table III']],
      clock: 'oft'},
    {id: 'diff', name: 'Diffusion Policy', year: 2023, kind: 'iterative', params: 89e6, paramText: '≈ 89M in the real-world CNN setup (67M network + 22M vision)',
      paramSrc: [DP + '#A1.SS4', 'DP Table 7'], paramNote: 'Plotted at 89M, our sum of the two reported parts. Simulated CNN variants use 256M + 22M.',
      views: '2 cameras, 320 × 240, last 2 observation times', language: false, state: true, inputSrc: [DP + '#A1.SS4', 'DP Table 7 and §VI'],
      action: 'Continuous end-effector chunk, denoised by a 1-D temporal U-Net', actionSrc: [DP + '#A4.SS0.SSS1', 'DP Appendix D'],
      chunk: 16, chunkText: '16 predicted, 8 executed (6 on real Push-T)', chunkSrc: [DP + '#S2.SS3', 'DP §II-C, Table 7'],
      steps: '100 DDPM steps in simulation. Real robot: DDIM, 16 steps (tables), 10 in the latency statement.', stepsSrc: [DP + '#A1.SS4', 'DP Appendix A-4'],
      rate: 10, rateText: '10 Hz commands, interpolated to 125 Hz on the UR5', rateSrc: [DP + '#S6.SS1', 'DP §VI-A'],
      latency: 100, latencyText: '0.1 s with 10 DDIM steps on an Nvidia 3080', latencySrc: [[DP + '#S3.SS4', 'DP §III-D']],
      clock: 'diff'},
    {id: 'act', name: 'ACT', year: 2023, kind: 'regression', params: 80e6, paramText: '≈ 80M, trained from scratch per task',
      paramSrc: [ACT + '#S4.SS3', 'ACT §IV-C'],
      views: '4 RGB cameras, 480 × 640', language: false, state: true, inputSrc: [ACT + '#S4.SS3', 'ACT §IV-C'],
      action: 'Continuous chunk of absolute joint targets (14-D), one pass of a CVAE decoder', actionSrc: [ACT + '#S4.SS3', 'ACT §IV-C'],
      chunk: 100, chunkText: '100. With temporal ensembling it is queried every step.', chunkSrc: [ACT + '#A0.SS4', 'ACT Table III and §IV-A'],
      steps: '1 forward pass (z = 0)', stepsSrc: [ACT + '#S4.SS2', 'ACT §IV-B'],
      rate: 50, rateText: '50 Hz', rateSrc: [ACT + '#S3', 'ACT §III'],
      latency: 10, latencyText: '≈ 0.01 s on an RTX 2080 Ti', latencySrc: [[ACT + '#S4.SS3', 'ACT §IV-C']],
      clock: 'act'},
    {id: 'pi', name: 'π₀', year: 2024, kind: 'iterative', params: 3.3e9, paramText: '3.3B (3B PaliGemma + 300M action expert)',
      paramSrc: [PI0 + '#S4', 'π₀ §IV'],
      views: '2 or 3 RGB images', language: true, state: true, inputSrc: [PI0 + '#S4', 'π₀ §IV'],
      action: 'Continuous chunk from a flow-matching action expert', actionSrc: [PI0 + '#S4', 'π₀ §IV'],
      chunk: 50, chunkText: '50. Executes 25 (50 Hz robots) or 16 (20 Hz robots) before the next inference.', chunkSrc: [PI0 + '#A1.SS4', 'π₀ Appendix D'],
      steps: '10 Euler integration steps', stepsSrc: [PI0 + '#S4', 'π₀ §IV'],
      rate: [20, 50], rateText: '20 Hz (UR5e, Franka) and 50 Hz (other robots)', rateSrc: [PI0 + '#A1.SS4', 'π₀ Appendix D'],
      latency: 73, latencyText: '73 ms on-board, 86 ms off-board, 3 cameras, RTX 4090', latencySrc: [[PI0 + '#A1.T1', 'π₀ Table I']],
      clock: 'pi'},
    {id: 'fast', name: 'π₀-FAST', year: 2025, kind: 'tokens', params: 3e9, paramText: 'No total stated. Built on the PaliGemma-3B π₀ backbone.',
      paramSrc: [FAST + '#S6.SS1', 'FAST §VI-A'], paramNote: 'Plotted at 3B, the stated backbone size.',
      views: '2 or 3 images, 224 × 224', language: true, state: true, inputSrc: [FAST + '#A0.SS3', 'FAST Appendix C'],
      action: 'Discrete tokens: DCT of a 1 s chunk, quantized and compressed with BPE, decoded autoregressively', actionSrc: [FAST + '#S5', 'FAST §V'],
      chunk: 15, chunkText: '1 s of actions: 15 steps on DROID (8 or 15 executed), 50 steps at 50 Hz', chunkSrc: [FAST + '#A0.SS4', 'FAST Appendix D and Table I'],
      steps: '≈ 30–60 action tokens decoded one by one', stepsSrc: [FAST + '#S6.SS5', 'FAST §VI-E'],
      rate: [15, 50], rateText: '15 Hz (DROID), 20 Hz (bussing), 50 Hz (T-shirt folding)', rateSrc: [FAST + '#S6.SS1', 'FAST §VI-A'],
      latency: 750, latencyText: '≈ 750 ms per chunk vs under 100 ms for π₀ “on an NVIDIA 4090 GPU”. The sentence names that GPU for the π₀ figure.', latencySrc: [[FAST + '#S6.SS5', 'FAST §VI-E']],
      clock: 'fast'},
    {id: 'pi05', name: 'π₀.5', year: 2025, kind: 'iterative', params: 2.3e9, paramText: 'No total stated: a 2B VLM + a 300M action expert',
      paramSrc: [PI05 + '#A1.SS5', 'π₀.5 Appendix E'], paramNote: 'Plotted at ≈ 2.3B, our sum. The π₀ paper calls the same PaliGemma backbone 3B.',
      views: '4 cameras for the subtask step, 3 for actions (mobile robot)', language: true, state: true, inputSrc: [PI05 + '#S4.SS5', 'π₀.5 §IV-E'],
      action: 'Text subtask, then a continuous chunk from a flow-matching expert (FAST tokens in pre-training)', actionSrc: [PI05 + '#S4', 'π₀.5 §IV'],
      chunk: 50, chunkText: '50 actions', chunkSrc: [PI05 + '#A1.SS5', 'π₀.5 Appendix E'],
      steps: 'Autoregressive subtask text, then 10 denoising steps', stepsSrc: [PI05 + '#S4.SS2', 'π₀.5 §IV-B'],
      rate: 50, rateText: '50 Hz targets, with action chunking', rateSrc: [PI05 + '#S4.SS5', 'π₀.5 §IV-E'],
      latency: null, latencyText: 'Not reported', latencySrc: [],
      clock: 'pi05'},
    {id: 'gr00t', name: 'GR00T N1', year: 2025, kind: 'iterative', params: 2.2e9, paramText: '2.2B (1.34B in the VLM)',
      paramSrc: [GR + '#S2', 'GR00T N1 §2'],
      views: 'Variable number of 224 × 224 views', language: true, state: true, inputSrc: [GR + '#S2.SS1.SSS0.Px2', 'GR00T N1 §2.1'],
      action: 'Continuous chunk from a flow-matching diffusion transformer (System 1)', actionSrc: [GR + '#S2.SS1', 'GR00T N1 §2.1'],
      chunk: 16, chunkText: '16', chunkSrc: [GR + '#S2.SS1.SSS0.Px1', 'GR00T N1 §2.1'],
      steps: '4 Euler steps (paper and repository). The released config lists 16.', stepsSrc: [GR + '#S2.SS1.SSS0.Px3', 'GR00T N1 §2.1'],
      rate: 120, rateText: '120 Hz actions (System 1). The VLM (System 2) runs at 10 Hz on an L40.', rateSrc: [GR + '#S1', 'GR00T N1 §1'],
      latency: 63.9, latencyText: '63.9 ms per 16-action chunk on an L40 in bf16', latencySrc: [[GR + '#S2', 'GR00T N1 §2']],
      clock: 'gr00t'},
    {id: 'smol', name: 'SmolVLA', year: 2025, kind: 'iterative', params: 450e6, paramText: '450M (≈ 100M action expert)',
      paramSrc: [SMOL + '#S4.SS3', 'SmolVLA §4.3'],
      views: 'Up to 3 views in pre-training, 2 on the real robots, resized to 512 × 512', language: true, state: true, inputSrc: [SMOL + '#S3.SS1', 'SmolVLA §3.1, §4.3'],
      action: 'Continuous chunk from a flow-matching transformer expert', actionSrc: [SMOL + '#S3.SS1', 'SmolVLA §3.1'],
      chunk: 50, chunkText: '50', chunkSrc: [SMOL + '#S4.SS3', 'SmolVLA §4.3'],
      steps: '10 flow-matching steps', stepsSrc: [SMOL + '#S4.SS3', 'SmolVLA §4.3'],
      rate: null, rateText: 'Not reported in the paper', rateSrc: [],
      latency: null, latencyText: 'Not reported. Asynchronous inference finished a task in 9.7 s vs 13.75 s synchronous.', latencySrc: [[SMOL + '#S4.SS6', 'SmolVLA §4.6']],
      clock: 'smol'}
  ];
  window.policyModels = models;

  const $ = id => document.getElementById(id);
  const chart = $('pm-chart'); if (!chart) return;
  const NS = 'http://www.w3.org/2000/svg';
  const kinds = {
    tokens: {label: 'Discrete action tokens', color: '#ad5a34'},
    regression: {label: 'One-pass continuous output', color: '#15508c'},
    iterative: {label: 'Iterative denoising or flow', color: '#087e77'}
  };
  const state = {metric: 'rate', kind: 'all', language: false, robot: false, selected: 'vla'};
  const visible = m => (state.kind === 'all' || m.kind === state.kind) && (!state.language || m.language) && (!state.robot || m.state);
  const el = (tag, attrs = {}, text) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  };
  const sourceLinks = list => list.map(([href, label]) => '<a href="' + href + '">' + label + '</a>').join(' · ');
  function drawChart() {
    const W = Math.max(300, Math.round(chart.getBoundingClientRect().width) || 760);
    const H = W < 520 ? 400 : 430, L = W < 520 ? 48 : 62, R = W < 520 ? 10 : 18, T = 18, B = 74;
    chart.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    chart.replaceChildren();
    const metric = state.metric;
    const yr = metric === 'rate' ? [3, 200] : [5, 1200];
    const lx = v => Math.log10(v), X = p => L + (lx(p) - lx(4e7)) / (lx(1.2e10) - lx(4e7)) * (W - L - R);
    const Y = v => T + (lx(yr[1]) - lx(v)) / (lx(yr[1]) - lx(yr[0])) * (H - T - B - 34);
    const strip = H - B - 14;
    chart.append(el('rect', {x: L, y: T, width: W - L - R, height: H - T - B - 34, class: 'pm-plot'}));
    const yt = metric === 'rate' ? [5, 10, 20, 50, 100, 200] : [10, 30, 100, 300, 1000];
    for (const v of yt) {
      chart.append(el('line', {x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'pm-grid'}));
      chart.append(el('text', {x: L - 6, y: Y(v) + 4, class: 'pm-tick', 'text-anchor': 'end'}, String(v)));
    }
    for (const [v, t] of [[1e8, '100M'], [3e8, '300M'], [1e9, '1B'], [3e9, '3B'], [1e10, '10B']]) {
      chart.append(el('line', {x1: X(v), x2: X(v), y1: T, y2: strip + 10, class: 'pm-grid'}));
      chart.append(el('text', {x: X(v), y: H - B + 28, class: 'pm-tick', 'text-anchor': 'middle'}, t));
    }
    chart.append(el('text', {x: (L + W - R) / 2, y: H - B + 46, class: 'pm-axis', 'text-anchor': 'middle'}, 'Parameters (log scale)'));
    const yl = el('text', {x: 14, y: T + (H - T - B - 34) / 2, class: 'pm-axis', 'text-anchor': 'middle', transform: 'rotate(-90 14 ' + (T + (H - T - B - 34) / 2) + ')'},
      metric === 'rate' ? 'Reported control rate (Hz, log)' : 'Reported latency per call (ms, log)');
    chart.append(yl);
    chart.append(el('line', {x1: L, x2: W - R, y1: strip, y2: strip, class: 'pm-strip'}));
    chart.append(el('text', {x: L + 4, y: strip - 6, class: 'pm-tick', 'text-anchor': 'start'}, 'not reported ↓'));
    // Place every circle first, then put each label where it overlaps the fewest circles and labels.
    const pts = models.map(m => {
      const value = m[metric], x = X(m.params), r = 4 + 12 * Math.sqrt(m.chunk / 100);
      const y = value == null ? strip : Array.isArray(value) ? Y(value[1]) : Y(value);
      return {m, value, x, y, r, show: visible(m)};
    });
    const boxes = pts.filter(p => p.show).map(p => [p.x - p.r, p.y - p.r, p.x + p.r, p.y + p.r]);
    boxes.push([L + 2, strip - 18, L + 92, strip - 2]);
    const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    for (const p of pts) {
      const wd = p.m.name.length * 7.4 + 2, {x, y, r} = p;
      const cands = [[x + r + 4, y + 4, 'start'], [x - r - 4, y + 4, 'end'], [x, y - r - 5, 'middle'], [x, y + r + 14, 'middle'],
        [x + r + 3, y - r - 2, 'start'], [x + r + 3, y + r + 11, 'start'], [x - r - 3, y - r - 2, 'end'], [x - r - 3, y + r + 11, 'end']];
      let best = null;
      cands.forEach(([lx, ly, anchor], i) => {
        const x0 = anchor === 'start' ? lx : anchor === 'end' ? lx - wd : lx - wd / 2;
        const box = [x0, ly - 11, x0 + wd, ly + 3];
        let score = i * 2;
        if (box[0] < L + 2 || box[2] > W - R - 2 || box[1] < T || box[3] > H - B + 8) score += 5000;
        for (const b of boxes) score += overlap(box, b) * (p.show ? 1 : .2);
        if (!best || score < best.score) best = {score, lx, ly, anchor, box};
      });
      if (p.show) boxes.push(best.box);
      p.label = best;
    }
    for (const p of pts) {
      const {m, value, x, y, r} = p;
      const g = el('g', {class: 'pm-point' + (p.show ? '' : ' dim') + (m.id === state.selected ? ' on' : ''), tabindex: p.show ? '0' : '-1', role: 'button',
        'aria-label': m.name + ': ' + (metric === 'rate' ? m.rateText : m.latencyText) + '. ' + m.paramText + '. Chunk ' + m.chunkText + '.'});
      if (Array.isArray(value)) g.append(el('line', {x1: x, x2: x, y1: Y(value[0]), y2: Y(value[1]), class: 'pm-range', stroke: kinds[m.kind].color}));
      else if (metric === 'latency' && m.latencyRange) g.append(el('line', {x1: x, x2: x, y1: Y(m.latencyRange[0]), y2: Y(m.latencyRange[1]), class: 'pm-range', stroke: kinds[m.kind].color}));
      g.append(el('circle', {cx: x, cy: y, r, fill: kinds[m.kind].color, class: value == null ? 'pm-missing' : ''}));
      g.append(el('text', {x: p.label.lx, y: p.label.ly, class: 'pm-label', 'text-anchor': p.label.anchor}, m.name));
      const pick = () => { state.selected = m.id; render(); };
      g.addEventListener('click', pick);
      g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      chart.append(g);
    }
    chart.setAttribute('aria-label', 'Scatter of published policy models by parameter count and ' + (metric === 'rate' ? 'reported control rate' : 'reported latency') + '. Circle area grows with chunk length.');
  }
  function drawTable() {
    const body = $('pm-rows'); body.replaceChildren();
    for (const m of models) {
      const row = body.insertRow();
      row.className = (visible(m) ? '' : 'pm-hide') + (m.id === state.selected ? ' on' : '');
      row.tabIndex = 0;
      const cells = [
        '<strong>' + m.name + '</strong><br><small>' + m.year + '</small>',
        m.paramText + '<br><small>' + sourceLinks([m.paramSrc]) + '</small>',
        m.views + '<br>' + (m.language ? 'Language' : 'No language') + ' · ' + (m.state ? 'robot state' : 'no robot state') + '<br><small>' + sourceLinks([m.inputSrc]) + '</small>',
        '<span class="pm-kind" style="--k:' + kinds[m.kind].color + '">' + kinds[m.kind].label + '</span><br>' + m.action + '<br><small>' + sourceLinks([m.actionSrc]) + '</small>',
        m.chunkText + '<br><small>' + sourceLinks([m.chunkSrc]) + '</small>',
        m.steps + '<br><small>' + sourceLinks([m.stepsSrc]) + '</small>',
        m.rateText + (m.rateSrc.length ? '<br><small>' + sourceLinks([m.rateSrc]) + '</small>' : '') + '<br>' + m.latencyText + (m.latencySrc.length ? '<br><small>' + sourceLinks(m.latencySrc) + '</small>' : '')
      ];
      cells.forEach(html => { row.insertCell().innerHTML = html; });
      row.addEventListener('click', e => { if (e.target.closest('a')) return; state.selected = m.id; render(); });
      row.addEventListener('keydown', e => { if (e.key === 'Enter') { state.selected = m.id; render(); } });
    }
    const shown = models.filter(visible).length;
    $('pm-count').textContent = shown + ' of ' + models.length + ' models match the filters.';
  }
  function drawCard() {
    const m = models.find(x => x.id === state.selected);
    const card = $('pm-card');
    const secPerChunk = m.rate && !Array.isArray(m.rate) ? m.chunk / m.rate : null;
    let arithmetic = '';
    if (m.id === 'gr00t') arithmetic = ' Our arithmetic: 16 actions at 120 Hz cover 133 ms, more than the 63.9 ms it takes to sample them.';
    else if (m.id === 'act') arithmetic = ' Our arithmetic: a 100-step chunk at 50 Hz covers 2 s of motion.';
    else if (m.id === 'pi') arithmetic = ' Our arithmetic: executing 25 of 50 slots at 50 Hz takes 0.5 s, matching the paper’s “inference every 0.5 seconds”.';
    else if (m.id === 'vla') arithmetic = ' This is the decoder that turned token 31808 into the course’s first command, +1.004 cm.';
    else if (secPerChunk) arithmetic = ' Our arithmetic: ' + m.chunk + ' steps at ' + m.rate + ' Hz cover ' + (secPerChunk * 1000).toFixed(0) + ' ms.';
    const end = t => t.replace(/[.\s]+$/, '') + '.';
    card.innerHTML = '<h3>' + m.name + '</h3><p>' + end(m.action) + ' Chunk: ' + end(m.chunkText) + ' Steps: ' + end(m.steps) + ' ' + end(m.rateText) + ' ' + end(m.latencyText) + arithmetic +
      (m.paramNote ? ' <em>' + m.paramNote + '</em>' : '') + '</p>';
    const go = $('pm-to-clock');
    go.textContent = 'Load ' + m.name + ' into the clock on the next page →';
    go.href = new URL(location.href).searchParams.has('step') ? location.pathname.split('/').pop() + '?step=0#clock-title' : '#clock-title';
  }
  function render() {
    document.querySelectorAll('[data-pm-kind]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.pmKind === state.kind)));
    document.querySelectorAll('[data-pm-metric]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.pmMetric === state.metric)));
    drawChart(); drawTable(); drawCard();
  }
  document.querySelectorAll('[data-pm-kind]').forEach(b => b.addEventListener('click', () => { state.kind = b.dataset.pmKind; render(); }));
  document.querySelectorAll('[data-pm-metric]').forEach(b => b.addEventListener('click', () => { state.metric = b.dataset.pmMetric; render(); }));
  $('pm-language').addEventListener('change', e => { state.language = e.target.checked; render(); });
  $('pm-robot').addEventListener('change', e => { state.robot = e.target.checked; render(); });
  $('pm-to-clock').addEventListener('click', () => {
    const m = models.find(x => x.id === state.selected);
    if (window.policyClock) window.policyClock.load(m.clock);
  });
  render();
  let lastW = -1;
  new ResizeObserver(e => { const w = e[0].contentRect.width; if (w > 0 && Math.abs(w - lastW) > 1) { lastW = w; drawChart(); } }).observe(chart.parentElement);
})();
