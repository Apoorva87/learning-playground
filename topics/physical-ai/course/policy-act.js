"use strict";
// ACT: the CVAE training/test views and a temporal-ensembling exercise.
// Architecture numbers come from the ACT paper (arXiv 2304.13705) and its released code.
// The ensembling predictions are synthetic: a smooth 12 cm carry plus seeded errors.
(() => {
  const $ = id => document.getElementById(id);

  // ---------- CVAE flow: training vs test, and chunk length arithmetic ----------
  const flow = $('act-flow');
  if (flow) {
    const kSel = $('act-k');
    function show(mode) {
      flow.dataset.mode = mode;
      document.querySelectorAll('[data-act-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.actMode === mode)));
      $('act-z').textContent = mode === 'train'
        ? 'z ~ q(z | joints, true chunk): a 32-number style variable in the released code'
        : 'z = 0, the mean of the prior. The encoder is discarded.';
      $('act-mode-note').textContent = mode === 'train'
        ? 'Training: the encoder sees the demonstrated chunk and compresses how it was performed into z. The loss is the L1 error of the predicted chunk plus β = 10 times the KL divergence between q(z | …) and a standard normal.'
        : 'Test time: no demonstrated chunk exists, so z is fixed at zero and the decoder produces the same chunk for the same images and joints.';
      count();
    }
    function count() {
      const k = Number(kSel.value), episode = 1000;
      $('act-k-out').textContent = 'k = ' + k;
      $('act-out-box').textContent = 'MLP → k × 14 = ' + (k * 14).toLocaleString('en-US') + ' joint targets';
      $('act-queries').textContent = 'Transformer decoder · 7 layers · ' + k + ' query position' + (k === 1 ? '' : 's');
      $('act-arith').textContent = 'At 50 Hz a chunk of ' + k + ' covers ' + (k / 50 * 1000).toFixed(0) + ' ms. Executed whole, a 1,000-step episode needs ' +
        Math.ceil(episode / k) + ' policy decisions instead of 1,000. That is the paper’s “k-fold reduction in the effective horizon”. In its ablation without ensembling, success rose “from 1% at k=1 to 44% at k=100”.';
    }
    document.querySelectorAll('[data-act-mode]').forEach(b => b.addEventListener('click', () => show(b.dataset.actMode)));
    kSel.addEventListener('input', count);
    show('train');
  }

  // ---------- Temporal ensembling ----------
  const canvas = $('act-ens'); if (!canvas) return;
  const kIn = $('act-ens-k'), mIn = $('act-ens-m'), tIn = $('act-ens-t'), out = $('act-ens-out');
  const N = 60, carry = 30;   // 1.2 s at 50 Hz; the story's 12 cm carry takes 0.6 s = 30 steps
  const minjerk = u => { u = Math.max(0, Math.min(1, u)); return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5; };
  const truth = tau => 12 * minjerk(tau / carry);
  function gauss(seed) {   // seeded normal pairs
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297; };
    return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
  }
  const noise = gauss(2304);
  const bias = [], drift = [];
  for (let s = 0; s < N; s++) { bias.push(0.18 * noise()); drift.push(0.05 * noise()); }
  const pred = (s, tau) => truth(tau) + bias[s] + drift[s] * (tau - s);   // chunk made at step s, for step tau
  function series(k, m) {
    const plain = [], ens = [];
    for (let tau = 0; tau < N; tau++) {
      plain.push(pred(Math.floor(tau / k) * k, tau));
      const s0 = Math.max(0, tau - k + 1);
      let num = 0, den = 0;
      for (let s = s0; s <= tau; s++) { const w = Math.exp(-m * (s - s0)); num += w * pred(s, tau); den += w; }
      ens.push(num / den);
    }
    return {plain, ens};
  }
  function fit() {
    const w = canvas.getBoundingClientRect().width; if (w < 2) return null;
    const h = Math.round(Math.min(380, Math.max(250, w * .5)));
    canvas.style.height = h + 'px';
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return {ctx, w, h};
  }
  function draw() {
    const k = Number(kIn.value), m = Number(mIn.value), t = Number(tIn.value);
    $('act-ens-k-out').textContent = k + ' steps';
    $('act-ens-m-out').textContent = m.toFixed(2);
    $('act-ens-t-out').textContent = 'step ' + t + ' · ' + (t * 20) + ' ms';
    const {plain, ens} = series(k, m);
    const r = fit();
    const s0 = Math.max(0, t - k + 1), weights = [];
    for (let s = s0; s <= t; s++) weights.push(Math.exp(-m * (s - s0)));
    const wsum = weights.reduce((a, b) => a + b, 0);
    if (r) {
      const {ctx, w, h} = r, L = 44, R = 12, T = 14, B = 24;
      const X = tau => L + tau / (N - 1) * (w - L - R), Y = v => T + (13.5 - v) / 15 * (h - T - B);
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = '#fbfdfc'; ctx.fillRect(0, 0, w, h);
      ctx.font = '500 10.5px system-ui'; ctx.fillStyle = '#5b787d';
      for (const v of [0, 3, 6, 9, 12]) {
        ctx.strokeStyle = '#e1eaea'; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - R, Y(v)); ctx.stroke();
        ctx.textAlign = 'right'; ctx.fillText(v + ' cm', L - 5, Y(v) + 4);
      }
      for (const ms of (w < 520 ? [0, 400, 800, 1180] : [0, 200, 400, 600, 800, 1000, 1180])) {
        ctx.textAlign = ms === 0 ? 'left' : ms === 1180 ? 'right' : 'center'; ctx.fillText(ms === 1180 ? '1.18 s' : (ms / 1000).toFixed(1) + ' s', X(ms / 20), h - B + 16);
      }
      for (let b = k; b < N; b += k) { ctx.strokeStyle = '#efd9c3'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(b), T); ctx.lineTo(X(b), h - B); ctx.stroke(); }
      ctx.setLineDash([]);
      // The chunk predicted at the current step.
      ctx.strokeStyle = '#9db7b4'; ctx.lineWidth = 1.2; ctx.beginPath();
      for (let tau = t; tau < Math.min(N, t + k); tau++) { const y = Y(pred(t, tau)); tau === t ? ctx.moveTo(X(tau), y) : ctx.lineTo(X(tau), y); }
      ctx.stroke();
      const line = (arr, color, width, dash) => {
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
        arr.forEach((v, i) => i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))); ctx.stroke(); ctx.setLineDash([]);
      };
      line(Array.from({length: N}, (_, i) => truth(i)), '#7a8f92', 1.4, [4, 4]);
      line(plain, '#c47f12', 2.2);
      line(ens, '#087e77', 2.6);
      ctx.strokeStyle = '#0d2c33'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(t), T); ctx.lineTo(X(t), h - B); ctx.stroke();
      weights.forEach((wt, i) => {
        const s = s0 + i, rr = 1.5 + 5 * Math.sqrt(wt / Math.max(...weights)) * Math.min(1, 6 / Math.sqrt(weights.length));
        ctx.fillStyle = '#6a4c93aa'; ctx.beginPath(); ctx.arc(X(t), Y(pred(s, t)), rr, 0, 2 * Math.PI); ctx.fill();
      });
    }
    let jump = 0, jumpAt = 0, step = 0;
    for (let i = 1; i < N; i++) {
      const dj = Math.abs(plain[i] - plain[i - 1] - (truth(i) - truth(i - 1)));
      if (dj > jump) { jump = dj; jumpAt = i; }
      step = Math.max(step, Math.abs(ens[i] - ens[i - 1] - (truth(i) - truth(i - 1))));
    }
    out.textContent = weights.length + ' chunk' + (weights.length === 1 ? '' : 's') + ' predict step ' + t + '. Weights run from 1.00 (oldest) to ' + (weights[weights.length - 1]).toFixed(2) + ' (newest); the newest gets ' +
      (100 * weights[weights.length - 1] / wsum).toFixed(1) + '% of the vote. Ensembled target ' + ens[t].toFixed(2) + ' cm; whole-chunk execution gives ' + plain[t].toFixed(2) + ' cm. ' +
      'Largest extra jump between steps: ' + jump.toFixed(2) + ' cm without ensembling (at ' + (jumpAt * 20) + ' ms), ' + step.toFixed(2) + ' cm with it.';
    canvas.setAttribute('aria-label', 'Temporal ensembling plot. ' + out.textContent);
  }
  [kIn, mIn, tIn].forEach(i => i.addEventListener('input', draw));
  let last = -1;
  new ResizeObserver(e => { const w = e[0].contentRect.width; if (Math.abs(w - last) > .5) { last = w; draw(); } }).observe(canvas);
  window.addEventListener('resize', draw);
  draw();
})();
