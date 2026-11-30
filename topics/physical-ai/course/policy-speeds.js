"use strict";
// Two speeds: a slow vision-language part and a fast action part, scheduled with a queue.
// Per-call timings are reported (sources in the page). The queue rule follows SmolVLA's
// asynchronous inference. Applying it to these models is a teaching schedule that the
// browser simulates; neither paper documents this exact scheduler.
(() => {
  const $ = id => document.getElementById(id);
  const canvas = $('sp-timeline'); if (!canvas) return;
  const designs = {
    gr00t: {name: 'GR00T N1', n: 16, hz: 120, slow: 22.92, fast: [9.90, 4],
      note: 'L40 benchmark in the GR00T repository: 22.92 ms VLM backbone + 4 × 9.90 ms action head = 62.53 ms per call. The paper reports 63.9 ms per 16-action chunk in bf16.'},
    pi: {name: 'π₀', n: 50, hz: 50, slow: 46, fast: [2.7, 10],
      note: 'π₀ Table I, RTX 4090, 3 cameras: 14 ms image encoders + 32 ms observation pass, then 27 ms for 10 action steps. That is 73 ms on-board.'}
  };
  const sel = $('sp-design'), gIn = $('sp-g'), out = $('sp-out'), note = $('sp-note');
  const WINDOW = 600;
  function simulate(d, g) {
    const P = 1000 / d.hz, latency = d.slow + d.fast[0] * d.fast[1];
    const calls = [], played = [];
    let queue = [], inflight = null, chunk = 0;
    const start = t => { inflight = {obs: t, ready: t + latency, id: chunk++}; calls.push(inflight); };
    start(0);
    for (let j = 0; j * P <= WINDOW + 1e-9; j++) {
      const t = j * P;
      if (inflight && inflight.ready <= t + 1e-9) {
        queue = Array.from({length: d.n}, () => ({obs: inflight.obs, id: inflight.id}));
        inflight = null;
      }
      if (queue.length) { const a = queue.shift(); played.push({t, obs: a.obs, id: a.id}); }
      else played.push({t, stall: true});
      if (!inflight && (queue.length === 0 || queue.length / d.n < g)) start(t);
    }
    return {calls, played, P, latency};
  }
  function fit() {
    const w = canvas.getBoundingClientRect().width; if (w < 2) return null;
    const h = w < 520 ? 300 : 270;
    canvas.style.height = h + 'px';
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return {ctx, w, h};
  }
  function draw() {
    const d = designs[sel.value], g = Number(gIn.value);
    $('sp-g-out').textContent = 'g = ' + g.toFixed(2);
    note.textContent = d.note;
    const sim = simulate(d, g);
    const r = fit();
    const narrow = r && r.w < 520;
    if (r) {
      const {ctx, w, h} = r, L = narrow ? 8 : 160, R = 10, top = narrow ? 18 : 10;
      const X = t => L + t / WINDOW * (w - L - R);
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = '#fbfdfc'; ctx.fillRect(0, 0, w, h);
      const maxAge = Math.max(300, Math.ceil(Math.max(...sim.played.filter(p => !p.stall).map(p => p.t - p.obs)) / 100) * 100);
      const lanes = [['Vision-language part', 'slow'], ['Action steps', 'fast'], ['Actions · ' + d.hz + ' Hz', 'act'], ['Servo · 1 kHz', 'servo'], ['Image age, 0–' + maxAge + ' ms', 'age']];
      const laneH = narrow ? 52 : 46;
      const Yl = i => top + i * laneH;
      ctx.font = '650 11.5px system-ui'; ctx.textBaseline = 'middle';
      lanes.forEach(([label], i) => {
        ctx.fillStyle = '#244b52'; ctx.textAlign = 'left';
        if (narrow) ctx.fillText(label, L, Yl(i) - 2 + 6);
        else ctx.fillText(label, 8, Yl(i) + 18);
        ctx.strokeStyle = '#e3ecec'; ctx.beginPath(); ctx.moveTo(L, Yl(i) + laneH - 4); ctx.lineTo(w - R, Yl(i) + laneH - 4); ctx.stroke();
      });
      const band = i => [Yl(i) + (narrow ? 14 : 8), narrow ? 22 : 22];
      const palette = ['#087e77', '#3f7f9b', '#6a4c93', '#ad5a34', '#1b6f64', '#5c7a80'];
      for (const c of sim.calls) {
        if (c.obs > WINDOW) continue;
        const [y0, bh] = band(0);
        ctx.fillStyle = '#c9b3e0'; ctx.fillRect(X(c.obs), y0, Math.max(1, X(c.obs + d.slow) - X(c.obs)), bh);
        const [y1, bh1] = band(1);
        for (let k = 0; k < d.fast[1]; k++) {
          const a = c.obs + d.slow + k * d.fast[0];
          ctx.fillStyle = k % 2 ? '#8fc7bf' : '#5faea3';
          ctx.fillRect(X(a), y1, Math.max(1, X(a + d.fast[0]) - X(a) - .6), bh1);
        }
        ctx.strokeStyle = '#0d2c33'; ctx.beginPath(); ctx.moveTo(X(c.obs), Yl(0) + 2); ctx.lineTo(X(c.obs), y0 + bh); ctx.stroke();
      }
      const [ya, bha] = band(2);
      for (const p of sim.played) {
        if (p.stall) { ctx.fillStyle = '#b23b25'; ctx.fillRect(X(p.t) - 1, ya, 2.5, bha); }
        else { ctx.fillStyle = palette[p.id % palette.length]; ctx.fillRect(X(p.t) - .8, ya + 3, 1.8, bha - 6); }
      }
      const [ys, bhs] = band(3);
      ctx.fillStyle = '#d6e4e2'; ctx.fillRect(L, ys + 5, w - L - R, bhs - 10);
      ctx.strokeStyle = '#9fbab6'; ctx.lineWidth = 1;
      for (let t = 0; t <= WINDOW; t += 10) { ctx.beginPath(); ctx.moveTo(X(t), ys + 5); ctx.lineTo(X(t), ys + bhs - 5); ctx.stroke(); }
      const [yg, bhg] = band(4);
      ctx.strokeStyle = '#ad5a34'; ctx.lineWidth = 2; ctx.beginPath();
      let first = true;
      for (const p of sim.played) {
        if (p.stall) { first = true; continue; }
        const y = yg + bhg - Math.min(maxAge, p.t - p.obs) / maxAge * bhg;
        if (first) { ctx.moveTo(X(p.t), y); first = false; } else ctx.lineTo(X(p.t), y);
      }
      ctx.stroke();
      ctx.font = '500 10.5px system-ui'; ctx.fillStyle = '#5b787d'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
      const stepT = narrow ? 200 : 100;
      for (let t = 0; t <= WINDOW; t += stepT) {
        ctx.textAlign = t === 0 ? 'left' : t === WINDOW ? 'right' : 'center';
        ctx.fillText(t + (t === WINDOW ? ' ms' : ''), X(t), h - 4);
      }
    }
    const firstReady = sim.calls[0].ready;
    const acts = sim.played.filter(p => !p.stall), stalls = sim.played.filter(p => p.stall && p.t >= firstReady).length;
    const startup = sim.played.filter(p => p.stall && p.t < firstReady).length;
    const ages = acts.map(p => p.t - p.obs);
    const busy = sim.calls.filter(c => c.obs <= WINDOW).reduce((s, c) => s + Math.min(sim.latency, WINDOW - c.obs), 0);
    out.textContent = 'In the first ' + WINDOW + ' ms: ' + sim.calls.filter(c => c.obs <= WINDOW).length + ' model calls of ' + sim.latency.toFixed(1) + ' ms each, ' + acts.length + ' actions played and ' +
      startup + ' start-up ticks while the first chunk is computed, then ' + stalls + ' empty ' + (stalls === 1 ? 'tick' : 'ticks') + ' (' + (stalls * sim.P).toFixed(0) + ' ms holding the last target, red). The images behind the played actions were ' + Math.min(...ages).toFixed(0) + '–' + Math.max(...ages).toFixed(0) +
      ' ms old. The accelerator was busy ' + (100 * busy / WINDOW).toFixed(0) + '% of the window. Each chunk covers ' + (d.n * sim.P).toFixed(0) + ' ms of motion.';
    canvas.setAttribute('aria-label', 'Timeline of model calls, actions and servo ticks. ' + out.textContent);
  }
  sel.addEventListener('change', draw); gIn.addEventListener('input', draw);
  let last = -1;
  new ResizeObserver(e => { const w = e[0].contentRect.width; if (Math.abs(w - last) > .5) { last = w; draw(); } }).observe(canvas);
  window.addEventListener('resize', draw);
  draw();
})();
