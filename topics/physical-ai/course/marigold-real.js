// Real Marigold v1.0 run on BridgeData V2 episode 16045, frame 0.
// Data: ../cases/block-to-tray/runs/marigold-real/depth-data.js (window.marigoldRealRun).
(() => {
  const run = window.marigoldRealRun, root = document.getElementById('mg-real')
  if (!run || !root) return
  const $ = id => document.getElementById(id)
  const N = run.meta.page_grid, FRAME = 256
  const inflate = async b64 => {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0))
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))
    return new Uint8Array(await new Response(stream).arrayBuffer())
  }
  // Near = light amber, far = deep blue-violet. Perceptual enough for a teaching view.
  const stops = [[252, 238, 196], [240, 176, 92], [196, 94, 92], [108, 62, 128], [34, 30, 70]]
  const ramp = t => {
    const x = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1), i = Math.floor(x), f = x - i
    return stops[i].map((v, k) => Math.round(v + f * (stops[i + 1][k] - v)))
  }
  const fmt = (v, d = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
  const state = { step: run.steps.length, mode: 'step', hover: null }
  const maps = {}
  const frame = new Image()
  frame.src = '../cases/block-to-tray/assets/real-frame/bridge-ep016045-f000.png'

  function drawFrame() {
    const g = $('mg-frame').getContext('2d')
    if (frame.complete && frame.naturalWidth) g.drawImage(frame, 0, 0, FRAME, FRAME)
    marker(g)
  }
  function marker(g) {
    if (!state.hover) return
    const [x, y] = state.hover, s = FRAME / N
    g.strokeStyle = '#fff'; g.lineWidth = 2; g.strokeRect(x * s - 3, y * s - 3, s + 6, s + 6)
    g.strokeStyle = '#1c2b39'; g.lineWidth = 1; g.strokeRect(x * s - 4.5, y * s - 4.5, s + 9, s + 9)
  }
  function current() {
    if (state.mode === 'ensemble') return maps.ensemble
    if (state.mode === 'spread') return maps.mad
    return maps['s' + state.step]
  }
  function drawDepth() {
    const canvas = $('mg-depth'), g = canvas.getContext('2d'), data = current()
    if (!data) return
    const img = g.createImageData(N, N)
    for (let i = 0; i < N * N; i++) {
      const c = state.mode === 'spread' ? [255 - data[i] * 0.55, 255 - data[i] * 0.9, 255 - data[i] * 0.9].map(Math.round)
        : ramp(data[i] / 255)
      img.data.set([c[0], c[1], c[2], 255], i * 4)
    }
    const off = document.createElement('canvas'); off.width = off.height = N
    off.getContext('2d').putImageData(img, 0, 0)
    g.imageSmoothingEnabled = false
    g.drawImage(off, 0, 0, FRAME, FRAME)
    marker(g)
  }
  function readout() {
    const s = run.steps[state.step - 1]
    $('mg-step-out').textContent = state.mode === 'step' ? 'step ' + state.step + ' of ' + run.steps.length : 'final'
    $('mg-t').textContent = s.t
    $('mg-ab').textContent = s.alpha_bar.toFixed(4)
    $('mg-a').textContent = s.a.toFixed(4)
    $('mg-b').textContent = s.b.toFixed(4)
    const L = s.latent_block_ch0
    $('mg-scalar').textContent = 'ẑ₀ = a·zₜ − b·v̂ = ' + s.a.toFixed(4) + ' × ' + fmt(L.z_t, 4) + ' − ' + s.b.toFixed(4) + ' × ' + fmt(L.v_hat, 4) + ' = ' + fmt(L.check, 4)
    $('mg-change').textContent = s.change == null ? 'first estimate' : fmt(s.change, 4)
    const cap = { step: 'Clean-depth estimate x̂₀ after DDIM step ' + state.step + ' (timestep ' + s.t + '), seed 0',
      ensemble: 'Median of 5 seeds after scale-and-shift alignment', spread: 'Spread: median absolute deviation across 5 aligned seeds' }
    $('mg-depth-caption').textContent = cap[state.mode]
    document.querySelectorAll('#mg-real [data-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === state.mode)))
    $('mg-step').disabled = state.mode !== 'step'
    hoverText()
  }
  function hoverText() {
    const out = $('mg-readout'), data = current()
    if (!state.hover || !data) {
      out.textContent = 'Hover over or tap either image to read the value at that spot.'
      return
    }
    const [x, y] = state.hover, i = y * N + x, px = '(' + Math.round((x + 0.5) * FRAME / N) + ', ' + Math.round((y + 0.5) * FRAME / N) + ')'
    if (state.mode === 'spread') {
      const v = data[i] / 255 * run.ensemble.mad_max
      out.textContent = 'Pixel ' + px + ': aligned seeds differ by a median of ' + v.toFixed(4) + ' relative-depth units (largest anywhere: ' + run.ensemble.mad_max.toFixed(4) + ').'
      return
    }
    const r = data[i] / 255
    let text = 'Pixel ' + px + ': relative depth r ≈ ' + r.toFixed(3) + ' (0 = nearest, 1 = farthest in this map).'
    if (state.mode === 'ensemble') {
      const m = run.metric
      text += ' With the constructed anchors, Z = ' + m.s.toFixed(3) + ' r ' + (m.b < 0 ? '− ' : '+ ') + Math.abs(m.b).toFixed(3) + ' ≈ ' + (m.s * r + m.b).toFixed(3) + ' m.'
    }
    out.textContent = text
  }
  function render() { drawFrame(); drawDepth(); readout() }
  function pick(e) {
    const box = e.currentTarget.getBoundingClientRect()
    const cell = (v, size) => Math.max(0, Math.min(N - 1, Math.floor(N * v / size)))
    state.hover = [cell(e.clientX - box.left, box.width), cell(e.clientY - box.top, box.height)]
    render()
  }
  for (const id of ['mg-frame', 'mg-depth']) {
    $(id).addEventListener('pointermove', pick)
    $(id).addEventListener('click', pick)
  }
  $('mg-step').addEventListener('input', e => { state.step = Number(e.target.value); render() })
  document.querySelectorAll('#mg-real [data-mode]').forEach(b => b.addEventListener('click', () => { state.mode = b.dataset.mode; render() }))
  frame.addEventListener('load', drawFrame)

  // Measured timings
  const t = run.timing, rows = [['VAE encode', t.vae_encode_ms, 'enc']]
    .concat(t.unet_ms_per_step.map((ms, k) => ['U-Net step ' + (k + 1), ms, 'unet']))
    .concat([['VAE decode', t.vae_decode_ms, 'dec']])
  const sum = rows.reduce((a, r) => a + r[1], 0), bar = $('mg-time-bar'), list = $('mg-time-list')
  rows.forEach(([name, ms, kind]) => {
    const seg = document.createElement('span'); seg.className = 'mg-seg mg-' + kind; seg.style.flexGrow = String(ms)
    seg.title = name + ': ' + ms.toFixed(1) + ' ms'; bar.append(seg)
  })
  const unet = t.unet_ms_per_step.reduce((a, b) => a + b, 0)
  list.textContent = 'VAE encode ' + t.vae_encode_ms.toFixed(1) + ' ms · ten U-Net calls ' + unet.toFixed(0) + ' ms (median call ' +
    t.unet_ms_median_all_calls.toFixed(1) + ' ms) · VAE decode ' + t.vae_decode_ms.toFixed(1) + ' ms · whole pipeline call ' + t.total_ms.toFixed(0) +
    ' ms. The stages above add to ' + sum.toFixed(0) + ' ms; preprocessing, scheduler arithmetic and resizing take the rest.'
  const peak = run.meta.peak_mps_driver_bytes_at_hook_boundaries
  if (peak) $('mg-memory').textContent = 'Highest Metal driver allocation seen at a stage boundary: ' + (peak / 2 ** 30).toFixed(2) + ' GiB, including the FP16 weights. Values between boundaries were not sampled.'

  Promise.all([
    ...run.steps.map((s, k) => inflate(s.depth).then(a => { maps['s' + (k + 1)] = a })),
    inflate(run.ensemble.depth).then(a => { maps.ensemble = a }),
    inflate(run.ensemble.mad).then(a => { maps.mad = a })
  ]).then(render)
  readout()
})()
