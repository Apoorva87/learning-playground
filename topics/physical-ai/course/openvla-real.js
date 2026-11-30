// Released OpenVLA-7B on BridgeData V2 episode 16045, frame 0.
// Data: ../cases/block-to-tray/runs/openvla-real/attention-data.js (window.openvlaRealRun).
(() => {
  const run = window.openvlaRealRun
  if (!run) return
  const $ = id => document.getElementById(id)
  const inflate = async b64 => {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0))
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))
    return new Uint8Array(await new Response(stream).arrayBuffer())
  }
  const frame = new Image()
  frame.src = '../cases/block-to-tray/assets/real-frame/bridge-ep016045-f000.png'
  const names = ['Δx', 'Δy', 'Δz', 'Δroll', 'Δpitch', 'Δyaw', 'gripper']
  const signed = (v, d) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d)
  const unit = (k, v) => k < 3 ? signed(v * 1000, 2) + ' mm' : k < 6 ? signed(v * 180 / Math.PI, 2) + '°' : v.toFixed(3)

  // ---------- Where do the action tokens look? ----------
  const A = run.attention, canvas = $('attn-canvas')
  if (canvas) {
    let maps = null, mean = null
    const state = { token: 0, layer: A.layers, patch: null }
    const tokenBox = $('attn-token')
    names.forEach((n, k) => {
      const b = document.createElement('button'); b.type = 'button'; b.dataset.token = String(k)
      b.textContent = (k + 1) + ' · ' + n; tokenBox.append(b)
      b.addEventListener('click', () => { state.token = k; draw() })
    })
    const layer = $('attn-layer'); layer.max = String(A.layers); layer.value = String(A.layers)
    layer.addEventListener('input', () => { state.layer = Number(layer.value); draw() })
    function weights() {
      if (!maps) return null
      const out = new Float64Array(256)
      if (state.layer === A.layers) {
        const max = A.mean_all_layers_max[state.token]
        for (let i = 0; i < 256; i++) out[i] = mean[state.token * 256 + i] / 255 * max
      } else {
        const off = (state.layer * 7 + state.token) * 256, max = A.map_max[state.layer][state.token]
        for (let i = 0; i < 256; i++) out[i] = maps[off + i] / 255 * max
      }
      return out
    }
    function draw() {
      const g = canvas.getContext('2d')
      g.clearRect(0, 0, 256, 256)
      if (frame.complete && frame.naturalWidth) g.drawImage(frame, 0, 0, 256, 256)
      g.fillStyle = 'rgba(12,28,38,.55)'; g.fillRect(0, 0, 256, 256)
      const w = weights()
      if (w) {
        const max = Math.max(...w)
        for (let i = 0; i < 256; i++) {
          const t = w[i] / max
          g.fillStyle = 'rgba(255,' + Math.round(214 - 120 * t) + ',' + Math.round(120 - 90 * t) + ',' + (0.08 + 0.8 * t).toFixed(3) + ')'
          g.fillRect(i % 16 * 16, Math.floor(i / 16) * 16, 16, 16)
        }
        if (state.patch != null) {
          g.strokeStyle = '#ffffff'; g.lineWidth = 2
          g.strokeRect(state.patch % 16 * 16 + 1, Math.floor(state.patch / 16) * 16 + 1, 14, 14)
        }
      }
      document.querySelectorAll('#attn-token [data-token]').forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.token) === state.token)))
      const L = state.layer, k = state.token
      $('attn-layer-out').textContent = L === A.layers ? 'mean of all ' + A.layers + ' layers' : 'layer ' + (L + 1) + ' of ' + A.layers
      const avg = key => L === A.layers ? A.mass.reduce((s, m) => s + m[key][k], 0) / A.layers : A.mass[L][key][k]
      const parts = [['bos', 'start token'], ['image', '256 image patches'], ['text', 'prompt text'], ['actions', 'earlier action tokens']]
      const split = $('attn-split'); split.replaceChildren()
      parts.forEach(([key, label]) => {
        const v = avg(key), seg = document.createElement('span'); seg.className = 'attn-' + key
        seg.style.flexGrow = String(Math.max(v, 0.0001)); seg.title = label + ': ' + (100 * v).toFixed(1) + '%'; split.append(seg)
      })
      $('attn-mass').textContent = 'Query row that chose token ' + (k + 1) + ' (' + names[k] + ' = ' + run.action.tokens[k] + '). Share of its attention: start token ' +
        (100 * avg('bos')).toFixed(1) + '%, image ' + (100 * avg('image')).toFixed(1) + '%, prompt text ' + (100 * avg('text')).toFixed(1) +
        '%, earlier action tokens ' + (100 * avg('actions')).toFixed(1) + '%.'
      const out = $('attn-readout')
      if (w && state.patch != null) {
        const p = state.patch, share = w[p] / w.reduce((a, b) => a + b, 0)
        out.textContent = 'Patch ' + p + ' at column ' + (p % 16) + ', row ' + Math.floor(p / 16) + ' (frame pixels ' + (p % 16) * 16 + '–' + ((p % 16) * 16 + 15) +
          ', ' + Math.floor(p / 16) * 16 + '–' + (Math.floor(p / 16) * 16 + 15) + '): head-averaged weight ' + w[p].toFixed(5) + ', which is ' + (100 * share).toFixed(1) + '% of the image share.'
      } else out.textContent = 'Hover over or tap a patch to read its attention weight.'
    }
    const pick = e => {
      const box = canvas.getBoundingClientRect(), cell = (v, s) => Math.max(0, Math.min(15, Math.floor(16 * v / s)))
      state.patch = cell(e.clientY - box.top, box.height) * 16 + cell(e.clientX - box.left, box.width); draw()
    }
    canvas.addEventListener('pointermove', pick); canvas.addEventListener('click', pick)
    frame.addEventListener('load', draw)
    Promise.all([inflate(A.maps), inflate(A.mean_all_layers)]).then(([m, a]) => { maps = m; mean = a; draw() })
    draw()
  }

  // ---------- The seven real tokens ----------
  const table = $('real-action-rows')
  if (table) {
    const act = run.action
    let open = 0
    function rows() {
      table.replaceChildren(...names.map((n, k) => {
        const tr = document.createElement('tr'); tr.tabIndex = 0
        if (k === open) tr.setAttribute('aria-selected', 'true')
        const minus = v => v.replace('-', '−')
        const cells = [n, act.tokens[k], act.discretized_bin[k], minus(act.normalized[k].toFixed(4)),
          act.mask[k] ? unit(k, act.unnormalized[k]) : act.normalized[k].toFixed(3) + ' (not rescaled)',
          k < 6 ? unit(k, act.recorded_demo_action[k]) : act.recorded_demo_action[k].toFixed(1) + ' (open)']
        cells.forEach((c, i) => { const td = document.createElement(i ? 'td' : 'th'); td.textContent = String(c); tr.append(td) })
        const choose = () => { open = k; rows(); detail() }
        tr.addEventListener('click', choose); tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose() } })
        return tr
      }))
    }
    function detail() {
      const k = open, top = act.top5[k]
      $('real-action-detail').textContent = names[k] + ': the model gave token ' + act.tokens[k] + ' probability ' + (100 * top[0].p).toFixed(1) +
        '%. Runners-up: ' + top.slice(1).map(t => t.token + ' (' + (100 * t.p).toFixed(1) + '%, ' + (act.mask[k] ? unit(k, t.value) : t.normalized.toFixed(3)) + ')').join(', ') + '.'
    }
    rows(); detail()
  }

  // ---------- Measured stage timings ----------
  const bar = $('vla-time-bar')
  if (bar) {
    const t = run.timing
    const items = [['DINOv2', t.dinov2_ms, 'dino'], ['SigLIP', t.siglip_ms, 'sig'], ['Projector', t.projector_ms, 'proj'],
      ['Language-model prefill', t.llm_prefill_ms, 'pre']].concat(t.llm_decode_ms.map((ms, k) => ['Decode step ' + (k + 2), ms, 'dec']))
    items.forEach(([name, ms, kind]) => {
      const seg = document.createElement('span'); seg.className = 'vt-seg vt-' + kind; seg.style.flexGrow = String(ms)
      seg.title = name + ': ' + ms.toFixed(1) + ' ms'; bar.append(seg)
    })
    const decode = t.llm_decode_ms.reduce((a, b) => a + b, 0)
    $('vla-time-list').textContent = 'DINOv2 ' + t.dinov2_ms.toFixed(1) + ' ms · SigLIP ' + t.siglip_ms.toFixed(1) + ' ms · projector ' + t.projector_ms.toFixed(1) +
      ' ms · language-model prefill over ' + (256 + run.meta.prompt_token_count) + ' positions ' + t.llm_prefill_ms.toFixed(1) + ' ms · six cached decode steps ' +
      decode.toFixed(1) + ' ms (' + t.llm_decode_ms.map(v => v.toFixed(1)).join(', ') + ') · whole predict_action call ' + t.total_predict_action_ms.toFixed(0) + ' ms.'
    const peak = run.meta.peak_mps_driver_bytes_phase_a
    if (peak) $('vla-memory').textContent = 'Highest Metal driver allocation seen at a stage boundary: ' + (peak / 2 ** 30).toFixed(1) + ' GiB. The BF16 weights alone are ' +
      (run.meta.weights_bytes / 2 ** 30).toFixed(1) + ' GiB.'
  }
})()
