// Body chapter: which contact sensor notices the slip, and how a current command becomes joint torque.
// All numbers are analytic consequences of the teaching assumptions written next to them.
(() => {
  const NS = 'http://www.w3.org/2000/svg'
  const el = (tag, attrs, parent, text) => {
    const n = document.createElementNS(NS, tag)
    for (const k in attrs) n.setAttribute(k, attrs[k])
    if (text != null) n.textContent = text
    if (parent) parent.appendChild(n)
    return n
  }
  const $ = id => document.getElementById(id)
  function surface(holder, draw) {
    const svg = el('svg', { role: 'img', class: 'bx-svg' }, holder)
    let lastW = 0
    const render = () => {
      const W = holder.clientWidth
      if (!W) return
      lastW = W
      while (svg.firstChild) svg.firstChild.remove()
      const H = draw(svg, W)
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H)
      svg.setAttribute('width', W); svg.setAttribute('height', H)
    }
    new ResizeObserver(() => { if (holder.clientWidth && holder.clientWidth !== lastW) render() }).observe(holder)
    return render
  }

  // ---------- Slip: which stream sees a block sliding in the fingers? ----------
  const slipHolder = $('slip-plot')
  if (slipHolder) {
    const slip = $('slip'), occluded = $('slip-occluded')
    const massKg = 0.02, g = 9.81 // teaching assumption: a 20 g block
    const f = 600, Z = 600         // camera focal length (px) and range (mm), same teaching values as chapter 08
    function drawSlip(svg, W) {
      const s = Number(slip.value) // mm
      const narrow = W < 560
      const fs = narrow ? 11.5 : 13
      const panelW = narrow ? W : W * 0.48
      const H = narrow ? 494 : 270
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      // Top view of the closed gripper. 2 cm block, 28 px per cm.
      const k = Math.min(28, panelW / 9.5), cx = panelW * 0.52, cy = narrow ? 128 : 140
      el('text', { x: 14, y: 24, class: 'bx-title', 'font-size': fs }, svg, 'Top view of the grasp')
      el('path', { d: 'M' + (cx - 3.2 * k) + ' 44h' + (6.4 * k) + 'm-10 -6l10 6l-10 6', stroke: '#1f8a77', 'stroke-width': 2.5, fill: 'none' }, svg)
      el('text', { x: cx, y: 38, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, 'carry direction, 20 cm/s')
      // Wrist F/T sensor sits above the fingers, centered on the wrist axis.
      el('circle', { cx, cy, r: 1.6 * k, fill: 'none', stroke: '#6f7f86', 'stroke-dasharray': '4 4' }, svg)
      el('text', { x: cx + 1.75 * k, y: cy - 1.55 * k, class: 'bx-note', 'font-size': fs - 1 }, svg, 'wrist F/T above')
      const fingerW = 3.4 * k
      ;[-1, 1].forEach(side => {
        el('rect', { x: cx - fingerW / 2, y: cy + side * 1.08 * k - (side < 0 ? 0.55 * k : 0), width: fingerW, height: 0.55 * k, fill: '#5d6f73', rx: 3 }, svg)
        el('rect', { x: cx - fingerW / 2 + 4, y: cy + side * 1.02 * k - (side < 0 ? 0.08 * k : 0), width: fingerW - 8, height: 0.08 * k + 2, fill: '#e3923d' }, svg)
      })
      const shift = -s / 10 * k // block lags opposite the carry direction
      el('rect', { x: cx - k + shift, y: cy - k, width: 2 * k, height: 2 * k, rx: 3, fill: '#3a78d4', stroke: '#1e4f99', 'stroke-width': 1.5 }, svg)
      el('line', { x1: cx, y1: cy - 1.9 * k, x2: cx, y2: cy + 1.9 * k, stroke: '#183b43', 'stroke-dasharray': '2 4' }, svg)
      if (occluded.checked) {
        // The wrist sits between the upper camera and the block at t = 0.30 s.
        el('circle', { cx: cx + .3 * k, cy: cy - .2 * k, r: 1.35 * k, fill: '#183b43', opacity: .28 }, svg)
        el('text', { x: cx, y: cy + 2.15 * k + 2 * fs + 8, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, 'shadow: the wrist blocks the upper camera')
      }
      if (s > 0) {
        el('path', { d: 'M' + cx + ' ' + (cy + 2.15 * k) + 'H' + (cx + shift), stroke: '#b23b25', 'stroke-width': 2 }, svg)
        el('text', { x: cx + shift / 2, y: cy + 2.15 * k + fs + 4, 'text-anchor': 'middle', class: 'bx-alarm', 'font-size': fs }, svg, 'slip ' + s.toFixed(1) + ' mm')
      }
      el('text', { x: cx - fingerW / 2 - 6, y: cy - 1.2 * k, 'text-anchor': 'end', class: 'bx-note', 'font-size': fs - 1 }, svg, 'finger')
      el('text', { x: cx - fingerW / 2 - 6, y: cy - 0.75 * k, 'text-anchor': 'end', class: 'bx-warm', 'font-size': fs - 1 }, svg, 'gel pad')
      // Tactile image seen by the camera inside one finger. Markers in the contact patch are dragged with the block.
      const ix = narrow ? 18 : panelW + 18, iy = narrow ? 280 : 54
      const iw = narrow ? W - 36 : W - panelW - 36, ih = narrow ? 170 : 176
      el('text', { x: ix, y: iy - 14, class: 'bx-title', 'font-size': fs }, svg, 'Tactile image inside the finger')
      el('rect', { x: ix, y: iy, width: iw, height: ih, rx: 8, fill: '#2b3a43' }, svg)
      const mmX = iw / 30 // the image spans 30 mm along the carry in this drawing
      const home = ix + iw / 2 - 10 * mmX, now = home - s * mmX
      // Ghost: where the block face touched the gel before slipping. Filled: where it touches now.
      el('rect', { x: home, y: iy + 18, width: 20 * mmX, height: ih - 36, rx: 6, fill: 'none', stroke: '#9fb3bd', 'stroke-dasharray': '5 4' }, svg)
      el('rect', { x: now, y: iy + 18, width: 20 * mmX, height: ih - 36, rx: 6, fill: '#5d7fa8', opacity: .55 }, svg)
      if (s > 0) {
        el('path', { d: 'M' + (home + 10 * mmX) + ' ' + (iy + ih / 2) + 'H' + (now + 10 * mmX + 6) + 'm8 -6l-8 6l8 6', stroke: '#ffd188', 'stroke-width': 2.5, fill: 'none' }, svg)
      }
      // Markers are printed on the gel. Inside the contact they shear toward the slip, up to ~0.5 mm, drawn ×4.
      const shear = Math.min(s, 0.5), gain = 4
      const cols = narrow ? 11 : 12, rows = 5
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const mx = ix + (c + .5) * iw / cols, my = iy + (r + .5) * ih / rows
        const inPatch = mx >= now && mx <= now + 20 * mmX
        const edge = inPatch ? Math.min(1, Math.min(mx - now, now + 20 * mmX - mx) / (3 * mmX)) : 0
        const d = -shear * edge * mmX * gain
        if (Math.abs(d) > .5) el('line', { x1: mx, y1: my, x2: mx + d, y2: my, stroke: '#ffb86b', 'stroke-width': 2.5 }, svg)
        el('circle', { cx: mx + d, cy: my, r: 3, fill: inPatch ? '#ffe0b8' : '#9fb3bd' }, svg)
      }
      const notes = narrow ? ['Dashed: contact before the slip. Shaded: now.', 'Orange: marker shear, drawn ×4.'] : ['Dashed: contact before the slip. Shaded: contact now. Orange: marker shear, drawn ×4.']
      notes.forEach((line, j) => el('text', { x: ix + 4, y: iy + ih + fs + 6 + j * (fs + 3), class: 'bx-note', 'font-size': fs - 1 }, svg, line))
      svg.setAttribute('aria-label', 'The block has slipped ' + s.toFixed(1) + ' millimeters behind the fingers. Markers on the tactile gel inside the contact patch move by the same amount.')
      return H
    }
    const renderSlip = surface(slipHolder, drawSlip)
    function updateSlip() {
      const s = Number(slip.value)
      $('slip-read').textContent = s.toFixed(1) + ' mm'
      const dTau = massKg * g * s / 1000 * 1000 // N·m → mN·m
      const camPx = s * f / Z
      const rows = {
        'sig-encoder': ['0', 'The arm stays on its reference. The slip happens after the last joint.', 'blind'],
        'sig-current': ['≈ 0', 'The payload’s weight is unchanged, so the motors need no extra torque.', 'blind'],
        'sig-ft': [s ? '|Δτ| = m g s = ' + dTau.toFixed(2) + ' mN·m' : '0', 'Force stays at the block’s weight, ' + (massKg * g).toFixed(3) + ' N. Only the lever arm changes.', s ? 'tiny' : 'quiet'],
        'sig-tactile': [s ? s.toFixed(1) + ' mm of contact motion' : '0', 'The gel images the contact patch directly, so the shift appears as marker motion.', s ? 'direct' : 'quiet'],
        'sig-camera': occluded.checked ? ['hidden', 'At t = 0.30 s the wrist blocks the upper camera’s view of the block.', 'blind'] : [s ? (camPx).toFixed(1) + ' px' : '0', 'Shift = s f / Z with f = 600 px and Z = 60 cm.', s ? 'small' : 'quiet']
      }
      for (const id in rows) {
        const row = $(id)
        if (!row) continue
        row.querySelector('.sig-value').textContent = rows[id][0]
        row.querySelector('.sig-why').textContent = rows[id][1]
        const pill = row.querySelector('.sig-pill')
        pill.textContent = rows[id][2]
        pill.dataset.level = rows[id][2]
      }
      renderSlip()
    }
    slip.addEventListener('input', updateSlip)
    occluded.addEventListener('change', updateSlip)
    updateSlip()
  }

  // ---------- Actuator chain: controller → drive current loop → motor → strain-wave gear → joint ----------
  const chainHolder = $('chain-plot')
  if (chainHolder) {
    const current = $('motor-current'), ratio = $('gear-ratio')
    const Kt = 0.025, eta = 0.7 // teaching assumptions: torque constant (N·m/A) and gear efficiency
    const jointSpeed = 90       // deg/s, roughly the shoulder rate during the 0.6 s carry
    function drawChain(svg, W) {
      const i = Number(current.value), N = Number(ratio.value)
      const tm = Kt * i, tj = eta * N * tm
      const motorRpm = jointSpeed / 360 * 60 * N
      const narrow = W < 640
      const fs = narrow ? 11.5 : 12.5
      const nodes = [
        { t: 'Joint controller', l: ['position error →', 'current command'], rate: '1 kHz', col: '#e6efe9' },
        { t: 'Drive', l: ['current loop', 'PWM to the coils'], rate: 'tens of kHz', col: '#e6edf6' },
        { t: 'Motor', l: ['τₘ = Kₜ × i', tm.toFixed(3) + ' N·m'], rate: '', col: '#f6ede3' },
        { t: 'Strain-wave gear', l: [N + ' : 1, η = ' + eta, motorRpm.toFixed(0) + ' rpm in'], rate: '', col: '#f3e9f1' },
        { t: 'Joint', l: ['τⱼ = η N τₘ', tj.toFixed(2) + ' N·m'], rate: jointSpeed + '°/s out', col: '#e9f2f2' }
      ]
      let H
      el('rect', { width: W, height: 10, fill: 'none' }, svg)
      if (!narrow) {
        H = 252
        el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
        const gap = 22, bw = (W - 32 - gap * 4) / 5, bh = 92, y = 40
        nodes.forEach((n, k) => {
          const x = 16 + k * (bw + gap)
          el('rect', { x, y, width: bw, height: bh, rx: 8, fill: n.col, stroke: '#9fb5b0' }, svg)
          el('text', { x: x + bw / 2, y: y + 22, 'text-anchor': 'middle', class: 'bx-title', 'font-size': fs + .5 }, svg, n.t)
          n.l.forEach((line, j) => el('text', { x: x + bw / 2, y: y + 46 + j * (fs + 6), 'text-anchor': 'middle', class: j ? 'bx-value' : 'bx-note', 'font-size': fs }, svg, line))
          if (k < 4) el('path', { d: 'M' + (x + bw + 3) + ' ' + (y + bh / 2) + 'h' + (gap - 8) + 'm-6 -5l6 5l-6 5', stroke: '#183b43', 'stroke-width': 1.8, fill: 'none' }, svg)
        })
        const mid = k => 16 + k * (bw + gap) + bw / 2
        // Feedback arcs: motor encoder closes the current/velocity loops inside the drive; joint sensors close the outer loop.
        const loop = (a, b, depth, label, col) => {
          const y0 = y + bh + 4, y1 = y0 + depth
          el('path', { d: 'M' + mid(b) + ' ' + y0 + 'V' + y1 + 'H' + mid(a) + 'V' + (y0 + 2) + 'm-5 8l5 -8l5 8', stroke: col, 'stroke-width': 2, fill: 'none' }, svg)
          el('text', { x: (mid(a) + mid(b)) / 2, y: y1 + 15, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - .5, fill: col }, svg, label)
        }
        loop(1, 2, 22, 'motor encoder + phase current · inner loop in the drive', '#2f5f9a')
        loop(0, 4, 62, 'joint encoder (and torque sensor) · outer loop over the bus, 1 kHz', '#1f6f5f')
        el('text', { x: 16, y: 24, class: 'bx-note', 'font-size': fs }, svg, 'One joint, from command to torque')
      } else {
        const bh = 62, gap = 18, x = 14, bw = W - 110
        H = 30 + nodes.length * (bh + gap) + 6
        el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
        el('text', { x, y: 20, class: 'bx-note', 'font-size': fs }, svg, 'One joint, from command to torque')
        nodes.forEach((n, k) => {
          const y = 30 + k * (bh + gap)
          el('rect', { x, y, width: bw, height: bh, rx: 8, fill: n.col, stroke: '#9fb5b0' }, svg)
          el('text', { x: x + 10, y: y + 20, class: 'bx-title', 'font-size': fs + .5 }, svg, n.t + (n.rate ? ' · ' + n.rate : ''))
          el('text', { x: x + 10, y: y + 38, class: 'bx-note', 'font-size': fs }, svg, n.l[0])
          el('text', { x: x + 10, y: y + 54, class: 'bx-value', 'font-size': fs }, svg, n.l[1])
          if (k < 4) el('path', { d: 'M' + (x + 30) + ' ' + (y + bh + 2) + 'v' + (gap - 5) + 'm-5 -6l5 6l5 -6', stroke: '#183b43', 'stroke-width': 1.8, fill: 'none' }, svg)
        })
        const midY = k => 30 + k * (bh + gap) + bh / 2
        const loop = (a, b, dx, label, col) => {
          const x0 = x + bw + 4, x1 = x0 + dx
          el('path', { d: 'M' + x0 + ' ' + midY(b) + 'H' + x1 + 'V' + midY(a) + 'H' + (x0 + 2) + 'm8 -5l-8 5l8 5', stroke: col, 'stroke-width': 2, fill: 'none' }, svg)
          el('text', { x: x1 + 4, y: (midY(a) + midY(b)) / 2, class: 'bx-note', 'font-size': fs - 1, fill: col }, svg, label)
        }
        loop(1, 2, 22, 'inner', '#2f5f9a')
        loop(0, 4, 52, 'outer', '#1f6f5f')
      }
      svg.setAttribute('aria-label', 'Actuator chain. A ' + i.toFixed(1) + ' ampere current gives ' + tm.toFixed(3) + ' newton meters at the motor and ' + tj.toFixed(2) + ' newton meters at the joint through a ' + N + ' to 1 strain-wave gear.')
      return H
    }
    const renderChain = surface(chainHolder, drawChain)
    function updateChain() {
      const i = Number(current.value), N = Number(ratio.value)
      $('current-read').textContent = i.toFixed(1) + ' A'
      const tm = Kt * i, tj = eta * N * tm
      $('chain-math').innerHTML = 'τ<sub>j</sub> = η × N × K<sub>t</sub> × i = ' + eta + ' × ' + N + ' × ' + Kt + ' N·m/A × ' + i.toFixed(1) + ' A = <b>' + tj.toFixed(2) + ' N·m</b><br>' +
        'Joint speed ' + jointSpeed + '°/s needs a motor speed of ' + jointSpeed + ' × ' + N + ' / 6 = <b>' + (jointSpeed / 6 * N).toFixed(0) + ' rpm</b>'
      renderChain()
    }
    current.addEventListener('input', updateChain)
    ratio.addEventListener('change', updateChain)
    updateChain()
  }
})()
