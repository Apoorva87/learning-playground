// State chapter figures: finding the block from words, triangulating two rays, and a 2-D Kalman filter.
// All numbers are analytic results of the teaching values shown on the page; nothing here is measured.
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
  const fx = (v, n = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(n)
  function surface(holder, draw) {
    const svg = el('svg', { role: 'img', class: 'sx-svg' }, holder)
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
    return { svg, render }
  }

  // ---------- 1. From "blue block" to a carry-frame reading ----------
  const pipe = $('find-pipeline')
  if (pipe) {
    const stages = [...pipe.querySelectorAll('[data-stage]')]
    // Shared synthetic camera frame, 200 × 130 drawing units.
    function frame(svg, stage) {
      el('rect', { width: 200, height: 130, rx: 6, fill: '#2a3b44' }, svg)
      el('path', { d: 'M0 70L200 58V130H0Z', fill: '#cdb995' }, svg)
      el('rect', { x: 132, y: 64, width: 46, height: 30, rx: 3, fill: 'none', stroke: '#e0a33a', 'stroke-width': 3 }, svg)
      el('ellipse', { cx: 104, cy: 82, rx: 10, ry: 6, fill: '#c98d64' }, svg)
      el('rect', { x: 101, y: 62, width: 6, height: 20, fill: '#c98d64' }, svg)
      el('path', { d: 'M152 44h14v18a7 7 0 0 1-14 0Z', fill: '#4f8fd1' }, svg) // a blue cup: a plausible distractor
      el('rect', { x: 40, y: 82, width: 22, height: 20, rx: 2, fill: '#3a78d4' }, svg)
      el('path', { d: 'M40 82l7-6h22l-7 6Z', fill: '#79a6ea' }, svg)
      el('path', { d: 'M62 82l7-6v20l-7 6Z', fill: '#2a5aa8' }, svg)
      el('path', { d: 'M76 0v60l-8 14M86 0v60l8 14', stroke: '#93a9ad', 'stroke-width': 5, fill: 'none', opacity: .55 }, svg)
      if (stage === 0) {
        el('rect', { x: 36, y: 72, width: 37, height: 34, fill: 'none', stroke: '#7fe0ce', 'stroke-width': 2.5 }, svg)
        el('rect', { x: 36, y: 58, width: 74, height: 13, fill: '#7fe0ce' }, svg)
        el('text', { x: 39, y: 68, 'font-size': 10, fill: '#123', 'font-weight': 700 }, svg, 'blue block .71')
        el('rect', { x: 148, y: 40, width: 22, height: 30, fill: 'none', stroke: '#ffd188', 'stroke-width': 2, 'stroke-dasharray': '4 3' }, svg)
        el('rect', { x: 120, y: 26, width: 52, height: 13, fill: '#ffd188' }, svg)
        el('text', { x: 123, y: 36, 'font-size': 10, fill: '#123', 'font-weight': 700 }, svg, 'blue .38')
      } else if (stage === 1) {
        el('rect', { width: 200, height: 130, rx: 6, fill: '#000', opacity: .45 }, svg)
        el('path', { d: 'M40 82l7-6h22v20l-7 6H40Z', fill: '#7fe0ce', opacity: .85 }, svg)
        for (let i = 0; i < 6; i++) el('line', { x1: 40 + i * 4.5, y1: 76, x2: 40 + i * 4.5, y2: 102, stroke: '#2a3b44', 'stroke-width': .6, opacity: .6 }, svg)
      } else if (stage === 2) {
        el('rect', { width: 200, height: 130, rx: 6, fill: '#000', opacity: .3 }, svg)
        const o = [51, 89]
        el('path', { d: 'M' + o[0] + ' ' + o[1] + 'l30 -4', stroke: '#ff7a6b', 'stroke-width': 3 }, svg)
        el('path', { d: 'M' + o[0] + ' ' + o[1] + 'l12 14', stroke: '#7fe0ce', 'stroke-width': 3 }, svg)
        el('path', { d: 'M' + o[0] + ' ' + o[1] + 'v-32', stroke: '#9cc0ff', 'stroke-width': 3 }, svg)
        el('text', { x: 84, y: 88, 'font-size': 11, fill: '#ffd1cc', 'font-weight': 700 }, svg, 'x')
        el('text', { x: 64, y: 112, 'font-size': 11, fill: '#bdf4e9', 'font-weight': 700 }, svg, 'y')
        el('text', { x: 55, y: 55, 'font-size': 11, fill: '#d6e5ff', 'font-weight': 700 }, svg, 'z')
      } else {
        el('rect', { width: 200, height: 130, rx: 6, fill: '#f3f6f1' }, svg)
        el('line', { x1: 20, y1: 70, x2: 180, y2: 70, stroke: '#9fb1aa', 'stroke-dasharray': '3 4' }, svg)
        el('circle', { cx: 100, cy: 70, r: 10, fill: '#e9c9ae', stroke: '#b47650' }, svg)
        el('rect', { x: 166, y: 58, width: 24, height: 24, rx: 2, fill: 'none', stroke: '#c9932d', 'stroke-width': 2.5 }, svg)
        el('rect', { x: 96, y: 86, width: 16, height: 16, rx: 2, fill: '#3a78d4' }, svg)
        el('path', { d: 'M20 112H124', stroke: '#1f8a77', 'stroke-width': 2.5 }, svg)
        el('path', { d: 'M124 112l-7-4v8z', fill: '#1f8a77' }, svg)
        el('text', { x: 20, y: 126, 'font-size': 11, fill: '#183b43', 'font-weight': 700 }, svg, 'x = 6.25 cm')
        el('text', { x: 20, y: 62, 'font-size': 10, fill: '#4c6d6f' }, svg, 'pickup')
        el('text', { x: 190, y: 50, 'font-size': 10, fill: '#a8661a', 'text-anchor': 'end' }, svg, 'tray')
      }
    }
    stages.forEach((card, i) => {
      const holder = card.querySelector('.find-art')
      const svg = el('svg', { viewBox: '0 0 200 130', role: 'img', 'aria-label': card.querySelector('b').textContent }, holder)
      frame(svg, i)
      card.addEventListener('click', () => select(i))
    })
    function select(i) {
      stages.forEach((c, j) => c.setAttribute('aria-pressed', String(i === j)))
      document.querySelectorAll('[data-stage-detail]').forEach((d, j) => { d.hidden = i !== j })
    }
    select(0)
  }

  // ---------- 2. Triangulation: depth from disparity and its error ----------
  const tri = $('tri-plot')
  if (tri) {
    const dIn = $('disparity'), sIn = $('pixel-error')
    const f = 600, B = 6 // px, cm
    let hoverD = null, map = null
    const { svg, render } = surface(tri, (svg, W) => {
      const d = Number(dIn.value), sd = Number(sIn.value)
      const Z = f * B / d, sZ = Z * Z * sd / (f * B)
      const narrow = W < 640
      const fs = narrow ? 11.5 : 12.5
      const gw = narrow ? W : W * .42, gh = narrow ? 200 : 300
      const H = narrow ? gh + 250 : gh
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      // Geometry panel: top view, baseline exaggerated, depth linear up to 150 cm.
      const zMax = 150, cy = gh - 52, top = 34
      const Yz = z => cy - Math.min(z, zMax) / zMax * (cy - top)
      const bx = gw / 2, half = Math.min(gw * .2, 70)
      el('text', { x: 12, y: 20, class: 'sx-title', 'font-size': fs }, svg, 'Top view · two calibrated cameras')
      const camL = bx - half, camR = bx + half
      const clipped = Z > zMax
      const px = bx, pz = Yz(Z)
      // Depth band where rays with ±σ disparity meet.
      const zNear = f * B / (d + sd), zFar = d - sd > 0 ? f * B / (d - sd) : Infinity
      el('rect', { x: bx - 26, y: Yz(zFar), width: 52, height: Math.max(2, Yz(zNear) - Yz(zFar)), fill: '#7fe0ce', opacity: .45, stroke: '#1f8a77' }, svg)
      ;[camL, camR].forEach(cx => {
        el('line', { x1: cx, y1: cy, x2: px, y2: pz, stroke: '#2f5f9a', 'stroke-width': 2 }, svg)
        el('rect', { x: cx - 14, y: cy, width: 28, height: 18, rx: 3, fill: '#183b43' }, svg)
        el('line', { x1: cx - 22, y1: cy - 10, x2: cx + 22, y2: cy - 10, stroke: '#7c8f89', 'stroke-width': 3 }, svg)
      })
      el('circle', { cx: px, cy: pz, r: 6, fill: '#3a78d4', stroke: '#1e4f99' }, svg)
      if (clipped) el('text', { x: px + 10, y: pz + 14, class: 'sx-warm', 'font-size': fs }, svg, '↑ Z = ' + Z.toFixed(0) + ' cm, off the drawing')
      el('path', { d: 'M' + camL + ' ' + (cy + 26) + 'H' + camR, stroke: '#a8661a', 'stroke-width': 2 }, svg)
      el('text', { x: bx, y: cy + 44, 'text-anchor': 'middle', class: 'sx-warm', 'font-size': fs - 1 }, svg, 'baseline B = 6 cm (drawn wider)')
      el('text', { x: bx + 32, y: Math.max(top + 12, Math.min(cy - 30, (Yz(zFar) + Yz(zNear)) / 2 + 4)), class: 'sx-value', 'font-size': fs }, svg, 'Z = ' + Z.toFixed(1) + ' ± ' + sZ.toFixed(1) + ' cm')
      // Plot panel: Z against disparity with the ±σ_Z band.
      const ox = narrow ? 50 : gw + 56, oy = narrow ? gh + 212 : gh - 40, pw = W - ox - 18, ph = narrow ? 172 : gh - 80
      const dMax = 120, zTop = 700
      const PX = v => ox + v / dMax * pw, PY = z => oy - Math.min(z, zTop) / zTop * ph
      map = { ox, pw, dMax, oy, ph }
      el('text', { x: ox - 40, y: oy - ph - 12, class: 'sx-title', 'font-size': fs }, svg, 'Depth Z (cm) against disparity d (px)')
      for (let v = 0; v <= 120; v += 20) {
        el('line', { x1: PX(v), y1: oy, x2: PX(v), y2: oy - ph, stroke: '#e0e7e1' }, svg)
        el('text', { x: PX(v), y: oy + 15, 'text-anchor': 'middle', class: 'sx-note', 'font-size': fs - 1.5 }, svg, String(v))
      }
      for (let z = 0; z <= 700; z += 100) {
        el('line', { x1: ox, y1: PY(z), x2: ox + pw, y2: PY(z), stroke: '#e0e7e1' }, svg)
        el('text', { x: ox - 6, y: PY(z) + 4, 'text-anchor': 'end', class: 'sx-note', 'font-size': fs - 1.5 }, svg, String(z))
      }
      const band = [], curve = []
      for (let v = 5.2; v <= dMax; v += .4) {
        const z = f * B / v, s = z * z * sd / (f * B)
        curve.push((curve.length ? 'L' : 'M') + PX(v).toFixed(1) + ' ' + PY(z).toFixed(1))
        band.push([PX(v), PY(z + s), PY(Math.max(0, z - s))])
      }
      el('path', { d: 'M' + band.map(b => b[0].toFixed(1) + ' ' + b[1].toFixed(1)).join('L') + 'L' + band.slice().reverse().map(b => b[0].toFixed(1) + ' ' + b[2].toFixed(1)).join('L') + 'Z', fill: '#7fe0ce', opacity: .4 }, svg)
      el('path', { d: curve.join(''), stroke: '#2f5f9a', 'stroke-width': 2.2, fill: 'none' }, svg)
      el('line', { x1: PX(d), y1: oy, x2: PX(d), y2: PY(Z), stroke: '#a8661a', 'stroke-dasharray': '3 3' }, svg)
      el('line', { x1: PX(d), y1: PY(Z + sZ), x2: PX(d), y2: PY(Math.max(0, Z - sZ)), stroke: '#1f8a77', 'stroke-width': 4 }, svg)
      el('circle', { cx: PX(d), cy: PY(Z), r: 5.5, fill: '#a8661a' }, svg)
      el('text', { x: ox + pw, y: oy + 30, 'text-anchor': 'end', class: 'sx-note', 'font-size': fs - 1 }, svg, 'disparity d (px) · shaded: ±σ_Z')
      if (hoverD != null) {
        const z = f * B / hoverD, s = z * z * sd / (f * B)
        const msg = 'd = ' + hoverD.toFixed(0) + ' px → Z = ' + z.toFixed(0) + ' ± ' + s.toFixed(1) + ' cm'
        const tx = Math.min(PX(hoverD) + 8, ox + pw - msg.length * fs * .55)
        el('line', { x1: PX(hoverD), y1: oy, x2: PX(hoverD), y2: oy - ph, stroke: '#183b43', 'stroke-dasharray': '2 3' }, svg)
        el('rect', { x: tx - 4, y: oy - ph + 4, width: msg.length * fs * .55 + 8, height: fs + 8, rx: 3, fill: '#fff', stroke: '#b9ced2' }, svg)
        el('text', { x: tx, y: oy - ph + fs + 6, class: 'sx-value', 'font-size': fs - 1 }, svg, msg)
      }
      svg.setAttribute('aria-label', 'Stereo triangulation. Disparity ' + d + ' pixels gives depth ' + Z.toFixed(1) + ' centimeters with one-sigma error ' + sZ.toFixed(1) + ' centimeters for a ' + sd + ' pixel matching error.')
      return H
    })
    function update() {
      const d = Number(dIn.value), sd = Number(sIn.value)
      const Z = f * B / d, sZ = Z * Z * sd / (f * B)
      $('disparity-read').textContent = d + ' px'
      $('pixel-error-read').textContent = sd.toFixed(1) + ' px'
      $('tri-math').innerHTML = 'Z = f B / d = 600 px × 6 cm / ' + d + ' px = <b>' + Z.toFixed(1) + ' cm</b><br>' +
        'σ<sub>Z</sub> ≈ Z² σ<sub>d</sub> / (f B) = ' + Z.toFixed(1) + '² × ' + sd.toFixed(1) + ' / 3600 = <b>' + sZ.toFixed(2) + ' cm</b> (' + (100 * sZ / Z).toFixed(1) + '% of Z)'
      render()
    }
    dIn.addEventListener('input', update)
    sIn.addEventListener('input', update)
    const pickD = (ev, set) => {
      if (!map) return
      const r = svg.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top
      if (x < map.ox || x > map.ox + map.pw || y > map.oy + 4 || y < map.oy - map.ph - 4) { if (hoverD != null) { hoverD = null; render() } return }
      const v = Math.max(6, Math.min(120, Math.round((x - map.ox) / map.pw * map.dMax)))
      if (set) { dIn.value = v; hoverD = null; update() } else { hoverD = v; render() }
    }
    svg.addEventListener('pointermove', ev => pickD(ev, false))
    svg.addEventListener('click', ev => pickD(ev, true))
    svg.addEventListener('pointerleave', () => { hoverD = null; render() })
    update()
  }

  // ---------- 3. Kalman filter on [x, v] with covariance ellipses ----------
  const kf = $('kf-plot')
  if (kf) {
    const dtIn = $('kf-dt'), rIn = $('kf-sigma'), skip = $('kf-occluded')
    const stageBtns = [...document.querySelectorAll('[data-kf-stage]')]
    let stage = 2
    const x0 = [3, 20], P0 = [[0.35, 0], [0, 25]], qx = 4, qv = 10, z = 6.25 // cm, cm/s, cm²/s, cm²/s³, cm
    const mul = (A, B) => [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]], [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]]
    const T = A => [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]
    const add = (A, B) => [[A[0][0] + B[0][0], A[0][1] + B[0][1]], [A[1][0] + B[1][0], A[1][1] + B[1][1]]]
    function compute() {
      const dt = Number(dtIn.value), R = Number(rIn.value) ** 2
      const F = [[1, dt], [0, 1]], Q = [[qx * dt, 0], [0, qv * dt]]
      const xp = [x0[0] + dt * x0[1], x0[1]]
      const Pp = add(mul(mul(F, P0), T(F)), Q)
      const S = Pp[0][0] + R, K = [Pp[0][0] / S, Pp[1][0] / S], y = z - xp[0]
      const xu = [xp[0] + K[0] * y, xp[1] + K[1] * y]
      const Pu = [[(1 - K[0]) * Pp[0][0], (1 - K[0]) * Pp[0][1]], [Pp[1][0] - K[1] * Pp[0][0], Pp[1][1] - K[1] * Pp[0][1]]]
      const aligned = Math.abs(dt - 0.1) < 1e-9
      return { dt, R, F, Q, xp, Pp, S, K, y, xu, Pu, aligned, canUpdate: aligned && !skip.checked }
    }
    function ellipse(P, k) { // k-sigma ellipse of a 2×2 covariance, returned as [a, b, angle]
      const a = P[0][0], b = P[0][1], c = P[1][1]
      const tr = (a + c) / 2, det = Math.sqrt(((a - c) / 2) ** 2 + b * b)
      const l1 = tr + det, l2 = Math.max(1e-9, tr - det)
      return [k * Math.sqrt(l1), k * Math.sqrt(l2), Math.atan2(l1 - a, b || 1e-12)]
    }
    let map = null, hover = null
    const { svg, render } = surface(kf, (svg, W) => {
      const v = compute()
      const narrow = W < 600
      const fs = narrow ? 11.5 : 12.5
      const H = narrow ? 320 : 340
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      const ox = 52, oy = H - 40, pw = W - ox - 16, ph = H - 70
      const xr = [1, 9], vr = [0, 40]
      const X = x => ox + (x - xr[0]) / (xr[1] - xr[0]) * pw, V = s => oy - (s - vr[0]) / (vr[1] - vr[0]) * ph
      const sx = pw / (xr[1] - xr[0]), sv = ph / (vr[1] - vr[0])
      map = { X, V, ox, oy, pw, ph, xr, vr }
      for (let x = 1; x <= 9; x++) {
        el('line', { x1: X(x), y1: oy, x2: X(x), y2: oy - ph, stroke: '#e0e7e1' }, svg)
        el('text', { x: X(x), y: oy + 15, 'text-anchor': 'middle', class: 'sx-note', 'font-size': fs - 1.5 }, svg, String(x))
      }
      for (let s = 0; s <= 40; s += 10) {
        el('line', { x1: ox, y1: V(s), x2: ox + pw, y2: V(s), stroke: '#e0e7e1' }, svg)
        el('text', { x: ox - 6, y: V(s) + 4, 'text-anchor': 'end', class: 'sx-note', 'font-size': fs - 1.5 }, svg, String(s))
      }
      el('text', { x: ox + pw, y: oy + 32, 'text-anchor': 'end', class: 'sx-note', 'font-size': fs - 1 }, svg, 'position x along the carry (cm)')
      el('text', { x: 12, y: 16, class: 'sx-note', 'font-size': fs - 1 }, svg, 'velocity v (cm/s)')
      // Draw an ellipse in data units; screen axes scale x and v differently.
      const drawE = (m, P, col, dash, fill, label, lx) => {
        for (const k of [2, 1]) {
          const pts = []
          const [a, b, th] = ellipse(P, k)
          for (let i = 0; i <= 64; i++) {
            const t = i / 64 * 2 * Math.PI
            const ex = a * Math.cos(t) * Math.cos(th) - b * Math.sin(t) * Math.sin(th)
            const ev = a * Math.cos(t) * Math.sin(th) + b * Math.sin(t) * Math.cos(th)
            pts.push((i ? 'L' : 'M') + X(m[0] + ex).toFixed(1) + ' ' + V(m[1] + ev).toFixed(1))
          }
          el('path', { d: pts.join('') + 'Z', fill: k === 1 ? fill : 'none', 'fill-opacity': .35, stroke: col, 'stroke-width': k === 1 ? 2.4 : 1.2, 'stroke-dasharray': dash || (k === 2 ? '4 4' : '') }, svg)
        }
        el('circle', { cx: X(m[0]), cy: V(m[1]), r: 4, fill: col }, svg)
        if (label) el('text', { x: lx != null ? lx : X(m[0]) + 8, y: V(m[1]) - 8, class: 'sx-title', 'font-size': fs - .5, fill: col }, svg, label)
      }
      // Measurement: a position-only reading is a vertical band in (x, v).
      if (stage >= 3 && v.aligned && !skip.checked) {
        const sR = Math.sqrt(v.R)
        el('rect', { x: X(z - sR), y: oy - ph, width: 2 * sR * sx, height: ph, fill: '#a8661a', opacity: .13 }, svg)
        el('line', { x1: X(z), y1: oy - ph, x2: X(z), y2: oy, stroke: '#a8661a', 'stroke-width': 2, 'stroke-dasharray': '6 4' }, svg)
        el('text', { x: X(z) + 6, y: oy - ph + 14, class: 'sx-warm', 'font-size': fs - .5 }, svg, 'camera z = 6.25 ± ' + sR.toFixed(2))
      }
      drawE(x0, P0, '#7c8f89', '3 3', '#c9d6d1', stage === 1 ? 'belief at 0.20 s' : '', null)
      if (stage >= 2) drawE(v.xp, v.Pp, '#c27a1e', '', '#f4c98c', stage === 2 || !v.canUpdate ? 'predicted at ' + (0.2 + v.dt).toFixed(2) + ' s' : '', null)
      if (stage >= 3 && v.canUpdate) drawE(v.xu, v.Pu, '#1f6f8a', '', '#8fd0e6', 'updated', null)
      if (hover) {
        const msg = 'x = ' + hover[0].toFixed(2) + ' cm, v = ' + hover[1].toFixed(1) + ' cm/s'
        el('rect', { x: ox + 6, y: oy - ph + 4, width: msg.length * fs * .55 + 10, height: fs + 8, rx: 3, fill: '#fff', stroke: '#b9ced2' }, svg)
        el('text', { x: ox + 11, y: oy - ph + fs + 6, class: 'sx-value', 'font-size': fs - 1 }, svg, msg)
      }
      svg.setAttribute('aria-label', 'Kalman filter state in position and velocity. Stage ' + stage + '. Predicted mean ' + v.xp[0].toFixed(2) + ' centimeters and ' + v.xp[1].toFixed(1) + ' centimeters per second.' + (v.canUpdate && stage >= 3 ? ' Updated mean ' + v.xu[0].toFixed(2) + ' centimeters and ' + v.xu[1].toFixed(1) + ' centimeters per second.' : ''))
      return H
    })
    const m2 = (name, A, n = 2) => '<div class="mat"><span>' + name + '</span><table><tr><td>' + fx(A[0][0], n) + '</td><td>' + fx(A[0][1], n) + '</td></tr><tr><td>' + fx(A[1][0], n) + '</td><td>' + fx(A[1][1], n) + '</td></tr></table></div>'
    const v2 = (name, a, n = 2) => '<div class="mat"><span>' + name + '</span><table><tr><td>' + fx(a[0], n) + '</td></tr><tr><td>' + fx(a[1], n) + '</td></tr></table></div>'
    function update() {
      const v = compute()
      $('kf-dt-read').textContent = v.dt.toFixed(2) + ' s'
      $('kf-sigma-read').textContent = Math.sqrt(v.R).toFixed(2) + ' cm'
      stageBtns.forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.kfStage) === stage)))
      let html = ''
      if (stage === 1) html = v2('x₀ [cm, cm/s]', x0) + m2('P₀', P0)
      if (stage >= 2) html = m2('F', v.F) + m2('Q', v.Q) + v2('x⁻ = F x₀', v.xp) + m2('P⁻ = F P₀ Fᵀ + Q', v.Pp)
      if (stage >= 3 && v.canUpdate) html = v2('x⁻', v.xp) + m2('P⁻', v.Pp) + v2('K = P⁻Hᵀ / S', v.K, 3) + v2('x⁺ = x⁻ + K (z − x⁻)', v.xu) + m2('P⁺ = (I − K H) P⁻', v.Pu)
      $('kf-mats').innerHTML = html
      let note
      if (stage === 1) note = 'At t = 0.20 s the filter believes x = 3.00 cm (σ ≈ 0.59 cm) and v = 20 cm/s (σ = 5 cm/s). Position and velocity are uncorrelated, so the ellipse is upright.'
      else if (stage === 2) note = 'Predict Δt = ' + v.dt.toFixed(2) + ' s ahead: x moves by v Δt. Velocity uncertainty leaks into position through F, so the ellipse widens along x and shears. Cross-covariance P⁻ₓᵥ = Δt P₀ᵥᵥ = ' + fx(v.Pp[0][1]) + ' links them.'
      else if (!v.aligned) note = 'The camera frame was exposed at t = 0.30 s. Predict to that instant (Δt = 0.10 s) before comparing, or the residual mixes motion with error.'
      else if (skip.checked) note = 'The wrist hides the block, so there is no update this tick. The filter keeps the prediction, and its uncertainty keeps growing with each tick.'
      else note = 'Residual z − x⁻ = ' + fx(v.y) + ' cm, S = P⁻ₓₓ + R = ' + v.S.toFixed(2) + ' cm². The camera measures only x, but the gain on v is P⁻ᵥₓ / S = ' + v.K[1].toFixed(2) + ' s⁻¹, so velocity moves by ' + fx(v.K[1] * v.y) + ' cm/s too. The ellipse shrinks along x: σₓ = ' + Math.sqrt(v.Pu[0][0]).toFixed(2) + ' cm.'
      $('kf-note').textContent = note
      render()
    }
    stageBtns.forEach(b => b.addEventListener('click', () => { stage = Number(b.dataset.kfStage); update() }))
    ;[dtIn, rIn].forEach(n => n.addEventListener('input', update))
    skip.addEventListener('change', update)
    svg.addEventListener('pointermove', ev => {
      if (!map) return
      const r = svg.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top
      if (x < map.ox || x > map.ox + map.pw || y > map.oy || y < map.oy - map.ph) { if (hover) { hover = null; render() } return }
      hover = [map.xr[0] + (x - map.ox) / map.pw * (map.xr[1] - map.xr[0]), map.vr[0] + (map.oy - y) / map.ph * (map.vr[1] - map.vr[0])]
      render()
    })
    svg.addEventListener('pointerleave', () => { hover = null; render() })
    update()
  }
})()
