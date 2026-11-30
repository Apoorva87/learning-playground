// Control chapter figures: (1) a sampled path becomes a timed joint reference, (2) lowering the block onto a
// surface with a stiff position controller versus an impedance controller. Both are browser simulations with
// teaching parameters; nothing here is measured on hardware.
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
    const svg = el('svg', { role: 'img', class: 'cx-svg' }, holder)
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

  // ---------- 1. From Diffuser's 16 rows to q*(t) ----------
  const refHolder = $('ref-plot')
  if (refHolder) {
    const tIn = $('ref-t')
    const T = 0.6
    const pathAt = t => { const x = 20 * t, y = -2.6 * Math.sin(Math.PI * x / 12); return { x, y, b: [12 - y, x - 6] } }
    const ik = b => { const c = (b[0] ** 2 + b[1] ** 2 - 128) / 128, q2 = Math.acos(Math.max(-1, Math.min(1, c))); return [(Math.atan2(b[1], b[0]) - q2 / 2) * 180 / Math.PI, q2 * 180 / Math.PI] }
    const rows = Array.from({ length: 16 }, (_, k) => { const t = k * T / 15, p = pathAt(t); return { t, p, q: ik(p.b) } })
    // Servo setpoints: linear interpolation in joint space between neighbouring rows.
    const qAt = t => {
      const k = Math.min(14, Math.floor(t / (T / 15))), a = rows[k], b = rows[k + 1], u = (t - a.t) / (b.t - a.t)
      return { k, u, q: [a.q[0] + u * (b.q[0] - a.q[0]), a.q[1] + u * (b.q[1] - a.q[1])] }
    }
    const { render } = surface(refHolder, (svg, W) => {
      const t = Number(tIn.value)
      const narrow = W < 640, fs = narrow ? 11.5 : 12.5
      const aw = narrow ? W : W * .4, ah = narrow ? 250 : 290
      const H = narrow ? ah + 230 : ah
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      // Arm panel in the base frame.
      const span = [-2, 18, -9, 9], s = Math.min((aw - 16) / (span[1] - span[0]), (ah - 36) / (span[3] - span[2]))
      const ox = 8 + (aw - 16 - s * (span[1] - span[0])) / 2 - s * span[0], oy = 26 + s * span[3]
      const X = x => ox + s * x, Y = y => oy - s * y
      el('text', { x: 10, y: 18, class: 'cx-title', 'font-size': fs }, svg, 'Top view · base frame (cm)')
      el('circle', { cx: X(0), cy: Y(0), r: 16 * s, fill: '#e7f1ec', stroke: '#8fb3a6', 'stroke-dasharray': '5 5' }, svg)
      el('circle', { cx: X(12), cy: Y(0), r: 1.5 * s, fill: '#e9c9ae', stroke: '#b47650' }, svg)
      el('rect', { x: X(10), y: Y(8), width: 4 * s, height: 4 * s, rx: 2, fill: 'none', stroke: '#c9932d', 'stroke-width': 2.5 }, svg)
      const pts = []
      for (let i = 0; i <= 60; i++) { const p = pathAt(i / 60 * T).b; pts.push((i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)) }
      el('path', { d: pts.join(''), fill: 'none', stroke: '#1f8a77', 'stroke-width': 2.5 }, svg)
      rows.forEach(r => el('circle', { cx: X(r.p.b[0]), cy: Y(r.p.b[1]), r: 3, fill: '#fff', stroke: '#1f8a77', 'stroke-width': 1.5 }, svg))
      const { q } = qAt(t), a = q[0] * Math.PI / 180, b = (q[0] + q[1]) * Math.PI / 180
      const e = [8 * Math.cos(a), 8 * Math.sin(a)], tip = [e[0] + 8 * Math.cos(b), e[1] + 8 * Math.sin(b)]
      el('path', { d: 'M' + X(0) + ' ' + Y(0) + 'L' + X(e[0]) + ' ' + Y(e[1]), stroke: '#65796d', 'stroke-width': 7, 'stroke-linecap': 'round' }, svg)
      el('path', { d: 'M' + X(e[0]) + ' ' + Y(e[1]) + 'L' + X(tip[0]) + ' ' + Y(tip[1]), stroke: '#1e5a54', 'stroke-width': 7, 'stroke-linecap': 'round' }, svg)
      el('circle', { cx: X(0), cy: Y(0), r: 6, fill: '#35493e' }, svg)
      el('circle', { cx: X(e[0]), cy: Y(e[1]), r: 4.5, fill: '#f5eee1', stroke: '#365347', 'stroke-width': 2.5 }, svg)
      el('rect', { x: X(tip[0]) - .9 * s, y: Y(tip[1]) - .9 * s, width: 1.8 * s, height: 1.8 * s, rx: 2, fill: '#3a78d4', stroke: '#1e4f99' }, svg)
      el('text', { x: X(14.3), y: Y(6.2), class: 'cx-warm', 'font-size': fs - 1 }, svg, 'tray')
      el('text', { x: X(14.3), y: Y(-6.6), class: 'cx-note', 'font-size': fs - 1 }, svg, 'pickup')
      // Joint-reference panel.
      const px = narrow ? 46 : aw + 52, py = narrow ? ah + 196 : ah - 40, pw = W - px - 16, ph = narrow ? 168 : ah - 80
      const qMin = -70, qMax = 80
      const PX = v => px + v / T * pw, PY = v => py - (v - qMin) / (qMax - qMin) * ph
      el('text', { x: px - 36, y: py - ph - 12, class: 'cx-title', 'font-size': fs }, svg, 'Joint reference q*(t) (degrees)')
      for (let v = -60; v <= 80; v += 20) {
        el('line', { x1: px, y1: PY(v), x2: px + pw, y2: PY(v), stroke: v ? '#e0e7e1' : '#c4d1cc' }, svg)
        el('text', { x: px - 6, y: PY(v) + 4, 'text-anchor': 'end', class: 'cx-note', 'font-size': fs - 1.5 }, svg, String(v))
      }
      for (let v = 0; v <= 6; v++) el('text', { x: PX(v / 10), y: py + 15, 'text-anchor': 'middle', class: 'cx-note', 'font-size': fs - 1.5 }, svg, (v / 10).toFixed(1))
      el('text', { x: px + pw, y: py + 30, 'text-anchor': 'end', class: 'cx-note', 'font-size': fs - 1 }, svg, 'time since the carry began (s)')
      ;[[0, '#a8661a', 'q₁*'], [1, '#1f6f8a', 'q₂*']].forEach(([j, col, name]) => {
        el('path', { d: rows.map((r, i) => (i ? 'L' : 'M') + PX(r.t).toFixed(1) + ' ' + PY(r.q[j]).toFixed(1)).join(''), fill: 'none', stroke: col, 'stroke-width': 2.2 }, svg)
        rows.forEach(r => el('circle', { cx: PX(r.t), cy: PY(r.q[j]), r: 3, fill: '#fff', stroke: col, 'stroke-width': 1.5 }, svg))
        el('text', { x: PX(T) - 4, y: PY(rows[15].q[j]) + (j ? -8 : 16), 'text-anchor': 'end', class: 'cx-title', 'font-size': fs, fill: col }, svg, name)
      })
      el('line', { x1: PX(t), y1: py, x2: PX(t), y2: py - ph, stroke: '#b23b25', 'stroke-width': 1.8 }, svg)
      ;[0, 1].forEach(j => el('circle', { cx: PX(t), cy: PY(q[j]), r: 4.5, fill: '#b23b25' }, svg))
      svg.setAttribute('aria-label', 'Joint reference at t = ' + t.toFixed(3) + ' seconds: q1 ' + q[0].toFixed(1) + ' degrees, q2 ' + q[1].toFixed(1) + ' degrees.')
      return H
    })
    function update() {
      const t = Number(tIn.value), { k, u, q } = qAt(t), p = pathAt(t)
      $('ref-t-read').textContent = t.toFixed(3) + ' s'
      $('ref-math').innerHTML = 'Rows ' + k + ' → ' + (k + 1) + ' (' + (rows[k].t * 1000).toFixed(0) + ' → ' + (rows[k + 1].t * 1000).toFixed(0) + ' ms), u = ' + u.toFixed(3) + '<br>' +
        'q*(t) = (1 − u) q[' + k + '] + u q[' + (k + 1) + '] = (<b>' + fx(q[0], 2) + '°</b>, <b>' + fx(q[1], 2) + '°</b>)<br>' +
        'The block’s carry position is (' + fx(p.x, 2) + ', ' + fx(p.y, 2) + ') cm. ' + Math.round((rows[k + 1].t - rows[k].t) * 1000) + ' servo ticks fall between these two rows.'
      render()
    }
    tIn.addEventListener('input', update)
    update()
  }

  // ---------- 2. Lowering into the tray: stiff position control versus impedance ----------
  const cHolder = $('contact-plot')
  if (cHolder) {
    const kIn = $('imp-k'), zIn = $('imp-zeta'), offIn = $('floor-offset'), kind = $('contact-kind')
    const m = 1.0, kEnv = 5e4, bEnv = 50, dist = 0.3 // kg, N/m, N·s/m, N of unmodeled load
    const Tend = 1.2, dt = 1e-4, ctrlEvery = 10   // physics at 10 kHz, controller at 1 kHz
    const start = 0.02, target = -0.003, speed = 0.04 // m, m, m/s
    const ref = t => Math.max(target, start - speed * t)
    const refV = t => (start - speed * t > target ? -speed : 0)
    function simulate(K, D, surfaceAt) {
      let z = start, v = 0, u = 0
      const out = []
      for (let i = 0, n = Math.round(Tend / dt); i <= n; i++) {
        const t = i * dt
        if (i % ctrlEvery === 0) u = K * (ref(t) - z) + D * (refV(t) - v) // gravity is compensated separately
        const pen = surfaceAt - z
        const fEnv = pen > 0 ? Math.max(0, kEnv * pen - bEnv * v) : 0
        const a = (u - dist + fEnv) / m
        v += a * dt; z += v * dt
        if (i % 20 === 0) out.push([t, z, fEnv])
      }
      return out
    }
    let cache = null, hoverT = null, map = null
    function runs() {
      const K = Number(kIn.value), zeta = Number(zIn.value), off = Number(offIn.value) / 100
      const key = [K, zeta, off].join()
      if (cache && cache.key === key) return cache
      const Ks = 2e4, Ds = 2 * 0.7 * Math.sqrt(Ks * m)
      const D = 2 * zeta * Math.sqrt(K * m)
      cache = { key, K, D, Ks, Ds, off, stiff: simulate(Ks, Ds, off), imp: simulate(K, D, off) }
      return cache
    }
    const { svg, render } = surface(cHolder, (svg, W) => {
      const r = runs(), wall = kind.value === 'wall'
      const narrow = W < 600, fs = narrow ? 11.5 : 12.5
      const H = narrow ? 420 : 400
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      const ox = 52, pw = W - ox - 18
      const top1 = 30, h1 = narrow ? 150 : 145, top2 = top1 + h1 + 58, h2 = narrow ? 140 : 135
      const X = t => ox + t / Tend * pw
      map = { ox, pw }
      // Panel 1: position (cm).
      const zLo = -1.2, zHi = 2.2, Z = v => top1 + (zHi - v) / (zHi - zLo) * h1
      el('text', { x: 10, y: 18, class: 'cx-title', 'font-size': fs }, svg, wall ? 'Gripper position toward the wall (cm)' : 'Gripper height above the believed tray floor (cm)')
      for (let v = -1; v <= 2; v++) {
        el('line', { x1: ox, y1: Z(v), x2: ox + pw, y2: Z(v), stroke: '#e0e7e1' }, svg)
        el('text', { x: ox - 6, y: Z(v) + 4, 'text-anchor': 'end', class: 'cx-note', 'font-size': fs - 1.5 }, svg, fx(v, 0))
      }
      el('rect', { x: ox, y: Z(r.off * 100), width: pw, height: Math.max(0, Z(zLo) - Z(r.off * 100)), fill: '#e9d3b8', opacity: .55 }, svg)
      el('line', { x1: ox, y1: Z(r.off * 100), x2: ox + pw, y2: Z(r.off * 100), stroke: '#9a6a3a', 'stroke-width': 2 }, svg)
      el('text', { x: ox + pw - 4, y: Z(r.off * 100) - 6, 'text-anchor': 'end', class: 'cx-warm', 'font-size': fs - 1 }, svg, (wall ? 'actual wall' : 'actual tray floor') + ' at ' + fx(r.off * 100, 1) + ' cm')
      el('line', { x1: ox, y1: Z(0), x2: ox + pw, y2: Z(0), stroke: '#7c8f89', 'stroke-dasharray': '2 4' }, svg)
      const refPts = []
      for (let i = 0; i <= 120; i++) { const t = i / 120 * Tend; refPts.push((i ? 'L' : 'M') + X(t).toFixed(1) + ' ' + Z(ref(t) * 100).toFixed(1)) }
      el('path', { d: refPts.join(''), stroke: '#183b43', 'stroke-dasharray': '6 4', 'stroke-width': 1.5, fill: 'none' }, svg)
      const line = (data, j, col, scale, P) => el('path', { d: data.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + P(p[j] * scale).toFixed(1)).join(''), stroke: col, 'stroke-width': 2.3, fill: 'none' }, svg)
      line(r.stiff, 1, '#c2571e', 100, Z)
      line(r.imp, 1, '#1f6f8a', 100, Z)
      // Panel 2: contact force (N).
      const fMax = Math.max(5, ...r.stiff.map(p => p[2]), ...r.imp.map(p => p[2])) * 1.08
      const F = v => top2 + h2 - Math.min(v, fMax) / fMax * h2
      el('text', { x: 10, y: top2 - 12, class: 'cx-title', 'font-size': fs }, svg, 'Contact force (N)')
      const step = fMax > 60 ? 25 : fMax > 25 ? 10 : fMax > 10 ? 5 : 1
      for (let v = 0; v <= fMax; v += step) {
        el('line', { x1: ox, y1: F(v), x2: ox + pw, y2: F(v), stroke: '#e0e7e1' }, svg)
        el('text', { x: ox - 6, y: F(v) + 4, 'text-anchor': 'end', class: 'cx-note', 'font-size': fs - 1.5 }, svg, String(v))
      }
      el('line', { x1: ox, y1: F(10), x2: ox + pw, y2: F(10), stroke: '#b23b25', 'stroke-dasharray': '5 4' }, svg)
      el('text', { x: ox + 4, y: F(10) - 4, class: 'cx-alarm', 'font-size': fs - 1.5 }, svg, 'illustrative limit 10 N')
      line(r.stiff, 2, '#c2571e', 1, F)
      line(r.imp, 2, '#1f6f8a', 1, F)
      for (let v = 0; v <= 12; v += 2) el('text', { x: X(v / 10), y: top2 + h2 + 15, 'text-anchor': 'middle', class: 'cx-note', 'font-size': fs - 1.5 }, svg, (v / 10).toFixed(1))
      el('text', { x: ox + pw, y: top2 + h2 + 31, 'text-anchor': 'end', class: 'cx-note', 'font-size': fs - 1 }, svg, 'time (s)')
      // Legend.
      const lg = [['#c2571e', 'stiff position control'], ['#1f6f8a', 'impedance'], ['#183b43', 'reference']]
      let lx = narrow ? 10 : ox + pw - 420
      const ly = top1 + h1 + 30
      lg.forEach(([col, name], i) => {
        el('line', { x1: lx, y1: ly - 4, x2: lx + 20, y2: ly - 4, stroke: col, 'stroke-width': 2.5, 'stroke-dasharray': i === 2 ? '6 4' : '' }, svg)
        el('text', { x: lx + 25, y: ly, class: 'cx-note', 'font-size': fs - 1 }, svg, name)
        lx += 25 + name.length * (fs - 1) * .56 + 16
      })
      if (hoverT != null) {
        const i = Math.min(r.stiff.length - 1, Math.round(hoverT / (20 * dt)))
        const s = r.stiff[i], q = r.imp[i]
        el('line', { x1: X(s[0]), y1: top1, x2: X(s[0]), y2: top2 + h2, stroke: '#183b43', 'stroke-dasharray': '2 3' }, svg)
        const msg = 't = ' + s[0].toFixed(3) + ' s · stiff ' + fx(s[1] * 100) + ' cm, ' + s[2].toFixed(1) + ' N · impedance ' + fx(q[1] * 100) + ' cm, ' + q[2].toFixed(2) + ' N'
        const wpx = msg.length * (fs - 1.5) * .55 + 10
        const bx = Math.max(4, Math.min(X(s[0]) - wpx / 2, W - wpx - 4))
        el('rect', { x: bx, y: top2 - 34, width: wpx, height: fs + 8, rx: 3, fill: '#fff', stroke: '#b9ced2' }, svg)
        el('text', { x: bx + 5, y: top2 - 34 + fs + 2, class: 'cx-value', 'font-size': fs - 1.5 }, svg, msg)
      }
      svg.setAttribute('aria-label', 'Simulated lowering onto a surface ' + fx(r.off * 100, 1) + ' centimeters above the believed height. Peak contact force: stiff controller ' + Math.max(...r.stiff.map(p => p[2])).toFixed(1) + ' newtons, impedance controller ' + Math.max(...r.imp.map(p => p[2])).toFixed(2) + ' newtons.')
      return H
    })
    function update() {
      const r = runs(), wall = kind.value === 'wall'
      $('imp-k-read').textContent = r.K + ' N/m'
      $('imp-zeta-read').textContent = Number(zIn.value).toFixed(2) + ' → D = ' + r.D.toFixed(1) + ' N·s/m'
      $('floor-offset-read').textContent = fx(Number(offIn.value), 1) + ' cm'
      const peak = d => Math.max(...d.map(p => p[2]))
      const last = d => d[d.length - 1][2]
      const free = d => d.find(p => p[0] >= 0.2)
      const errS = (ref(0.2) - free(r.stiff)[1]) * 1000, errI = (ref(0.2) - free(r.imp)[1]) * 1000
      $('contact-table').innerHTML = '<tr><th></th><th>Stiff position</th><th>Impedance</th></tr>' +
        '<tr><td>Stiffness K</td><td>20,000 N/m</td><td>' + r.K + ' N/m</td></tr>' +
        '<tr><td>Tracking error in free motion (t = 0.2 s)</td><td>' + errS.toFixed(2) + ' mm</td><td>' + errI.toFixed(2) + ' mm</td></tr>' +
        '<tr><td>Peak contact force</td><td>' + peak(r.stiff).toFixed(1) + ' N</td><td>' + peak(r.imp).toFixed(2) + ' N</td></tr>' +
        '<tr><td>Force when settled (t = 1.2 s)</td><td>' + last(r.stiff).toFixed(1) + ' N</td><td>' + last(r.imp).toFixed(2) + ' N</td></tr>'
      $('contact-floor-label').textContent = wall ? 'Wall is closer than believed by' : 'Tray floor is higher than believed by'
      render()
    }
    ;[kIn, zIn, offIn].forEach(n => n.addEventListener('input', update))
    kind.addEventListener('change', update)
    svg.addEventListener('pointermove', ev => {
      if (!map) return
      const b = svg.getBoundingClientRect(), x = ev.clientX - b.left
      hoverT = x < map.ox || x > map.ox + map.pw ? null : (x - map.ox) / map.pw * Tend
      render()
    })
    svg.addEventListener('pointerleave', () => { hoverT = null; render() })
    update()
  }
})()
