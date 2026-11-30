// Body chapter: a shared time axis around t = 0.30 s, and how PTP puts two clocks on one timeline.
// Rates are example configurations (see the cited sources on the page). Phases and latencies are teaching assumptions.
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
  const minus = v => (v < 0 ? '−' : '') + Math.abs(v)
  const fx = (v, n) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(n)

  // Course arm along the carry: x = 20 t cm, detour y = −2.6 sin(π x / 12) in the carry frame.
  // Base frame = (12 − y, x − 6). Joint angles from inverse kinematics on the q₂ > 0 branch.
  function jointsAt(t) {
    const x = 20 * t, y = -2.6 * Math.sin(Math.PI * x / 12)
    const bx = 12 - y, by = x - 6
    const c = (bx * bx + by * by - 128) / 128
    const q2 = Math.acos(Math.max(-1, Math.min(1, c)))
    const q1 = Math.atan2(by, bx) - q2 / 2
    return { q1: q1 * 180 / Math.PI, q2: q2 * 180 / Math.PI, p: [bx, by] }
  }

  const timeline = $('timeline-plot')
  if (timeline) {
    const slider = $('instant')
    const T0 = 0.25, T1 = 0.35
    const ms = 1e-3
    // Each stream: capture times, the instant data are usable on the host, and how to draw a sample.
    const streams = [
      { id: 'policy', name: 'Policy decision', short: 'Policy · 10 Hz', rate: '10 Hz', color: '#a8661a',
        samples: () => [0.2, 0.3, 0.4].map(c => ({ c, a: c })), kind: 'tick' },
      { id: 'camera', name: 'RGB camera', short: 'Camera · 30 Hz', rate: '30 frames/s', color: '#2f5f9a',
        samples: () => [5, 6, 7, 8, 9, 10, 11].map(k => ({ c: k / 30, a: k / 30 + 6 * ms, exp: 4 * ms })), kind: 'frame' },
      { id: 'ft', name: 'Wrist force/torque', short: 'F/T · 1 kHz', rate: '1 kHz', color: '#8a4d8f',
        samples: () => range(200, 360).map(k => ({ c: k * ms, a: (k + 1) * ms })), kind: 'dense' },
      { id: 'enc', name: 'Joint encoders', short: 'Encoders · 1 kHz', rate: '1 kHz', color: '#1f6f5f',
        samples: () => range(200, 360).map(k => ({ c: (k + .4) * ms, a: (k + 1) * ms })), kind: 'dense' },
      { id: 'imu', name: 'Wrist IMU', short: 'IMU · 200 Hz', rate: '200 Hz', color: '#58707a',
        samples: () => range(48, 72).map(k => ({ c: (5 * k + 1.2) * ms, a: (5 * k + 1.5) * ms })), kind: 'dot' },
      { id: 'lidar', name: 'Lidar (vehicle)', short: 'Lidar · 20 Hz', rate: '20 scans/s', color: '#6b7d2c', adas: true,
        samples: () => [3, 4, 5, 6, 7].map(k => ({ c: k * .05, end: (k + 1) * .05, a: (k + 1) * .05 + 2 * ms })), kind: 'scan' },
      { id: 'radar', name: 'Radar (vehicle)', short: 'Radar · 20 Hz', rate: '20 frames/s', color: '#9a3f2b', adas: true,
        samples: () => [3, 4, 5, 6, 7].map(k => ({ c: k * .05, chirp: 10 * ms, a: k * .05 + 25 * ms })), kind: 'frame' }
    ]
    function range(a, b) { const r = []; for (let k = a; k < b; k++) r.push(k); return r }
    streams.forEach(s => { s.list = s.samples() })
    const latest = (s, t) => s.list.filter(x => x.a <= t + 1e-9).pop()
    let map = null
    const svg = el('svg', { role: 'img', class: 'bx-svg tl-svg' }, timeline)
    function draw() {
      const W = timeline.clientWidth
      if (!W) return
      const t = Number(slider.value)
      const narrow = W < 600
      const fs = narrow ? 11.5 : 12.5
      const left = narrow ? 106 : 168, right = narrow ? 10 : 22, rowH = narrow ? 40 : 38, top = 26
      const H = top + streams.length * rowH + 44
      const X = v => left + (v - T0) / (T1 - T0) * (W - left - right)
      map = { left, right, W }
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('width', W); svg.setAttribute('height', H)
      while (svg.firstChild) svg.firstChild.remove()
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      for (let v = 250; v <= 350; v += 10) {
        const major = v % 50 === 0
        el('line', { x1: X(v * ms), y1: top - 6, x2: X(v * ms), y2: top + streams.length * rowH, stroke: major ? '#c4d1cc' : '#e2e9e4' }, svg)
        if (major || !narrow) el('text', { x: X(v * ms), y: top + streams.length * rowH + 16, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, (v / 1000).toFixed(narrow ? 2 : 2))
      }
      el('text', { x: W - right, y: top + streams.length * rowH + 34, 'text-anchor': 'end', class: 'bx-note', 'font-size': fs - 1 }, svg, 'time on the shared clock (s)')
      streams.forEach((s, i) => {
        const y = top + i * rowH, mid = y + rowH / 2
        if (s.adas && !streams[i - 1].adas) el('line', { x1: 8, y1: y, x2: W - 8, y2: y, stroke: '#9fb1aa', 'stroke-dasharray': '4 4' }, svg)
        const last = latest(s, t)
        el('text', { x: 8, y: mid - 3, class: 'bx-title', 'font-size': narrow ? fs - 1 : fs, fill: s.color }, svg, narrow ? s.short : s.name)
        const age = last ? (t - last.c) / ms : NaN
        el('text', { x: 8, y: mid + fs + 1, class: 'bx-note', 'font-size': fs - 1 }, svg, (narrow ? '' : s.rate + ' · ') + 'age ' + (isNaN(age) ? '—' : age.toFixed(age < 10 ? 1 : 0) + ' ms'))
        el('line', { x1: X(T0), y1: mid, x2: X(T1), y2: mid, stroke: '#dbe4df' }, svg)
        const clip = v => Math.max(X(T0), Math.min(X(T1), X(v)))
        for (const sm of s.list) {
          if (sm.a < T0 - .06 || sm.c > T1) continue
          const isLast = sm === last
          const col = isLast ? s.color : '#a9b8b4'
          if (s.kind === 'tick') {
            if (sm.c < T0 || sm.c > T1) continue
            el('path', { d: 'M' + X(sm.c) + ' ' + (mid - 11) + 'v22', stroke: col, 'stroke-width': 3 }, svg)
            el('path', { d: 'M' + (X(sm.c) - 5) + ' ' + (mid - 15) + 'h10l-5 6z', fill: col }, svg)
          } else if (s.kind === 'dense') {
            if (sm.c < T0 || sm.c > T1) continue
            el('line', { x1: X(sm.c), y1: mid - (isLast ? 10 : 6), x2: X(sm.c), y2: mid + (isLast ? 10 : 6), stroke: col, 'stroke-width': isLast ? 2.5 : 1 }, svg)
          } else if (s.kind === 'dot') {
            if (sm.c < T0 || sm.c > T1) continue
            el('circle', { cx: X(sm.c), cy: mid, r: isLast ? 5 : 3, fill: col }, svg)
          } else if (s.kind === 'frame') {
            const w = sm.exp || sm.chirp
            const x0 = s.id === 'camera' ? sm.c - w / 2 : sm.c
            if (x0 + w >= T0 && x0 <= T1) el('rect', { x: clip(x0), y: mid - 8, width: Math.max(2, clip(x0 + w) - clip(x0)), height: 16, fill: col, rx: 2, opacity: isLast ? 1 : .75 }, svg)
            if (sm.a >= T0 && sm.a <= T1) {
              el('line', { x1: clip(x0 + w), y1: mid, x2: X(sm.a), y2: mid, stroke: col, 'stroke-dasharray': '2 3', 'stroke-width': 1.5 }, svg)
              el('path', { d: 'M' + X(sm.a) + ' ' + (mid - 6) + 'l6 6l-6 6l-6 -6z', fill: isLast ? s.color : '#ffffff', stroke: col, 'stroke-width': 1.5 }, svg)
            }
          } else if (s.kind === 'scan') {
            if (sm.end >= T0 && sm.c <= T1) {
              el('rect', { x: clip(sm.c), y: mid - 7, width: clip(sm.end) - clip(sm.c), height: 14, fill: col, opacity: isLast ? .85 : .3 }, svg)
              for (let k = 0; k < 10; k++) { const v = sm.c + k * .005; if (v >= T0 && v <= T1) el('line', { x1: X(v), y1: mid - 7, x2: X(v), y2: mid + 7, stroke: '#f3f6f1', 'stroke-width': 1 }, svg) }
            }
            if (sm.a >= T0 && sm.a <= T1) el('path', { d: 'M' + X(sm.a) + ' ' + (mid - 6) + 'l6 6l-6 6l-6 -6z', fill: isLast ? s.color : '#ffffff', stroke: col, 'stroke-width': 1.5 }, svg)
          }
        }
      })
      // The instant being inspected.
      el('line', { x1: X(t), y1: top - 10, x2: X(t), y2: top + streams.length * rowH, stroke: '#b23b25', 'stroke-width': 2 }, svg)
      el('text', { x: Math.min(Math.max(X(t), left + 30), W - 34), y: 15, 'text-anchor': 'middle', class: 'bx-alarm', 'font-size': fs }, svg, 't = ' + t.toFixed(4) + ' s')
      svg.setAttribute('aria-label', 'Multi-rate timeline from 0.25 to 0.35 seconds. Inspected instant ' + t.toFixed(4) + ' seconds. ' + streams.map(s => { const l = latest(s, t); return s.name + ' latest sample ' + (l ? ((t - l.c) / ms).toFixed(1) + ' ms old' : 'none') }).join('. ') + '.')
    }
    function readouts() {
      const t = Number(slider.value)
      $('instant-read').textContent = t.toFixed(4) + ' s'
      const cam = latest(streams[1], t), pol = latest(streams[0], t)
      const enc = streams[3].list
      const m = cam.c
      const i = enc.findIndex(x => x.c > m)
      const a = enc[i - 1], b = enc[i]
      const alpha = (m - a.c) / (b.c - a.c)
      const qa = jointsAt(a.c).q1, qb = jointsAt(b.c).q1, qm = (1 - alpha) * qa + alpha * qb
      const qArrive = jointsAt(cam.a).q1
      const pm = jointsAt(m).p, pa = jointsAt(cam.a).p
      const err = Math.hypot(pa[0] - pm[0], pa[1] - pm[1]) * 10
      $('interp').innerHTML = 'Latest frame in memory: exposure midpoint t<sub>m</sub> = ' + m.toFixed(4) + ' s, ' + ((t - m) / ms).toFixed(1) + ' ms ago.<br>' +
        'Encoder samples around it: q₁(' + a.c.toFixed(4) + ') = ' + fx(qa, 3) + '°, q₁(' + b.c.toFixed(4) + ') = ' + fx(qb, 3) + '°<br>' +
        'α = (t<sub>m</sub> − ' + a.c.toFixed(4) + ') / 0.0010 = ' + alpha.toFixed(2) + ' → q₁(t<sub>m</sub>) = (1 − α)q₁(a) + α q₁(b) = <b>' + fx(qm, 3) + '°</b><br>' +
        'Using the sample at the frame’s arrival (' + cam.a.toFixed(4) + ' s) instead gives ' + fx(qArrive, 3) + '°, which misplaces the gripper by <b>' + err.toFixed(1) + ' mm</b>.'
      const usable = streams[1].list.filter(x => x.a <= pol.c).pop()
      $('policy-frame').textContent = 'The decision at ' + pol.c.toFixed(2) + ' s could use only the frame exposed at ' + usable.c.toFixed(4) + ' s, ' + ((pol.c - usable.c) / ms).toFixed(1) + ' ms earlier. The frame exposed at ' + (Math.round(pol.c * 30) / 30).toFixed(4) + ' s reaches memory 6 ms after its midpoint.'
      draw()
    }
    slider.addEventListener('input', readouts)
    const pick = ev => {
      if (!map) return
      const r = svg.getBoundingClientRect(), x = ev.clientX - r.left
      if (x < map.left - 4) return
      const v = T0 + (x - map.left) / (map.W - map.left - map.right) * (T1 - T0)
      slider.value = Math.max(T0, Math.min(T1, Math.round(v / 0.0005) * 0.0005)).toFixed(4)
      readouts()
    }
    let dragging = false
    svg.addEventListener('pointerdown', ev => { dragging = true; svg.setPointerCapture(ev.pointerId); pick(ev) })
    svg.addEventListener('pointermove', ev => { if (dragging) pick(ev) })
    svg.addEventListener('pointerup', () => { dragging = false })
    let lastW = 0
    new ResizeObserver(() => { if (timeline.clientWidth && timeline.clientWidth !== lastW) { lastW = timeline.clientWidth; draw() } }).observe(timeline)
    readouts()
  }

  // ---------- PTP: four timestamps estimate offset and path delay ----------
  const ptp = $('ptp-plot')
  if (ptp) {
    const offIn = $('ptp-offset'), delayIn = $('ptp-delay'), asymIn = $('ptp-asym')
    const svg = el('svg', { role: 'img', class: 'bx-svg' }, ptp)
    function compute() {
      const theta = Number(offIn.value), d = Number(delayIn.value), asym = Number(asymIn.value)
      const dms = d + asym / 2, dsm = d - asym / 2
      const t1 = 1000, t2 = t1 + dms + theta, t3 = t2 + 150, t4 = t3 - theta + dsm
      const offset = ((t2 - t1) - (t4 - t3)) / 2, delay = ((t2 - t1) + (t4 - t3)) / 2
      return { theta, d, asym, dms, dsm, t1, t2, t3, t4, offset, delay }
    }
    function draw() {
      const W = ptp.clientWidth
      if (!W) return
      const v = compute()
      const narrow = W < 560
      const fs = narrow ? 11.5 : 12.5
      const H = 300
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('width', W); svg.setAttribute('height', H)
      while (svg.firstChild) svg.firstChild.remove()
      el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
      const xm = narrow ? 52 : W * .26, xs = narrow ? W - 52 : W * .74
      const top = 54, span = 330 // microseconds of true time shown
      const Y = trueUs => top + (trueUs - 960) / span * (H - top - 26)
      el('text', { x: xm, y: 20, 'text-anchor': 'middle', class: 'bx-title', 'font-size': fs }, svg, 'Grandmaster')
      el('text', { x: xm, y: 36, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, 'controller clock')
      el('text', { x: xs, y: 20, 'text-anchor': 'middle', class: 'bx-title', 'font-size': fs }, svg, 'Camera')
      el('text', { x: xs, y: 36, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, 'its own clock')
      ;[xm, xs].forEach(x => el('line', { x1: x, y1: top - 6, x2: x, y2: H - 18, stroke: '#7c8f89', 'stroke-width': 2 }, svg))
      // Clock ticks: the camera's tick labels are its own readings, shifted by the true offset θ.
      for (let u = 975; u <= 1275; u += 50) {
        el('line', { x1: xm - 5, y1: Y(u), x2: xm, y2: Y(u), stroke: '#7c8f89' }, svg)
        el('text', { x: xm - 8, y: Y(u) + 4, 'text-anchor': 'end', class: 'bx-note', 'font-size': fs - 2 }, svg, String(u))
      }
      for (let u = 1000; u <= 1300; u += 50) {
        const trueU = u - v.theta
        if (trueU < 960 || trueU > 960 + span) continue
        el('line', { x1: xs, y1: Y(trueU), x2: xs + 5, y2: Y(trueU), stroke: '#7c8f89' }, svg)
        el('text', { x: xs + 8, y: Y(trueU) + 4, class: 'bx-note', 'font-size': fs - 2 }, svg, String(u))
      }
      const arrow = (x1, y1, x2, y2, col, label, side) => {
        el('line', { x1, y1, x2, y2, stroke: col, 'stroke-width': 2.2 }, svg)
        const a = Math.atan2(y2 - y1, x2 - x1)
        el('path', { d: 'M' + x2 + ' ' + y2 + 'l' + (-9 * Math.cos(a - .4)) + ' ' + (-9 * Math.sin(a - .4)) + 'm' + (9 * Math.cos(a - .4)) + ' ' + (9 * Math.sin(a - .4)) + 'l' + (-9 * Math.cos(a + .4)) + ' ' + (-9 * Math.sin(a + .4)), stroke: col, 'stroke-width': 2.2, fill: 'none' }, svg)
        el('text', { x: (x1 + x2) / 2, y: (y1 + y2) / 2 + side, 'text-anchor': 'middle', class: 'bx-title', 'font-size': fs - 1, fill: col }, svg, label)
      }
      const trueT2 = v.t1 + v.dms, trueT3 = v.t3 - v.theta, trueT4 = trueT3 + v.dsm
      arrow(xm, Y(v.t1), xs, Y(trueT2), '#2f5f9a', 'Sync', -8)
      arrow(xs, Y(trueT3), xm, Y(trueT4), '#a8661a', 'Delay_Req', -8)
      const stamp = (x, y, label, anchor, dy) => {
        el('circle', { cx: x, cy: y, r: 4, fill: '#183b43' }, svg)
        el('text', { x: x + (anchor === 'end' ? -8 : 8), y: y + dy, 'text-anchor': anchor, class: 'bx-value', 'font-size': fs - 1 }, svg, label)
      }
      // Labels sit between the two clocks, on the side the message arrow leaves free.
      stamp(xm, Y(v.t1), 't₁ = ' + v.t1.toFixed(0), 'start', 18)
      stamp(xs, Y(trueT2), 't₂ = ' + v.t2.toFixed(0), 'end', 18)
      stamp(xs, Y(trueT3), 't₃ = ' + v.t3.toFixed(0), 'end', -9)
      stamp(xm, Y(trueT4), 't₄ = ' + v.t4.toFixed(0), 'start', 18)
      el('text', { x: W / 2, y: H - 4, 'text-anchor': 'middle', class: 'bx-note', 'font-size': fs - 1 }, svg, 'true time runs downward · timestamps in µs')
      svg.setAttribute('aria-label', 'Precision Time Protocol exchange. True offset ' + v.theta + ' microseconds. Estimated offset ' + v.offset.toFixed(1) + ' microseconds.')
    }
    function update() {
      const v = compute()
      $('ptp-offset-read').textContent = minus(v.theta) + ' µs'
      $('ptp-delay-read').textContent = v.d + ' µs'
      $('ptp-asym-read').textContent = minus(v.asym) + ' µs'
      const err = v.offset - v.theta
      $('ptp-math').innerHTML = 'offset = [(t₂ − t₁) − (t₄ − t₃)] / 2 = [' + minus(v.t2 - v.t1) + ' − ' + minus(v.t4 - v.t3) + '] / 2 = <b>' + fx(v.offset, 1) + ' µs</b><br>' +
        'delay = [(t₂ − t₁) + (t₄ − t₃)] / 2 = <b>' + fx(v.delay, 1) + ' µs</b><br>' +
        (Math.abs(err) < .05 ? 'The estimate equals the true offset. Symmetric paths cancel.' : 'Error = (forward − reverse delay) / 2 = <b>' + fx(err, 1) + ' µs</b>. PTP cannot see path asymmetry.')
      draw()
    }
    ;[offIn, delayIn, asymIn].forEach(n => n.addEventListener('input', update))
    let lastW = 0
    new ResizeObserver(() => { if (ptp.clientWidth && ptp.clientWidth !== lastW) { lastW = ptp.clientWidth; draw() } }).observe(ptp)
    update()
  }
})()
