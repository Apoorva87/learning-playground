// Forward kinematics of the course arm: two 8 cm links, shoulder at the base-frame origin.
// Geometry matches scene.js. Everything here is analytic; no measured data.
(() => {
  const holder = document.getElementById('fk-plot')
  const q1In = document.getElementById('shoulder'), q2In = document.getElementById('elbow')
  if (!holder || !q1In || !q2In) return
  const NS = 'http://www.w3.org/2000/svg'
  const el = (tag, attrs, parent, text) => {
    const n = document.createElementNS(NS, tag)
    for (const k in attrs) n.setAttribute(k, attrs[k])
    if (text != null) n.textContent = text
    if (parent) parent.appendChild(n)
    return n
  }
  const scene = window.physicalScene || {}
  const L = (scene.arm && scene.arm.links && scene.arm.links[0]) || 8
  const pickup = [12, -6], tray = [12, 6], fixture = { c: [12, 0], r: 1.5 }
  const rad = d => d * Math.PI / 180
  const fmt = (v, n = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(n)
  const signed = (v, n = 1) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(n)
  function fk(q1, q2) {
    const a = rad(q1), b = rad(q1 + q2)
    const e = [L * Math.cos(a), L * Math.sin(a)]
    return { e, t: [e[0] + L * Math.cos(b), e[1] + L * Math.sin(b)] }
  }
  // Four answers: two targets × two elbow branches. Labels quote the planning chapter.
  const goals = [
    { id: 'pickup-pos', target: pickup, q: [-59.5, 66], name: 'Pickup', branch: 'q₂ > 0', text: 'q₂ ≈ +66.0°, q₁ ≈ −59.6°' },
    { id: 'pickup-neg', target: pickup, q: [6.5, -66], name: 'Pickup', branch: 'q₂ < 0', text: 'q₂ ≈ −66.0°, q₁ ≈ +6.5°' },
    { id: 'tray-pos', target: tray, q: [-6.5, 66], name: 'Tray', branch: 'q₂ > 0', text: 'q₂ ≈ +66.0°, q₁ ≈ −6.5°' },
    { id: 'tray-neg', target: tray, q: [59.5, -66], name: 'Tray', branch: 'q₂ < 0', text: 'q₂ ≈ −66.0°, q₁ ≈ +59.6°' }
  ]
  const found = new Set()
  let reveal = false, hover = null, map = null
  const svg = el('svg', { class: 'fk-svg', role: 'img' }, holder)
  const tolerance = 0.5 // cm; the block is 2 cm wide

  function state() {
    const q1 = Number(q1In.value), q2 = Number(q2In.value)
    const { e, t } = fk(q1, q2)
    const dPick = Math.hypot(t[0] - pickup[0], t[1] - pickup[1])
    const dTray = Math.hypot(t[0] - tray[0], t[1] - tray[1])
    return { q1, q2, e, t, dPick, dTray }
  }

  function draw() {
    const W = holder.clientWidth
    if (!W) return
    const narrow = W < 520
    const H = Math.round(Math.min(W * (narrow ? 0.78 : 0.86), narrow ? 300 : 400))
    const span = { x0: -3.5, x1: 18, y0: -10, y1: 10 }
    const s = Math.min(W / (span.x1 - span.x0), H / (span.y1 - span.y0))
    const ox = (W - s * (span.x1 - span.x0)) / 2 - s * span.x0
    const oy = H / 2 + s * (span.y1 + span.y0) / 2
    const X = x => ox + s * x, Y = y => oy - s * y
    map = { s, ox, oy }
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H)
    svg.setAttribute('width', W); svg.setAttribute('height', H)
    while (svg.firstChild) svg.firstChild.remove()
    const fs = narrow ? 11.5 : 13
    const st = state()
    el('rect', { width: W, height: H, fill: '#f3f6f1' }, svg)
    for (let g = -2; g <= 18; g += 2) el('line', { x1: X(g), y1: Y(span.y0), x2: X(g), y2: Y(span.y1), stroke: g === 0 ? '#9fb1aa' : '#e0e7e1', 'stroke-width': g === 0 ? 1.4 : 1 }, svg)
    for (let g = -10; g <= 10; g += 2) el('line', { x1: X(span.x0), y1: Y(g), x2: X(span.x1), y2: Y(g), stroke: g === 0 ? '#9fb1aa' : '#e0e7e1', 'stroke-width': g === 0 ? 1.4 : 1 }, svg)
    el('text', { x: X(span.x1) - 4, y: Y(0) + fs + 3, class: 'fk-axis', 'text-anchor': 'end', 'font-size': fs - 1 }, svg, '+x')
    el('text', { x: X(0) + 6, y: Y(9.3), class: 'fk-axis', 'font-size': fs }, svg, '+y')
    ;[4, 8].forEach(v => el('text', { x: X(v), y: Y(0) + fs + 3, class: 'fk-tick', 'text-anchor': 'middle', 'font-size': fs - 1.5 }, svg, String(v)))
    // Reachable workspace: |p| ≤ 16 cm for two equal 8 cm links.
    el('circle', { cx: X(0), cy: Y(0), r: s * 2 * L, fill: '#e7f1ec', stroke: '#8fb3a6', 'stroke-dasharray': '5 5', 'fill-opacity': .55 }, svg)
    const ra = rad(-38)
    el('text', { x: X(2 * L * Math.cos(ra)) - 4, y: Y(2 * L * Math.sin(ra)) + fs, class: 'fk-note', 'text-anchor': 'end', 'font-size': fs - 1 }, svg, 'reach 16 cm')
    // Line x = 12 cm, on which pickup, fixture and tray sit.
    el('line', { x1: X(12), y1: Y(-9.5), x2: X(12), y2: Y(9.5), stroke: '#c49a5a', 'stroke-dasharray': '3 5' }, svg)
    el('circle', { cx: X(fixture.c[0]), cy: Y(fixture.c[1]), r: s * fixture.r, fill: '#e9c9ae', stroke: '#b47650', 'stroke-width': 1.5 }, svg)
    el('text', { x: X(12) + s * 1.9, y: Y(0) - 6, class: 'fk-label', 'font-size': fs }, svg, 'fixture')
    el('rect', { x: X(10), y: Y(8), width: 4 * s, height: 4 * s, rx: 2, fill: '#fbf3e2', stroke: '#c9932d', 'stroke-width': 2.5 }, svg)
    el('text', { x: X(12), y: Y(8) - 6, class: 'fk-label fk-warm', 'text-anchor': 'middle', 'font-size': fs }, svg, 'tray (12, 6)')
    el('rect', { x: X(11), y: Y(-5), width: 2 * s, height: 2 * s, rx: 2, fill: '#3a78d4', stroke: '#1e4f99', 'stroke-width': 1.5 }, svg)
    el('text', { x: X(12), y: Y(-7) + fs + 4, class: 'fk-label fk-blue', 'text-anchor': 'middle', 'font-size': fs }, svg, 'block (12, −6)')
    if (reveal) goals.forEach(g => {
      const { e, t } = fk(g.q[0], g.q[1])
      el('path', { d: 'M' + X(0) + ' ' + Y(0) + 'L' + X(e[0]) + ' ' + Y(e[1]) + 'L' + X(t[0]) + ' ' + Y(t[1]), fill: 'none', stroke: '#7c9a92', 'stroke-width': 5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', opacity: .35 }, svg)
      el('circle', { cx: X(e[0]), cy: Y(e[1]), r: 4, fill: '#7c9a92', opacity: .6 }, svg)
    })
    // Angle arcs: q₁ from the base x axis, q₂ from the extension of link 1.
    const arc = (cx, cy, r, a0, a1, col) => {
      const steps = 24, pts = []
      for (let i = 0; i <= steps; i++) { const a = rad(a0 + (a1 - a0) * i / steps); pts.push((i ? 'L' : 'M') + (cx + r * Math.cos(a)).toFixed(1) + ' ' + (cy - r * Math.sin(a)).toFixed(1)) }
      el('path', { d: pts.join(''), fill: 'none', stroke: col, 'stroke-width': 2 }, svg)
    }
    const { e, t, q1, q2 } = st
    el('line', { x1: X(e[0]), y1: Y(e[1]), x2: X(e[0] + 3 * Math.cos(rad(q1))), y2: Y(e[1] + 3 * Math.sin(rad(q1))), stroke: '#9fb1aa', 'stroke-dasharray': '3 3' }, svg)
    arc(X(0), Y(0), s * 2.4, 0, q1, '#a8661a')
    arc(X(e[0]), Y(e[1]), s * 2, q1, q1 + q2, '#1f6f8a')
    const lab1 = rad(q1 / 2), lab2 = rad(q1 + q2 / 2)
    el('text', { x: X(3.4 * Math.cos(lab1)) - 6, y: Y(3.4 * Math.sin(lab1)) + 4, class: 'fk-angle fk-warm', 'font-size': fs }, svg, 'q₁')
    el('text', { x: X(e[0] + 3 * Math.cos(lab2)) - 6, y: Y(e[1] + 3 * Math.sin(lab2)) + 4, class: 'fk-angle fk-cool', 'font-size': fs }, svg, 'q₂')
    el('line', { x1: X(0), y1: Y(0), x2: X(e[0]), y2: Y(e[1]), stroke: '#65796d', 'stroke-width': Math.max(6, s * .7), 'stroke-linecap': 'round' }, svg)
    el('line', { x1: X(e[0]), y1: Y(e[1]), x2: X(t[0]), y2: Y(t[1]), stroke: '#1e5a54', 'stroke-width': Math.max(6, s * .7), 'stroke-linecap': 'round' }, svg)
    el('circle', { cx: X(0), cy: Y(0), r: 8, fill: '#35493e' }, svg)
    el('circle', { cx: X(e[0]), cy: Y(e[1]), r: 6, fill: '#f5eee1', stroke: '#365347', 'stroke-width': 3 }, svg)
    // Gripper drawn along link 2, opening toward its tip.
    const b = rad(q1 + q2), u = [Math.cos(b), Math.sin(b)], n = [-u[1], u[0]]
    const P = (along, side) => X(t[0] + u[0] * along + n[0] * side) + ' ' + Y(t[1] + u[1] * along + n[1] * side)
    el('path', { d: 'M' + P(.9, -1.15) + 'L' + P(-.5, -1.15) + 'L' + P(-.5, 1.15) + 'L' + P(.9, 1.15), fill: 'none', stroke: '#22343a', 'stroke-width': 3, 'stroke-linejoin': 'round' }, svg)
    el('circle', { cx: X(t[0]), cy: Y(t[1]), r: 3.2, fill: '#b23b25' }, svg)
    el('text', { x: X(0) - 10, y: Y(0) + fs + 8, class: 'fk-label', 'text-anchor': 'middle', 'font-size': fs }, svg, 'shoulder')
    el('text', { x: X(t[0]) + (t[0] > 9 ? -14 : 14), y: Y(t[1]) + (t[1] > 0 ? -16 : 24), 'text-anchor': t[0] > 9 ? 'end' : 'start', class: 'fk-tip', 'font-size': fs }, svg, '(' + fmt(t[0]) + ', ' + fmt(t[1]) + ')')
    if (hover) {
      el('circle', { cx: X(hover[0]), cy: Y(hover[1]), r: 4, fill: 'none', stroke: '#183b43' }, svg)
      const r = Math.hypot(hover[0], hover[1])
      const msg = '(' + fmt(hover[0], 1) + ', ' + fmt(hover[1], 1) + ') cm · ' + r.toFixed(1) + ' cm from the shoulder' + (r > 2 * L ? ' · out of reach' : '')
      const tx = Math.min(Math.max(X(hover[0]), 8), W - 8)
      const anchor = tx > W * .6 ? 'end' : 'start'
      el('rect', { x: anchor === 'end' ? tx - msg.length * fs * .56 - 8 : tx - 2, y: Y(hover[1]) - fs - 22, width: msg.length * fs * .56 + 12, height: fs + 9, rx: 3, fill: '#ffffffee', stroke: '#b9ced2' }, svg)
      el('text', { x: anchor === 'end' ? tx - 4 : tx + 4, y: Y(hover[1]) - 17, 'text-anchor': anchor, class: 'fk-label', 'font-size': fs - 1 }, svg, msg)
    }
    svg.setAttribute('aria-label', 'Top view of the two-link arm in the base frame. Shoulder angle ' + q1 + ' degrees, elbow angle ' + q2 + ' degrees, gripper at ' + fmt(t[0]) + ', ' + fmt(t[1]) + ' centimeters. The block is at 12, −6, the fixture at 12, 0 and the tray at 12, 6.')
  }

  function update() {
    const st = state()
    const { q1, q2, t, dPick, dTray } = st
    document.getElementById('q1-read').textContent = signed(q1) + '°'
    document.getElementById('angle-read').textContent = signed(q2) + '°'
    document.getElementById('tip-read').textContent = '(' + fmt(t[0]) + ', ' + fmt(t[1]) + ') cm'
    const c1 = Math.cos(rad(q1)), c12 = Math.cos(rad(q1 + q2)), s1 = Math.sin(rad(q1)), s12 = Math.sin(rad(q1 + q2))
    document.getElementById('fk-formula').innerHTML =
      'x = 8 cos(q₁) + 8 cos(q₁ + q₂)<br>&nbsp;&nbsp;= 8 × ' + fmt(c1, 3) + ' + 8 × ' + fmt(c12, 3) + ' = <b>' + fmt(t[0]) + ' cm</b><br>' +
      'y = 8 sin(q₁) + 8 sin(q₁ + q₂)<br>&nbsp;&nbsp;= 8 × ' + fmt(s1, 3) + ' + 8 × ' + fmt(s12, 3) + ' = <b>' + fmt(t[1]) + ' cm</b>'
    let status = 'Gripper is ' + dPick.toFixed(1) + ' cm from the block and ' + dTray.toFixed(1) + ' cm from the tray center.'
    for (const g of goals) {
      const d = g.target === pickup ? dPick : dTray
      const branchOk = g.q[1] > 0 ? q2 > 0 : q2 < 0
      if (d <= tolerance && branchOk) { found.add(g.id); status = 'Over the ' + (g.target === pickup ? 'block' : 'tray') + ' with ' + g.branch + '. ' + (found.size < 4 ? 'Found ' + found.size + ' of 4 poses.' : 'All four poses found.') }
    }
    document.getElementById('fk-status').textContent = status
    for (const g of goals) {
      const item = document.querySelector('[data-goal="' + g.id + '"]')
      if (!item) continue
      const done = found.has(g.id)
      item.classList.toggle('done', done)
      item.querySelector('.fk-goal-mark').textContent = done ? '✓' : '○'
      item.querySelector('.fk-goal-q').textContent = (done || reveal) ? g.text : 'not found yet'
    }
    draw()
  }

  q1In.addEventListener('input', update)
  q2In.addEventListener('input', update)
  const revealBtn = document.getElementById('fk-reveal')
  if (revealBtn) revealBtn.addEventListener('click', () => {
    reveal = !reveal
    revealBtn.setAttribute('aria-pressed', String(reveal))
    revealBtn.textContent = reveal ? 'Hide the four solutions' : 'Show the four solutions'
    document.getElementById('fk-goals').classList.toggle('revealed', reveal)
    update()
  })
  document.querySelectorAll('[data-goal] button').forEach(btn => btn.addEventListener('click', () => {
    const g = goals.find(x => x.id === btn.closest('[data-goal]').dataset.goal)
    q1In.value = g.q[0]; q2In.value = g.q[1]; update()
  }))
  svg.addEventListener('pointermove', ev => {
    if (!map) return
    const r = svg.getBoundingClientRect()
    hover = [(ev.clientX - r.left - map.ox) / map.s, (map.oy - (ev.clientY - r.top)) / map.s]
    draw()
  })
  svg.addEventListener('pointerleave', () => { hover = null; draw() })
  let lastW = 0
  new ResizeObserver(() => { if (holder.clientWidth && holder.clientWidth !== lastW) { lastW = holder.clientWidth; draw() } }).observe(holder)
  update()
})()
