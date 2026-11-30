// Body chapter: where each stream travels from the sensor to the computer, and how much of the link it uses.
// Capacities are nominal signaling rates from the cited specifications. Payloads are analytic for the stated example modes.
(() => {
  const holder = document.getElementById('links-plot')
  const pick = document.getElementById('link-pick')
  if (!holder || !pick) return
  const NS = 'http://www.w3.org/2000/svg'
  const el = (tag, attrs, parent, text) => {
    const n = document.createElementNS(NS, tag)
    for (const k in attrs) n.setAttribute(k, attrs[k])
    if (text != null) n.textContent = text
    if (parent) parent.appendChild(n)
    return n
  }
  const rate = b => b >= 1e9 ? (b / 1e9).toFixed(b % 1e9 ? 1 : 0) + ' Gbit/s' : b >= 1e6 ? (b / 1e6).toFixed(b >= 1e8 ? 0 : 1) + ' Mbit/s' : (b / 1e3).toFixed(1) + ' kbit/s'
  // Each row: nominal link rate (bits/s) and an analytic example payload (bits/s).
  const links = [
    { sensor: 'Upper RGB camera', course: true, link: 'MIPI CSI-2, 4 D-PHY v1.2 lanes', capacity: 4 * 2.5e9, port: 'CSI-2 receiver → ISP', payload: 640 * 480 * 10 * 30,
      math: '640 × 480 pixels × 10-bit raw Bayer × 30 frames/s', why: 'A short ribbon or board link from the image sensor into the SoC’s camera receiver. D-PHY v1.2 signals 2.5 Gbit/s per lane; v2.x reaches 4.5 and v3.0 9 Gbit/s. The image signal processor then demosaics to the 27.65 MB/s RGB8 frame.',
      sources: [['MIPI CSI-2', 'https://www.mipi.org/specifications/csi-2'], ['MIPI PHY roadmap (D-PHY rates per lane)', 'https://www.mipi.org/hubfs/DevCon-2022/2022-MIPI-DevCon-PHY-Roadmap.pdf']] },
    { sensor: 'Depth camera over USB', link: 'USB 3.2 Gen 1', capacity: 5e9, port: 'USB host', payload: 640 * 480 * 30 * (16 + 24),
      math: '640 × 480 × 30 frames/s × (16-bit depth + 24-bit RGB)', why: 'A packaged stereo camera computes depth on the device and streams depth and color over one cable.',
      sources: [['USB-IF · USB 3.2 naming and rates', 'https://www.usb.org/sites/default/files/usb_3_2_language_product_and_packaging_guidelines_final.pdf'], ['RealSense D400 datasheet', 'https://www.realsenseai.com/wp-content/uploads/2022/04/Intel-RealSense-D400-Series-Datasheet-April-2022-v2.pdf']] },
    { sensor: 'Industrial camera', link: 'GigE Vision', capacity: 1e9, port: 'Ethernet port', payload: 1920 * 1200 * 8 * 40,
      math: '1920 × 1200 pixels × 8-bit mono × 40 frames/s', why: 'Long cables and standard network hardware, at the cost of bandwidth. Higher resolutions move to 10 GigE or compress.',
      sources: [['A3 · GigE Vision', 'https://www.automate.org/vision/vision-standards/vision-standards-gige-vision']] },
    { sensor: 'Joint encoders', course: true, link: 'Drive → EtherCAT', capacity: 100e6, port: 'EtherCAT main device', payload: 84 * 8 * 1000,
      math: 'One frame per 1 ms cycle: 2 drives × 16 bytes of process data fit in a minimum Ethernet frame, 84 bytes on the wire with preamble and gap, × 8 bits × 1000 cycles/s', why: 'Bandwidth is not the constraint. EtherCAT supports cycle times of 100 µs or less with jitter below 1 µs, so every drive’s sample arrives on time and on one clock.',
      sources: [['EtherCAT technology', 'https://www.ethercat.org/en/technology.html']] },
    { sensor: 'Wrist force/torque', link: 'EtherCAT', capacity: 100e6, port: 'EtherCAT main device', payload: 6 * 32 * 1000,
      math: '6 wrench values × 32 bits × 1000 samples/s', why: 'The sensor joins the same cyclic bus as the drives, so wrench and joint samples share one cycle. Axia80 offers Ethernet or EtherCAT at up to 8 kHz.',
      sources: [['ATI Axia80 flyer', 'https://www.ati-ia.com/Library/documents/Axia80_Flyer.pdf']] },
    { sensor: 'Tactile camera', link: 'USB 3 hub', capacity: 5e9, port: 'USB host', payload: 320 * 240 * 24 * 60,
      math: '320 × 240 pixels × 24-bit RGB × 60 frames/s, uncompressed', why: 'A small camera inside each finger. The DIGIT paper connects several sensors through one SuperSpeed USB 3.0 hub.',
      sources: [['DIGIT paper', 'https://arxiv.org/abs/2005.14679'], ['digit-interface stream modes', 'https://github.com/facebookresearch/digit-interface']] },
    { sensor: 'Wrist IMU', link: 'SPI', capacity: 10e6, port: 'microcontroller', payload: 12 * 8 * 200,
      math: '12 bytes (3 gyro + 3 accelerometer axes × 16 bits) × 200 samples/s', why: 'A few centimeters of board traces to a nearby microcontroller, which forwards samples to the controller. The BMI088 accepts SPI clocks up to 10 MHz; its gyroscope runs at 100 to 2000 samples/s.',
      sources: [['Bosch BMI088 datasheet', 'https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi088-ds001.pdf']] },
    { sensor: 'Radar (vehicle)', adas: true, link: 'CAN FD (example data rate)', capacity: 5e6, port: 'CAN controller', payload: 100 * 16 * 8 * 20,
      math: '100 detections × 16 bytes × 8 bits × 20 frames/s, data phase only', why: 'On-sensor processing sends compact detections or tracks, so a few Mbit/s suffice. CAN FD frames carry up to 64 bytes. Arbitration is limited to 1 Mbit/s, and the faster data phase depends on the transceivers.',
      sources: [['CAN in Automation · CAN FD', 'https://www.can-cia.org/can-knowledge/can-fd-the-basic-idea'], ['TI AWR1843', 'https://www.ti.com/product/AWR1843']] },
    { sensor: 'Lidar (vehicle)', adas: true, link: 'Gigabit Ethernet, UDP', capacity: 1e9, port: 'Ethernet port', payload: 64 * 1024 * 20 * 12 * 8,
      math: '64 beams × 1024 columns × 20 scans/s × 12 bytes per point (example packing)', why: 'Packets stream continuously while the sensor rotates, so one scan arrives over 50 ms.',
      sources: [['Ouster sensor data', 'https://static.ouster.dev/sensor-docs/image_route1/image_route2/sensor_data/sensor-data.html']] },
    { sensor: 'Vehicle camera', adas: true, link: 'GMSL2 serial link', capacity: 6e9, port: 'deserializer → CSI-2', payload: 1920 * 1080 * 12 * 30,
      math: '1920 × 1080 pixels × 12-bit raw × 30 frames/s', why: 'Several meters of coax to a deserializer near the SoC. Each GMSL2 link runs at 3 or 6 Gbit/s forward, and the MAX96724 merges four links onto CSI-2 outputs.',
      sources: [['MAX96724 product highlight (Digi-Key)', 'https://www.digikey.com/en/product-highlight/a/analog-devices/max96724-deserializer'], ['Analog Devices MAX96724', 'https://www.analog.com/en/products/max96724.html']] }
  ]
  let selected = links.findIndex(l => l.course) || 0
  const svg = el('svg', { role: 'img', class: 'bx-svg' }, holder)
  links.forEach((l, i) => { const o = document.createElement('option'); o.value = i; o.textContent = l.sensor; pick.append(o) })
  pick.value = selected

  function draw() {
    const W = holder.clientWidth
    if (!W) return
    const narrow = W < 640
    const fs = narrow ? 11.5 : 12.5
    const rowH = narrow ? 54 : 40, top = 34
    const H = top + links.length * rowH + 14
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('width', W); svg.setAttribute('height', H)
    while (svg.firstChild) svg.firstChild.remove()
    el('rect', { width: W, height: H, fill: '#f3f6f1', rx: 6 }, svg)
    const sensorW = narrow ? W - 64 : W * .27
    const computeX = narrow ? W - 40 : W * .78
    el('text', { x: 10, y: 20, class: 'bx-title', 'font-size': fs }, svg, 'Sensor')
    if (!narrow) el('text', { x: sensorW + 24, y: 20, class: 'bx-title', 'font-size': fs }, svg, 'Link · nominal rate')
    el('rect', { x: computeX, y: top - 6, width: W - computeX - 8, height: links.length * rowH + 4, rx: 8, fill: '#183b43' }, svg)
    if (narrow) {
      const cx = computeX + (W - computeX - 8) / 2, cy = top + links.length * rowH / 2
      el('text', { x: cx, y: cy, 'text-anchor': 'middle', fill: '#e7f4f4', 'font-size': fs, transform: 'rotate(-90 ' + cx + ' ' + cy + ')', class: 'bx-title' }, svg, 'SoC and real-time controller')
    } else {
      el('text', { x: computeX + 10, y: 20, class: 'bx-title', 'font-size': fs }, svg, 'Computer port')
    }
    links.forEach((l, i) => {
      const y = top + i * rowH, mid = y + rowH / 2 - (narrow ? 6 : 2)
      const on = i === selected
      const g = el('g', { class: 'link-row', 'data-row': i, tabindex: -1 }, svg)
      el('rect', { x: 4, y: y - 2, width: W - 8, height: rowH - 2, rx: 5, fill: on ? '#e2efe9' : 'transparent' }, g)
      if (l.adas && !(links[i - 1] || {}).adas) el('line', { x1: 8, y1: y - 3, x2: computeX - 8, y2: y - 3, stroke: '#9fb1aa', 'stroke-dasharray': '4 4' }, svg)
      el('text', { x: 12, y: mid + 4, class: 'bx-title', 'font-size': fs, fill: l.course ? '#1e4f99' : '#183b43' }, g, l.sensor + (l.course ? ' ★' : ''))
      const width = Math.max(1.5, Math.log10(l.capacity / 1e5) * 1.6)
      const x0 = narrow ? 12 : sensorW + 16, lineY = narrow ? mid + 23 : mid
      el('line', { x1: narrow ? 12 : sensorW + 8, y1: lineY, x2: computeX, y2: lineY, stroke: on ? '#1f8a77' : '#8da49e', 'stroke-width': width, 'stroke-linecap': 'round', opacity: narrow ? .45 : 1 }, g)
      el('text', { x: x0, y: narrow ? mid + 17 : lineY - width / 2 - 4, class: 'bx-note', 'font-size': fs - 1, fill: on ? '#0e5c50' : '#4c6d6f', 'font-weight': on ? 700 : 500 }, g, l.link + ' · ' + rate(l.capacity))
      if (!narrow) el('text', { x: computeX + 10, y: mid + 4, 'font-size': fs - 1, fill: '#e7f4f4', class: 'bx-note' }, g, l.port)
      el('circle', { cx: computeX, cy: lineY, r: 4, fill: on ? '#7fe0ce' : '#adc7cb' }, g)
    })
    svg.setAttribute('aria-label', 'Sensor to computer links. ' + links.map(l => l.sensor + ' over ' + l.link + ' at ' + rate(l.capacity)).join('. ') + '.')
  }
  function details() {
    const l = links[selected]
    const share = l.payload / l.capacity
    document.getElementById('link-title').textContent = l.sensor + ' → ' + l.link
    document.getElementById('link-bar').style.width = Math.max(.6, Math.min(100, share * 100)) + '%'
    document.getElementById('link-share').textContent = (share * 100 < .1 ? (share * 100).toFixed(3) : (share * 100).toFixed(share < .1 ? 2 : 1)) + '% of ' + rate(l.capacity)
    document.getElementById('link-math').textContent = l.math + ' = ' + rate(l.payload) + '.'
    const why = document.getElementById('link-why')
    why.textContent = l.why + ' '
    l.sources.forEach(([label, url], k) => { const a = document.createElement('a'); a.href = url; a.textContent = label; if (k) why.append(' · '); why.append(a) })
    draw()
  }
  pick.addEventListener('change', () => { selected = Number(pick.value); details() })
  svg.addEventListener('click', ev => {
    const row = ev.target.closest('[data-row]')
    if (!row) return
    selected = Number(row.dataset.row); pick.value = selected; details()
  })
  let lastW = 0
  new ResizeObserver(() => { if (holder.clientWidth && holder.clientWidth !== lastW) { lastW = holder.clientWidth; draw() } }).observe(holder)
  details()
})()
