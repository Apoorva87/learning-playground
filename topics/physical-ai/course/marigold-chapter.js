(() => {
  const figure = document.getElementById('marigold-arch')
  window.addEventListener('message', event => {
    if (event.source !== figure.contentWindow || event.data?.kind !== 'marigold-figure-height') return
    const height = event.data.height
    if (Number.isFinite(height) && height >= 180 && height <= 1800) figure.style.height = height + 'px'
  })
  const requestHeight = () => figure.contentWindow.postMessage('marigold-size-request', '*')
  figure.addEventListener('load', requestHeight)
  requestHeight()

  const anchors = document.getElementById('anchors')
  function updateAnchors() {
    const near = document.getElementById('anchor-near')
    const block = document.getElementById('anchor-block')
    const table = document.getElementById('anchor-table')
    const explanation = document.getElementById('anchor-feedback')
    near.textContent = anchors.value === 'none' ? 'Unknown' : '560 mm'
    block.textContent = anchors.value === 'two' ? '600 mm' : 'Multiple depths fit'
    table.textContent = anchors.value === 'two' ? '640 mm' : 'Unknown'
    if (anchors.value === 'none') explanation.textContent = 'Surface ordering is available. Both the scale and the shift remain free.'
    else if (anchors.value === 'one') explanation.textContent = 'Both Z = 100r + 540 mm and Z = 200r + 520 mm place the near patch at 560 mm. At the block, those fits give 590 mm and 620 mm.'
    else explanation.textContent = 's = (640 − 560) / (0.80 − 0.20) = 133⅓ mm per unit. b = 533⅓ mm. At r = 0.50, the estimated camera-axis depth is 600 mm.'
  }
  anchors.addEventListener('change', updateAnchors)
  updateAnchors()
})()
