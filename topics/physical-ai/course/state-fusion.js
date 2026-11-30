(() => {
  const get = (id) => document.getElementById(id)
  const sigma = get('sigma')
  const occluded = get('occluded')
  const positionToPixel = (cm) => 110 + (cm - 3) * 60

  function whisker(center, spread, row) {
    const left = positionToPixel(center - spread)
    return 'M' + left + ' ' + (row - 6) + 'v12m0-6h' + (120 * spread) + 'm0-6v12'
  }

  function updateBelief() {
    const cameraStd = Number(sigma.value)
    const cameraVariance = cameraStd ** 2
    const gain = occluded.checked ? 0 : 1 / (1 + cameraVariance)
    const mean = 5 + gain * 1.25
    const variance = 1 - gain
    const spread = Math.sqrt(variance)
    sigma.disabled = occluded.checked
    get('sigma-label').textContent = cameraStd.toFixed(2) + ' cm'
    get('estimate').textContent = mean.toFixed(2) + ' cm'
    get('stddev').textContent = spread.toFixed(2) + ' cm'
    get('remaining').textContent = (12 - mean).toFixed(2) + ' cm'
    get('camera-range').setAttribute('d', whisker(6.25, cameraStd, 99))
    get('measurement-mark').setAttribute('visibility', occluded.checked ? 'hidden' : 'visible')
    get('fused-range').setAttribute('d', whisker(mean, spread, 142))
    get('fused-dot').setAttribute('cx', positionToPixel(mean))
    get('arithmetic').textContent = occluded.checked ? 'Camera occluded. Keep the prediction x = 5.00 cm, P = 1.00 cm² for this tick.' :
      'K = 1 / (1 + ' + Number(cameraVariance.toFixed(4)) + ') ≈ ' + gain.toFixed(2) + '. x = 5 + K × 1.25 ≈ ' + mean.toFixed(2) + ' cm. P ≈ ' + variance.toFixed(2) + ' cm².'
    get('plot-desc').textContent = 'Arm prior centered at 5 cm. ' + (occluded.checked ? 'Camera observation unavailable. ' : 'Camera observation at 6.25 cm. ') + 'Fused estimate ' + mean.toFixed(2) + ' cm with standard deviation ' + spread.toFixed(2) + ' cm.'
    get('state-packet').textContent = 't = 0.30 s      frame = carry_from_pickup\nobject = blue_block      grasp = assumed_closed\nx = ' + mean.toFixed(3) + ' cm             Pxx = ' + variance.toFixed(4) + ' cm²'
  }
  sigma.addEventListener('input', updateBelief)
  occluded.addEventListener('change', updateBelief)
  updateBelief()
})()
