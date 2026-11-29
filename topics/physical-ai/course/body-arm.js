(() => {
  const elbow = document.getElementById('elbow')
  function updateArm() {
    const angle = Number(elbow.value)
    const radians = angle * Math.PI / 180
    const x = 10 + 4 * Math.cos(radians)
    const y = 4 * Math.sin(radians)
    const sx = 36 + 18 * x
    const sy = 155 - 18 * y
    document.getElementById('angle-read').textContent = angle + '°'
    document.getElementById('tip-read').textContent = '(' + x.toFixed(2) + ', ' + y.toFixed(2) + ') cm'
    document.getElementById('tip').setAttribute('transform', 'translate(' + sx + ' ' + sy + ')')
    document.getElementById('link2').setAttribute('d', 'M216 155L' + sx + ' ' + sy)
    document.getElementById('arm-desc').textContent = 'The first link extends to the right. The second link turns ' + angle + ' degrees, placing the gripper at ' + x.toFixed(2) + ', ' + y.toFixed(2) + ' centimeters.'
  }
  elbow.addEventListener('input', updateArm)
  updateArm()
})()
