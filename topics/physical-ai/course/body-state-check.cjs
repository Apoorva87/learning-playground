const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require('../../looped-transformers/tests/node_modules/playwright-core')

async function checkModules() {
  const browser = await chromium.launch({ channel: 'chrome' })
  try {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    await page.route(/^https?:/, route => route.abort())
    const bodyUrl = pathToFileURL(path.join(__dirname, 'body.html')).href
    const stateUrl = pathToFileURL(path.join(__dirname, 'state.html')).href
    await page.goto(bodyUrl)
    assert.equal(await page.locator('#tip-read').textContent(), '(8.00, 3.46) cm')
    await page.locator('#elbow').focus()
    await page.keyboard.press('Home')
    assert.equal(await page.locator('#tip-read').textContent(), '(14.00, 0.00) cm')
    for (let i = 0; i < 12; ++i) await page.keyboard.press('ArrowRight')
    assert.equal(await page.locator('#tip-read').textContent(), '(12.00, 3.46) cm')
    await page.getByText('Which joints appear on a robot?').click()
    assert.equal(await page.locator('.sensor-defs').isVisible(), true)
    await page.getByRole('link', { name: /Next · Fuse/ }).click()
    assert.equal(page.url(), stateUrl)
    assert.equal(await page.locator('#estimate').textContent(), '6.00 cm')
    assert.equal(await page.locator('#stddev').textContent(), '0.45 cm')
    assert.equal(await page.locator('#remaining').textContent(), '6.00 cm')
    assert.match(await page.locator('#state-packet').textContent(), /Pxx = 0\.2000/)
    await page.locator('#sigma').focus()
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('ArrowRight')
    assert.equal(await page.locator('#estimate').textContent(), '5.63 cm')
    assert.equal(await page.locator('#stddev').textContent(), '0.71 cm')
    await page.keyboard.press('End')
    assert.equal(await page.locator('#estimate').textContent(), '5.25 cm')
    assert.equal(await page.locator('#remaining').textContent(), '6.75 cm')
    await page.locator('#occluded').check()
    assert.equal(await page.locator('#stddev').textContent(), '1.00 cm')
    assert.equal(await page.locator('#estimate').textContent(), '5.00 cm')
    assert.equal(await page.locator('#measurement-mark').getAttribute('visibility'), 'hidden')
    assert.equal(await page.locator('#sigma').isDisabled(), true)
    await page.locator('#occluded').uncheck()
    assert.equal(await page.locator('#measurement-mark').getAttribute('visibility'), 'visible')
    assert.equal(await page.locator('#estimate').textContent(), '5.25 cm')
    assert.equal(await page.getByRole('link', { name: /Leave a question on perception/ }).getAttribute('href'), '../index.html#state')
    await page.getByRole('link', { name: /Predict the block/ }).click()
    assert.equal(await page.locator('h1').textContent(), 'Predict the move before making it')
    for (const url of [bodyUrl, stateUrl]) {
      await page.goto(url)
      for (const width of [320, 390, 768, 1280]) {
        await page.setViewportSize({ width, height: 850 })
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, url + ' horizontal overflow at ' + width)
      }
    }
    assert.deepEqual(errors, [])
    console.log('PASS: arm geometry, keyboard controls, joint taxonomy, default and equal-noise fusion, occlusion, live state packet, navigation, mobile layout and offline behavior.')
  } finally {
    await browser.close()
  }
}
checkModules().catch(error => { console.error(error); process.exitCode = 1 })
