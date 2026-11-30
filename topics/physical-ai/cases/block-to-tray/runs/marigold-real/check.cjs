// Browser check for the real-frame Marigold page. Run from the playground root:
//   node topics/physical-ai/cases/block-to-tray/runs/marigold-real/check.cjs [screenshot-dir]
const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require('../../../../../looped-transformers/tests/node_modules/playwright-core')

const chapter = pathToFileURL(path.resolve(__dirname, '../../../../course/marigold.html')).href
const shots = process.argv[2]

;(async () => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true })
  const errors = [], external = []
  try {
    for (const width of [360, 768, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: width < 500 ? 780 : 850 } })
      page.on('pageerror', e => errors.push(width + ': ' + e.message))
      page.on('console', m => { if (m.type() === 'error') errors.push(width + ' console: ' + m.text()) })
      await page.route(/^https?:/, r => { external.push(r.request().url()); r.abort() })
      // Locate the page in guided mode by its section id.
      await page.goto(chapter + '?step=0')
      const step = await page.evaluate(() => [...document.querySelectorAll('main > section')].findIndex(s => s.id === 'real-run') + 1)
      assert.ok(step > 0, 'real-run section exists')
      await page.goto(chapter + '?step=' + step)
      await page.locator('#mg-real').waitFor()
      await page.waitForFunction(() => document.getElementById('mg-step-out').textContent.length > 0)
      assert.equal(await page.locator('main > section:visible').getAttribute('id'), 'real-run')
      // Depth canvas changes between the first and last DDIM step.
      const pixels = () => page.evaluate(() => {
        const g = document.getElementById('mg-depth').getContext('2d'), d = g.getImageData(0, 0, 256, 256).data
        let s = 0; for (let i = 0; i < d.length; i += 97) s += d[i]; return s
      })
      await page.waitForFunction(() => { const d = document.getElementById('mg-depth').getContext('2d').getImageData(128, 128, 1, 1).data; return d[3] > 0 })
      const last = await pixels()
      await page.locator('#mg-step').fill('1')
      assert.equal(await page.locator('#mg-t').textContent(), String(window_t(1)))
      const first = await pixels()
      assert.notEqual(first, last, 'step 1 and step 10 estimates differ')
      assert.match(await page.locator('#mg-depth-caption').textContent(), /step 1 /)
      await page.locator('#mg-step').fill('10')
      // Hover reads a value.
      const box = await page.locator('#mg-depth').boundingBox()
      await page.mouse.move(box.x + box.width * 0.24, box.y + box.height * 0.38)
      assert.match(await page.locator('#mg-readout').textContent(), /relative depth r ≈ 0\.\d{3}/)
      await page.getByRole('button', { name: '5-seed median' }).click()
      assert.match(await page.locator('#mg-depth-caption').textContent(), /Median of 5 seeds/)
      await page.mouse.move(box.x + box.width * 0.24, box.y + box.height * 0.38)
      assert.match(await page.locator('#mg-readout').textContent(), /constructed anchors.* m\./)
      await page.getByRole('button', { name: '5-seed spread' }).click()
      await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5)
      assert.match(await page.locator('#mg-readout').textContent(), /median of 0\.\d{4}/)
      assert.ok(await page.locator('#mg-step').isDisabled())
      await page.getByRole('button', { name: 'This step' }).click()
      assert.ok(!(await page.locator('#mg-step').isDisabled()))
      assert.ok((await page.locator('#mg-time-bar span').count()) === 12)
      assert.match(await page.locator('#mg-time-list').textContent(), /ten U-Net calls \d+ ms/)
      // Layout: no horizontal overflow; slider visible above the fixed dock once the figure is in view.
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'overflow at ' + width)
      await page.locator('#mg-depth').scrollIntoViewIfNeeded()
      const visible = await page.evaluate(() => {
        const dock = document.querySelector('.reader-dock'), top = dock ? dock.getBoundingClientRect().top : innerHeight
        const s = document.getElementById('mg-step').getBoundingClientRect(), c = document.getElementById('mg-depth').getBoundingClientRect()
        return { slider: s.bottom <= top && s.top >= 0, canvas: c.top >= -1, gap: Math.round(s.top - c.bottom) }
      })
      assert.ok(visible.slider && visible.canvas, 'slider and figure visible together at ' + width + ' ' + JSON.stringify(visible))
      if (shots) {
        await page.evaluate(() => window.scrollTo(0, 0))
        await page.screenshot({ path: path.join(shots, 'marigold-real-' + width + '.png'), fullPage: false })
      }
      // Earlier pages still work: architecture iframe at step 1.
      await page.goto(chapter + '?step=1')
      await page.frameLocator('#marigold-arch').locator('#stages button').nth(2).click()
      await page.close()
    }
    assert.deepEqual(errors, [])
    assert.deepEqual(external, [])
    console.log('Marigold real-frame page passed at 360, 768 and 1280 px with no page errors or external requests.')
  } finally { await browser.close() }
})().catch(e => { console.error(e); process.exitCode = 1 })

function window_t(step) { return 1001 - 100 * step }
