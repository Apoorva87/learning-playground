// Browser check for the real-frame OpenVLA pages. Run from the playground root:
//   node topics/physical-ai/cases/block-to-tray/runs/openvla-real/check.cjs [screenshot-dir]
const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require('../../../../../looped-transformers/tests/node_modules/playwright-core')

const chapter = pathToFileURL(path.resolve(__dirname, '../../../../course/openvla.html')).href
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
      await page.goto(chapter + '?step=0')
      const stepOf = sel => page.evaluate(s => [...document.querySelectorAll('main > section')].findIndex(x => x.matches(s)) + 1, sel)
      const steps = { address: 1, projector: 2, attention: await stepOf('#real-attention'),
        tokens: await stepOf('section:has(#token-id)'), cache: await stepOf('section:has(#vla-time-bar)') }
      assert.ok(steps.attention > 2 && steps.tokens > steps.attention && steps.cache > steps.tokens, JSON.stringify(steps))
      const fits = async where => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'overflow at ' + width + ' ' + where)
      const aboveDock = async (figure, control) => {
        await page.locator(figure).scrollIntoViewIfNeeded()
        const r = await page.evaluate(([f, c]) => {
          const dock = document.querySelector('.reader-dock'), top = dock ? dock.getBoundingClientRect().top : innerHeight
          const a = document.querySelector(f).getBoundingClientRect(), b = document.querySelector(c).getBoundingClientRect()
          return { ok: b.bottom <= top && b.top >= 0 && a.top >= -1, a: [a.top, a.bottom], b: [b.top, b.bottom], top }
        }, [figure, control])
        assert.ok(r.ok, control + ' visible with ' + figure + ' at ' + width + ' ' + JSON.stringify(r))
      }
      const shot = async name => { if (shots) { await page.evaluate(() => window.scrollTo(0, 0)); await page.screenshot({ path: path.join(shots, 'openvla-' + name + '-' + width + '.png') }) } }

      // Page 1: real frame, similarity views.
      await page.goto(chapter + '?step=' + steps.address)
      await page.waitForFunction(() => /Measured lengths/.test(document.getElementById('patch-coordinate').textContent))
      await page.getByRole('button', { name: 'DINOv2 similarity' }).click()
      await page.waitForFunction(() => /Most similar other patch in DINOv2/.test(document.getElementById('patch-coordinate').textContent))
      await page.locator('#patch-address').fill('255')
      assert.match(await page.locator('#patch-coordinate').textContent(), /Row 255 at \(15, 15\)/)
      await fits('address'); await aboveDock('#patch-camera', '#patch-address'); await shot('address')

      // Page 2: projector, real by default, seeded on request.
      await page.goto(chapter + '?step=' + steps.projector)
      assert.match(await page.locator('#projector-source').textContent(), /Released OpenVLA-7B weights on the real frame/)
      await page.getByRole('button', { name: 'Compress', exact: true }).click()
      await page.locator('#channel').selectOption('3')
      assert.match(await page.locator('#layer-title').textContent(), /8,704 → 4,096/)
      assert.match(await page.locator('#layer-work').textContent(), /Apple GPU/)
      const realValue = await page.locator('#activation-number').textContent()
      await page.getByRole('button', { name: /Seeded random/ }).click()
      assert.match(await page.locator('#layer-work').textContent(), /CPU/)
      assert.notEqual(await page.locator('#activation-number').textContent(), realValue)
      await page.getByRole('button', { name: /Released weights/ }).click()
      assert.equal(await page.locator('#activation-number').textContent(), realValue)
      await fits('projector'); await aboveDock('#patch-heat', '#layer-select'); await shot('projector')

      // Attention page.
      await page.goto(chapter + '?step=' + steps.attention)
      await page.waitForFunction(() => /Share of its attention/.test(document.getElementById('attn-mass').textContent))
      assert.equal(await page.locator('#attn-token button').count(), 7)
      await page.locator('#attn-token button').nth(6).click()
      assert.match(await page.locator('#attn-mass').textContent(), /token 7 \(gripper/)
      await page.locator('#attn-layer').fill('0')
      assert.match(await page.locator('#attn-layer-out').textContent(), /layer 1 of 32/)
      const box = await page.locator('#attn-canvas').boundingBox()
      await page.mouse.move(box.x + box.width * 0.25, box.y + box.height * 0.4)
      assert.match(await page.locator('#attn-readout').textContent(), /head-averaged weight 0\.\d{5}/)
      await page.locator('#attn-layer').fill('32')
      assert.match(await page.locator('#attn-layer-out').textContent(), /mean of all 32 layers/)
      await fits('attention'); await aboveDock('#attn-canvas', '#attn-layer'); await shot('attention')

      // Seven coordinates: teaching example unchanged, real tokens beside it.
      await page.goto(chapter + '?step=' + steps.tokens)
      await page.locator('#token-id').selectOption('31808')
      assert.match(await page.locator('#decoded-action').textContent(), /0\.50196 → Δx \+1\.004 cm/)
      assert.equal(await page.locator('#real-action-rows tr').count(), 7)
      await page.locator('#real-action-rows tr').nth(2).click()
      assert.match(await page.locator('#real-action-detail').textContent(), /^Δz: the model gave token \d+ probability/)
      await fits('tokens'); await shot('tokens')

      await page.goto(chapter + '?step=' + steps.cache)
      assert.ok((await page.locator('#vla-time-bar span').count()) === 10)
      assert.match(await page.locator('#vla-time-list').textContent(), /whole predict_action call \d+ ms/)
      await fits('cache')
      await page.close()
    }
    assert.deepEqual(errors, [])
    assert.deepEqual(external, [])
    console.log('OpenVLA real-frame pages passed at 360, 768 and 1280 px with no page errors or external requests.')
  } finally { await browser.close() }
})().catch(e => { console.error(e); process.exitCode = 1 })
