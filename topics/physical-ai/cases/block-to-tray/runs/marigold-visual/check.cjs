const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require(path.resolve('topics/looped-transformers/tests/node_modules/playwright-core'))

async function check() {
  const browser = await chromium.launch({ channel: 'chrome' })
  try {
    const page = await browser.newPage()
    const errors = [], requests = []
    page.on('pageerror', error => errors.push(error.message))
    await page.route(/^https?:/, route => {requests.push(route.request().url());return route.abort()})
    await page.goto(pathToFileURL(path.resolve('topics/physical-ai/course/marigold.html')).href)
    const frame = page.frameLocator('#marigold-arch')
    const stages = frame.locator('#stages button')
    assert.equal(await stages.count(),6)
    const images = new Set()
    for(let i=0;i<6;i++){
      await stages.nth(i).click()
      assert.equal(await stages.nth(i).getAttribute('aria-pressed'),'true')
      const img = await frame.locator('canvas').evaluate(c=>c.toDataURL())
      images.add(img)
    }
    assert.equal(images.size,6)
    await frame.locator('#covered').check()
    assert.match(await frame.locator('#detail').textContent(),/gripper surface/)
    assert.ok(!images.has(await frame.locator('canvas').evaluate(c=>c.toDataURL())))
    await frame.locator('#back').click()
    assert.match(await frame.locator('#stage-title').textContent(),/scheduler/)
    await frame.locator('#next').click()
    assert.equal(await frame.locator('#next').isDisabled(),true)
    for(const mode of ['none','one','two']){
      await page.locator('#anchors').selectOption(mode)
      const block=await page.locator('#anchor-block').textContent()
      assert.equal(block,mode==='two'?'600 mm':'Multiple depths fit')
    }
    for(const width of [320,390,768,1280]){
      await page.setViewportSize({ width,height:850 })
      for (const idx of [0,2,3,5]){
        await stages.nth(idx).click()
        await page.waitForFunction(()=>{
          const a=document.getElementById('marigold-arch')
          return a.clientHeight>200
        })
        const bounds = await frame.locator('#trace').evaluate(e=>({w:document.documentElement.scrollWidth,vw:innerWidth,h:e.offsetHeight,vh:innerHeight}))
        assert.ok(bounds.w<=bounds.vw, JSON.stringify(bounds))
        await frame.locator('#trace').evaluate(e=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))))
        const fits = await frame.locator('#trace').evaluate(e=>e.offsetHeight<=innerHeight+1)
        assert.ok(fits, 'embedded vertical clipping at '+width)
      }
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    }
    assert.deepEqual(errors,[])
    assert.deepEqual(requests,[])
    assert.equal(await page.getByRole('link',{name:'Leave a question on generative perception'}).getAttribute('href'),'../index.html#state')
    console.log('PASS: all six distinct drawings, occlusion, next/back, all anchors, iframe fit and no horizontal overflow at 4 widths, zero external requests or page errors.')
  } finally { await browser.close() }
}
check().catch(e=>{console.error(e);process.exitCode=1})
