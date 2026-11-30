// Set PHYSICAL_COURSE_URL to the topic's HTTP URL to exercise a local notebook.
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('../../looped-transformers/tests/node_modules/playwright-core');

(async () => {
  const root = process.env.PHYSICAL_COURSE_URL || pathToFileURL(path.resolve(__dirname,'../index.html')).href;
  const browser=await chromium.launch({channel:'chrome',headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:850}});
    const errors=[], missing=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('response',r=>{if(r.status()>=400&&!r.url().includes('/api/'))missing.push([r.url(),r.status()]);});
    await page.route(/^https?:/,r=>['localhost','127.0.0.1'].includes(new URL(r.request().url()).hostname)?r.continue():r.abort());
    await page.goto(root);
    await page.locator('.model-loop input[value="planning"]').check();
    assert.ok(await page.locator('.route-planning').isVisible());
    assert.ok(!await page.locator('.route-policy').isVisible());
    await page.locator('.model-loop input[value="policy"]').check();
    assert.ok(await page.locator('.route-policy').isVisible());
    await page.getByRole('link',{name:/Start the illustrated course/}).click();
    await page.getByRole('button',{name:'Joint encoders'}).click();
    assert.match(await page.locator('.opening-figure figcaption p').textContent(),/Encoders/);
    const dirs=await page.evaluate(()=>window.physicalStory.map(s=>s.id));
    const visited=new Set(), sceneCounts={};
    const shots=process.env.PHYSICAL_COURSE_SHOTS;
    const illustratedExamples = new Set(['body:0','marigold:1','openvla:2','diffuser:1','safety-model:1']);
    while(true){
      await page.locator('.reader-dock').waitFor();
      const where=page.url();assert.ok(!visited.has(where),'Repeated page '+where+' with '+await page.locator('.reader-position').innerText()+' and '+await page.locator('.reader-next').getAttribute('href')+'; JS errors '+errors.join(', '));visited.add(where);
      const chapter=new URL(where).pathname.split('/').pop().replace('.html','');
      sceneCounts[chapter]=(sceneCounts[chapter]||0)+1;
      const step=new URL(where).searchParams.get('step');
      if(chapter==='marigold' && step==='1'){
        const architecture=page.frameLocator('#marigold-arch');
        await architecture.locator('#stages button').nth(2).click();
        assert.equal(await architecture.locator('#stages button').nth(2).getAttribute('aria-pressed'),'true');
        await page.evaluate(()=>window.scrollTo(0,0));
      }
      if(shots && illustratedExamples.has(chapter+':'+step)){
        await page.screenshot({path:path.join(shots,'physical-reader-'+chapter+'.png')});
      }
      if(step==='0'){
        // Every chapter opens with where the block is, what arrives and what it hands on.
        assert.ok(await page.locator('.story-moment .journey-track').isVisible(),'journey track at '+where);
        assert.ok(await page.locator('.story-card.out').isVisible(),'hand-on card at '+where);
        assert.equal(await page.locator('.story-previously').count(),chapter===dirs[0]?0:1,'recap at '+where);
      }
      const section=page.locator('main > section:visible'), opening=page.locator('.reader-opening:visible');
      assert.equal((await section.count())+(await opening.count()),1,'one scene at '+where);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow at '+where);
      const next=page.locator('.reader-next');
      if(await page.locator('.reader-handoff:visible').count()){
        const onward=await page.locator('.handoff-next').getAttribute('href');
        const nextId=dirs[dirs.indexOf(chapter)+1]||dirs[0];
        assert.ok(onward.startsWith(nextId+'.html'),'handoff from '+chapter+' points to '+onward);
      }
      if((await next.textContent()).includes('Finish')){await next.click();break;}
      await Promise.all([page.waitForURL(u=>u.href!==where),next.click()]);
      if(visited.size>180)throw Error('Unbounded reading route');
    }
    assert.deepEqual(Object.keys(sceneCounts),dirs);
    assert.ok(page.url().endsWith('#progress'));
    await page.locator('#resume-story').click();assert.ok(page.url().includes(dirs.at(-1)+'.html?step='));
    await page.goto(new URL('course/openvla.html?step=2',root).href);
    await page.getByRole('button',{name:'Compress',exact:true}).click();
    await page.locator('#channel').selectOption('3');
    assert.match(await page.locator('#layer-title').textContent(),/8,704 → 4,096/);
    const value=await page.locator('#activation-number').textContent();
    await page.locator('.reader-next').click();await page.goBack();
    assert.equal(await page.locator('#activation-number').textContent(),value);
    assert.equal(await page.locator('#channel').inputValue(),'3');
    await page.locator('.reader-prev').click();await page.locator('#patch-address').fill('255');
    assert.match(await page.locator('#patch-coordinate').textContent(),/Row 255 at \(15, 15\)/);
    await page.locator('.reader-menu summary').click();await page.locator('.reader-contents').getByRole('link',{name:/Seven coordinates/}).click();
    await page.locator('#token-id').selectOption('31936');assert.match(await page.locator('#decoded-action').textContent(),/Δx -1\.004 cm/);
    await page.goto(new URL('course/body.html?step=0',root).href);
    await page.locator('.reader-menu summary').click();await page.locator('.reader-contents a').filter({hasText:'The uncertain grasp'}).first().click();
    await page.locator('.reader-prev').click();assert.ok(page.url().includes('control.html?step=last'));
    await page.locator('.reader-next').click();assert.ok(page.url().includes('state.html?step=0'));
    await page.locator('.reader-comment').click();await page.locator('details#state[open]').waitFor();
    assert.match(await page.locator('#notes-state form').innerText(),/This note refers to/);
    if(root.startsWith('file:')){
      await page.locator('#notes-state textarea').fill('Reader regression check');
      await page.locator('#notes-state button').click();
      await page.locator('#notes-state .history').getByText(/The uncertain grasp · page .*Reader regression check/s).waitFor();
    }
    await page.locator('#notes-state').getByRole('link',{name:'Return to reading'}).click();
    assert.ok(page.url().includes('state.html?step='));
    for(const width of [360,768]){
      await page.setViewportSize({width,height:800});
      for(const id of dirs){
        for(const i of [0,1]){
          await page.goto(new URL('course/'+id+'.html?step='+i,root).href);
          assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),id+' at '+width+' on '+i);
          assert.ok(await page.locator('.reader-next').isVisible());
        }
      }
    }
    assert.deepEqual(errors,[]);assert.deepEqual(missing,[]);
    console.log('Passed '+visited.size+' reading pages across '+dirs.length+' chapters, previous/next, resume, contents, history, activation data, notebook links and narrow layouts.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
