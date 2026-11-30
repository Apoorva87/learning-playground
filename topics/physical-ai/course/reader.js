// The full article remains the source of truth. Guided mode keeps each exercise
// mounted while paging so its inputs and computed handoff stay together.
(() => {
  const chapters=window.physicalStory;
  const slug=location.pathname.split('/').pop().replace(/\.html$/,'');
  const chapterIndex=chapters.findIndex(c=>c.id===slug);
  if(chapterIndex<0) return;
  const chapter=chapters[chapterIndex], main=document.querySelector('main');
  if(!main) return;
  const acts=(window.physicalScene&&window.physicalScene.acts)||[
    {id:'before',title:'Before the carry'},{id:'during',title:'During the carry'},{id:'after',title:'After the carry'}];
  const roman=['I','II','III','IV'];
  const actIndex=Math.max(0,acts.findIndex(a=>a.id===chapter.act));
  const el=(tag,text,cls)=>{
    const n=document.createElement(tag);if(text)n.textContent=text;if(cls)n.className=cls;return n;
  };
  function link(label,url,cls){
    const a=el('a',label,cls);a.href=url;return a;
  }
  const urlFor=(id,step=0)=>id+'.html?step='+step;
  // A top-view strip of the carry frame: pickup at 0, fixture at 6, tray at 12 cm.
  // Lateral distances are stretched less than travel so the strip stays short.
  function journeyTrack(c){
    const NS='http://www.w3.org/2000/svg', b=c.block||{x:0,state:'table'};
    const X=x=>70+x*(860/12), Y=y=>56-y*18;
    const curveY=x=>{let lo=0,hi=1;for(let k=0;k<40;k++){const t=(lo+hi)/2,xt=9*t*(1-t)**2+27*t*t*(1-t)+12*t**3;if(xt<x)lo=t;else hi=t;}const t=(lo+hi)/2;return -11.7*t*(1-t);};
    const at=x=>[X(x),Y(b.path?curveY(x):0)];
    const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox','0 0 1000 156');svg.setAttribute('class','journey-track');
    svg.setAttribute('role','img');
    const put=(tag,attrs,text)=>{const n=document.createElementNS(NS,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);if(text)n.textContent=text;svg.append(n);return n;};
    put('line',{x1:X(0),y1:Y(0),x2:X(12),y2:Y(0),class:'jt-axis'});
    [0,3,6,9,12].forEach(v=>{put('line',{x1:X(v),y1:Y(0)-4,x2:X(v),y2:Y(0)+4,class:'jt-axis'});});
    put('ellipse',{cx:X(6),cy:Y(0),rx:1.5*860/12,ry:17,class:'jt-fixture'});
    put('rect',{x:X(12)-26,y:Y(0)-19,width:52,height:38,rx:3,class:'jt-tray'});
    put('text',{x:X(0),y:22,class:'jt-label jt-mid'},'pickup · 0 cm');
    put('text',{x:X(12),y:22,class:'jt-label jt-mid'},'tray · 12 cm');
    put('text',{x:X(6),y:22,class:'jt-label jt-mid'},'fixture · 6 cm');
    if(b.path)put('path',{d:'M'+X(0)+' '+Y(0)+'C'+X(3)+' '+Y(-3.9)+' '+X(9)+' '+Y(-3.9)+' '+X(12)+' '+Y(0),class:'jt-path'});
    if(b.straight){put('line',{x1:X(0),y1:Y(0),x2:X(12),y2:Y(0),class:'jt-straight'});
      put('path',{d:'M'+(X(6)-9)+' '+(Y(0)-9)+'l18 18m0 -18l-18 18',class:'jt-cross'});}
    if(b.step){put('line',{x1:X(0)+12,y1:Y(0),x2:X(b.step)+4,y2:Y(0),class:'jt-step'});
      put('path',{d:'M'+(X(b.step)+6)+' '+Y(0)+'l-10 -6v12z',class:'jt-head'});
      put('text',{x:X(b.step)+14,y:Y(0)+30,class:'jt-label jt-warm'},'first command +'+b.step.toFixed(3)+' cm');}
    const [bx,by]=b.state==='released'?[X(12),Y(0)]:at(b.x);
    if(b.spread){put('rect',{x:X(b.x-b.spread),y:by-14,width:X(b.spread)-X(0),height:28,class:'jt-spread'});
      put('text',{x:X(b.x),y:by+36,class:'jt-label jt-mid'},'x = '+b.x.toFixed(2)+' cm, σ = '+b.spread.toFixed(2)+' cm');}
    if(b.ghost!=null){const [gx,gy]=at(b.ghost);put('rect',{x:gx-9,y:gy-9,width:18,height:18,class:'jt-ghost'});
      put('text',{x:gx,y:gy-16,class:'jt-label jt-warm jt-mid'},(b.ghostLabel||'predicted')+' '+b.ghost+' cm');}
    const gripAt=b.state==='slip'?b.x+1:b.x;
    if(b.state==='held'||b.state==='slip'){const [hx,hy]=at(gripAt);
      put('path',{d:'M'+(hx-15)+' '+(hy-15)+'v30M'+(hx+15)+' '+(hy-15)+'v30M'+(hx-15)+' '+(hy-15)+'h30',class:'jt-gripper'});}
    put('rect',{x:bx-9,y:by-9,width:18,height:18,rx:2,class:'jt-block'+(b.state==='rewind'?' faded':'')});
    if(b.state==='slip')put('text',{x:bx,y:by-20,class:'jt-label jt-mid'},'lagging');
    if(b.alarm)put('text',{x:X(b.x+1)+22,y:by-14,class:'jt-label jt-alarm'},'⚠ alarm');
    if(b.state==='rewind')put('text',{x:X(0)+22,y:Y(0)-22,class:'jt-label'},'↺ rewind to the recorded demonstrations');
    const where=b.state==='released'?'released over the tray':b.state==='rewind'?'rewound to the start':'at '+b.x+' cm'+(b.state==='slip'?', lagging the gripper':b.state==='held'?', held':'');
    svg.setAttribute('aria-label','Top view of the carry: pickup at 0 cm, fixture at 6 cm, tray at 12 cm. The block is '+where+'.');
    return svg;
  }
  const full=slug+'.html';
  if(!new URL(location.href).searchParams.has('step')){
    const nav=el('nav',null,'read-in-sequence');
    nav.setAttribute('aria-label','Reading mode');
    nav.append(link('Read this chapter one page at a time',urlFor(slug)));
    main.prepend(nav);return;
  }
  const original=Array.from(main.children);
  const sections=original.filter(n=>n.tagName==='SECTION');
  if(!sections.length) return;
  const groups=[[]];
  for(const node of original){
    if(node.tagName==='SECTION')groups.push([node]);
    else if(groups.length>1 && !node.matches('nav,footer,script,style'))groups.at(-1).push(node);
    else groups[0].push(node);
  }
  // Most prefaces repeat the opening. Keep any original interactive/attributed
  // figures, technical notes, and controls that live before the first section.
  const openingExtras=groups[0].filter(n=>!n.matches('header,h1,h2,.kicker,.lede,.eyebrow,nav,footer,script,style'));
  const headingFor=i=>i===0?chapter.headline:(sections[i-1].querySelector('h2,h3')?.textContent.trim()||'Continue the chapter');
  const last=sections.length;
  const feedback='../index.html#'+chapter.section;
  const sectionNotes=[];
  for(const anchor of main.querySelectorAll('a[href]')){
    const path=anchor.getAttribute('href');
    if(path===feedback)sectionNotes.push(anchor);
    const target=chapters.find(c=>path===c.id+'.html');
    if(target)anchor.href=urlFor(target.id);
  }
  document.body.classList.add('guided');
  document.querySelectorAll('body > header, body > nav, body > footer, main .next').forEach(n=>n.setAttribute('data-reader-chrome',''));
  const bar=el('header',null,'reader-bar');
  const brand=link('Physical AI','../index.html#coursework','reader-brand');
  const book=el('span','The blue block','reader-book');
  const menu=el('details',null,'reader-menu');const summary=el('summary','Contents');menu.append(summary);
  const menuPanel=el('nav',null,'reader-contents');menuPanel.setAttribute('aria-label','Course contents');
  const chapterMenu=el('div'),pageMenu=el('div');
  chapterMenu.append(el('h2','Chapters'));pageMenu.append(el('h2',chapter.title));
  acts.forEach((act,k)=>{
    chapterMenu.append(el('h3','Act '+roman[k]+' · '+act.title,'contents-act'));
    chapters.forEach((c,i)=>{
      if(c.act!==act.id)return;
      const a=link(String(i+1).padStart(2,'0')+'   '+c.title,urlFor(c.id));
      if(c.id===slug)a.setAttribute('aria-current','true');
      chapterMenu.append(a);
    });
  });
  const stepLinks=[];
  for(let i=0;i<=last;i++){
    const a=link(headingFor(i),urlFor(slug,i));stepLinks.push(a);pageMenu.append(a);
  }
  menuPanel.append(chapterMenu,pageMenu);menu.append(menuPanel);
  bar.append(brand,book,menu,link('Comment',feedback,'reader-comment'));
  document.body.prepend(bar);
  // Chapter strip grouped by act. Each tick opens that chapter.
  const strip=el('nav',null,'reader-strip');strip.setAttribute('aria-label','Chapters by act');
  acts.forEach((act,k)=>{
    const members=chapters.map((c,i)=>[c,i]).filter(([c])=>c.act===act.id);
    const group=el('div',null,'strip-act'+(chapter.act===act.id?' here':''));group.style.flexGrow=String(members.length);
    const row=el('div',null,'strip-row');
    members.forEach(([c,i])=>{
      const t=link('',urlFor(c.id));t.title=(i+1)+' · '+c.title;t.setAttribute('aria-label','Chapter '+(i+1)+': '+c.title);
      if(i<=chapterIndex)t.className=i===chapterIndex?'current':'past';
      if(i===chapterIndex)t.setAttribute('aria-current','true');
      row.append(t);
    });
    group.append(row,el('span','Act '+roman[k]+' · '+act.title,'strip-label'));strip.append(group);
  });
  bar.after(strip);

  const opening=el('div',null,'reader-opening');const intro=el('div',null,'opening-copy');
  const prevChapter=chapters[chapterIndex-1],nextChapter=chapters[chapterIndex+1];
  intro.append(el('p',chapter.group,'reader-phase'),el('h1',chapter.headline),el('p',chapter.text,'reader-lede'));
  const figure=el('figure',null,'opening-figure'),canvas=el('canvas'), caption=el('figcaption'),controls=el('div',null,'figure-switch');
  canvas.setAttribute('role','img');canvas.setAttribute('aria-label',chapter.headline+' '+chapter.captions[0]);
  const note=el('p',chapter.captions[0]);note.setAttribute('aria-live','polite');
  let alternate=false;
  const tabs=chapter.choices.map((label,i)=>{
    const b=el('button',label);b.type='button';b.setAttribute('aria-pressed',String(!i));
    b.addEventListener('click',()=>{
      alternate=Boolean(i);tabs.forEach((t,j)=>t.setAttribute('aria-pressed',String(j===i)));
      note.textContent=chapter.captions[i];canvas.setAttribute('aria-label',chapter.captions[i]);
      window.drawStoryFigure(canvas,slug,alternate);
    });
    controls.append(b);return b;
  });
  caption.append(controls,note);figure.append(canvas,caption);
  // Where the block is in the attempt, then what this chapter takes in and hands on.
  const moment=el('div',null,'story-moment');
  const momentText=el('div',null,'story-when');momentText.append(el('strong','Chapter '+(chapterIndex+1)+' of '+chapters.length+'  ·  Act '+roman[actIndex]+' · '+acts[actIndex].title),el('p',chapter.moment||''));
  if(prevChapter&&prevChapter.recap){
    const recap=el('aside',null,'story-previously');
    recap.append(el('span','Previously · '+String(chapterIndex).padStart(2,'0')+' '+prevChapter.title),el('p',prevChapter.recap));
    momentText.append(recap);
  }
  moment.append(momentText,journeyTrack(chapter));
  const io=el('div',null,'story-io');
  const card=(cls,tag,data)=>{const c=el('div',null,'story-card '+cls);c.append(el('span',tag),el('b',data.label),el('p',data.value));return c;};
  if(chapter.receives)io.append(card('in','Arrives'+(prevChapter?' from '+String(chapterIndex).padStart(2,'0')+' '+prevChapter.title:''),chapter.receives));
  io.append(el('div','This chapter','story-io-here'));
  if(chapter.produces)io.append(card('out','Hands on'+(nextChapter?' to '+String(chapterIndex+2).padStart(2,'0')+' '+nextChapter.title:' to the next attempt'),chapter.produces));
  opening.append(moment,intro,figure,io);
  const marker=el('p',null,'reader-location');main.prepend(marker,opening);
  const transition=el('aside',null,'reader-handoff');
  transition.append(el('strong','Carry this forward'));
  if(chapter.produces){const packet=el('p',null,'handoff-packet');packet.append(el('span',chapter.produces.label),el('b',chapter.produces.value));transition.append(packet);}
  transition.append(el('p',chapter.handoff));
  const onward=nextChapter?link('Next · '+String(chapterIndex+2).padStart(2,'0')+' '+nextChapter.title+' — '+nextChapter.headline+' →',urlFor(nextChapter.id),'handoff-next')
    :link('Start the next attempt · 01 '+chapters[0].title+' ↺',urlFor(chapters[0].id),'handoff-next');
  transition.append(onward);main.append(transition);

  const dock=el('nav',null,'reader-dock');dock.setAttribute('aria-label','Page navigation');
  const dockInner=el('div',null,'dock-inner');dock.append(dockInner);
  const back=link('← Previous','#','reader-prev'),next=link('Next →','#','reader-next');
  const position=el('div',null,'reader-position'),count=el('span'),progress=el('progress');
  position.append(count,progress);dockInner.append(back,position,next);document.body.append(dock);
  const access=el('div',null,'reader-access');access.append(link('Read the whole chapter',full),link('Comment on this section',feedback));main.append(access);
  function controlsFor(i){
    const previous=chapters[chapterIndex-1],following=chapters[chapterIndex+1];
    back.href=i?urlFor(slug,i-1):previous?urlFor(previous.id,'last'):'../index.html#coursework';
    const dest=i<last?headingFor(i+1):following?.title;
    next.textContent=dest?'Next →':'Finish · course notebook';
    next.setAttribute('aria-label',dest?'Next: '+dest:'Finish in the course notebook');
    next.title=dest||'Course notebook';
    next.href=i<last?urlFor(slug,i+1):following?urlFor(following.id):'../index.html#progress';
  }
  let current=-1;
  function readURL(){
    const url=new URL(location.href), raw=url.searchParams.get('step');
    let i=raw==='last'?last:Math.max(0,Math.min(last,Number.parseInt(raw,10)||0));
    if(url.hash){
      const anchor=document.getElementById(decodeURIComponent(url.hash.slice(1)));
      const section=sections.findIndex(s=>s===anchor||s.contains(anchor));
      if(section>=0)i=section+1;
    }
    return i;
  }
  function show(moveFocus=false){
    current=readURL();menu.open=false;
    groups.forEach((group,i)=>group.forEach(n=>n.toggleAttribute('data-reader-hidden',i===0?current!==0||!openingExtras.includes(n):i!==current)));
    opening.hidden=current!==0;marker.hidden=current===0;transition.hidden=current!==last;
    marker.textContent='Chapter '+(chapterIndex+1)+' / '+chapters.length+'   ·   '+chapter.title;
    count.textContent='Page '+(current+1)+' of '+(last+1);progress.max=last+1;progress.value=current+1;progress.setAttribute('aria-label',count.textContent);
    stepLinks.forEach((a,i)=>{if(i===current)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
    controlsFor(current);
    const noteURL='../index.html?lesson='+slug+'&page='+current+'#'+chapter.section;
    sectionNotes.forEach(a=>a.href=noteURL);
    bar.querySelector('.reader-comment').href=noteURL;
    access.lastElementChild.href=noteURL;
    document.title=headingFor(current)+' · Physical AI';
    try{localStorage.setItem('physical-ai-reading-place',JSON.stringify({id:slug,step:current,title:chapter.title}));}catch{}
    if(current===0)window.drawStoryFigure(canvas,slug,alternate);
    window.dispatchEvent(new Event('resize'));
    if(moveFocus){
      const title=current===0?opening.querySelector('h1'):sections[current-1].querySelector('h2,h3');
      if(title){title.tabIndex=-1;title.focus({preventScroll:true});}
      window.scrollTo(0,0);
    }
  }
  document.addEventListener('click',e=>{
    if(menu.open&&!menu.contains(e.target))menu.open=false;
    const a=e.target.closest('a');
    if(!a||e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey||a.target)return;
    const u=new URL(a.href);
    if(u.origin===location.origin&&u.pathname===location.pathname&&u.searchParams.has('step')){
      e.preventDefault();window.history.pushState({},'',u);show(true);
    }
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&menu.open){menu.open=false;summary.focus();}
  });
  window.addEventListener('popstate',()=>show(true));
  window.addEventListener('hashchange',()=>show());
  window.addEventListener('pageshow',e=>{if(e.persisted)show();});
  let priorWidth=0;
  new ResizeObserver(()=>{if(current===0&&canvas.clientWidth!==priorWidth){priorWidth=canvas.clientWidth;window.drawStoryFigure(canvas,slug,alternate);}}).observe(figure);
  show();
})();
