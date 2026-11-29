// The full article remains the source of truth. Guided mode keeps each exercise
// mounted while paging so its inputs and computed handoff stay together.
(() => {
  const chapters=window.physicalStory;
  const slug=location.pathname.split('/').pop().replace(/\.html$/,'');
  const chapterIndex=chapters.findIndex(c=>c.id===slug);
  if(chapterIndex<0) return;
  const chapter=chapters[chapterIndex], main=document.querySelector('main');
  if(!main) return;
  const el=(tag,text,cls)=>{
    const n=document.createElement(tag);if(text)n.textContent=text;if(cls)n.className=cls;return n;
  };
  function link(label,url,cls){
    const a=el('a',label,cls);a.href=url;return a;
  }
  const urlFor=(id,step=0)=>id+'.html?step='+step;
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
  chapters.forEach((c,i)=>{
    const a=link(String(i+1).padStart(2,'0')+'   '+c.title,urlFor(c.id));
    if(c.id===slug)a.setAttribute('aria-current','true');
    chapterMenu.append(a);
  });
  const stepLinks=[];
  for(let i=0;i<=last;i++){
    const a=link(headingFor(i),urlFor(slug,i));stepLinks.push(a);pageMenu.append(a);
  }
  menuPanel.append(chapterMenu,pageMenu);menu.append(menuPanel);
  bar.append(brand,book,menu,link('Comment',feedback,'reader-comment'));
  document.body.prepend(bar);
  const strip=el('div',null,'reader-strip');
  strip.setAttribute('aria-hidden','true');
  chapters.forEach((_,i)=>{const t=el('span');if(i<=chapterIndex)t.className=i===chapterIndex?'current':'past';strip.append(t);});
  bar.after(strip);

  const opening=el('div',null,'reader-opening');const intro=el('div',null,'opening-copy');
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
  opening.append(intro,figure);
  const marker=el('p',null,'reader-location');main.prepend(marker,opening);
  const transition=el('aside',null,'reader-handoff');transition.append(el('strong','Carry this forward'),el('p',chapter.handoff));main.append(transition);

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
    opening.hidden=current!==0;transition.hidden=current!==last;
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
