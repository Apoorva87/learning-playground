(() => {
  const resume=document.querySelector('#resume-story');
  function restore() {
    try{
      const place=JSON.parse(localStorage.getItem('physical-ai-reading-place'));
      const match=Array.from(document.querySelectorAll('#reading-list a')).some(a=>a.getAttribute('href').split('?')[0]==='course/'+place?.id+'.html');
      if(!match||!Number.isInteger(place.step)||place.step<0)return;
      resume.href='course/'+place.id+'.html?step='+place.step;
      resume.textContent='Resume · '+place.title;resume.hidden=false;
    }catch{}
  }
  const observer=new ResizeObserver(entries=>{
    for(const entry of entries){
      const c=entry.target;
      const w=Math.round(c.clientWidth);
      if(w>0&&w!==Number(c.dataset.drawnWidth)){
        c.dataset.drawnWidth=w;window.drawStoryFigure(c,c.dataset.cover,true);
      }
    }
  });
  const watch=()=>document.querySelectorAll('canvas[data-cover]').forEach(c=>observer.observe(c));
  watch();restore();
  // The notebook can replace its coursework section while open.
  new MutationObserver(watch).observe(document.querySelector('#coursework'),{childList:true});
  window.addEventListener('pageshow',restore);
})();
