(() => {
  const key = 'physical-ai-field-notes-v1';
  const localHost = ['127.0.0.1','localhost'].includes(location.hostname) && location.protocol === 'http:';
  const api = '/api/physical-ai/notes';
  const params = new URLSearchParams(location.search);
  const sceneChapter = window.physicalStory?.find(c=>c.id===params.get('lesson'));
  const sceneIndex = Number(params.get('page'));
  const hasScene = params.has('page') && Number.isInteger(sceneIndex) && sceneIndex>=0 && sceneIndex<100;

  const depths = ['Open','Overview','Go deeper','Skip'];
  const forms = new Map();
  let entries = [], mode = 'browser', initialized = false, revision = 0;
  const saveMode = document.getElementById('save-mode');
  function readDevice(){
    const stored=JSON.parse(localStorage.getItem(key) || '[]');
    if (!Array.isArray(stored)) throw Error('Invalid notebook');
    return stored;
  }
  function latestDepth(section) {
    const last = [...entries].reverse().find(n=>n.section===section && n.author==='Learner');
    return last?.depth || 'Open';
  }
  function list(notes, includeSection) {
    const ul = element('ul','','history');
    for(const n of [...notes].reverse()) {
      const li=element('li');
      const time=new Date(n.saved).toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'});
      li.append(element('small',[time,n.author,includeSection?sectionTitles[n.section]:null,
        n.section!=='general' && n.author==='Learner'?n.depth:null].filter(Boolean).join(' · ')));
      if(n.message) li.append(element('p',n.message));
      ul.append(li);
    }
    return ul;
  }
  function render() {
    for (const [section, form] of forms) {
      const saved=entries.filter(n=>n.section===section);
      if(section!=='general'){
        const depth=latestDepth(section);
        document.getElementById('tag-'+section).textContent = saved.some(n=>n.author==='Learner') ? 'Your direction · '+depth : '';
        if (!form.dirty) form.select.value=depth;
        form.history.replaceChildren(list(saved,false));
      }
      form.button.disabled=!initialized || form.saving;
    }
    const selected=Object.keys(courseSections).map(latestDepth);
    const counts=depths.slice(1).map(depth=>[depth,selected.filter(value=>value===depth).length]);
    document.getElementById('directions-count').textContent='Your directions · '+counts.map(([name,n])=>name+' '+n).join(' / ')+' / Open '+selected.filter(d=>d==='Open').length;
    document.getElementById('map-mode').textContent=mode==='workspace'?'Section feedback saves to your private workspace notebook.':'This edition saves section feedback in your browser. Download the HTML notebook to share it.';
    const notebook=document.getElementById('notebook');
    notebook.replaceChildren(entries.length ? list(entries,true) : element('p','Your saved directions, questions and course replies will appear here.'));
  }
  function makeForm(section, host) {
    const form=element('form','','note-form');
    let select;
    const contextual = hasScene && sceneChapter?.section===section;
    const contextLabel = contextual ? sceneChapter.title+' · page '+(sceneIndex+1) : '';
    if(contextual){
      const ref=element('p','This note refers to '+contextLabel+'. ');
      const back=element('a','Return to reading');back.href='course/'+sceneChapter.id+'.html?step='+sceneIndex;
      ref.append(back);form.append(ref);
    }
    if(section!=='general') {
      const label=element('label','Depth for '+sectionTitles[section]);
      select=element('select');
      for(const d of depths){const option=element('option',d==='Open'?'Leave open':d);option.value=d;select.append(option);}
      label.append(select);form.append(label);
    }
    const label=element('label',section==='general'?'Message about the whole course':'Question or comment for this section');
    const message=element('textarea');message.maxLength=5000-(contextual?contextLabel.length+3:0);message.rows=2;message.required=section==='general';label.append(message);
    const button=element('button',section==='general'?'Save message':'Save direction');button.type='submit';button.disabled=true;
    const status=element('p','','form-status');status.setAttribute('role','status');
    const history=element('div');
    form.append(label,button,status);host.append(form,history);
    const state={select,button,message,status,history,dirty:false,saving:false,pending:null};
    forms.set(section,state);
    form.addEventListener('input',()=>{state.dirty=true;state.pending=null;status.textContent='';});
    form.addEventListener('submit',async event=>{
      event.preventDefault();
      if(state.saving || !initialized) return;
      const note=state.pending || {id:crypto.randomUUID(),section,depth:select?select.value:'Open',message:(contextual?'['+contextLabel+']\n':'')+message.value.trim(),author:'Learner',saved:new Date().toISOString()};
      if(section==='general' && !note.message){status.textContent='Write a message first.';return;}
      state.pending=note;state.saving=true;button.disabled=true;message.readOnly=true;if(select) select.disabled=true;
      try {
        if(mode==='workspace'){
          const response=await fetch(api,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(note),signal:AbortSignal.timeout(7000)});
          if(!response.ok) throw Error('Save failed');
          const data=await response.json();
          acceptWorkspace(data);
        }else{
          const current=readDevice();
          if(!current.some(n=>n.id===note.id)) current.push(note);
          localStorage.setItem(key,JSON.stringify(current));entries=current;
        }
        message.value='';state.dirty=false;state.pending=null;
        status.textContent=mode==='workspace'?'Saved to the workspace notebook.':'Saved in this browser. Download the HTML notebook to share it.';
      }catch{
        status.textContent='Could not save. Your draft is here. Try Save again.';
      }finally{state.saving=false;message.readOnly=false;if(select) select.disabled=false;render();}
    });
  }
  for (const section of Object.keys(sectionTitles)) {
    makeForm(section,document.getElementById(section==='general'?'general-note':'notes-'+section));
  }
  function acceptWorkspace(data) {
    if(data.notebook!=='physical-ai' || !Array.isArray(data.entries)) throw Error('Unexpected notebook');
    // The journal only grows. An older poll can finish after a newer save.
    if(mode!=='workspace' || data.entries.length>=revision){
      entries=data.entries;revision=entries.length;
    }
    mode='workspace';
  }
  async function sync() {
    if(localHost){
      try{
        const response=await fetch(api,{cache:'no-store',signal:AbortSignal.timeout(4000)});
        if(!response.ok) throw Error('Notebook unavailable');
        acceptWorkspace(await response.json());
        saveMode.textContent='Connected to your private workspace notebook. Saved messages are available for the next course pass. Course replies appear here while this page is open.';
        initialized=true;render();return;
      }catch{
        if(mode==='workspace'){
          saveMode.textContent='Workspace notebook disconnected. Your saved history is shown below. Reconnecting…';return;
        }
      }
    }
    try{entries=readDevice();initialized=true;
      saveMode.textContent='This edition saves feedback in this browser. Use “Download feedback as HTML” and share the file with your course agent to deliver your choices.';
    }catch{initialized=false;saveMode.textContent='Browser storage is unavailable. Open the local workspace notebook to save feedback.';}
    render();
  }
  document.getElementById('export-notes').addEventListener('click',()=>{
    const doc=document.implementation.createHTMLDocument('Physical AI · Learning feedback');
    doc.documentElement.lang='en';
    const meta=doc.createElement('meta');meta.setAttribute('charset','utf-8');doc.head.prepend(meta);
    doc.body.append(element('h1','Physical AI · Learning feedback'),element('p',new Date().toLocaleString()),list(entries,true));
    const blob=new Blob(['<!doctype html>\n',doc.documentElement.outerHTML],{type:'text/html;charset=utf-8'});
    const url=URL.createObjectURL(blob);const link=element('a');link.href=url;link.download='physical-ai-learning-feedback.html';link.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  });
  sync();
  setInterval(()=>{if(!document.hidden && mode==='workspace') sync();},8000);
  window.addEventListener('focus',()=>{if(mode==='workspace') sync();});
  window.addEventListener('storage',e=>{if(mode==='browser' && e.key===key) sync();});
})();
