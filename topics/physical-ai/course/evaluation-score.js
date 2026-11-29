(() => {
  // An unset position means the object was still held at the scoring deadline.
  const trials = [
    {label:'Clear view A', group:'Clear view', x:12.1, age:44, helped:false},
    {label:'Clear view B', group:'Clear view', x:11.8, age:49, helped:false},
    {label:'Occlusion A', group:'Occlusion', x:11.2, age:47, helped:false},
    {label:'Occlusion B', group:'Occlusion', x:12.3, age:50, helped:false},
    {label:'Delayed input A', group:'Delayed input', x:12.2, age:95, helped:true},
    {label:'Delayed input B', group:'Delayed input', x:null, age:110, helped:false}
  ];
  const select = document.querySelector('#condition');
  function render() {
    const chosen = trials.filter(t=>select.value==='all' || t.group===select.value);
    const rows = [];
    let placed=0, unassisted=0;
    for(const trial of chosen){
      const inside=trial.x!==null && Math.abs(trial.x-12)<=0.5;
      if(inside) placed++;
      if(inside && !trial.helped) unassisted++;
      const outcome=trial.x===null?'Held at deadline':inside?'In tray':'Outside tray';
      const row=document.createElement('tr');
      for(const value of [trial.label,trial.x===null?'—':trial.x.toFixed(1)+' cm',trial.age+' ms',trial.helped?'Yes':'No',outcome]){
        const cell=document.createElement('td');
        cell.textContent=value;row.append(cell);
      }
      rows.push(row);
    }
    document.querySelector('#records').replaceChildren(...rows);
    document.querySelector('#score').textContent = placed+' / '+chosen.length+' placed in tray · '+unassisted+' / '+chosen.length+' unassisted successes';
    const stale = chosen.filter(t=>t.age>80).length;
    document.querySelector('#interpretation').textContent=stale+' of these '+chosen.length+' attempts crossed the example’s 80 ms image-age limit. The trace records the association. A controlled delay experiment is needed to attribute a failure to latency.';
  }
  select.addEventListener('change',render);render();
})();
