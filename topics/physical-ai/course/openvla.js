(() => {
  const byId=id=>document.getElementById(id);
  const patch=byId('patch-address'), row=byId('activation-row'), channel=byId('channel');
  const trace=window.projectorTrace;
  let layer=0;
  function paintInput() {
    const n=Number(patch.value),cx=n%16,cy=Math.floor(n/16),g=byId('patch-camera').getContext('2d');
    g.fillStyle='#456670';g.fillRect(0,0,256,256);
    for(let j=0;j<16;j++)for(let i=0;i<16;i++){
      g.fillStyle=(i+j)%2?'#42636b':'#486971';g.fillRect(16*i,16*j,15,15);
    }
    g.fillStyle='#d1bd95';g.fillRect(164,126,67,91);g.fillStyle='#817968';g.fillRect(171,133,53,77);
    g.fillStyle='#7caafa';g.fillRect(70,83,54,51);g.fillStyle='#577fc6';g.fillRect(70,124,54,10);
    g.strokeStyle='#b6c7c8';g.lineWidth=9;g.beginPath();g.moveTo(58,107);g.lineTo(58,70);g.lineTo(134,70);g.lineTo(134,107);g.stroke();
    g.strokeStyle='#b5d2cb50';g.lineWidth=1;
    for(let i=1;i<16;i++){g.beginPath();g.moveTo(16*i,0);g.lineTo(16*i,256);g.moveTo(0,i*16);g.lineTo(256,i*16);g.stroke();}
    g.lineWidth=3;g.strokeStyle='#ffe4ad';g.strokeRect(cx*16+1.5,cy*16+1.5,13,13);
    byId('patch-coordinate').textContent='Row '+n+' at ('+cx+', '+cy+') → 1,024 + 1,152 values.';
  }
  function selectCell(canvas,control,render){
    canvas.addEventListener('click',e=>{
      const box=canvas.getBoundingClientRect();
      const index=(offset,size)=>Math.max(0,Math.min(15,Math.floor(16*offset/size)));
      control.value=index(e.clientY-box.top,box.height)*16+index(e.clientX-box.left,box.width);
      render();
    });
  }
  patch.addEventListener('input',paintInput);selectCell(byId('patch-camera'),patch,paintInput);paintInput();
  for(let i=0;i<8;i++)channel.add(new Option(String(i),String(i)));
  function paintProjection(){
    const record=trace.layers[layer], c=Number(channel.value),r=Number(row.value);
    byId('layer-title').textContent=record.width_in.toLocaleString()+' → '+record.width_out.toLocaleString()+' features';
    byId('layer-work').textContent=(record.macs/1e9).toFixed(2)+' billion MACs · '+(record.cpu_us/1000).toFixed(2)+' ms for this profiled CPU matrix operation.';
    const values=record.channels.map(a=>a[c]),limit=Math.max(...values.map(Math.abs));
    const g=byId('patch-heat').getContext('2d');
    values.forEach((v,i)=>{
      const t=Math.abs(v)/limit,high=v<0?[183,155,226]:[117,221,188],low=[33,59,73];
      g.fillStyle='rgb('+low.map((base,k)=>Math.round(base+t*(high[k]-base))).join(',')+')';
      g.fillRect(i%16*16,Math.floor(i/16)*16,16,16);
    });
    g.strokeStyle='#ffda98';g.lineWidth=2;g.strokeRect(r%16*16+1,Math.floor(r/16)*16+1,14,14);
    byId('activation-number').textContent='Row '+r+', channel '+c+' = '+values[r].toFixed(5)+' before the next operation.';
    document.querySelectorAll('[data-layer]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.layer)===layer)));
  }
  document.querySelectorAll('[data-layer]').forEach(b=>b.addEventListener('click',()=>{layer=Number(b.dataset.layer);paintProjection();}));
  row.addEventListener('input',paintProjection);channel.addEventListener('change',paintProjection);
  selectCell(byId('patch-heat'),row,paintProjection);paintProjection();
  function attention(){
    const q=Number(byId('query-position').value);
    const slots=['Image · block','Image · tray','Instruction','Action token'];
    const scores=q===2?[1.4,.2,.8,0]:[.5,1.3,.9,.2];
    const logits=scores.map((v,i)=>i<=q?Math.exp(v):0),z=logits.reduce((a,b)=>a+b,0);
    const rows=slots.map((name,i)=>{
      const who=document.createElement('span'),bar=document.createElement('i'),pct=document.createElement('small'),row=document.createElement('div');
      row.className='att-row';who.textContent=name;const weight=logits[i]/z;
      bar.style.width=100*weight+'%';pct.textContent=i>q?'masked':(weight*100).toFixed(1)+'%';
      row.append(who,bar,pct);return row;
    });byId('attention-bars').replaceChildren(...rows);
    byId('attention-result').textContent='Allowed scaled scores: '+scores.slice(0,q+1).join(', ')+'. The weights on the allowed value vectors sum to one.';
  }
  byId('query-position').addEventListener('change',attention);attention();
  const measured={31808:.5019607843137255,31872:0,31936:-.5019607843137255};
  function decode(){
    const norm=measured[byId('token-id').value],delta=2*norm;
    byId('token-marker').style.left=(50+norm*44)+'%';
    byId('decoded-action').textContent='Normalized '+norm.toFixed(5)+' → Δx '+(delta>0?'+':'')+delta.toFixed(3)+' cm → target '+(10+delta).toFixed(3)+' cm.';
  }
  byId('token-id').addEventListener('change',decode);decode();
  function cache(){
    const t=Number(byId('text-count').value),n=256+t;
    byId('cache-parts').firstElementChild.style.width=256/320*100+'%';byId('cache-parts').lastElementChild.style.width=t/320*100+'%';
    byId('cache-total').textContent='256 image + '+t+' text = '+n+' prefix positions. Logical FP16/BF16 KV cache: '+(n*.5).toFixed(1)+' MiB (blue: 128 MiB vision, amber: '+(t*.5).toFixed(1)+' MiB text).';
  }
  byId('text-count').addEventListener('input',cache);cache();
})();
