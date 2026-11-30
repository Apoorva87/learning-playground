(() => {
  const byId=id=>document.getElementById(id);
  const patch=byId('patch-address'), row=byId('activation-row'), channel=byId('channel');
  // Two projector records share one schema: released weights on the real frame, or the earlier seeded run.
  const traces={real:window.projectorTraceReal,seeded:window.projectorTrace};
  let source=traces.real?'real':'seeded', trace=traces[source];
  let layer=0;
  // The shared real camera frame (BridgeData V2 episode 16045, frame 0) and its measured patch features.
  const real=window.openvlaRealRun, frame=new Image(), cosine={};
  let view='frame';
  frame.src='../cases/block-to-tray/assets/real-frame/bridge-ep016045-f000.png';
  const frameReady=()=>frame.complete&&frame.naturalWidth>0;
  function paintInput() {
    const n=Number(patch.value),cx=n%16,cy=Math.floor(n/16),g=byId('patch-camera').getContext('2d');
    if(frameReady()){
      g.drawImage(frame,0,0,256,256);
      const cos=cosine[view];
      if(cos){
        g.fillStyle='rgba(10,24,32,.62)';g.fillRect(0,0,256,256);
        for(let i=0;i<256;i++){
          const s=cos[n*256+i]/255*2-1,t=Math.max(0,s);
          g.fillStyle='rgba(126,226,196,'+(t*t*.95).toFixed(3)+')';g.fillRect(i%16*16,Math.floor(i/16)*16,16,16);
        }
      }
    }else{
      g.fillStyle='#456670';g.fillRect(0,0,256,256);
      for(let j=0;j<16;j++)for(let i=0;i<16;i++){
        g.fillStyle=(i+j)%2?'#42636b':'#486971';g.fillRect(16*i,16*j,15,15);
      }
      g.fillStyle='#d1bd95';g.fillRect(164,126,67,91);g.fillStyle='#817968';g.fillRect(171,133,53,77);
      g.fillStyle='#7caafa';g.fillRect(70,83,54,51);g.fillStyle='#577fc6';g.fillRect(70,124,54,10);
      g.strokeStyle='#b6c7c8';g.lineWidth=9;g.beginPath();g.moveTo(58,107);g.lineTo(58,70);g.lineTo(134,70);g.lineTo(134,107);g.stroke();
    }
    g.strokeStyle='rgba(225,240,236,.28)';g.lineWidth=1;
    for(let i=1;i<16;i++){g.beginPath();g.moveTo(16*i,0);g.lineTo(16*i,256);g.moveTo(0,i*16);g.lineTo(256,i*16);g.stroke();}
    g.lineWidth=3;g.strokeStyle='#ffe4ad';g.strokeRect(cx*16+1.5,cy*16+1.5,13,13);
    let text='Row '+n+' at ('+cx+', '+cy+') → 1,024 + 1,152 values.';
    if(real&&frameReady())text+=' Measured lengths: DINOv2 '+real.vision.dinov2.norm[n].toFixed(1)+', SigLIP '+real.vision.siglip.norm[n].toFixed(1)+'.';
    if(cosine[view]){
      const row=Array.from(cosine[view].subarray(n*256,n*256+256)),best=row.map((v,i)=>[v,i]).filter(([,i])=>i!==n).sort((a,b)=>b[0]-a[0])[0];
      text+=' Most similar other patch in '+(view==='dinov2'?'DINOv2':'SigLIP')+': row '+best[1]+' (cosine '+(best[0]/255*2-1).toFixed(2)+').';
    }
    byId('patch-coordinate').textContent=text;
  }
  frame.addEventListener('load',()=>{paintInput();paintProjection();});
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{
    view=b.dataset.view;paintInput();
    document.querySelectorAll('[data-view]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.view===view)));
  }));
  if(real){
    const inflate=async b64=>{const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
      return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());};
    ['dinov2','siglip'].forEach(k=>inflate(real.vision[k].cosine).then(a=>{cosine[k]=a;if(view===k)paintInput();}));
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
    byId('layer-work').textContent=(record.macs/1e9).toFixed(2)+' billion MACs · '+(source==='real'
      ?(record.time_us/1000).toFixed(2)+' ms for this BF16 matrix operation on the Apple GPU (median of repeated runs).'
      :(record.cpu_us/1000).toFixed(2)+' ms for this profiled CPU matrix operation.');
    const values=record.channels.map(a=>a[c]),limit=Math.max(...values.map(Math.abs));
    const g=byId('patch-heat').getContext('2d'),under=source==='real'&&frameReady();
    if(under)g.drawImage(frame,0,0,256,256);
    g.globalAlpha=under?.82:1;
    values.forEach((v,i)=>{
      const t=Math.abs(v)/limit,high=v<0?[183,155,226]:[117,221,188],low=[33,59,73];
      g.fillStyle='rgb('+low.map((base,k)=>Math.round(base+t*(high[k]-base))).join(',')+')';
      g.fillRect(i%16*16,Math.floor(i/16)*16,16,16);
    });
    g.globalAlpha=1;
    g.strokeStyle='#ffda98';g.lineWidth=2;g.strokeRect(r%16*16+1,Math.floor(r/16)*16+1,14,14);
    byId('activation-number').textContent='Row '+r+', channel '+c+' = '+values[r].toFixed(5)+' before the next operation.';
    document.querySelectorAll('[data-layer]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.layer)===layer)));
    document.querySelectorAll('[data-source]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.source===source)));
    const note=byId('projector-source');
    if(note)note.textContent=source==='real'
      ?'Released OpenVLA-7B weights on the real frame · BF16 on the Apple GPU · '+trace.layers.length+' recorded linear outputs'
      :'Earlier run · seeded random weights and inputs · FP32 on one CPU thread · no visual meaning';
  }
  document.querySelectorAll('[data-source]').forEach(b=>b.addEventListener('click',()=>{
    if(!traces[b.dataset.source])return;source=b.dataset.source;trace=traces[source];paintProjection();
  }));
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
    byId('decoded-action').textContent='Normalized '+norm.toFixed(5)+' → Δx '+(delta>0?'+':'')+delta.toFixed(3)+' cm → target x = '+delta.toFixed(3)+' cm from the pickup point.';
  }
  byId('token-id').addEventListener('change',decode);decode();
  function cache(){
    const t=Number(byId('text-count').value),n=256+t;
    byId('cache-parts').firstElementChild.style.width=256/320*100+'%';byId('cache-parts').lastElementChild.style.width=t/320*100+'%';
    byId('cache-total').textContent='256 image + '+t+' text = '+n+' prefix positions. Logical FP16/BF16 KV cache: '+(n*.5).toFixed(1)+' MiB (blue: 128 MiB vision, amber: '+(t*.5).toFixed(1)+' MiB text).';
  }
  byId('text-count').addEventListener('input',cache);cache();
})();
