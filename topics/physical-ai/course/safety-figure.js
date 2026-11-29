"use strict";
(() => {
 const trace=window.SAFE_TRACE;
 const el=id=>document.getElementById("safe-"+id);
 const canvas=el("drawing"), ctx=canvas.getContext("2d");
 const ink="#193d49", slate="#44636b", blue="#2076a1", rust="#ac512b", teal="#197a71", grid="#becfcd";
 const clipControl=el("clip"), alphaControl=el("alpha"),tickControl=el("tick");
 const labelNames=["Observe the grasp","Pool the token rows","Score one observation","Compare the whole prefix","Report the first crossing"];
 const fmt=n=>n.toFixed(3);
 let stage=0, playTimer;
 function rect(x,y,w,h,fill,stroke,r=5){
   ctx.beginPath();ctx.roundRect(x,y,w,h,r);if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.lineWidth=1.5;ctx.strokeStyle=stroke;ctx.stroke();}
 }
 function line(p,color=ink,w=2,dash=[]){
   ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=w;ctx.setLineDash(dash);
   p.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();ctx.setLineDash([]);
 }
 function label(s,x,y,size=15,color=ink,align="left",weight=550){
   ctx.fillStyle=color;ctx.textAlign=align;ctx.font=weight+" "+size+"px system-ui,sans-serif";ctx.fillText(s,x,y);
 }
 function dot(x,y,r,color){ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();}
 function arrow(x1,y1,x2,y2,color=teal){
   line([[x1,y1],[x2,y2]],color,2.7);const a=Math.atan2(y2-y1,x2-x1);
   line([[x2-8*Math.cos(a-.5),y2-8*Math.sin(a-.5)],[x2,y2],[x2-8*Math.cos(a+.5),y2-8*Math.sin(a+.5)]],color,2.7);
 }
 function heat(v){const amount=Math.min(1,Math.abs(v)/1.2);const end=v>=0?[51,120,148]:[169,99,62];return "rgb("+end.map((n,i)=>Math.round([234,240,237][i]*(1-amount)+n*amount)).join(",")+")";}
 function axisX(t){return 44+t*37.5;}
 function title(s){label(s,24,34,20,ink,"left",650);}
 function scene(id,t) {
   title("Camera view · side elevation");
   rect(25,48,389,185,"#dfece9","#bbcfca",10);
   for(let i=0;i<7;i++)line([[40+i*60,194],[40+i*60,218]],"#cad9d5",1);
   rect(26,202,387,14,"#c2c8ad","#b2b69b",1);
   line([[291,190],[302,204],[367,204],[377,190]],"#618381",4);
   const x=99+t*17, lifted=100;
   line([[x,60],[x,90]],ink,8);rect(x-17,85,34,23,"#759196",ink,4);
   line([[x-21,126],[x-21,104],[x+21,104],[x+21,126]],ink,5);
   const slip=(id==="slip"||id==="hidden")&&t>=4;
   const drop=slip?Math.min(66,(t-3)*17):0;
   const bx=x-(slip?Math.min(34,(t-3)*8):0),by=lifted+19+drop;
   rect(bx-13,by-9,26,25,"#69b8dc",blue,2);line([[bx-13,by-3],[bx+5,by-3],[bx+13,by-9]],blue,1.6);
   if(slip){line([[x,126],[bx,by-10]],rust,2,[4,3]);}
   if(id==="hidden" && t>=4){rect(x-66,111,110,71,"#a8b5ac","#78887e",1);label("Occluder",x-13,154,16,ink,"center");}
   if(id==="glare" && t===4){ctx.fillStyle="#fff7d4";ctx.beginPath();ctx.arc(x,122,37,0,2*Math.PI);ctx.fill();label("Glare",x,129,16,"#80691b","center");}
   label("Tray",333,183,15,slate,"center");label("Illustrated exposure at "+(t*trace.tick_ms)+" ms",25,261,16);
 }
 function branches(t) {
   title("One policy call, two consumers");
   rect(31,86,123,75,"#d5e8ea","#88a9b3",8);label("Frozen VLA",92,117,17,ink,"center");label("last layer",92,140,15,slate,"center");
   line([[155,124],[198,124],[198,78],[235,78]],slate,2);line([[198,124],[198,182],[235,182]],teal,2);
   arrow(211,78,239,78,slate);arrow(211,182,239,182,teal);
   rect(241,47,166,61,"#f0f3ef","#a7bab5");label("Action head",324,72,17,ink,"center");label("→ motor target",324,94,15,slate,"center");
   rect(241,151,166,61,"#d8ece3","#75a597");label("SAFE probe",324,177,17,ink,"center");label("→ failure score",324,200,15,teal,"center");
   label("Tick "+t+" · features reused from the same policy call",28,250,15,slate);
 }
 function matrix(clip,t){
   title("Seven pre-logit token features");
   const data=clip.tokens[t];
   for(let j=0;j<4;j++)label("f"+(j+1),128+j*67,63,15,slate,"center");
   data.forEach((row,i)=>{
     label("token "+(i+1),31,88+i*23,13);
     row.forEach((v,j)=>{rect(95+j*67,72+i*23,63,21,heat(v),null,2);
       label(v.toFixed(2),126+j*67,87+i*23,13,Math.abs(v)>.65?"white":ink,"center");});
   });
   label("Each column is a synthetic latent coordinate.",24,258,15,slate);
 }
 function pooled(clip,t){
   title("Average each column across tokens");
   const vals=clip.features[t],mid=218;
   line([[mid,61],[mid,209]],"#a2b9b6",1);
   vals.forEach((v,i)=>{
     const y=76+i*33;label("f"+(i+1),28,y+4,15);line([[78,y],[356,y]],"#d5e2de",1);
     const end=mid+v*103;line([[mid,y],[end,y]],v>=0?blue:rust,9);dot(end,y,5,v>=0?blue:rust);label(v.toFixed(2),404,y+5,15,ink,"right");
   });
   label("−",94,225,16,rust);label("0",mid,225,16,slate,"center");label("+",330,225,16,blue);
   label("One input vector for the probe at this tick.",24,258,15,slate);
 }
 function network(clip,t){
   title("Dense layers at tick "+t);
   const f=clip.features[t],h=clip.hidden[t],cols=[58,218,366],sy=(i,n)=>72+i*145/(n-1);
   const weights=trace.weights;
   for(let k=0;k<5;k++){
     f.forEach((_,j)=>line([[cols[0],sy(j,4)],[cols[1],sy(k,5)]],weights["0.weight"][k][j]>=0?"#a6c7c6":"#ddc3ab",1+Math.abs(weights["0.weight"][k][j])*.65));
     line([[cols[1],sy(k,5)],[cols[2],139]],h[k]>.01?"#70a5a1":"#d5dfda",h[k]>.01?2.5:1);
   }
   f.forEach((v,j)=>{dot(cols[0],sy(j,4),11,heat(v));label((j+1).toString(),cols[0],sy(j,4)+4,11,ink,"center");});
   h.forEach((v,k)=>{dot(cols[1],sy(k,5),11,v>.01?teal:"#c4cfca");label((k+1).toString(),cols[1],sy(k,5)+4,11,v>.01?"white":ink,"center");});
   dot(cols[2],139,15,blue);label("z",cols[2],144,15,"white","center");
   label("4 inputs",cols[0],250,15,ink,"center");label("5 after ReLU",cols[1],250,15,ink,"center");label("1 logit",cols[2],250,15,ink,"center");
 }
 function sigmoid(clip,t){
   title("Turn the logit into an increment");
   const px=z=>43+(z+6)/12*346,py=p=>204-p*126;
   line([[40,72],[40,206],[397,206]],grid);
   line(Array.from({length:61},(_,i)=>{const z=-6+i*.2;return[px(z),py(1/(1+Math.exp(-z)))];}),teal,3);
   [-6,0,6].forEach(v=>label(String(v),px(v),226,14,slate,"center"));
   [0,.5,1].forEach(v=>label(String(v),32,py(v)+3,14,slate,"right"));
   const z=clip.logits[t],inc=clip.increments[t];
   const x=px(Math.max(-6,Math.min(6,z))),y=py(inc);line([[x,204],[x,y],[41,y]],"#819c96",1.5,[4,4]);dot(x,y,6,rust);
   label("σ("+fmt(z)+") = "+fmt(inc),24,258,17,ink,"left",650);
 }
 function scorePlot(clip,t,band){
   title("Score and calibrated upper band");
   const high=Math.max(1.35,...clip.scores,...band)*1.06;
   const py=v=>213-v/high*147;
   for(let j=0;j<4;j++){const val=high*j/3;line([[43,py(val)],[391,py(val)]],"#d0dcd8",1);label(val.toFixed(1),36,py(val)+4,12,slate,"right");}
   line(band.map((v,i)=>[axisX(i),py(v)]),rust,2.7,[6,4]);line(clip.scores.slice(0,t+1).map((v,i)=>[axisX(i),py(v)]),blue,3.4);
   line([[axisX(t),64],[axisX(t),213]],"#809a97",1,[2,3]);dot(axisX(t),py(clip.scores[t]),6,blue);
   [0,3,6,9].forEach(v=>label(String(v),axisX(v),234,13,slate,"center"));
   line([[24,256],[49,256]],blue,3);label("score",55,261,14);line([[125,256],[150,256]],rust,2,[4,3]);label("threshold",157,261,14);
 }
 function accumulated(clip,t,band){
   title("Evidence collected over time");
   const max=Math.max(1,...clip.increments);const bottom=199;
   clip.increments.forEach((v,i)=>{
     const x=37+37*i;const ht=Math.max(1,v/max*122);
     rect(x,bottom-ht,25,ht,i<=t?(i===t?rust:teal):"#d8e2dd",null,2);label(String(i),x+12,220,13,slate,"center");
   });
   label("Per-tick increments",25,63,15,slate);line([[35,bottom+2],[397,bottom+2]],grid,1);
   label("At tick "+t+": "+fmt(clip.scores[t])+" compared with "+fmt(band[t]),25,256,16);
 }
 function timeline(clip,t,first){
   title("Outcome and first alarm");
   const x=n=>53+n*35;
   label("Physical event",25,72,16,slate);line([[x(0),100],[x(9),100]],grid,3);
   label("Detector",25,150,16,slate);line([[x(0),179],[x(9),179]],grid,3);
   for(let i=0;i<=9;i++){dot(x(i),100,i===clip.onset&&i<=t?7:2,i===clip.onset&&i<=t?rust:grid);dot(x(i),179,first===i&&i<=t?7:2,first===i&&i<=t?blue:grid);}
   if(clip.onset!==null && clip.onset<=t)label("Slip · "+clip.onset,x(clip.onset),125,14,rust,"center");
   if(first>=0 && first<=t)label("Alarm · "+first,x(first),205,14,blue,"center");
   line([[x(t),83],[x(t),188]],"#75918e",1,[2,3]);label("Tick "+t+" · "+(t*trace.tick_ms)+" ms",25,254,16,ink);
 }
 function supervisor(clip,t,first){
   title("Supervisor receives the event");
   const alarm=first>=0 && first<=t, state=alarm?"Warning latched":"Watching";
   rect(34,63,191,56,alarm?"#f1decd":"#dcece3",alarm?"#bf8662":"#85aa97",5);label(state,129,98,18,alarm?rust:teal,"center");
   arrow(131,120,131,145,alarm?rust:teal);
   rect(34,146,348,63,"#edf3f0","#a4bab5",5);
   label(alarm?"Pause new transport targets":"Accept the next observation",49,174,18,ink);
   label(alarm?"Request a grasp check.":"Compare its score with its band.",49,196,15,slate);
   label("Illustrative response policy",25,254,15,slate);
 }
 function draw(pair){
   const width=Math.max(260,canvas.clientWidth);const stacked=width<640;
   const nominal=stacked?446:892, height=stacked?565:282;
   const factor=width/nominal,dpr=Math.min(window.devicePixelRatio||1,3);
   canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*factor*dpr);canvas.style.height=height*factor+"px";
   ctx.setTransform(dpr*factor,0,0,dpr*factor,0,0);ctx.fillStyle="#e7f0eb";ctx.fillRect(0,0,nominal,height);
   pair.forEach((fn,i)=>{ctx.save();ctx.translate(i&&!stacked?446:0,i&&stacked?282:0);fn();ctx.restore();});
   if(stacked)line([[18,281],[428,281]],"#bdd0c9",1);else line([[445,20],[445,261]],"#bdd0c9",1);
 }
 function render(){
   const id=clipControl.value,a=alphaControl.value,t=Number(tickControl.value),clip=trace.clips[id],band=trace.bands[a];
   const first=clip.scores.findIndex((v,i)=>v>=band[i]);
   const fired=first>=0 && first<=t;
   const previous=t===0?0:clip.scores[t-1], delta=first<0||clip.onset===null?null:(first-clip.onset)*trace.tick_ms;
   const math=[
     "Policy call at "+t*trace.tick_ms+" ms → 7 token positions → last-layer feature tap",
     "Mean of column 1 = ("+clip.tokens[t].map(row=>row[0].toFixed(2)).join(" + ")+") / 7 ≈ "+fmt(clip.features[t][0]),
     "score["+t+"] = "+fmt(previous)+" + sigmoid("+fmt(clip.logits[t])+") = "+fmt(clip.scores[t]),
     "score "+fmt(clip.scores[t])+(clip.scores[t]>=band[t]?" ≥ ":" < ")+"threshold "+fmt(band[t])+" at tick "+t+" · α = "+(Number(a)/100),
     fired?"First warning at tick "+first+" ("+first*trace.tick_ms+" ms). "+(delta===null?"Ground truth: completed successfully.":"Delay from authored slip onset: "+delta+" ms."):
       (t===9?"No warning during the clip. "+(clip.success?"The task succeeded.":"The slip was missed."):"No warning through tick "+t+". The next observation can change the decision.")
   ];
   const stories=[
     "The camera sketch depicts the selected clip. The action head and the monitor share the policy’s hidden representation. The illustrative scene supplies the context for this numerical trace.",
     "Average across the seven action-token positions at the current tick. This keeps the feature axis intact. The table shows the numbers fed to the pooling method, rounded for display.",
     "W₁e + b₁ mixes four coordinates. ReLU keeps positive hidden values. W₂h + b₂ combines five units into a logit. Its sigmoid supplies a positive increment. The monitor adds it to the earlier score.",
     "The orange dashed curve sets a separate limit at each tick. Only the blue prefix has been observed. Higher α can give an earlier warning and can also flag a successful rollout.",
     "The supervisor remembers the earliest threshold crossing. The upper timeline shows the authored slip time for comparison. Only the detector’s alarm is available to the runtime supervisor."
   ];
   const captions=["A camera can lose sight of a slipping object while the policy keeps issuing plausible motion.","Synthetic token features at the selected tick, taken from the CPU run. Warm and cool cells encode signed values.","The lines represent trained dense weights. Green hidden units have positive activations. The dot is the actual sigmoid output.","The blue score uses past and current increments. The orange band was fitted before evaluating this clip. Pale bars are later recorded increments shown retrospectively.","The scenario label and authored event time are available to the evaluator. A supervisor receives a warning with a timestamp."];
   el("title").textContent=(stage+1)+". "+labelNames[stage];el("story").textContent=stories[stage];
   el("equation").textContent=math[stage];el("caption").textContent=captions[stage];
   el("now").textContent=t+" / 9 · "+t*trace.tick_ms+" ms";
   const pairs=[[()=>scene(id,t),()=>branches(t)],[()=>matrix(clip,t),()=>pooled(clip,t)],[()=>network(clip,t),()=>sigmoid(clip,t)],[()=>scorePlot(clip,t,band),()=>accumulated(clip,t,band)],[()=>timeline(clip,t,first),()=>supervisor(clip,t,first)]];
   draw(pairs[stage]);canvas.setAttribute("aria-label",labelNames[stage]+". "+clip.name+". "+math[stage]);
   document.querySelectorAll(".safe-stages [data-stage]").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.stage===stage)));
 }
 function stop(){clearInterval(playTimer);playTimer=null;el("play").textContent="▶ Replay ticks";el("play").setAttribute("aria-pressed","false");}
 document.querySelectorAll(".safe-stages [data-stage]").forEach(b=>b.addEventListener("click",()=>{stage=+b.dataset.stage;render();}));
 for(const control of [clipControl,alphaControl,tickControl])control.addEventListener(control===tickControl?"input":"change",()=>{stop();render();});
 el("play").addEventListener("click",()=>{
   if(playTimer){stop();return;}
   tickControl.value=0;render();el("play").textContent="Ⅱ Pause ticks";el("play").setAttribute("aria-pressed","true");
   playTimer=setInterval(()=>{const t=+tickControl.value;if(t===9){stop();return;}tickControl.value=t+1;render();if(t+1===9)stop();},650);
 });
 if(window.ResizeObserver){let last=0;new ResizeObserver(entries=>{const width=entries[0].contentRect.width;if(width!==last){last=width;render();}}).observe(canvas);}
 window.addEventListener("resize",render);document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
 render();
})();
