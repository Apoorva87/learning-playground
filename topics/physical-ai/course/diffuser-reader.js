(() => {
"use strict";
const data = window.diffuserCapture;
const el = id => document.getElementById("diff-" + id);
const n = (v, digits=2) => Number(v).toFixed(digits).replace("-", "−");
const coords = (x,y) => "(" + n(x) + ", " + n(y) + ")";
const shape = key => data.shapes[key].map(v => v.join(" × ")).join(" → ");
const stages = [
  ["Input", "Transpose the trajectory", "1 × 16 × 4 → 1 × 4 × 16", "The last axis originally contains two actions and two positions. Transposing puts channels before robot time so a one-dimensional convolution can slide along the plan. A sinusoidal embedding of diffusion index k passes through an MLP and conditions all twelve residual blocks."],
  ["Encode", "Build features at three resolutions", shape("encode0") + " · " + shape("down0"), "Two residual blocks learn local combinations of motion and position. A stride-two convolution halves 16 slots to 8. The next encoder pair emits 16 channels, then a second downsample leaves four slots. The deepest encoder pair emits 32 channels."],
  ["Middle", "Mix context in the shortest timeline", shape("middle"), "Two more residual blocks operate on four coarse robot-time slots. Each block adds a projected diffusion embedding between its two convolution blocks. A residual connection adds the input or a channel projection back to the result."],
  ["Skip", "Recover the encoder’s timing information", shape("decode0"), "Concatenate the 32-channel bottleneck with the saved 32-channel encoder map at the same four slots. The first decoder pair compresses 64 channels to 16. At the next resolution another saved map supplies detail at eight slots. Concatenation joins features without adding time steps."],
  ["Upsample", "Restore the original number of slots", shape("up0") + " · " + shape("up1"), "A transposed convolution with kernel width four and stride two doubles temporal length. The decoder does this twice, moving from four slots to eight, then sixteen. Each intermediate feature mixes context from a wider portion of the plan."],
  ["Output", "Produce a clean-table estimate", shape("project"), "A final temporal convolution followed by a pointwise projection produces four predicted features per slot. Transpose back to [1, 16, 4]. The reverse sampler uses the estimate and current noisy table to compute the next mean, adds scheduled noise on nonfinal steps, and restores the endpoint conditions."]
];
let focus = 0;
function surface(canvas) {
  const {width,height} = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  const c = canvas.getContext("2d");
  c.scale(ratio,ratio);
  return {c,width,height};
}
function line(c,points,color,weight=1,dash=[]) {
  c.beginPath(); c.strokeStyle=color; c.lineWidth=weight; c.setLineDash(dash);
  points.forEach(([x,y],i) => i ? c.lineTo(x,y) : c.moveTo(x,y));
  c.stroke(); c.setLineDash([]);
}
function circle(c,x,y,r,fill,stroke) {
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);
  if(fill){c.fillStyle=fill;c.fill();}
  if(stroke){c.strokeStyle=stroke;c.lineWidth=1.5;c.stroke();}
}
function routeChart(rows, selected) {
  const s=surface(el("route")); if(!s)return;
  const {c,width:w,height:h}=s;
  const points = rows.map(row=>row.slice(2));
  const xs = points.map(p=>p[0]), ys = points.map(p=>p[1]);
  const xmin=Math.min(-1.4,...xs)-.4, xmax=Math.max(13.4,...xs)+.4;
  const ymin=Math.min(-3.8,...ys)-.4, ymax=Math.max(3.8,...ys)+.4;
  const scale=Math.min((w-65)/(xmax-xmin),(h-53)/(ymax-ymin));
  const X=x=>(w+13)/2+(x-(xmin+xmax)/2)*scale;
  const Y=y=>(h-6)/2-(y-(ymin+ymax)/2)*scale;
  const left=30,right=w-12,top=14,bottom=h-28;
  c.save(); c.beginPath();c.rect(left,top,right-left,bottom-top);c.clip();
  for(let x=-40;x<=40;x+=2)line(c,[[X(x),top],[X(x),bottom]],"#d0ddd6");
  for(let y=-30;y<=30;y+=2)line(c,[[left,Y(y)],[right,Y(y)]],"#d0ddd6");
  line(c,[[X(0),Y(0)],[X(12),Y(0)]],"#82998f",1,[4,5]);
  circle(c,X(6),Y(0),1.5*scale,"#eed2b8","#aa693c");
  c.fillStyle="#734a30";c.textAlign="center";c.font="11px system-ui";
  if(scale>16)c.fillText("fixture",X(6),Y(0)+4);
  line(c,points.map(([x,y])=>[X(x),Y(y)]),"#18746e",2.6);
  points.forEach(([x,y])=>circle(c,X(x),Y(y),3.3,"#fcf9ec","#18746e"));
  c.lineWidth=2;c.strokeStyle="#487749";c.strokeRect(X(12)-7,Y(0)-7,14,14);
  const [sx,sy]=points[selected];c.save();c.translate(X(sx),Y(sy));c.rotate(Math.PI/4);c.fillStyle="#1e5da2";c.fillRect(-5,-5,10,10);c.restore();
  c.restore();
  c.font="12px system-ui";c.fillStyle="#3d5751";c.textAlign="center";
  for(let x=-36;x<=36;x+=4)if(X(x)>left&&X(x)<right)c.fillText(x,X(x),bottom+15);
  c.textAlign="right";for(let y=-24;y<=24;y+=4)if(Y(y)>top&&Y(y)<bottom)c.fillText(y,left-4,Y(y)+4);
  c.textAlign="right";c.fillText("x (cm)",w-3,h-3);c.textAlign="left";c.fillText("y (cm)",2,12);
  c.font="bold 11px system-ui";c.fillText("Start",X(0)+3,Y(0)+21);
  c.textAlign="right";c.fillText("Tray",X(12)-2,Y(0)+21);
}
function clearance(rows) {
  let min=Infinity;
  for(let i=0;i<rows.length-1;i++){
    const [, ,x,y]=rows[i],dx=rows[i+1][2]-x,dy=rows[i+1][3]-y;
    const sq=dx*dx+dy*dy;
    const t=sq?Math.max(0,Math.min(1,((6-x)*dx-y*dy)/sq)):0;
    min=Math.min(min,Math.hypot(x+t*dx-6,y+t*dy));
  }
  return min-1.5;
}
function replay() {
  const chain=data.captures[el("seed").value+"-"+el("guide").value];
  const index=Number(el("pass").value), t=Number(el("row").value), rows=chain[index], r=rows[t];
  el("count").textContent=index+" of 16";el("row-id").textContent=t+" of 15";
  el("sample").textContent="Row "+t+" · center "+coords(r[2],r[3])+" cm · action "+coords(r[0],r[1])+" cm";
  const gap=clearance(rows);
  el("clear").textContent=gap>=0?"Closest segment clears the exclusion disk by "+n(gap)+" cm.":"A segment enters the exclusion disk by "+n(-gap)+" cm.";
  const first=chain[16][0],next=chain[16][1];
  el("exec").textContent="Completed sample · first command "+coords(first[0],first[1])+" cm · adjacent state difference "+coords(next[2]-first[2],next[3]-first[3])+" cm.";
  routeChart(rows,t);
}
function architecture() {
  const s=surface(el("net"));if(!s)return;
  const {c,width:w,height:h}=s;
  const xs=[.07,.19,.30,.41,.54,.65,.77,.93].map(v=>v*w);
  const ys=[.17,.34,.48,.64,.81,.64,.44,.17].map(v=>v*h);
  const blocks=[16,16,8,4,4,4,8,16];
  const labels=["in","E₀","E₁","E₂","mid","D₀","D₁","out"];
  const highlighted=[[0],[1,2,3],[4],[3,5],[5,6],[7]][focus];
  const radius=Math.min(27,w*.045);
  for(let i=0;i<xs.length-1;i++)line(c,[[xs[i],ys[i]],[xs[i+1],ys[i+1]]],"#73949a",2);
  const skipColor=focus===3?"#b65a32":"#8b9d97";
  line(c,[[xs[2],ys[2]],[xs[2],h*.27],[xs[6],h*.27],[xs[6],ys[6]]],skipColor,focus===3?3:1.5,[5,3]);
  line(c,[[xs[3],ys[3]],[xs[3],h*.48],[xs[5],h*.48],[xs[5],ys[5]]],skipColor,focus===3?3:1.5,[5,3]);
  for(let i=0;i<xs.length;i++){
    const active=highlighted.includes(i), ww=2*radius, hh=24;
    c.fillStyle=active?"#16596d":"#dfebeb";c.strokeStyle=active?"#16596d":"#759ba1";c.lineWidth=1.3;
    c.fillRect(xs[i]-radius,ys[i]-hh/2,ww,hh);c.strokeRect(xs[i]-radius,ys[i]-hh/2,ww,hh);
    c.strokeStyle=active?"#a0d4d2":"#9ab4b7";c.lineWidth=1;
    for(let j=1;j<blocks[i];j++){const x=xs[i]-radius+j*ww/blocks[i];line(c,[[x,ys[i]-hh/2+2],[x,ys[i]+hh/2-2]],c.strokeStyle);}
    c.fillStyle="#254953";c.font="bold "+(w<400?11:13)+"px system-ui";c.textAlign="center";c.fillText(labels[i],xs[i],ys[i]+25);
  }
  c.textAlign="center";c.fillStyle=skipColor;c.font="12px system-ui";c.fillText("saved features",w*.52,h*.24);
}
function selectStage(index){
  focus=index;
  [...el("stages").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(i===focus)));
  const [,name,shapeText,explain]=stages[index];
  el("stage-name").textContent=name;el("shape").textContent=shapeText;el("explain").textContent=explain;
  architecture();
}
stages.forEach(([title],i)=>{const b=document.createElement("button");b.type="button";b.textContent=title;b.addEventListener("click",()=>selectStage(i));el("stages").append(b);});
function bars(id,rows,unit){
  const max=Math.max(...rows.map(r=>r[1]));
  for(const [name,value] of rows){
    const row=document.createElement("div");row.className="diff-bar";
    const label=document.createElement("span");label.textContent=name;
    const track=document.createElement("span");track.className="diff-track";track.setAttribute("aria-hidden","true");
    const fill=document.createElement("i");fill.style.width=value/max*100+"%";track.append(fill);
    const output=document.createElement("b");output.textContent=n(value,unit==="ms"?2:1)+" "+unit;
    row.append(label,track,output);el(id).append(row);
  }
}
bars("bars",[["Single pass (50 repeats)",data.single.median_ms],["16 passes (15 plans)",data.plain.median_ms],["16 guided passes (15 plans)",data.guided.median_ms]],"ms");
bars("regions",data.regions.map(r=>[r.name.slice(3),r.mean_us]),"µs");
el("machine").textContent="PyTorch "+data.torch+" · macOS "+data.cpu+" · one CPU thread · batch 1 · float32 · "+data.parameters.toLocaleString("en-US")+" parameters. Training took "+n(data.training.wall_s)+" s.";
el("loss").textContent=n(data.training.first_20_loss,3)+" to "+n(data.training.last_20_loss,3);
for(const id of ["row","pass"])el(id).addEventListener("input",replay);
for(const id of ["seed","guide"])el(id).addEventListener("change",replay);
const observer = new ResizeObserver(() => { architecture(); replay(); });
observer.observe(el("route"));
observer.observe(el("net"));
selectStage(0);replay();
})();
