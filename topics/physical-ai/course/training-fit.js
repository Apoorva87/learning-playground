"use strict";
const input = id => document.getElementById(id);
const within = n => Math.abs(12-n)<=0.25;
function simulate(x, predict, fraction){
  const path=[x];
  for(let tick=0; tick<8; tick++){
    x+=fraction*predict(12-x);
    path.push(x);
  }
  return path;
}
function draw(path) {
  const canvas=input("train-plot");
  const width=Math.max(300,canvas.clientWidth);
  const height=Math.min(290,Math.max(210,width*.38));
  const scale=window.devicePixelRatio||1;
  canvas.width=Math.round(width*scale);
  canvas.height=Math.round(height*scale);
  canvas.style.height=height+"px";
  const ctx=canvas.getContext("2d");
  ctx.scale(scale,scale);
  const left=41,right=width-21,top=34,bottom=height-40;
  const low=Math.min(8,Math.floor((Math.min(...path)-1)/2)*2);
  const high=Math.max(16,Math.ceil((Math.max(...path)+1)/2)*2);
  const x=t=>left+t*(right-left)/8;
  const y=cm=>bottom-(cm-low)/(high-low)*(bottom-top);
  function line(points,color,dash=[],w=1){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=w;ctx.setLineDash(dash);
    points.forEach(([a,b],i)=>i ? ctx.lineTo(a,b):ctx.moveTo(a,b));
    ctx.stroke();ctx.setLineDash([]);
  }
  ctx.fillStyle="#edf4f3";ctx.fillRect(0,0,width,height);
  ctx.font="13px system-ui";ctx.fillStyle="#365563";
  ctx.fillText("Block position (cm)",9,19);
  const step=high-low>24?8:4;
  for(let cm=4*Math.ceil(low/4);cm<=high;cm+=step){
    line([[left,y(cm)],[right,y(cm)]],"#c4d5d4");ctx.fillText(String(cm),12,y(cm)+4);
  }
  ctx.fillStyle="#d9e8dc";ctx.fillRect(left,y(12.25),right-left,y(11.75)-y(12.25));
  line([[left,y(12)],[right,y(12)]],"#397160",[4,4],2);
  line(path.map((v,i)=>[x(i),y(v)]),"#17598a",[],3);
  for(let i=0;i<path.length;i++){
    ctx.beginPath();ctx.fillStyle="#17598a";ctx.arc(x(i),y(path[i]),3.5,0,2*Math.PI);ctx.fill();
    ctx.fillStyle="#365563";ctx.textAlign="center";ctx.fillText(String(i),x(i),bottom+17);
  }
  ctx.textAlign="right";ctx.fillText("Tick",right,bottom+34);ctx.textAlign="left";
}
function fitAndTest(){
  const gaps=input("train-coverage").value==="one"?[2,4,6]:[-6,-4,-2,2,4,6];
  const pairs=gaps.map(e=>[e,e/2]);
  const useGap=input("train-model").value==="gap";
  const total=fn=>pairs.reduce((sum,pair)=>sum+fn(...pair),0);
  const w=useGap?total((e,u)=>e*u)/total(e=>e*e):total((e,u)=>u)/pairs.length;
  const predict=gap=>useGap?w*gap:w;
  const mse=total((e,u)=>(u-predict(e))**2)/pairs.length;
  const fraction=Number(input("train-response").value);
  const start=Number(input("train-start").value);
  const positions=simulate(start,predict,fraction);
  const score=[7,9,13,17].filter(x=>within(simulate(x,predict,fraction).at(-1))).length;
  input("train-fit").textContent=(useGap?"Fitted gain w = ":"Fitted constant b = ")+w.toFixed(2)+(useGap?"":" cm")+". Training mean squared error = "+mse.toFixed(3)+" cm².";
  input("train-outcome").textContent="From x = "+start+" cm, the final center is "+positions.at(-1).toFixed(3)+" cm. "+(within(positions.at(-1))?"Inside":"Outside")+" the 0.25 cm tolerance. "+score+" of 4 held-out starts finish inside.";
  input("train-pairs").textContent="Signed gap → demonstrated displacement, in cm: "+pairs.map(([e,u])=>e+" → "+u).join(", ")+".";
  input("train-caption").textContent="Blue dots show the executed position. The dashed line is the tray at 12 cm and the green band marks the acceptance interval.";
  input("train-plot").setAttribute("aria-label","Positions by tick in cm: "+positions.map(v=>v.toFixed(2)).join(", ")+". Target 12 cm.");
  draw(positions);
}
for(const id of ["train-coverage","train-model","train-response","train-start"])input(id).addEventListener("change",fitAndTest);
window.addEventListener("resize",fitAndTest);
fitAndTest();
