"use strict";

const $ = id => document.getElementById(id);
const canvas = $("graphic");
const ctx = canvas.getContext("2d");
const blue = "#286fa6";
const ink = "#203e46";
const teal = "#137c70";
const rust = "#ab4c2d";
const selected = {mode:"vla", step:0};
const sourceBase = "https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/";
const sources = [
  ["Read the Lift observation fields", "config/task/lift_image_abs.yaml#L3-L24"],
  ["See how the encoder builds the conditioning vector", "policy/diffusion_unet_image_policy.py#L131-L141"],
  ["Inspect the denoising loop", "policy/diffusion_unet_image_policy.py#L85-L110"],
  ["Inspect the executable action slice", "policy/diffusion_unet_image_policy.py#L159-L172"]
];

function tokenTrace() {
  const id = Number($("token").value);
  // OpenVLA's defaults have 256 boundaries and 255 bin centers.
  const bin = Math.min(254, Math.max(0, 32000 - id - 1));
  const normalized = -1 + (2 * bin + 1) / 255;
  const cm = normalized * 2;
  return {id, normalized, cm, target:10 + cm};
}
const waypoints = [10,10.5,11,11.5,12,12.5,13,13.5,14,14,14,14,14,14,14,14];
const offsets = [2,-1.4,1.7,-2.4,1.5,2.1,-1.8,1.7,-2.2,1,-1.3,1.8,-1.6,.6,1.4,-.7];
const signed = n => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toFixed(3);
function pages() {
  const t = tokenTrace();
  return selected.mode === "vla" ? [
    ["Where is the blue block?", "The camera shows a gripper, two blocks and a tray. The words “put the blue block in the tray” identify which block matters. Original OpenVLA accepts the image and instruction. The robot can measure its pose separately for control.", "Policy inputs = RGB image + instruction", "A top-down teaching sketch. A ruler in the robot’s frame lets us follow one horizontal coordinate."],
    ["Give the words and pixels a common format", "OpenVLA splits the image into patches. Two vision encoders, DINOv2 and SigLIP, describe each patch. A projection puts their combined features into the language model’s input space. The model reads those features together with the instruction tokens.", "Image features + text tokens → language model", "The colored tiles stand for image patches. The word groups illustrate the instruction. Both drawings simplify the actual token counts."],
    ["Predict numbers as tokens", "The language model generates an action token for each coordinate in turn. Three translations, three rotations and one gripper channel describe one action. Choose a supplied token for horizontal motion and inspect the output of the published decoder.", "ID " + t.id + " → normalized x = " + t.normalized.toFixed(6), "The seven slots belong to one control step. Only the horizontal slot has a supplied value in this probe."],
    ["Turn one coordinate into a target", "The decoder returns a normalized value. With an illustrative displacement range of −2 to +2 cm, multiply it by 2 cm. Add that displacement to the measured 10 cm position to obtain the controller’s next horizontal target. A fresh image would guide the next prediction.", "10 cm + (" + signed(t.cm) + " cm) = " + t.target.toFixed(3) + " cm", "The hollow marker shows the initial gripper center and the solid gripper shows the calculated target. The target assumes ideal execution."]
  ] : [
    ["What can the robot sense?", "In the published Lift setup, Diffusion Policy reads a fixed camera and a wrist camera. It also receives the gripper’s 3D position, orientation and finger positions. Lifting is the task represented in its demonstrations. This configuration has no instruction field.", "Observation = two camera images + robot state", "The sketch shows an outside view and the wrist camera location. The example uses the reaching phase shared by lifting a cube and placing one."],
    ["Keep two recent observations", "For each time point, the encoder turns camera pixels into features and includes the robot measurements. Two consecutive observations give the policy information about motion. The resulting vector guides every denoising step for this action sequence.", "2 observation times → 1 conditioning vector", "Each column is one observation time. The views and the pose come from that same time. These labels describe shapes in the published configuration."],
    ["Refine a whole sequence", "The policy starts with random candidate actions. Its trained network estimates noise using the current sequence, the noise level and the observation features. A scheduler updates all the action slots together. Move the slider to see that idea on an authored horizontal path.", "16 slots × 10 action coordinates for Lift", "The chart plots just x. The slider uses a fixed example curve and hand-chosen offsets. Its four views illustrate refinement and contain no model samples."],
    ["Execute a prefix, then look again", "In this configuration the 16-slot window includes one slot before the executable segment. Starting at slot 1, the controller gets eight targets. It then collects fresh observations and asks the policy for another sequence. A displaced block can change that next prediction.", "Example x targets = [10.5, 11, …, 13.5, 14] cm", "Green marks the eight executable targets. The grey slots are outside this call’s execution window. All positions on the plotted path are supplied examples."]
  ];
}

function box(x,y,w,h,fill,stroke,r=7) {
  ctx.beginPath(); ctx.roundRect(x,y,w,h,r);
  if(fill){ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.6;ctx.stroke();}
}
function line(points,color,width=2,dash=[]) {
  ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=width; ctx.setLineDash(dash);
  points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y)); ctx.stroke(); ctx.setLineDash([]);
}
function label(str,x,y,size=18,color=ink,align="left",weight=600) {
  ctx.fillStyle=color;ctx.textAlign=align;ctx.font=weight+" "+size+"px 'Avenir Next',system-ui,sans-serif";ctx.fillText(str,x,y);
}
function point(x,y,r,color) {ctx.beginPath();ctx.fillStyle=color;ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();}
function cube(x,y,color,shade) {
  box(x-16,y-15,32,32,color,shade,2);
  line([[x-16,y-8],[x+9,y-8],[x+15,y-15]],shade,2);
  line([[x+9,y-8],[x+9,y+17]],shade,2);
}
function claw(x,y,ghost=false) {
  const color = ghost ? "#748d92" : ink;
  ctx.save(); if(ghost)ctx.globalAlpha=.7;
  line([[x-21,y+8],[x-21,y-18],[x+21,y-18],[x+21,y+8]],color,ghost?3:6,ghost?[4,3]:[]);
  if(!ghost){box(x-13,y-47,26,24,"#59747d",ink,3);line([[x,y-48],[x,y-65]],ink,9);}
  ctx.restore();
}
function tabletop() {
  const pos = cm => 42+(cm-7)*38;
  box(24,32,552,234,"#edf3ec","#b6c8c0",10);
  for(let x=pos(8);x<565;x+=38)line([[x,33],[x,265]],"#d8e2d9",1);
  for(let y=62;y<265;y+=34)line([[25,y],[575,y]],"#d8e2d9",1);
  const targetX=pos(19),blockX=pos(14),currentX=pos(10);
  box(targetX-32,105,65,54,"#d8e6dc","#526e65",7); box(targetX-25,112,51,40,"#ebf1e6","#9cafa1",4);
  cube(blockX,136,"#64add5",blue);cube(pos(16),214,"#e4a891","#a75d43");
  label("Blue block",blockX,185,17,blue,"center");label("Tray",targetX,187,17,ink,"center");
  const moving = selected.step===3 && selected.mode==="vla";
  if(moving)claw(currentX,137,true);
  const gripperX=pos(moving ? tokenTrace().target : 10);
  claw(gripperX,137);
  if(moving && Math.abs(tokenTrace().cm)>.001){
    line([[currentX,161],[gripperX,161]],teal,4); point(gripperX,161,4,teal);
  }
  if(selected.mode==="diff"){
    box(currentX-9,101,18,13,"#6abdb3","#195e58",3);
    label("Wrist camera",currentX,64,17,teal,"center");
  } else label(moving ? "Target" : "Gripper",gripperX,185,17,ink,"center");
  line([[pos(8),268],[pos(20),268]],ink);
  for(let n=8;n<=20;n++){const x=pos(n);line([[x,268],[x,274]],ink,1.5);
    if(n%2===0)label(String(n),x,292,14,ink,"center",500);}
  label("x (cm)",558,311,14,ink,"right",600);
}
function patchGrid(x,y) {
  const tones=["#cadbcb","#abc6b7","#dbe3d0","#c5d5c7","#9bc4ca","#5496b5",
    "#d2ded0","#b4c7ba","#aec8c2","#5b9fbd","#cbd9cd","#dfc4ad",
    "#b4c7b7","#dbe2cf","#d0d9ca","#98b7b0","#c7d8c7","#d2dfd1"];
  tones.forEach((color,i)=>box(x+(i%6)*24,y+Math.floor(i/6)*24,22,22,color,null,2));
}
function encode() {
  if(selected.mode==="vla"){
    label("Image patches",45,64,20);patchGrid(45,81);
    label("Instruction",307,64,20);
    [["put the",0,0],["blue block",85,0],["in the tray",0,43]].forEach(([word,x,y])=>{
      const width=word.length*9+19;box(307+x,79+y,width,32,"#faf4e8","#c7ae85",4);
      label(word,315+x,100+y,15,"#6d5533");
    });
    line([[115,166],[115,189],[300,189],[300,209]],"#648f94",2);
    line([[404,166],[404,189],[300,189]],"#648f94",2);
    box(112,208,376,58,"#d8e7ed","#7294a1",7);label("Language model",300,244,23,ink,"center");
  } else {
    [51,310].forEach((x,i)=>{
      label(i?"Current observation":"Previous observation",x,55,20);
      ["Fixed camera","Wrist camera","Gripper pose + fingers"].forEach((word,row)=>{
        box(x,72+row*40,230,31,row===2?"#f4e8d6":"#d5e6e7",row===2?"#c6ae88":"#8fb1b2",4);
        label(word,x+12,94+row*40,16);
      });line([[x+115,194],[x+115,211],[299,211]],"#668c8b");
    });line([[299,211],[299,229]],"#668c8b");
    box(110,229,380,50,"#d7e8e0","#659e8c");label("Observation features",300,260,22,ink,"center");
  }
}
function tokens() {
  const t=tokenTrace();
  label("One control step",40,65,22);
  const dims=["Δx","Δy","Δz","Δrx","Δry","Δrz","Grip"];
  dims.forEach((d,i)=>{
    const x=41+i*75;
    box(x,96,67,51,i?"#e0e9e9":"#d2e8f6",i?"#a4b7b9":blue,6);
    label(d,x+33,128,21,i?ink:blue,"center");
  });
  line([[75,148],[75,187],[115,187]],blue);
  label("ID "+t.id,126,193,20,blue);
  line([[235,185],[274,185]],blue,3);
  label(t.normalized.toFixed(6),289,193,23,ink);
  label("supplied token",126,218,16,"#536d72");
  label("normalized displacement",289,218,16,"#536d72");
}
function chart() {
  const prefix=selected.step===3;
  const level=Number($("refinement").value);
  const fraction=prefix?0:[1,.64,.26,0][level];
  const px=i=>74+i*32,py=v=>250-(v-8)*22;
  label("Horizontal target position (cm)",40,43,20);
  if(prefix)box(px(1)-10,63,px(8)-px(1)+20,188,"#d2e8dc",null,3);
  for(const y of [8,10,12,14,16]){
    line([[61,py(y)],[563,py(y)]],"#afc2c0",1);
    label(String(y),47,py(y)+5,15,ink,"right",500);
  }
  const points=waypoints.map((v,i)=>[px(i),py(v+fraction*offsets[i])]);
  line(points,prefix?"#94a6a5":blue,prefix?2:3);
  if(prefix)line(points.slice(1,9),teal,4);
  points.forEach(([x,y],i)=>point(x,y,4.5,prefix?(i>=1&&i<=8?teal:"#8c9e9d"):blue));
  [0,1,4,8,12,15].forEach(n=>label(String(n),px(n),274,14,ink,"center",500));
  label("Sequence slot",558,301,15,ink,"right",500);
}
function render() {
  const [title,story,value,caption]=pages()[selected.step];
  $("counter").textContent=(selected.mode==="vla"?"Original OpenVLA":"Diffusion Policy · Lift")+" · "+(selected.step+1)+" of 4";
  $("title").textContent=title;$("story").textContent=story;$("value").textContent=value;
  $("caption").textContent=caption;
  const activity=selected.step===0?"Tabletop with gripper, blue block, distractor and tray.":title+".";
  canvas.setAttribute("aria-label",activity+" "+value+". "+caption);
  const src=$("source");
  if(selected.mode==="vla"){src.href="walkthrough.html";src.textContent="Open the source walkthrough";}
  else {const [text,file]=sources[selected.step]; src.href=sourceBase+file;src.textContent=text;}
  $("back").disabled=selected.step===0;
  $("next").disabled=selected.step===3;
  $("tokens").hidden=selected.mode!=="vla" || selected.step<2;
  $("refine").hidden=selected.mode!=="diff" || selected.step!==2;
  $("refinement-value").value=$("refinement").value+" / 3";
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===selected.mode)));
  document.querySelectorAll("[data-step]").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.step)===selected.step)));
  const scale=Math.max(1,Math.min(3, (window.devicePixelRatio || 1) * canvas.clientWidth / 600));
  canvas.width=600*scale;canvas.height=320*scale;
  ctx.setTransform(scale,0,0,scale,0,0);ctx.fillStyle="#e7f0ef";ctx.fillRect(0,0,600,320);
  if(selected.step===0 || (selected.mode==="vla" && selected.step===3))tabletop();
  else if(selected.step===1)encode();
  else if(selected.mode==="vla")tokens();
  else chart();
}
document.querySelectorAll("[data-mode]").forEach(b=>b.addEventListener("click",()=>{selected.mode=b.dataset.mode;render();}));
document.querySelectorAll("[data-step]").forEach(b=>b.addEventListener("click",()=>{selected.step=Number(b.dataset.step);render();}));
$("back").addEventListener("click",()=>{if(selected.step>0)selected.step--;render();});
$("next").addEventListener("click",()=>{if(selected.step<3)selected.step++;render();});
$("token").addEventListener("change",render);
$("refinement").addEventListener("input",render);
document.querySelectorAll("[data-choice]").forEach(b=>b.addEventListener("click",()=>{
  const correct=b.dataset.choice==="vla";
  $("answer").textContent=correct?"Yes. Original OpenVLA receives the instruction, so a different object name can affect its action. The Lift policy receives camera views and robot measurements.":"Check the Observe step for each policy. Original OpenVLA receives the words. The Lift configuration only receives images and robot measurements, so changing the words alone cannot tell it to switch blocks.";
  document.querySelectorAll("[data-choice]").forEach(choice=>choice.setAttribute("aria-pressed",String(choice===b)));
}));
render();
