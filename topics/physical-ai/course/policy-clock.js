"use strict";
const clocks = {
  vla: {slots:1,start:0,prefix:1,name:"OpenVLA",text:"Seven action-token choices can describe this single robot-time slot."},
  diff: {slots:16,start:1,prefix:8,name:"Lift Diffusion Policy",text:"The hatched slot belongs to the older observation. The released configuration executes eight slots by default."},
  pi: {slots:50,start:0,prefix:10,name:"π₀",text:"The original model generates 50 time slots. This exercise starts with an illustrative execution prefix of ten."}
};
const select = document.getElementById("clock-policy");
const rate = document.getElementById("clock-rate");
const prefix = document.getElementById("clock-prefix");
function updatePolicyClock(reset=false){
  const model=clocks[select.value];
  prefix.max=model.slots-model.start;
  if(reset)prefix.value=model.prefix;
  prefix.disabled=Number(prefix.max)===1;
  const sent=Number(prefix.value);
  const period=1000/Number(rate.value);
  const inference=40;
  const disturbance=inference+period/2;
  const nextObservation=inference+period*sent;
  const nextCommand=nextObservation+inference;
  const plural=sent===1?" slot":" slots";
  document.getElementById("clock-prefix-out").textContent=sent+plural;
  const strip=document.getElementById("clock-strip");
  strip.replaceChildren();
  strip.style.setProperty("--slots",model.slots);
  for(let i=0;i<model.slots;i++){
    const slot=document.createElement("span");
    if(i<model.start)slot.className="earlier";
    else if(i<model.start+sent)slot.className="sent";
    strip.append(slot);
  }
  document.getElementById("clock-caption").textContent=model.name+" produces "+model.slots+" robot-time "+(model.slots===1?"slot":"slots")+". Green marks "+sent+" to execute. "+model.text;
  document.getElementById("clock-result").textContent="Shift at "+disturbance+" ms → next observation at "+nextObservation+" ms → first updated command at "+nextCommand+" ms.";
  document.getElementById("clock-why").textContent="The original observation is at 0 ms. The first command starts at 40 ms. After "+sent+" × "+period+" ms of execution, a fresh observation enters the model. In this schedule, "+(nextCommand-disturbance)+" ms elapse from the shift to a command that can respond.";
}
select.addEventListener("change",()=>updatePolicyClock(true));
rate.addEventListener("change",()=>updatePolicyClock());
prefix.addEventListener("input",()=>updatePolicyClock());
updatePolicyClock(true);

const representations={
  vla:{
    dims:7,slots:1,display:"1 × 7 · One instant, seven scalar coordinates",
    input:"One RGB view and the tokenized instruction.",
    network:"Two vision transformers → patch projection → Llama 2 → action tokens.",
    reading:"The orange cell is the first coordinate of this one action. During training its target is a discrete token ID. Generation conditions each following coordinate on earlier ones."
  },
  diff:{
    dims:10,slots:16,display:"16 × 10 · Sixteen instants in the Lift window",
    input:"Two times, each with two cameras plus the measured position, orientation and finger positions.",
    network:"Observation encoder → conditioning features for a temporal U-Net → denoised chunk.",
    reading:"The first dark column refers to the older observation. Orange marks one coordinate at the first executable instant. A denoising iteration updates all 160 numbers before the executable prefix is sliced out."
  },
  pi:{
    dims:7,slots:50,display:"50 × D · The diagram draws seven example coordinates per instant",
    input:"Multiple camera views, words specifying the task and the robot’s joint state.",
    network:"Vision-language backbone + action expert → vector field → continuous chunk.",
    reading:"The orange cell is one continuous coordinate inside the chunk. The action expert jointly updates the time slots. D depends on the robot and its action representation. The colors mark positions in the array."
  }
};
function showRepresentation(id){
  const data=representations[id];
  for(const key of ["input","network"])document.getElementById("repr-"+key).textContent=data[key];
  document.getElementById("repr-shape").textContent=data.display;
  document.getElementById("repr-read").textContent=data.reading;
  const grid=document.getElementById("repr-matrix");
  grid.style.setProperty("--time",data.slots);grid.style.setProperty("--dims",data.dims);
  grid.style.setProperty("--ideal-width",data.slots*18+"px");grid.replaceChildren();
  for(let t=0;t<data.slots;t++)for(let d=0;d<data.dims;d++){
    const item=document.createElement("span");
    if(d===0 && t===(id==="diff"?1:0))item.className="primary";
    else if(t===0)item.className="leading";
    grid.append(item);
  }
  document.querySelectorAll("[data-repr]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.repr===id)));
}
document.querySelectorAll("[data-repr]").forEach(button=>button.addEventListener("click",()=>showRepresentation(button.dataset.repr)));
showRepresentation("vla");
