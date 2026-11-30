"use strict";
// Slot counts and default executed prefixes follow the cited sources. π₀.5's prefix is
// illustrative because its paper states none. Reported rates and latencies load only
// through the comparison page, and the caption then names their hardware.
const clocks = {
  vla: {slots:1,start:0,prefix:1,name:"OpenVLA",text:"Seven action-token choices describe this single robot-time slot."},
  oft: {slots:25,start:0,prefix:25,name:"OpenVLA-OFT+ · ALOHA",text:"The ALOHA configuration predicts 25 slots and executes all 25 before it queries again."},
  diff: {slots:16,start:1,prefix:8,name:"Lift Diffusion Policy",text:"The hatched slot belongs to the older observation. The released configuration executes eight slots by default."},
  act: {slots:100,start:0,prefix:100,name:"ACT",text:"Without temporal ensembling ACT executes the whole 100-slot chunk. With ensembling it queries every slot, so set the prefix to 1."},
  pi: {slots:50,start:0,prefix:25,name:"π₀",text:"The paper executes 25 of the 50 slots on its 50 Hz robots, and 16 on its 20 Hz robots, before the next inference."},
  fast: {slots:15,start:0,prefix:8,name:"π₀-FAST · DROID",text:"On DROID it predicts 15-step chunks and executes 8 or 15 open-loop."},
  pi05: {slots:50,start:0,prefix:25,name:"π₀.5",text:"The paper gives a 50-action horizon but no executed prefix. Twenty-five is illustrative."},
  gr00t: {slots:16,start:0,prefix:16,name:"GR00T N1",text:"Each call returns a 16-action chunk. This exercise executes all 16 before the next call."},
  smol: {slots:50,start:0,prefix:50,name:"SmolVLA",text:"Its released configuration executes all 50 actions (n_action_steps = 50) in synchronous mode."}
};
const select = document.getElementById("clock-policy");
const rate = document.getElementById("clock-rate");
const prefix = document.getElementById("clock-prefix");
const inferenceInput = document.getElementById("clock-infer");
const provenance = document.getElementById("clock-provenance");
const teachingNote = "Rate and inference time are teaching assumptions here. Load a model from the comparison to use its reported values.";
function updatePolicyClock(reset=false){
  const model=clocks[select.value];
  prefix.max=model.slots-model.start;
  if(reset)prefix.value=model.prefix;
  prefix.disabled=Number(prefix.max)===1;
  const sent=Number(prefix.value);
  const period=1000/Number(rate.value);
  const inference=Number(inferenceInput.value);
  const round=v=>Math.round(v*10)/10;
  const disturbance=round(inference+period/2);
  const nextObservation=round(inference+period*sent);
  const nextCommand=round(nextObservation+inference);
  const plural=sent===1?" slot":" slots";
  document.getElementById("clock-prefix-out").textContent=sent+plural;
  document.getElementById("clock-infer-out").textContent=inference+" ms";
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
  document.getElementById("clock-why").textContent="The original observation is at 0 ms. The first command starts at "+inference+" ms. After "+sent+" × "+round(period)+" ms of execution, a fresh observation enters the model. In this schedule, "+round(nextCommand-disturbance)+" ms elapse from the shift to a command that can respond.";
}
function ensureRate(hz){
  if(![...rate.options].some(o=>o.value===String(hz))){
    const o=document.createElement("option");o.value=String(hz);o.textContent=hz+" Hz";rate.append(o);
  }
  rate.value=String(hz);
}
// Called by the comparison page: use the model's reported rate and latency where they exist.
window.policyClock={load(id){
  const data=(window.policyModels||[]).find(m=>m.clock===id);
  select.value=id;updatePolicyClock(true);
  const notes=[];
  if(data){
    const hz=Array.isArray(data.rate)?data.rate[1]:data.rate;
    if(hz){ensureRate(hz);notes.push("rate "+hz+" Hz ("+data.rateText+")");}
    else notes.push("no reported rate, so the rate stays a teaching choice");
    if(data.latency){inferenceInput.value=String(Math.round(data.latency));notes.push("inference "+Math.round(data.latency)+" ms ("+data.latencyText+")");}
    else notes.push("no reported latency, so the inference time stays a teaching choice");
  }
  provenance.textContent="Loaded "+(data?data.name:id)+" from the comparison: "+notes.join("; ")+". Reported numbers come from different hardware. The schedule is still synchronous arithmetic.";
  updatePolicyClock();
}};
select.addEventListener("change",()=>{provenance.textContent=teachingNote;updatePolicyClock(true);});
rate.addEventListener("change",()=>updatePolicyClock());
prefix.addEventListener("input",()=>updatePolicyClock());
inferenceInput.addEventListener("input",()=>updatePolicyClock());
provenance.textContent=teachingNote;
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
