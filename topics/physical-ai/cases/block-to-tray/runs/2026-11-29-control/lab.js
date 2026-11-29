"use strict";

const reference = [0, 2, 4, 6, 8, 10, 12, 12, 12];
const nudgeTick = 3;

function simulate(push, gain) {
  let open = 0;
  let feedback = 0;
  return reference.map((plan, tick) => {
    if (tick > 0) {
      const previous = reference[tick - 1];
      const advance = plan - previous;
      const nudge = tick === nudgeTick ? push : 0;
      open += advance + nudge;
      feedback += advance + gain * (previous - feedback) + nudge;
    }
    return {tick, plan, open, feedback};
  });
}

const get = id => document.getElementById(id);
const format = value => String(Number(value.toFixed(3))).replace("-", "−");
const signed = value => value > 0 ? "+" + format(value) : format(value);
let data;
let tick;
let gain;
let push;

function describeStep(row) {
  if (tick === 0) return "Both blocks start at 0 cm. Each arm receives the same list of planned positions.";
  if (tick < nudgeTick) return "Both measured centers match the plan. The feedback arm adds zero correction.";
  if (tick === nudgeTick) return push === 0
    ? "The push is zero. Both measured centers still match the plan."
    : "The push shifts each measured center by " + signed(push) + " cm after the command. The feedback arm can use this new reading on the next tick.";
  if (tick === reference.length - 1) return "Release check. The tray center is 12 cm. Compare each final center with the allowed interval from 11.5 to 12.5 cm.";
  if (row.open === row.feedback && row.feedback === row.plan) return "The block centers match the planned position. Neither run needs a correction.";
  if (gain === 0) return "At zero gain the feedback arm ignores the measured error. Its movement matches the open-loop command.";
  if (tick > 6) return "The plan holds at 12 cm. The feedback arm can still use the remaining time to correct its position.";
  return "The open-loop arm repeats the planned displacement. The feedback arm also uses the last measured position to adjust its command.";
}

function describeCalculation(row) {
  const error = row.plan - row.feedback;
  if (tick === reference.length - 1) {
    return "At release the signed feedback error is 12 − " + format(row.feedback) + " = " + format(error) + " cm. Compare its magnitude with the 0.5 cm allowance.";
  }
  const advance = reference[tick + 1] - row.plan;
  const correction = gain * error;
  const command = advance + correction;
  return "At tick " + tick + ", the feedback arm measures " + format(row.feedback) + " cm against a plan of " + format(row.plan) + " cm. Its next command is " +
    format(advance) + " + (" + format(gain) + " × " + format(error) + ") ≈ " + format(command) +
    " cm. The open-loop arm commands " + signed(advance) + " cm.";
}

function drawChart() {
  const canvas = get("chart");
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const left = 30, top = 21, right = width - 14, bottom = height - 30;
  const x = k => left + (right - left) * k / 8;
  const y = value => bottom - (bottom - top) * value / 16;
  function line(points, color, lineWidth, dash = []) {
    ctx.beginPath();
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    points.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillStyle = "#445e5e";
  ctx.fillText("cm", 3, 11);
  ctx.textAlign = "right";
  for (let value = 0; value <= 16; value += 4) {
    line([[left,y(value)],[right,y(value)]], "#d5dfd8", 1);
    ctx.fillText(value, left - 5, y(value) + 4);
  }
  ctx.textAlign = "center";
  reference.forEach((_, k) => ctx.fillText(k, x(k), bottom + 15));
  ctx.fillText("tick", (left + right) / 2, height - 1);
  line([[x(nudgeTick),top],[x(nudgeTick),bottom]], "#b5c3b9", 1, [2,3]);
  ctx.fillText("push", x(nudgeTick), 12);
  const visible = data.slice(0, tick + 1);
  for (const [key, color, weight, radius] of [["open","#ac492f",4,4.5],["feedback","#00776e",2,2.5]]) {
    line(visible.map(row => [x(row.tick),y(row[key])]), color, weight);
    ctx.fillStyle = color;
    visible.forEach(row => {
      ctx.beginPath();
      ctx.arc(x(row.tick),y(row[key]),radius,0,Math.PI*2);
      ctx.fill();
    });
  }
  line(data.map(row => [x(row.tick),y(row.plan)]), "#615d4d", 1.4, [4,4]);
}

function render() {
  tick = Number(get("tick").value);
  gain = Number(get("gain").value);
  push = Number(get("nudge").value);
  data = simulate(push, gain);
  const row = data[tick];
  get("nudge-value").textContent = signed(push) + " cm";
  get("gain-value").textContent = format(gain);
  get("time").textContent = "Tick " + tick + " of 8";
  get("open-value").textContent = format(row.open) + " cm";
  get("closed-value").textContent = format(row.feedback) + " cm";
  const horizontal = cm => (10 + 5 * cm) + "%";
  get("open-block").style.left = horizontal(row.open);
  get("closed-block").style.left = horizontal(row.feedback);
  document.querySelectorAll(".target").forEach(el => { el.style.left = horizontal(row.plan); });
  get("back").disabled = tick === 0;
  get("next").disabled = tick === reference.length - 1;
  get("narration").textContent = describeStep(row);
  get("calculation").textContent = describeCalculation(row);
  const table = get("samples");
  table.replaceChildren();
  for (const sample of data.slice(0, tick + 1)) {
    const tr = table.insertRow();
    for (const value of [sample.tick, sample.plan, sample.open, sample.feedback]) {
      tr.insertCell().textContent = format(value);
    }
  }
  drawChart();
}

get("tick").addEventListener("input", render);
for (const id of ["nudge", "gain"]) {
  get(id).addEventListener("input", () => {
    get("predict").reset();
    get("result").textContent = "";
    render();
  });
}
for (const [id, step] of [["back",-1],["next",1]]) {
  get(id).addEventListener("click", () => {
    get("tick").value = tick + step;
    render();
  });
}

get("predict").addEventListener("submit", event => {
  event.preventDefault();
  const final = data[data.length - 1];
  const openError = Math.abs(final.open - final.plan);
  const feedbackError = Math.abs(final.feedback - final.plan);
  const outcomes = ["neither", "open", "feedback", "both"];
  const descriptions = ["Neither arm is aligned", "Only the open-loop arm is aligned",
    "Only the feedback arm is aligned", "Both arms are aligned"];
  const outcome = Number(openError <= 0.5) + 2 * Number(feedbackError <= 0.5);
  const selected = new FormData(event.currentTarget).get("answer");
  get("result").textContent = (selected === outcomes[outcome] ? "Correct. " : "Check the final distances. ") +
    descriptions[outcome] + ". At tick 8 the open-loop center is " + format(openError) +
    " cm from the tray center and the feedback center is " + format(feedbackError) + " cm away.";
  get("tick").value = 8;
  render();
});
window.addEventListener("resize", drawChart);
render();
