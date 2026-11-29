"use strict";

const calibration = [[-2, -1.5], [2, 1.5], [4, 3]];
const fittedGain = calibration.reduce((sum, [u, dx]) => sum + u * dx, 0) /
  calibration.reduce((sum, [u]) => sum + u * u, 0);
const start = 6;
const goal = 12;
const camera = 8;
const byId = id => document.getElementById(id);
const number = value => String(Number(value.toFixed(2)));
const colors = ["#12669a", "#ac482c"];

function draw(sequences, posterior) {
  const canvas = byId("branches");
  const {width, height} = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const ticks = sequences[0].length - 1;
  const left = 35, right = width - 23, top = 30, bottom = height - 30;
  const x = k => left + k * (right - left) / ticks;
  const y = v => bottom - (v - 4) * (bottom - top) / 14;
  function line(points, color, weight = 1, dash = []) {
    ctx.beginPath();
    points.forEach(([a,b], i) => i ? ctx.lineTo(a,b) : ctx.moveTo(a,b));
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.font = "12px system-ui";
  ctx.textAlign = "right";
  ctx.fillStyle = "#28464d";
  ctx.fillText("cm", left - 6, 14);
  for (let v = 4; v <= 18; v += 2) {
    line([[left,y(v)],[right,y(v)]], v === goal ? "#526b55" : "#d5dfe1", v === goal ? 2 : 1, v === goal ? [4,4] : []);
    ctx.fillText(v, left - 7, y(v) + 4);
  }
  ctx.textAlign = "center";
  for (let t = 0; t <= ticks; t++) ctx.fillText("t" + t, x(t), bottom + 19);
  sequences.forEach((series, i) => {
    line(series.map((v,t) => [x(t),y(v)]), colors[i], 3);
    ctx.fillStyle = colors[i];
    series.forEach((v,t) => {
      ctx.beginPath();
      ctx.arc(x(t), y(v), 4.5, 0, 2 * Math.PI);
      ctx.fill();
    });
    const last = series[ticks];
    ctx.textAlign = "right";
    ctx.fillText(i ? "+4" : "+2", right - 8, y(last) - 8);
  });
  if (posterior !== null) {
    ctx.fillStyle = "#34265d";
    ctx.save();
    ctx.translate(x(1), y(posterior));
    ctx.rotate(Math.PI / 4);
    ctx.fillRect(-4, -4, 8, 8);
    ctx.restore();
  }
}

function render() {
  const gain = byId("predictor").value === "fit" ? fittedGain : 1;
  const horizon = Number(byId("horizon").value);
  const sequences = [2, 4].map(u => Array.from({length:horizon+1}, (_, t) => start + t * gain * u));
  const summary = byId("rollout-readout");
  summary.replaceChildren();
  sequences.forEach((series, i) => {
    const p = document.createElement("p");
    p.textContent = "+" + (i ? 4 : 2) + " cm command · " + series.map(number).join(" → ") + " cm";
    summary.append(p);
  });
  const errors = sequences.map(s => Math.abs(s[horizon] - goal));
  const conclusion = document.createElement("strong");
  const winner = errors[0] < errors[1] ? "+2 cm" : "+4 cm";
  conclusion.textContent = errors[0] === errors[1]
    ? "Both branches finish " + number(errors[0]) + " cm from the center."
    : "The " + winner + " branch finishes closer. Its final distance from the center is " + number(Math.min(...errors)) + " cm.";
  summary.append(conclusion);
  const prior = sequences[1][1];
  const kalmanGain = 1 / (1 + 0.25);
  const posterior = prior + kalmanGain * (camera - prior);
  const correction = byId("correction");
  correction.textContent = "The +4 branch predicted " + number(prior) + " cm at tick 1. Assume independent Gaussian errors, prior variance 1 cm² and camera variance 0.25 cm². The camera weight is 1 / (1 + 0.25) = 0.8. The revised center is " +
    number(prior) + " + 0.8 × (8 − " + number(prior) + ") = " + number(posterior) + " cm (purple diamond). Another +4 cm request from there predicts " +
    number(posterior + 4 * gain) + " cm at tick 2. The two lines preserve the original forecasts. This scalar filter illustrates an observation update. Dreamer learns its update in latent space.";
  draw(sequences, correction.hidden ? null : posterior);
}
for (const id of ["predictor","horizon"]) byId(id).addEventListener("change", render);
byId("measure").addEventListener("click", () => {
  const el = byId("correction");
  el.hidden = !el.hidden;
  byId("measure").setAttribute("aria-expanded", String(!el.hidden));
  byId("measure").textContent = el.hidden ? "Use the camera reading" : "Hide the camera update";
  render();
});
window.addEventListener("resize", render);
render();
