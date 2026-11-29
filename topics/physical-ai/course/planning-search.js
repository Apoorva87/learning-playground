"use strict";

const $ = id => document.getElementById(id);
const goal = [12, 0];
const steps = [[2, 0], [0, 2], [0, -2], [-2, 0]];
let history = [[0, 0]];
let plan;
const key = pair => pair.join(",");
const last = items => items[items.length - 1];

function blocked([x, y], gate) {
  if (x !== 6 || gate === "none") return false;
  if (gate === "upper") return y >= 0;
  if (gate === "lower") return y <= 0;
  return gate === "wall" || y === 0;
}

// Dijkstra on the four-connected grid. Equal-cost ties keep the first discovery.
function search(start, gate, fee) {
  const frontier = [{point:start, cost:0}];
  const cost = new Map([[key(start), 0]]);
  const parent = new Map();
  while (frontier.length) {
    frontier.sort((a,b) => a.cost - b.cost);
    const current = frontier.shift();
    const id = key(current.point);
    if (current.cost !== cost.get(id)) continue;
    if (id === key(goal)) {
      const route = [current.point];
      while (parent.has(key(route[0]))) route.unshift(parent.get(key(route[0])));
      return {route, cost:current.cost};
    }
    for (const [dx,dy] of steps) {
      const point = [current.point[0] + dx, current.point[1] + dy];
      const [x,y] = point;
      if (x < 0 || x > 12 || y < -4 || y > 4 || blocked(point, gate)) continue;
      const total = current.cost + 2 + (y > 0 ? fee : 0);
      if (total >= (cost.get(key(point)) ?? Infinity)) continue;
      cost.set(key(point), total);
      parent.set(key(point), current.point);
      frontier.push({point, cost:total});
    }
  }
  return {route:[], cost:Infinity};
}

function draw(gate, fee) {
  const canvas = $("route");
  const {width, height} = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const left = 46, right = width - 33, top = 22, bottom = height - 37;
  const px = x => left + x / 12 * (right - left);
  const py = y => bottom - (y + 4) / 8 * (bottom - top);
  function line(points, color, weight) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    points.forEach(([x,y], i) => i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y)));
    ctx.lineWidth = weight;
    ctx.stroke();
  }
  if (fee) {
    ctx.fillStyle = "#f6ead8";
    ctx.fillRect(left - 10, top - 9, right - left + 20, py(1) - top + 9);
  }
  ctx.font = "12px system-ui";
  for (let x = 0; x <= 12; x += 2) {
    line([[x,-4],[x,4]], "#c5d4d6", 1);
    ctx.fillStyle = "#36535b";
    ctx.textAlign = "center";
    ctx.fillText(x, px(x), bottom + 17);
  }
  ctx.fillText("x (cm)", (right + left) / 2, height - 2);
  for (let y = -4; y <= 4; y += 2) {
    line([[0,y],[12,y]], "#c5d4d6", 1);
    ctx.textAlign = "right";
    ctx.fillText(y, left - 14, py(y) + 4);
    if (blocked([6,y], gate)) {
      const x = px(6), v = py(y);
      ctx.fillStyle = "#fae8de";
      ctx.fillRect(x-10,v-10,20,20);
      ctx.strokeStyle = "#a44226";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x-5,v-5); ctx.lineTo(x+5,v+5);
      ctx.moveTo(x-5,v+5); ctx.lineTo(x+5,v-5);
      ctx.stroke();
      ctx.fillStyle = "#36535b";
    }
  }
  ctx.textAlign = "left";
  ctx.fillText("y (cm)", 0, 10);
  line(history, "#67777b", 3);
  line(plan.route, "#087e77", 4);
  ctx.strokeStyle = "#31724a";
  ctx.beginPath();
  ctx.arc(px(12), py(0), 10, 0, 2 * Math.PI);
  ctx.lineWidth = 3;
  ctx.stroke();
  const [cx,cy] = last(history);
  ctx.fillStyle = "#15508c";
  ctx.fillRect(px(cx)-6,py(cy)-6,12,12);
}

function renderRoute() {
  const current = last(history);
  const gate = $("gate").value;
  const fee = Number($("fee").value);
  for (const option of $("gate").options) option.disabled = blocked(current, option.value);
  plan = search(current, gate, fee);
  $("step").disabled = plan.route.length < 2;
  const where = "Block at (" + current.join(", ") + ") cm. ";
  if (!plan.route.length) {
    $("status").textContent = where + "No feasible route through this crossing. The planner issues no motion. Reopen a lane to continue.";
  } else if (plan.route.length === 1) {
    $("status").textContent = where + "The block center reached the tray. The horizontal carry is complete.";
  } else {
    const distance = 2 * (plan.route.length - 1);
    $("status").textContent = where + "Shortest remaining cost is " + plan.cost + " cm equivalent (" + distance +
      " cm traveled and " + (plan.cost - distance) + " cm lane penalty). Next target is (" + plan.route[1].join(", ") + ") cm.";
  }
  $("waypoints").textContent = plan.route.length ? plan.route.map(p => "(" + p.join(", ") + ")").join(" → ") + " cm" : "No feasible sequence.";
  draw(gate, fee);
}

function renderMpc() {
  const x = Number($("mpc-x").value);
  const candidates = [];
  for (let first = 0; first <= 2; first++) {
    for (let second = 0; second <= 2; second++) {
      const end = x + first + second;
      const cost = (12 - end) ** 2 + 0.1 * (first ** 2 + second ** 2);
      candidates.push({first, second, end, cost});
    }
  }
  candidates.sort((a,b) => a.cost - b.cost || b.first - a.first);
  const best = candidates[0];
  $("mpc-choice").textContent = "From " + x + " cm, choose [" + best.first + ", " + best.second + "] cm at cost " +
    best.cost.toFixed(1) + " cm². Execute only +" + best.first + " cm, predict x = " + (x + best.first) +
    " cm, then measure again. Equal-cost pairs favor the larger first move.";
  const body = $("mpc-candidates");
  body.replaceChildren();
  for (const item of candidates) {
    const row = body.insertRow();
    for (const value of ["[" + item.first + ", " + item.second + "]", item.end, item.cost.toFixed(1)]) {
      row.insertCell().textContent = value;
    }
  }
}
for (const id of ["gate","fee"]) $(id).addEventListener("change",renderRoute);
$("step").addEventListener("click",() => {
  if (plan.route.length > 1) history.push(plan.route[1]);
  renderRoute();
});
$("reset").addEventListener("click",() => {
  history = [[0,0]];
  $("gate").value = "center";
  $("fee").value = "0";
  renderRoute();
});
$("mpc-x").addEventListener("change",renderMpc);
window.addEventListener("resize",renderRoute);
renderRoute();
renderMpc();
