// Inside a learned world model. Every figure reads window.dreamerCapture, written by
// cases/block-to-tray/runs/world-model-rssm/train.py from a locally trained RSSM.
(() => {
"use strict";
const D = window.dreamerCapture;
if (!D) return;
const $ = id => document.getElementById(id);
const T = D.config.T, PX = D.config.pxPerCm, XL = D.config.xLeft, YT = D.config.yTop;
const COL = {prior:"#b05a22", post:"#13715f", obs:"#183b43", grid:"#d5e0df", text:"#2c4950", muted:"#5d7479", priorSoft:"#e2b48c"};
const META = {
  slip:{label:"Slip at x = 6 cm", short:"Slip", color:"#b23b25"},
  secure:{label:"Secure grasp", short:"Secure", color:"#1f63a8"},
  hidden:{label:"Slip behind the wrist · frames fed", short:"Hidden · fed", color:"#6f4aa0"},
  hiddenSkip:{label:"Slip behind the wrist · prior only", short:"Hidden · prior only", color:"#8b6a12", dash:[6,4]}
};
// Episodes share ticks 0–3 with the slip carry; the capture stores those once.
const EP = {};
for (const [key, ep] of Object.entries(D.episodes)) {
  const base = D.episodes.slip;
  EP[key] = Object.assign({}, ep, {ticks: ep.ticks.map((t, i) => t || base.ticks[i])});
  if (ep.imagine) EP[key].imagine = Object.fromEntries(Object.entries(ep.imagine).map(([k, v]) => [k, v || base.imagine[k]]));
}
const n = (v, d = 2) => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d).replace("-", "−");
const int = v => Math.round(v).toLocaleString("en-US");
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const readX = r => r ? r[0] : null;

// ---------------------------------------------------------------- drawing kit
function surface(canvas, aspect, minH, maxH) {
  const w = canvas.clientWidth;
  if (!w) return null;
  const h = Math.round(typeof aspect === "function" ? aspect(w) : clamp(w * aspect, minH, maxH));
  if (canvas.style.height !== h + "px") canvas.style.height = h + "px";
  const r = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
  const c = canvas.getContext("2d");
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, h);
  return {c, w, h};
}
function line(c, pts, color, width = 1, dash = []) {
  c.beginPath(); pts.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
  c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash); c.stroke(); c.setLineDash([]);
}
function text(c, s, x, y, {size = 12, color = COL.text, align = "left", weight = 550, base = "alphabetic", max} = {}) {
  c.font = weight + " " + size + "px system-ui, -apple-system, sans-serif";
  c.fillStyle = color; c.textAlign = align; c.textBaseline = base;
  max ? c.fillText(s, x, y, max) : c.fillText(s, x, y);
  c.textBaseline = "alphabetic";
}
function dot(c, x, y, r, fill, stroke) {
  c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = 1.5; c.stroke(); }
}
function roundRect(c, x, y, w, h, r, fill, stroke, width = 1.4) {
  c.beginPath(); c.roundRect(x, y, w, h, r);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = width; c.stroke(); }
}
const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16));
function mix(a, b, t) { const A = hex(a), B = hex(b); return "rgb(" + A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",") + ")"; }
const diverge = (v, m) => { const t = clamp(v / m, -1, 1); return t < 0 ? mix("#f7f7f3", "#2b67b0", -t) : mix("#f7f7f3", "#c0582a", t); };
const ramp = v => mix("#f4f6f2", "#13715f", clamp(v, 0, 1));

const images = new Map();
function image(uri) {
  let im = images.get(uri);
  if (!im) { im = new Image(); im.onload = scheduleRedraw; im.src = uri; images.set(uri, im); }
  return im;
}
// Draw a 64 × 32 frame at (x, y) with width fw, then a centimeter ruler with optional markers.
function frame(c, uri, x, y, fw, {title, ruler = true, marks = [], outline, sub} = {}) {
  const fh = fw / 2, s = fw / 64;
  if (title) text(c, title, x, y - 6, {size: 12, weight: 650, max: fw});
  roundRect(c, x - 1, y - 1, fw + 2, fh + 2, 3, "#e7eeee");
  if (uri) {
    const im = image(uri);
    if (im.complete && im.naturalWidth) { c.imageSmoothingEnabled = false; c.drawImage(im, x, y, fw, fh); }
  } else {
    text(c, "no frame used", x + fw / 2, y + fh / 2 + 4, {size: 12, align: "center", color: COL.muted});
  }
  const X = cm => x + (cm - XL) * PX * s, Y = cm => y + (YT - cm) * PX * s;
  if (outline) {
    const half = D.config.blockHalf * PX * s;
    c.save(); c.setLineDash([4, 3]); c.strokeStyle = outline.color; c.lineWidth = 2;
    c.strokeRect(X(outline.x) - half, Y(outline.y) - half, half * 2, half * 2); c.restore();
  }
  if (sub) text(c, sub, x, y + fh + (ruler ? 30 : 15), {size: 11, color: COL.muted, max: fw});
  if (!ruler) return {X, Y, bottom: y + fh};
  const ry = y + fh + 4;
  line(c, [[X(0), ry], [X(12), ry]], "#9fb3b5", 1);
  for (let cm = 0; cm <= 12; cm += 2) {
    line(c, [[X(cm), ry], [X(cm), ry + 4]], "#9fb3b5", 1);
    if (fw > 150 || cm % 4 === 0) text(c, String(cm), X(cm), ry + 14, {size: 9.5, align: "center", color: COL.muted});
  }
  for (const m of marks) if (m.x != null) {
    c.beginPath(); c.moveTo(X(m.x), ry + 1); c.lineTo(X(m.x) - 4, ry - 6); c.lineTo(X(m.x) + 4, ry - 6); c.closePath();
    c.fillStyle = m.color; c.fill();
  }
  return {X, Y, bottom: ry + 16};
}

// Hover/tap readout: each draw registers rectangles with text and an optional pick action.
function hover(canvas, out, fallback) {
  canvas._regions = [];
  const find = e => {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    return canvas._regions.find(g => x >= g.x && x <= g.x + g.w && y >= g.y && y <= g.y + g.h);
  };
  canvas.addEventListener("pointermove", e => { const g = find(e); out.textContent = g ? g.text : fallback; canvas.style.cursor = g && g.pick ? "pointer" : "default"; });
  canvas.addEventListener("pointerdown", e => { const g = find(e); if (g) { out.textContent = g.text; if (g.pick) g.pick(); } });
  canvas.addEventListener("pointerleave", () => { out.textContent = fallback; });
}
const region = (canvas, x, y, w, h, txt, pick) => canvas._regions.push({x, y, w, h, text: txt, pick});

function segmented(container, items, initial, onPick) {
  const buttons = items.map(([value, label]) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.dataset.value = value;
    b.setAttribute("aria-pressed", String(value === initial));
    b.addEventListener("click", () => { buttons.forEach(o => o.setAttribute("aria-pressed", String(o === b))); onPick(value); });
    container.append(b); return b;
  });
  return value => buttons.forEach(o => o.setAttribute("aria-pressed", String(o.dataset.value === String(value))));
}
function fillSelect(select, keys) {
  for (const k of keys) { const o = document.createElement("option"); o.value = k; o.textContent = META[k].label; select.append(o); }
}
const tickLabel = t => t + " · t = " + n(t * D.config.tick_s, 1) + " s";

// ---------------------------------------------------------------- numbers quoted in the prose
const slip = EP.slip.ticks, secure = EP.secure.ticks, skip = EP.hiddenSkip.ticks;
const hk = D.heldout.kl, im = D.heldout.imagination.mean_abs_err_cm;
const samples4 = EP.slip.imagine["3"][0].samples.filter(v => v != null);
const samples5 = EP.slip.imagine["3"][1].samples.filter(v => v != null);
const bound = {
  slipPriorX: n(readX(slip[4].read.prior)), slipPostX: n(readX(slip[4].read.post)),
  trainEpisodes: int(D.config.trainEpisodes), heldoutEpisodes: int(D.config.heldoutEpisodes),
  priorStd3: n(mean(slip[3].prior.std)), priorStd4: n(mean(slip[4].prior.std)),
  centroidErr: n(D.heldout.centroid_on_true_frames_mean_abs_cm, 3),
  sampleLo: n(Math.min(...samples4), 1), sampleHi: n(Math.max(...samples4), 1),
  imErr1: n(im.quiet[0]), imErr5: n(im.quiet[4]), imSlip1: n(im.slip[0]), imSlip5: n(im.slip[4]),
  skipRevealKL: n(skip[6].kl, 1), skipAfterKL: n(skip[7].kl, 1),
  klQuiet: n(hk.quiet.median), klSlip: n(hk["slip onset"].median), klOcc: n(hk["occlusion begins"].median, 1),
  updates: int(D.training.updates), batch: D.config.batch, trainWall: n(D.training.wall_s, 0),
  macEnc: int(D.macs.encoder), macDec: int(D.macs.decoder), macImag: int(D.macs.memory + D.macs.prior),
  dreamerParams: int(D.dreamerV1Sized.params.total), auc: n(D.heldout.surprise_vs_failure.auc),
  slipKL: n(slip[4].kl), slipKL3: n(slip[3].kl), secureKL: n(secure[4].kl),
  meanAt5: n(readX(EP.slip.imagine["3"][1].read)), samp5: n(Math.min(...samples5)) + "–" + n(Math.max(...samples5)), samp5n: samples5.length
};
document.querySelectorAll("[data-v]").forEach(el => { if (bound[el.dataset.v] != null) el.textContent = bound[el.dataset.v]; });

const redraws = [];
let queued = false;
function scheduleRedraw() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; redraws.forEach(f => f()); }); }

// ---------------------------------------------------------------- 1 · equation versus learned predictor
(() => {
  const canvas = $("cmp-canvas"), read = $("cmp-read"), source = $("cmp-source");
  const s3 = slip[3], s4 = slip[4];
  const pathY = x => -2.6 * Math.sin(Math.PI * clamp(x, 0, 12) / 12);
  const choices = [
    {id:"rigid", label:"Rigid equation", x:10, tag:"analytic", uri:s3.frames.obs, outline:10, frameTitle:"Tick 3 frame + rigid prediction (outline)",
     say:"x′ = x + u = 6 + 4 = 10 cm. A person chose this rule. It keeps one number and assumes the block moves exactly as commanded.",
     src:"Analytic. The outline is drawn where the equation puts the block. The equation predicts only x."},
    {id:"fitted", label:"Fitted equation", x:9, tag:"analytic", uri:s3.frames.obs, outline:9, frameTitle:"Tick 3 frame + fitted prediction (outline)",
     say:"x′ = x + 0.75·u = 6 + 3 = 9 cm. The 0.75 came from three calibration moves in the world chapter.",
     src:"Analytic, using the world chapter’s illustrative calibration."},
    {id:"prior", label:"Learned prior", x:readX(s4.read.prior), tag:"model", uri:s4.frames.prior, frameTitle:"Decoded prior, tick 4 (before the frame)",
     say:"Before frame 4 is used, the prior p(z₄ | h₄) decodes to a block centered at " + n(readX(s4.read.prior)) + " cm. Mean prior σ " + n(mean(s4.prior.std)) + ", up from " + n(mean(s3.prior.std)) + " at tick 3.",
     src:"Local model. The frame is decoded from (h₄, prior mean) and stored at 5 bits per channel. The position is the blue-pixel centroid."},
    {id:"camera", label:"Camera frame", x:readX(s4.read.obs), tag:"synthetic", uri:s4.frames.obs, frameTitle:"Camera frame, tick 4",
     say:"The rendered frame at tick 4 puts the block’s blue centroid at " + n(readX(s4.read.obs)) + " cm. The fingers have already reached 10 cm, so the block lags by 2 cm.",
     src:"Synthetic input rendered by train.py: block keep fraction 0.5 from tick 4."},
    {id:"fused", label:"Scalar filter", x:8.4, tag:"analytic", uri:s4.frames.obs, outline:8.4, frameTitle:"Camera frame + scalar fusion (outline)",
     say:"10 + 0.8 × (8 − 10) = 8.4 cm. The world chapter weighted the camera by 0.8 because it assumed variances of 1 cm² for the prediction and 0.25 cm² for the camera.",
     src:"Analytic, from the world chapter."},
    {id:"post", label:"Learned posterior", x:readX(s4.read.post), tag:"model", uri:s4.frames.post, frameTitle:"Decoded posterior, tick 4 (after the frame)",
     say:"After encoding frame 4, q(z₄ | h₄, e₄) decodes to " + n(readX(s4.read.post)) + " cm. KL(q ‖ p) = " + n(s4.kl) + " nats. With a secure grasp, the same tick costs " + n(secure[4].kl) + " nats.",
     src:"Local model. Posterior mean, decoded."}
  ];
  const tagColor = {analytic:"#30407a", model:"#0f5c4d", synthetic:"#1d4f7a"};
  let pick = "prior";
  const setPick = segmented($("cmp-choices"), choices.map(c => [c.id, c.label]), pick, v => { pick = v; draw(); });
  hover(canvas, read, "");
  function draw() {
    const wide = canvas.clientWidth >= 640;
    const fwOf = w => wide ? Math.min(w * 0.47, 400) : Math.min(w - 8, 400);
    const s = surface(canvas, w => wide ? Math.max(22 + fwOf(w) / 2 + 30, 236) : 22 + fwOf(w) / 2 + 44 + 6 * 28 + 26); if (!s) return;
    const {c, w} = s; canvas._regions = [];
    const ch = choices.find(o => o.id === pick);
    const fw = fwOf(w);
    const fx = wide ? 4 : (w - fw) / 2, fy = 22;
    const marks = [{x: ch.x, color: tagColor[ch.tag]}];
    frame(c, ch.uri, fx, fy, fw, {title: ch.frameTitle, marks,
      outline: ch.outline ? {x: ch.outline, y: pathY(ch.outline), color: "#b05a22"} : null});
    // Dot plot: one row per prediction.
    const px0 = wide ? fx + fw + 36 : 10, py0 = wide ? 22 : fy + fw / 2 + 44;
    const pw = w - px0 - 8, labelW = Math.min(132, pw * 0.42), ax0 = px0 + labelW, ax1 = px0 + pw - 34;
    const X = v => ax0 + (v - 7) / (11 - 7) * (ax1 - ax0);
    const rowH = Math.min(30, (s.h - py0 - 26) / choices.length);
    text(c, "Block position at tick 4 (cm)", px0, py0 - 6, {size: 12, weight: 650});
    for (let v = 7; v <= 11; v++) {
      line(c, [[X(v), py0 + 2], [X(v), py0 + rowH * choices.length]], COL.grid, 1);
      text(c, String(v), X(v), py0 + rowH * choices.length + 14, {size: 11, align: "center", color: COL.muted});
    }
    choices.forEach((o, i) => {
      const y = py0 + rowH * (i + 0.6), on = o.id === pick;
      if (on) roundRect(c, px0 - 4, y - rowH / 2 + 2, pw + 6, rowH - 3, 4, "#e9f2f0");
      text(c, o.label, px0, y + 4, {size: 12, weight: on ? 750 : 550, color: on ? COL.obs : COL.text, max: labelW - 6});
      dot(c, X(o.x), y, on ? 6 : 4.5, tagColor[o.tag]);
      text(c, n(o.x), X(o.x) + 9, y + 4, {size: 11, color: COL.muted});
      region(canvas, px0 - 4, y - rowH / 2, pw + 6, rowH, o.label + " · " + n(o.x) + " cm · " + o.tag, () => { pick = o.id; setPick(pick); draw(); });
    });
    read.textContent = ch.say;
    source.textContent = ch.src;
  }
  redraws.push(draw);
})();

// ---------------------------------------------------------------- 2 · one tick, stage by stage
(() => {
  const graph = $("tick-graph"), values = $("tick-values"), hoverOut = $("tick-hover");
  const epSel = $("tick-episode"), tIn = $("tick-t");
  fillSelect(epSel, Object.keys(EP));
  const sh = D.shapes, shp = a => a.join(" × ");
  const STAGES = [
    {id:"remember", label:"1 · Remember", nodes:["prev","gru","h"], edges:[["prev","gru"],["gru","h"]],
     title:"Update the memory with the command",
     shape:() => "[z₍t−1₎, a₍t−1₎/4] " + shp(sh.pre.in[0]) + " → Linear+ELU " + shp(sh.pre.out) + " → GRUCell with h₍t−1₎ " + shp(sh.gru.in[1]) + " → h_t " + shp(sh.gru.out),
     eq:"u = σ(W_u x + U_u h₍t−1₎) · n = tanh(W_n x + r ⊙ U_n h₍t−1₎) · h_t = (1 − u) ⊙ n + u ⊙ h₍t−1₎",
     why:"The memory carries the history forward. The gate u decides, per number, how much of the old memory to keep (PyTorch’s convention). The new frame has not been used yet. Only the previous code z and the command that was just sent enter here."},
    {id:"predict", label:"2 · Predict", nodes:["h","priorNet","p"], edges:[["h","priorNet"],["priorNet","p"]],
     title:"Forecast the next code before looking",
     shape:() => "h_t " + shp(sh.prior.in[0]) + " → Linear+ELU → Linear → " + shp(sh.prior.out) + " → μ_p, σ_p (16 each)",
     eq:"p(z_t | h_t) = 𝒩(μ_p, diag σ_p²) · σ_p = softplus(·) + 0.1",
     why:"The prior is the model’s forecast in latent space: which code the next frame should produce, given the memory and the command. A wide σ means the model is unsure. Imagination repeats only stages 1 and 2."},
    {id:"encode", label:"3 · Encode", nodes:["frame","enc","e"], edges:[["frame","enc"],["enc","e"]],
     title:"Compress the camera frame",
     shape:() => shp(sh.conv1.in[0]) + " → " + shp(sh.conv1.out) + " → " + shp(sh.conv2.out) + " → " + shp(sh.conv3.out) + " → e_t 1 × 1,024",
     eq:"e_t = flatten(ELU(conv₃(ELU(conv₂(ELU(conv₁(o_t − ½))))))) · kernel 4, stride 2",
     why:"Three stride-2 convolutions halve the image each time. Each of the 4 × 8 output cells summarizes a 22 × 22 pixel window (about 5.5 cm). This is the only place the block’s actual position enters the tick."},
    {id:"correct", label:"4 · Correct", nodes:["h","e","postNet","q"], edges:[["h","postNet"],["e","postNet"],["postNet","q"]],
     title:"Correct the forecast with the frame",
     shape:() => "[h_t, e_t] " + shp(sh.post.in[0]) + " → Linear+ELU → Linear → " + shp(sh.post.out) + " → μ_q, σ_q (16 each)",
     eq:"q(z_t | h_t, e_t) = 𝒩(μ_q, diag σ_q²)",
     why:"The posterior sees the memory and the frame together. When the frame agrees with the memory, μ_q stays near μ_p. When it disagrees, the posterior moves and usually narrows. Its mean becomes z_t, which the next tick’s memory update reads."},
    {id:"surprise", label:"5 · Surprise", nodes:["p","q","kl"], edges:[["p","kl"],["q","kl"]],
     title:"Measure how far the frame moved the belief",
     shape:() => "16 per-dimension terms → 1 number, in nats",
     eq:"KL(q ‖ p) = Σᵢ log(σ_p,ᵢ/σ_q,ᵢ) + (σ_q,ᵢ² + (μ_q,ᵢ − μ_p,ᵢ)²)/(2σ_p,ᵢ²) − ½",
     why:"Training uses this term to make the prior predictive. During a carry, it becomes a surprise signal. It is large when the frame forces the code far from the forecast, measured in prior standard deviations."},
    {id:"decode", label:"6 · Decode", nodes:["h","q","dec","out"], edges:[["q","dec"],["dec","out"]],
     title:"Draw what the state means",
     shape:() => "[h_t, z_t] " + shp(sh.fc.in[0]) + " → " + shp(sh.fc.out) + " → 1 × 64 × 4 × 8 → " + shp(sh.up1.out) + " → " + shp(sh.up2.out) + " → " + shp(sh.up3.out),
     eq:"ô_t = up₃(ELU(up₂(ELU(up₁(reshape(W [h_t; z_t])))))) + ½",
     why:"The decoder provides the reconstruction training signal and a view for people. Dreamer’s actor and critic read (h, z) directly. Decoding the prior shows the expectation. Decoding the posterior shows what the model concluded."}
  ];
  const NODE = {
    prev:["h, z, a from t−1","memory · code · command"], gru:["Memory update","Linear + GRU"], h:["h_t","64 numbers"],
    priorNet:["Prior MLP","64 → 64 → 32"], p:["Prior p(z_t | h_t)",""], frame:["Camera o_t","3 × 32 × 64"],
    enc:["Encoder CNN","3 stride-2 convs"], e:["e_t","1,024 numbers"], postNet:["Posterior MLP","1,088 → 64 → 32"],
    q:["Posterior q(z_t | h_t, e_t)",""], kl:["KL(q ‖ p)",""], dec:["Decoder","reads h_t and z_t"], out:["Decoded ô_t",""]
  };
  const WIDE = {prev:[.075,.19],gru:[.225,.19],h:[.375,.19],priorNet:[.53,.19],p:[.685,.19],
    frame:[.075,.56],enc:[.225,.56],e:[.375,.56],postNet:[.53,.56],q:[.685,.56],kl:[.875,.375],dec:[.685,.87],out:[.875,.87]};
  const NARROW = {prev:[.27,.07],frame:[.73,.07],gru:[.27,.22],enc:[.73,.22],h:[.27,.37],e:[.73,.37],
    priorNet:[.27,.52],postNet:[.73,.52],p:[.27,.67],q:[.73,.67],kl:[.27,.83],dec:[.73,.83],out:[.73,.96]};
  const EDGES = [["prev","gru"],["gru","h"],["h","priorNet"],["priorNet","p"],["frame","enc"],["enc","e"],["e","postNet"],
    ["h","postNet"],["postNet","q"],["p","kl"],["q","kl"],["q","dec"],["dec","out"]];
  let stage = 3, ep = "slip";
  const setStage = segmented($("tick-stages"), STAGES.map((s, i) => [String(i), s.label]), String(stage), v => { stage = Number(v); drawAll(); });
  epSel.value = ep;
  epSel.addEventListener("change", () => { ep = epSel.value; drawAll(); });
  tIn.addEventListener("input", drawAll);
  hover(graph, hoverOut, "Hover or tap a cell to read its value.");
  hover(values, hoverOut, "Hover or tap a cell to read its value.");

  function nodeSub(id, tk) {
    if (id === "p") return "mean σ " + n(mean(tk.prior.std));
    if (id === "q") return tk.skipped ? "skipped: q = p" : "mean σ " + n(mean(tk.post.std));
    if (id === "kl") return n(tk.kl) + " nats";
    if (id === "frame") return tk.skipped ? "not used" : tk.occluded ? "wrist covers block" : "block " + n(readX(tk.read.obs)) + " cm";
    if (id === "out") return tk.read.post ? "block " + n(readX(tk.read.post)) + " cm" : "no block drawn";
    if (id === "h") return "64 numbers · Δ‖h‖ " + n(tk.hChange);
    return NODE[id][1];
  }
  function drawGraph() {
    const wide = graph.clientWidth >= 640;
    const s = surface(graph, wide ? 0.27 : 1.12, 230, 420); if (!s) return;
    const {c, w, h} = s; graph._regions = [];
    const t = Number(tIn.value), tk = EP[ep].ticks[t], st = STAGES[stage];
    const pos = wide ? WIDE : NARROW;
    const bw = wide ? Math.min(w * 0.138, 150) : Math.min(w * 0.44, 170), bh = wide ? 42 : 40;
    const P = id => [pos[id][0] * w, pos[id][1] * h];
    const lit = id => st.nodes.includes(id);
    const edgeLit = (a, b) => st.edges.some(([x, y]) => x === a && y === b);
    const clipTo = ([x0, y0], [x1, y1]) => {           // point where the segment leaves the box around (x1, y1)
      const dx = x0 - x1, dy = y0 - y1, sx = (bw / 2 + 3) / Math.abs(dx || 1e-9), sy = (bh / 2 + 3) / Math.abs(dy || 1e-9), k = Math.min(sx, sy);
      return [x1 + dx * k, y1 + dy * k];
    };
    for (const [a, b] of EDGES) {
      const on = edgeLit(a, b), color = on ? "#14596c" : "#b7c9c9";
      const pts = [P(a), P(b)];
      const start = clipTo(pts[1], pts[0]), end = clipTo(pts[pts.length - 2], pts[pts.length - 1]);
      const path = [start, ...pts.slice(1, -1), end];
      line(c, path, color, on ? 2.6 : 1.4);
      const [ex, ey] = end, [px, py] = path[path.length - 2], ang = Math.atan2(ey - py, ex - px);
      c.beginPath(); c.moveTo(ex, ey); c.lineTo(ex - 8 * Math.cos(ang - .4), ey - 8 * Math.sin(ang - .4)); c.lineTo(ex - 8 * Math.cos(ang + .4), ey - 8 * Math.sin(ang + .4)); c.closePath(); c.fillStyle = color; c.fill();
    }
    if (wide) {
      text(c, "before the frame is used", w * .30, h * .19 - bh / 2 - 7, {size: 11, align: "center", color: COL.muted});
      text(c, "uses the frame", w * .30, h * .56 - bh / 2 - 7, {size: 11, align: "center", color: COL.muted});
    }
    for (const id of Object.keys(NODE)) {
      const [x, y] = P(id), on = lit(id);
      const fill = on ? (id === "p" || id === "priorNet" ? "#f6e3d3" : id === "kl" ? "#fbe7df" : "#d8ecea") : "#f4f7f6";
      const stroke = on ? (id === "p" || id === "priorNet" ? COL.prior : id === "kl" ? "#b23b25" : "#14596c") : "#b9cbcb";
      roundRect(c, x - bw / 2, y - bh / 2, bw, bh, 7, fill, stroke, on ? 2.2 : 1.1);
      text(c, NODE[id][0], x, y - 4, {size: wide ? 11.5 : 11.5, align: "center", weight: 700, color: on ? COL.obs : "#58706f", max: bw - 8});
      text(c, nodeSub(id, tk), x, y + 12, {size: 10.5, align: "center", color: on ? "#2b4d52" : "#7d9192", max: bw - 8});
      region(graph, x - bw / 2, y - bh / 2, bw, bh, NODE[id][0] + " · " + nodeSub(id, tk), () => {
        const k = STAGES.findIndex(sg => sg.nodes[sg.nodes.length - 1] === id) ;
        if (k >= 0) { stage = k; setStage(String(k)); drawAll(); }
      });
    }
  }
  function strip(c, vals, x, y, cell, cols, colorOf, label, fmtFn) {
    text(c, label, x, y - 6, {size: 11.5, weight: 650});
    vals.forEach((v, i) => {
      const cx = x + (i % cols) * cell, cy = y + Math.floor(i / cols) * cell;
      c.fillStyle = colorOf(v); c.fillRect(cx, cy, cell - 1, cell - 1);
      region(values, cx, cy, cell, cell, label + " [" + i + "] = " + fmtFn(v));
    });
  }
  function gaussRows(c, w, tk, withPost) {
    const dims = tk.prior.mean.length, top = 30, rowH = 14.5, left = 34, right = w - 12;
    let m = 2.5;
    for (let i = 0; i < dims; i++) {
      m = Math.max(m, Math.abs(tk.prior.mean[i]) + tk.prior.std[i]);
      if (withPost) m = Math.max(m, Math.abs(tk.post.mean[i]) + tk.post.std[i]);
    }
    m = Math.ceil(m);
    const X = v => left + (v + m) / (2 * m) * (right - left);
    for (let v = -m; v <= m; v += m > 4 ? 2 : 1) {
      line(c, [[X(v), top - 4], [X(v), top + rowH * dims]], v === 0 ? "#9fb3b5" : COL.grid, 1);
      text(c, String(v).replace("-", "−"), X(v), top + rowH * dims + 13, {size: 10, align: "center", color: COL.muted});
    }
    text(c, withPost ? "prior μ ± σ (amber) and posterior μ ± σ (teal) per dimension" : "prior μ ± σ per dimension", left, 14, {size: 11.5, weight: 650, max: w - left});
    for (let i = 0; i < dims; i++) {
      const y = top + rowH * i + rowH / 2;
      text(c, "z" + i, left - 6, y + 4, {size: 10, align: "right", color: COL.muted});
      const pm = tk.prior.mean[i], ps = tk.prior.std[i];
      line(c, [[X(pm - ps), y - (withPost ? 2 : 0)], [X(pm + ps), y - (withPost ? 2 : 0)]], withPost ? COL.priorSoft : COL.prior, 3);
      dot(c, X(pm), y - (withPost ? 2 : 0), 3.2, COL.prior);
      let tip = "z" + i + " · prior μ " + n(pm) + ", σ " + n(ps);
      if (withPost) {
        const qm = tk.post.mean[i], qs = tk.post.std[i];
        line(c, [[X(qm - qs), y + 3], [X(qm + qs), y + 3]], COL.post, 3);
        dot(c, X(qm), y + 3, 3.2, COL.post);
        tip += " · posterior μ " + n(qm) + ", σ " + n(qs) + " · KL term " + n(tk.klDims[i], 3);
      }
      region(values, 0, y - rowH / 2, w, rowH, tip);
    }
  }
  function drawValues() {
    const t = Number(tIn.value), tk = EP[ep].ticks[t], prev = t ? EP[ep].ticks[t - 1] : null, id = STAGES[stage].id;
    const narrow = values.clientWidth < 430;
    const cellOf = w => Math.floor(Math.min(narrow ? (w - 20) / 16 : (w - 40) / 24, 22));
    const encFw = w => Math.min(w, narrow ? w : w * 0.62, 300);
    const encCell = w => Math.min((w - 35) / 64, 9);
    const decFw = w => narrow ? Math.min(w, 260) : (w - 24) / 3;
    const heightOf = {
      remember: w => narrow ? 2 * (8 * cellOf(w)) + 22 + 38 + 52 : 22 + 8 * cellOf(w) + 52,
      predict: () => 30 + 16 * 14.5 + 22, correct: () => 30 + 16 * 14.5 + 22,
      encode: w => 20 + encFw(w) / 2 + 30 + 4 * (encCell(w) * 4 + 8) + 4,
      surprise: () => 210,
      decode: w => narrow ? 20 + 3 * (decFw(w) / 2 + 52) : 22 + decFw(w) / 2 + 46
    }[id];
    const s = surface(values, heightOf); if (!s) return;
    const {c, w} = s; values._regions = [];
    if (id === "remember") {
      const hPrev = prev ? prev.h : new Array(64).fill(0);
      const cols = 8, cell = cellOf(w);
      const blocks = narrow ? [[0, 22], [cols * cell + 20, 22], [0, cols * cell + 60]] : [[0, 22], [cols * cell + 20, 22], [2 * (cols * cell + 20), 22]];
      strip(c, hPrev, ...blocks[0], cell, cols, v => diverge(v, 1), "h₍t−1₎", v => n(v, 3));
      strip(c, tk.keep, ...blocks[1], cell, cols, ramp, "keep gate u", v => n(v, 2));
      strip(c, tk.h, ...blocks[2], cell, cols, v => diverge(v, 1), "h_t", v => n(v, 3));
      const yb = narrow ? blocks[2][1] + cols * cell + 26 : 22 + cols * cell + 26;
      const a = prev ? prev.action : [0, 0];
      text(c, "a₍t−1₎ = (" + n(a[0]) + ", " + n(a[1]) + ") cm · z₍t−1₎ = previous posterior mean", 0, yb, {size: 11.5, color: COL.text, max: w});
      text(c, "blue −1 · white 0 · orange +1 for h; white 0 → teal 1 for the gate", 0, yb + 17, {size: 10.5, color: COL.muted, max: w});
    } else if (id === "predict" || id === "correct") {
      gaussRows(c, w, tk, id === "correct");
    } else if (id === "encode") {
      const fw = encFw(w);
      frame(c, tk.skipped ? null : tk.frames.obs, (w - fw) / 2, 20, fw, {title: tk.skipped ? "Frame skipped (prior-only update)" : "Camera frame o_t", ruler: false});
      if (!tk.embed) { text(c, "No embedding: the posterior was not computed at this tick.", 0, fw / 2 + 50, {size: 12, color: COL.muted, max: w}); return; }
      const raw = atob(tk.embed.u8), lo = tk.embed.lo, hi = tk.embed.hi;
      const vals = Array.from(raw, ch => lo + ch.charCodeAt(0) / 255 * (hi - lo));
      const top = 20 + fw / 2 + 30, perRow = 8, gap = 5, mw = (w - gap * (perRow - 1)) / perRow, cellW = mw / 8, cellH = encCell(w);
      text(c, "e_t as 32 channels × 4 × 8 cells (white 0 → teal max " + n(hi, 1) + ")", 0, top - 8, {size: 11.5, weight: 650, max: w});
      for (let ch = 0; ch < 32; ch++) {
        const ox = (ch % perRow) * (mw + gap), oy = top + Math.floor(ch / perRow) * (cellH * 4 + 8);
        for (let r = 0; r < 4; r++) for (let col = 0; col < 8; col++) {
          const v = vals[ch * 32 + r * 8 + col];
          c.fillStyle = ramp(v / Math.max(hi, 1e-6)); c.fillRect(ox + col * cellW, oy + r * cellH, cellW - .4, cellH - .4);
          region(values, ox + col * cellW, oy + r * cellH, cellW, cellH, "channel " + ch + ", row " + r + ", column " + col + " = " + n(v, 3) + " (stored at 8 bits)");
        }
      }
    } else if (id === "surprise") {
      const dims = tk.klDims.length, top = 26, bottom = s.h - 26, left = 34, bwid = (w - left - 6) / dims;
      const m = Math.max(1, ...tk.klDims);
      const Y = v => bottom - v / m * (bottom - top);
      text(c, "KL term per latent dimension (nats) · total " + n(tk.kl), left, 14, {size: 11.5, weight: 650, max: w - left});
      for (let v = 0; v <= m; v += m > 8 ? 2 : m > 3 ? 1 : .5) { line(c, [[left, Y(v)], [w, Y(v)]], COL.grid); text(c, n(v, v % 1 ? 1 : 0), left - 5, Y(v) + 4, {size: 10, align: "right", color: COL.muted}); }
      tk.klDims.forEach((v, i) => {
        const x = left + i * bwid + 2;
        c.fillStyle = "#c0582a"; c.fillRect(x, Y(v), bwid - 4, bottom - Y(v));
        text(c, String(i), x + (bwid - 4) / 2, bottom + 13, {size: 10, align: "center", color: COL.muted});
        region(values, x, top, bwid, bottom - top + 14, "z" + i + " · KL " + n(v, 3) + " nats · prior μ " + n(tk.prior.mean[i]) + " σ " + n(tk.prior.std[i]) + " → posterior μ " + n(tk.post.mean[i]) + " σ " + n(tk.post.std[i]));
      });
    } else {
      const items = [["Decoded prior", tk.frames.prior, tk.read.prior, COL.prior, tk.err.prior], ["Camera", tk.frames.obs, tk.read.obs, COL.obs, null], ["Decoded posterior", tk.frames.post || tk.frames.prior, tk.read.post, COL.post, tk.err.post]];
      const fw = decFw(w);
      items.forEach(([label, uri, rd, color, err], i) => {
        const x = narrow ? (w - fw) / 2 : i * (fw + 12), y = narrow ? 20 + i * (fw / 2 + 52) : 22;
        const res = frame(c, uri, x, y, fw, {title: label, marks: [{x: readX(rd), color}]});
        text(c, (rd ? "block " + n(readX(rd)) + " cm" : "no block found") + (err != null ? " · error " + n(err, 1) : ""), x, res.bottom + 12, {size: 11, color: COL.muted, max: fw});
        region(values, x, y, fw, fw / 2 + 20, label + (rd ? " · blue centroid x = " + n(readX(rd)) + ", y = " + n(rd[1]) + " cm" : " · no block found") + (err != null ? " · ½‖ô − o‖² = " + n(err, 3) : ""));
      });
    }
  }
  function drawText() {
    const t = Number(tIn.value), tk = EP[ep].ticks[t], prev = t ? EP[ep].ticks[t - 1] : null, st = STAGES[stage];
    $("tick-t-out").textContent = tickLabel(t);
    $("tick-name").textContent = st.title;
    $("tick-shape").textContent = st.shape();
    $("tick-eq").textContent = st.eq;
    $("tick-why").textContent = st.why;
    const a = prev ? prev.action : [0, 0];
    let now = "";
    if (st.id === "remember") now = (t ? "Command sent after tick " + (t - 1) + ": Δx " + n(a[0]) + " cm, Δy " + n(a[1]) + " cm." : "Tick 0 starts from h = 0, z = 0 and no command.") + " Mean keep gate " + n(tk.keepMean) + ". Mean reset gate " + n(tk.reset) + ". The memory moved by ‖h_t − h₍t−1₎‖ = " + n(tk.hChange) + ".";
    if (st.id === "predict") now = "Mean prior σ " + n(mean(tk.prior.std)) + ". Decoded, the prior mean puts the block at " + (tk.read.prior ? n(readX(tk.read.prior)) + " cm" : "no clear position (too blurred to find)") + ". The gripper was commanded to " + n(tk.grip[0]) + " cm.";
    if (st.id === "encode") now = tk.skipped ? "This tick skips the frame: a prior-only update." : tk.occluded ? "The wrist covers the block. The embedding still changes, because a dark patch appeared. Embedding norm " + n(tk.embed.norm) + "." : "The camera’s blue centroid is " + n(readX(tk.read.obs)) + " cm. Embedding values run from " + n(tk.embed.lo) + " to " + n(tk.embed.hi) + ", with norm " + n(tk.embed.norm) + ".";
    if (st.id === "correct") {
      if (tk.skipped) now = "Skipped: the posterior equals the prior, so z_t is the prior mean.";
      else {
        const shifts = tk.post.mean.map((v, i) => Math.abs(v - tk.prior.mean[i]) / tk.prior.std[i]);
        const i = shifts.indexOf(Math.max(...shifts));
        now = "Mean σ narrowed from " + n(mean(tk.prior.std)) + " to " + n(mean(tk.post.std)) + ". The largest move is z" + i + ", from μ " + n(tk.prior.mean[i]) + " to " + n(tk.post.mean[i]) + ", which is " + n(shifts[i], 1) + " prior σ. Decoded posterior: block at " + (tk.read.post ? n(readX(tk.read.post)) + " cm." : "not visible.");
      }
    }
    if (st.id === "surprise") {
      const order = tk.klDims.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, 3);
      now = "KL = " + n(tk.kl) + " nats. Largest terms: " + order.map(([v, i]) => "z" + i + " " + n(v)).join(", ") + ". Held-out median on uneventful ticks: " + n(hk.quiet.median) + ".";
    }
    if (st.id === "decode") now = "Reconstruction error ½‖ô − o‖²: prior " + n(tk.err.prior, 2) + ", posterior " + n(tk.err.post, 2) + ". This is the image term of the training loss for one frame.";
    $("tick-now").textContent = now;
  }
  function drawAll() { drawGraph(); drawValues(); drawText(); }
  redraws.push(drawAll);
})();

// ---------------------------------------------------------------- 3 · imagination
(() => {
  const frames = $("im-frames"), plot = $("im-plot"), epSel = $("im-episode"), sIn = $("im-start"), kIn = $("im-k");
  hover(plot, $("im-hover"), "Hover or tap the chart to read a tick.");
  hover(frames, $("im-hover"), "Hover or tap the chart to read a tick.");
  const rollout = () => EP[epSel.value].imagine[sIn.value];
  function sync() {
    const s = Number(sIn.value);
    kIn.max = String(T - 1 - s);
    if (Number(kIn.value) > T - 1 - s) kIn.value = String(T - 1 - s);
    $("im-start-out").textContent = tickLabel(s);
    $("im-k-out").textContent = kIn.value + " → tick " + (s + Number(kIn.value));
  }
  function draw() {
    sync();
    const ep = EP[epSel.value], s = Number(sIn.value), k = Number(kIn.value), r = rollout(), step = r[k - 1], truth = ep.ticks[step.t];
    // Frames side by side.
    const S = surface(frames, .29, 120, 230);
    if (S) {
      const {c, w} = S; frames._regions = [];
      const fw = Math.min((w - 16) / 2, 360), x0 = (w - 2 * fw - 16) / 2;
      frame(c, step.frame, x0, 20, fw, {title: "Imagined tick " + step.t + " (" + k + (k > 1 ? " steps" : " step") + " without frames)", marks: [{x: readX(step.read), color: COL.prior}]});
      frame(c, truth.frames.obs, x0 + fw + 16, 20, fw, {title: "Camera at tick " + step.t, marks: [{x: readX(truth.read.obs), color: COL.obs}]});
      region(frames, x0, 20, fw, fw / 2, "Imagined block " + n(readX(step.read)) + " cm · mean prior σ " + n(step.std));
      region(frames, x0 + fw + 16, 20, fw, fw / 2, "Camera block " + n(readX(truth.read.obs)) + " cm · gripper " + n(truth.grip[0]) + " cm");
    }
    const P = surface(plot, .34, 200, 300);
    if (P) {
      const {c, w, h} = P; plot._regions = [];
      const left = 38, right = w - 12, top = 14, bottom = h - 28;
      const X = t => left + t / (T - 1) * (right - left), Y = v => bottom - (v + .5) / 13 * (bottom - top);
      for (let v = 0; v <= 12; v += 2) { line(c, [[left, Y(v)], [right, Y(v)]], COL.grid); text(c, String(v), left - 6, Y(v) + 4, {size: 10.5, align: "right", color: COL.muted}); }
      text(c, "cm", 4, top + 4, {size: 10.5, color: COL.muted});
      for (let t = 0; t < T; t++) text(c, String(t), X(t), bottom + 16, {size: 10.5, align: "center", color: COL.muted});
      text(c, "tick", right, bottom + 26, {size: 10, align: "right", color: COL.muted});
      c.fillStyle = "#eef4f2"; c.fillRect(left, top, X(s) - left, bottom - top);
      line(c, [[X(s), top], [X(s), bottom]], "#7e9898", 1.4, [3, 3]);
      text(c, "frames seen", X(s) - 4, top + 12, {size: 10.5, align: "right", color: COL.muted});
      // Samples.
      for (let j = 0; j < r[0].samples.length; j++) {
        const pts = [[X(s), Y(readX(ep.ticks[s].read.post) ?? 0)]];
        r.forEach(st => { if (st.samples[j] != null) pts.push([X(st.t), Y(st.samples[j])]); });
        line(c, pts, COL.priorSoft, 1.2);
      }
      const obs = ep.ticks.map(tk => readX(tk.read.obs));
      line(c, obs.map((v, t) => [X(t), Y(v)]).filter(p => p[1] === p[1]), COL.obs, 2);
      obs.forEach((v, t) => v != null && dot(c, X(t), Y(v), 3, COL.obs));
      ep.ticks.slice(0, s + 1).forEach((tk, t) => tk.read.post && dot(c, X(t), Y(readX(tk.read.post)), 4.5, null, COL.post));
      const meanPts = [[X(s), Y(readX(ep.ticks[s].read.post))], ...r.filter(st => st.read).map(st => [X(st.t), Y(readX(st.read))])];
      line(c, meanPts, COL.prior, 2.4, [6, 4]);
      r.forEach(st => st.read && dot(c, X(st.t), Y(readX(st.read)), st.t === step.t ? 6 : 3.4, COL.prior));
      line(c, [[X(step.t), top], [X(step.t), bottom]], COL.prior, 1, [2, 3]);
      for (let t = 0; t < T; t++) {
        const st = r.find(x => x.t === t), tk = ep.ticks[t];
        const sm = st ? st.samples.filter(v => v != null) : [];
        const msg = "Tick " + t + " · camera " + n(readX(tk.read.obs)) + " cm" + (t <= s ? " · filtered " + n(readX(tk.read.post)) + " cm" : "") +
          (st ? " · imagined " + n(readX(st.read)) + " cm · samples " + (sm.length ? n(Math.min(...sm)) + "–" + n(Math.max(...sm)) : "–") + " cm" : "");
        region(plot, X(t) - (right - left) / (2 * (T - 1)), top, (right - left) / (T - 1), bottom - top + 20, msg, st ? () => { kIn.value = String(t - s); draw(); } : null);
      }
    }
    const err = step.read && truth.read.obs ? Math.abs(readX(step.read) - readX(truth.read.obs)) : null;
    const sm = step.samples.filter(v => v != null);
    $("im-read").textContent = "Last frame used: tick " + s + ". Imagined tick " + step.t + ": block " + n(readX(step.read)) + " cm, camera " + n(readX(truth.read.obs)) + " cm, error " + n(err) + " cm. Samples " + (sm.length ? n(Math.min(...sm)) + "–" + n(Math.max(...sm)) + " cm" : "–") + ". Mean prior σ " + n(step.std) + ".";
  }
  [sIn, kIn].forEach(el => el.addEventListener("input", draw));
  epSel.addEventListener("change", draw);
  redraws.push(draw);
})();

// ---------------------------------------------------------------- 4 · surprise per tick
(() => {
  const chart = $("kl-chart"), detail = $("kl-detail"), tIn = $("kl-t"), out = $("kl-hover");
  let focus = "slip";
  const CAP = 30;
  const setFocus = segmented($("kl-episodes"), Object.keys(EP).map(k => [k, META[k].short]), focus, v => { focus = v; draw(); });
  const legend = $("kl-legend");
  for (const k of Object.keys(EP)) { const sp = document.createElement("span"); sp.style.setProperty("--c", META[k].color); if (META[k].dash) sp.className = "dash"; sp.textContent = META[k].label; legend.append(sp); }
  const capNote = document.createElement("em"); capNote.textContent = "▲ marks a tick above " + CAP + " nats (prior only reaches " + n(Math.max(...EP.hiddenSkip.ticks.map(x => x.kl)), 0) + "); select its carry to label it.";
  legend.append(capNote);
  hover(chart, out, "Hover or tap a bar or point to read its value.");
  hover(detail, out, "Hover or tap a bar or point to read its value.");
  tIn.addEventListener("input", draw);
  function draw() {
    const t = Number(tIn.value);
    $("kl-t-out").textContent = tickLabel(t);
    const S = surface(chart, .3, 250, 300);
    if (S) {
      const {c, w, h} = S; chart._regions = [];
      const left = 36, right = w - 14, top = 22, bottom = h - 30;
      const X = i => left + i / (T - 1) * (right - left), Y = v => bottom - Math.min(v, CAP) / CAP * (bottom - top);
      c.fillStyle = "#efe9f6"; c.fillRect(X(3.5), top, X(5.5) - X(3.5), bottom - top);
      text(c, "wrist covers block", X(4.5), top + 12, {size: 10.5, align: "center", color: "#6f4aa0"});
      line(c, [[X(4), top + 16], [X(4), bottom]], "#b23b25", 1.4, [4, 3]);
      text(c, "slip onset", X(4) + 4, bottom - 6, {size: 10.5, color: "#b23b25"});
      for (let v = 0; v <= CAP; v += 5) { line(c, [[left, Y(v)], [right, Y(v)]], COL.grid); text(c, String(v), left - 6, Y(v) + 4, {size: 10.5, align: "right", color: COL.muted}); }
      text(c, "nats", 2, top - 6, {size: 10.5, color: COL.muted});
      for (let i = 0; i < T; i++) text(c, String(i), X(i), bottom + 16, {size: 10.5, align: "center", color: COL.muted});
      line(c, [[X(t), top], [X(t), bottom]], "#7e9898", 1, [2, 3]);
      const order = Object.keys(EP).filter(k => k !== focus).concat(focus);
      const Yu = v => bottom - v / CAP * (bottom - top);
      for (const k of order) {
        const tks = EP[k].ticks, on = k === focus;
        c.save(); c.beginPath(); c.rect(left, top - 2, right - left + 8, bottom - top + 4); c.clip();
        line(c, tks.map((tk, i) => [X(i), Yu(tk.kl)]), META[k].color, on ? 3 : 1.4, META[k].dash || []);
        c.restore();
        tks.forEach((tk, i) => {
          if (tk.kl > CAP) {
            c.beginPath(); c.moveTo(X(i), top - 6); c.lineTo(X(i) - 5, top + 3); c.lineTo(X(i) + 5, top + 3); c.closePath(); c.fillStyle = META[k].color; c.fill();
            if (on) text(c, n(tk.kl, 0) + " nats", X(i) + 8, top + 4, {size: 11, weight: 700, color: META[k].color});
          } else dot(c, X(i), Y(tk.kl), on ? (i === t ? 6.5 : 4.2) : 2.6, META[k].color);
          region(chart, X(i) - 7, Y(tk.kl) - 7, 14, 14, META[k].label + " · tick " + i + " · KL " + n(tk.kl) + " nats" + (tk.skipped ? " (posterior skipped)" : ""), () => { focus = k; setFocus(k); tIn.value = String(i); draw(); });
        });
      }
      for (let i = 0; i < T; i++) region(chart, X(i) - 12, bottom - 4, 24, 26, "Tick " + i + ": " + Object.keys(EP).map(k => META[k].short + " " + n(EP[k].ticks[i].kl)).join(" · "), () => { tIn.value = String(i); draw(); });
    }
    const tk = EP[focus].ticks[t], narrow = detail.clientWidth < 520;
    const fwOf = w => narrow ? (w - 16) / 3 : Math.min((w * .6 - 24) / 3, 200);
    const Dt = surface(detail, w => narrow ? 20 + fwOf(w) / 2 + 56 + 150 : 20 + fwOf(w) / 2 + 50);
    if (Dt) {
      const {c, w} = Dt; detail._regions = [];
      const fw = fwOf(w);
      const items = [["Prior", tk.frames.prior, tk.read.prior, COL.prior], ["Camera", tk.skipped ? null : tk.frames.obs, tk.read.obs, COL.obs], ["Posterior", tk.frames.post || tk.frames.prior, tk.read.post, COL.post]];
      items.forEach(([label, uri, rd, color], i) => {
        const x = i * (fw + 8);
        frame(c, uri, x, 20, fw, {title: label, marks: [{x: readX(rd), color}], sub: rd ? n(readX(rd)) + " cm" : (tk.occluded && label !== "Prior" ? "block hidden" : "no block found")});
        region(detail, x, 20, fw, fw / 2, label + " frame at tick " + t + (rd ? " · block " + n(readX(rd)) + " cm" : ""));
      });
      const bx = narrow ? 0 : 3 * (fw + 8) + 18, by = narrow ? 20 + fw / 2 + 62 : 20, bw = w - bx - 4, bh = Dt.h - by - 20;
      const m = Math.max(1, ...tk.klDims), cw = (bw - 26) / tk.klDims.length;
      text(c, "per-dimension KL · total " + n(tk.kl) + " nats", bx, by - 6, {size: 11.5, weight: 650, max: bw});
      line(c, [[bx + 24, by + bh], [bx + bw, by + bh]], "#9fb3b5");
      text(c, n(m, 1), bx + 20, by + 10, {size: 10, align: "right", color: COL.muted});
      text(c, "0", bx + 20, by + bh, {size: 10, align: "right", color: COL.muted});
      tk.klDims.forEach((v, i) => {
        const x = bx + 26 + i * cw, hgt = v / m * (bh - 8);
        c.fillStyle = META[focus].color; c.fillRect(x, by + bh - hgt, cw - 2, hgt);
        if (cw > 12 || i % 3 === 0) text(c, String(i), x + cw / 2 - 1, by + bh + 12, {size: 9.5, align: "center", color: COL.muted});
        region(detail, x, by, cw, bh + 12, "z" + i + " · KL " + n(v, 3) + " nats");
      });
    }
    $("kl-read").textContent = META[focus].label + " · tick " + t + " · KL " + n(tk.kl) + " nats" +
      (tk.skipped ? " · posterior skipped, so KL is 0 by construction" : tk.occluded ? " · the wrist covers the block" : "") +
      " · block " + n(tk.block[0]) + " cm, fingers " + n(tk.grip[0]) + " cm.";
  }
  // Held-out medians by event.
  const host = $("kl-heldout");
  const rows = [["Uneventful tick", "quiet"], ["First commanded move (tick 1)", "first motion"], ["Slip onset", "slip onset"], ["Slip continues", "slip continues"], ["Wrist first covers block", "occlusion begins"], ["Wrist still covers block", "during occlusion"], ["Wrist leaves", "occlusion ends"]];
  const max = Math.max(...rows.map(([, k]) => hk[k].p90));
  for (const [label, k] of rows) {
    const row = document.createElement("div"); row.className = "dm-bar";
    const a = document.createElement("span"); a.textContent = label + " (n = " + hk[k].n + ")";
    const track = document.createElement("span"); track.className = "track"; track.setAttribute("aria-hidden", "true");
    const p90 = document.createElement("i"); p90.className = "alt"; p90.style.width = hk[k].p90 / max * 100 + "%"; p90.style.opacity = ".35";
    const med = document.createElement("i"); med.className = "warm"; med.style.width = hk[k].median / max * 100 + "%";
    track.append(p90, med);
    const b = document.createElement("b"); b.textContent = n(hk[k].median) + " · " + n(hk[k].p90, 1);
    row.title = "median " + n(hk[k].median) + " nats, 90th percentile " + n(hk[k].p90) + " nats";
    row.append(a, track, b); host.append(row);
  }
  const note = document.createElement("p"); note.className = "dm-small"; note.textContent = "Dark bar: median. Pale bar: 90th percentile. Numbers: median · 90th percentile, in nats, over " + D.config.heldoutEpisodes + " held-out carries.";
  host.after(note);
  redraws.push(draw);
})();

// ---------------------------------------------------------------- 5 · learning: KL by hand and the loss curve
(() => {
  const epSel = $("ln-episode"), tIn = $("ln-t"), dimSel = $("ln-dim"), g = $("ln-gauss");
  fillSelect(epSel, Object.keys(EP));
  for (let i = 0; i < 16; i++) { const o = document.createElement("option"); o.value = String(i); o.textContent = "z" + i; dimSel.append(o); }
  const argmax = a => a.indexOf(Math.max(...a));
  dimSel.value = String(argmax(slip[4].klDims));
  let userDim = false;
  dimSel.addEventListener("change", () => { userDim = true; draw(); });
  [epSel, tIn].forEach(el => el.addEventListener(el === tIn ? "input" : "change", () => { if (!userDim) dimSel.value = String(argmax(EP[epSel.value].ticks[Number(tIn.value)].klDims)); draw(); }));
  function draw() {
    const t = Number(tIn.value), tk = EP[epSel.value].ticks[t], i = Number(dimSel.value);
    $("ln-t-out").textContent = tickLabel(t);
    const pm = tk.prior.mean[i], ps = tk.prior.std[i], qm = tk.post.mean[i], qs = tk.post.std[i];
    const a = Math.log(ps / qs), b = (qs * qs + (qm - pm) ** 2) / (2 * ps * ps), kl = a + b - .5;
    $("ln-steps").innerHTML = "";
    const lines = ["prior μ_p = " + n(pm, 4) + ", σ_p = " + n(ps, 4), "posterior μ_q = " + n(qm, 4) + ", σ_q = " + n(qs, 4),
      "log(σ_p/σ_q) = log(" + n(ps, 4) + "/" + n(qs, 4) + ") = " + n(a, 4),
      "(σ_q² + (μ_q − μ_p)²)/(2σ_p²) = (" + n(qs * qs, 4) + " + " + n((qm - pm) ** 2, 4) + ")/" + n(2 * ps * ps, 4) + " = " + n(b, 4),
      "KL term = " + n(a, 4) + " + " + n(b, 4) + " − 0.5 = " + n(kl, 4) + " nats"];
    lines.forEach((s, k) => { if (k) $("ln-steps").append(document.createElement("br")); $("ln-steps").append(s); });
    $("ln-total").textContent = "Recorded term for z" + i + ": " + n(tk.klDims[i], 4) + " nats. Sum over all 16 dimensions: " + n(tk.kl, 3) + " nats. The image term for this frame, ½‖ô − o‖², is " + n(tk.err.post, 3) + ", so the total loss at this tick is about " + n(tk.err.post + tk.kl, 2) + "." + (tk.skipped ? " This tick was skipped, so q = p and every term is zero." : "");
    const S = surface(g, .55, 170, 250); if (!S) return;
    const {c, w, h} = S;
    const lo = Math.min(pm - 3.2 * ps, qm - 3.2 * qs), hi = Math.max(pm + 3.2 * ps, qm + 3.2 * qs);
    const pdf = (x, m, s) => Math.exp(-.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    const top = Math.max(pdf(pm, pm, ps), pdf(qm, qm, qs));
    const X = x => 10 + (x - lo) / (hi - lo) * (w - 20), Y = v => h - 24 - v / top * (h - 40);
    line(c, [[10, h - 24], [w - 10, h - 24]], "#9fb3b5");
    for (const [m, s, col] of [[pm, ps, COL.prior], [qm, qs, COL.post]]) {
      const pts = []; for (let k = 0; k <= 120; k++) { const x = lo + (hi - lo) * k / 120; pts.push([X(x), Y(pdf(x, m, s))]); }
      line(c, pts, col, 2.4);
      line(c, [[X(m), h - 24], [X(m), Y(pdf(m, m, s))]], col, 1, [3, 3]);
    }
    const step = (hi - lo) > 8 ? 2 : 1;
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) text(c, String(v).replace("-", "−"), X(v), h - 8, {size: 10.5, align: "center", color: COL.muted});
    text(c, "z" + i + " at tick " + t, 10, 14, {size: 11.5, weight: 650});
  }
  // Loss curve.
  const cv = $("ln-curve"), out = $("ln-hover");
  hover(cv, out, "Hover or tap the curve to read an update.");
  const curve = D.training.curve;
  $("ln-curve-note").textContent = "Each point averages 20 updates of " + D.config.batch + " carries. The reconstruction term fell from " + n(curve[0][1], 1) + " to " + n(curve[curve.length - 1][1], 2) + " per frame, and the KL from " + n(curve[0][2], 2) + " to " + n(curve[curve.length - 1][2], 2) + " nats per tick. Training sampled z from the posterior, as Dreamer does. The learning rate decayed on a cosine schedule from 0.001.";
  function drawCurve() {
    const S = surface(cv, .34, 200, 280); if (!S) return;
    const {c, w, h} = S; cv._regions = [];
    const left = 40, right = w - 34, top = 14, bottom = h - 28, N = D.training.updates;
    const X = u => left + u / N * (right - left);
    const lmin = Math.log10(1), lmax = Math.log10(400);
    const YL = v => bottom - (Math.log10(v) - lmin) / (lmax - lmin) * (bottom - top);
    const kmax = 16, YR = v => bottom - v / kmax * (bottom - top);
    for (const v of [1, 3, 10, 30, 100, 300]) { line(c, [[left, YL(v)], [right, YL(v)]], COL.grid); text(c, String(v), left - 5, YL(v) + 4, {size: 10.5, align: "right", color: "#1f63a8"}); }
    for (let v = 0; v <= kmax; v += 4) text(c, String(v), right + 5, YR(v) + 4, {size: 10.5, color: COL.prior});
    for (let u = 0; u <= N; u += 1000) text(c, int(u), X(u), bottom + 16, {size: 10.5, align: "center", color: COL.muted});
    text(c, "update", right, bottom + 26, {size: 10, align: "right", color: COL.muted});
    line(c, curve.map(p => [X(p[0]), YL(Math.max(p[1], 1))]), "#1f63a8", 2);
    line(c, curve.map(p => [X(p[0]), YR(p[2])]), COL.prior, 2);
    const span = (right - left) / curve.length;
    curve.forEach(p => region(cv, X(p[0]) - span / 2, top, span, bottom - top, "Update " + int(p[0]) + " · reconstruction " + n(p[1], 2) + " per frame · KL " + n(p[2], 2) + " nats per tick"));
  }
  redraws.push(draw, drawCurve);
})();

// ---------------------------------------------------------------- 6 · cost
(() => {
  const bars = $("cost-bars"), table = $("cost-table");
  const m = D.machine, local = D.timing, big = D.dreamerV1Sized.timing;
  $("cost-machine").textContent = m.chip + " · macOS " + m.os.split("-")[1] + " · PyTorch " + m.torch + " · Python " + m.python + " · batch 1 · float32. MPS times include a device synchronize after each call.";
  function draw(which) {
    bars.replaceChildren();
    const src = which === "local" ? local : big;
    const rows = [];
    for (const [dev, label] of [["cpu_1_thread", "CPU, 1 thread"], ["cpu_8_threads", "CPU, 8 threads"], ["mps", "Apple GPU (MPS)"]]) {
      if (!src[dev]) continue;
      for (const [op, opLabel] of [["observe", "observe one tick"], ["imagine", "imagine one tick"], ["decode", "decode one frame"]])
        rows.push([label + " · " + opLabel, src[dev][op], op]);
    }
    const max = Math.max(...rows.map(r => r[1].median_ms));
    for (const [label, rec, op] of rows) {
      const row = document.createElement("div"); row.className = "dm-bar";
      const a = document.createElement("span"); a.textContent = label;
      const track = document.createElement("span"); track.className = "track";
      const fill = document.createElement("i"); fill.style.width = rec.median_ms / max * 100 + "%"; if (op === "imagine") fill.className = "warm"; if (op === "decode") fill.className = "alt";
      track.append(fill);
      const b = document.createElement("b"); b.textContent = n(rec.median_ms, 3) + " ms";
      row.title = "median " + n(rec.median_ms, 4) + " ms · 10th–90th percentile " + n(rec.p10_ms, 4) + "–" + n(rec.p90_ms, 4) + " ms · " + rec.repeats + " repeats after " + rec.warmups + " warmups";
      row.append(a, track, b); bars.append(row);
    }
    table.replaceChildren();
    const head = document.createElement("thead");
    if (which === "local") {
      head.innerHTML = "<tr><th>Module</th><th>Parameters</th><th>Multiply-accumulates per tick</th></tr>";
      table.append(head);
      const body = document.createElement("tbody");
      for (const [k, label] of [["encoder", "Encoder (3 convolutions)"], ["memory", "Memory (Linear + GRU)"], ["prior", "Prior MLP"], ["posterior", "Posterior MLP"], ["decoder", "Decoder (Linear + 3 transposed convolutions)"]]) {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td>" + label + "</td><td>" + int(D.params[k]) + "</td><td>" + int(D.macs[k]) + "</td>";
        body.append(tr);
      }
      const tot = document.createElement("tr");
      tot.innerHTML = "<td><b>Total</b></td><td><b>" + int(D.params.total) + "</b></td><td><b>" + int(Object.values(D.macs).reduce((s, v) => s + v, 0)) + "</b></td>";
      body.append(tot); table.append(body);
    } else {
      head.innerHTML = "<tr><th>Module (Dreamer-sized, random weights)</th><th>Parameters</th><th>Tensor shape</th></tr>";
      table.append(head);
      const body = document.createElement("tbody"), p = D.dreamerV1Sized.params, sh = D.dreamerV1Sized.shapes;
      for (const [k, label, shape] of [["encoder", "Encoder (4 convolutions, depth 32)", "embedding " + sh.embed.join(" × ")], ["rssm", "RSSM (200 deterministic, 30 stochastic, 200 hidden)", "h 200 · z 30"], ["decoder", "Decoder (Linear + 4 transposed convolutions)", "frame " + sh.decoded.join(" × ")]]) {
        const tr = document.createElement("tr"); tr.innerHTML = "<td>" + label + "</td><td>" + int(p[k]) + "</td><td>" + shape + "</td>"; body.append(tr);
      }
      const tot = document.createElement("tr"); tot.innerHTML = "<td><b>Total (no reward, value or actor heads)</b></td><td><b>" + int(p.total) + "</b></td><td></td>"; body.append(tot);
      table.append(body);
    }
  }
  segmented($("cost-model"), [["local", "This model · " + int(D.params.total) + " parameters"], ["dreamer", "Dreamer-sized · " + int(D.dreamerV1Sized.params.total)]], "local", draw);
  draw("local");
})();

// ---------------------------------------------------------------- 7 · surprise is not a verdict
(() => {
  const cv = $("mon-chart"), th = $("mon-th"), out = $("mon-hover");
  const sv = D.heldout.surprise_vs_failure, pts = sv.points;   // [maxKL, fail, slip, occluded, partial]
  const GROUPS = [
    ["Secure, full travel", p => !p[2] && !p[3] && !p[4]],
    ["Secure, partial travel", p => !p[2] && !p[3] && p[4]],
    ["Wrist covered block, no slip", p => !p[2] && p[3]],
    ["Slip, block visible", p => p[2] && !p[3]],
    ["Slip, wrist covered block", p => p[2] && p[3]]
  ];
  const LO = 0.5, HI = 200, toTh = v => LO * Math.pow(HI / LO, v / 100), toV = x => Math.log(x / LO) / Math.log(HI / LO) * 100;
  th.value = String(toV(sv.threshold));
  hover(cv, out, "Hover or tap a group to read it.");
  function draw() {
    const thr = toTh(Number(th.value));
    $("mon-th-out").textContent = n(thr, 1) + " nats";
    const narrow = cv.clientWidth < 560;
    const S = surface(cv, narrow ? .95 : .42, 260, 380);
    if (S) {
      const {c, w, h} = S; cv._regions = [];
      const labelW = narrow ? 0 : 190, left = labelW + 10, right = w - 12, top = 10, bottom = h - 30;
      const rowH = (bottom - top) / GROUPS.length;
      const X = v => left + Math.log(clamp(v, LO, HI) / LO) / Math.log(HI / LO) * (right - left);
      for (const v of [0.5, 1, 2, 5, 10, 20, 50, 100, 200]) { line(c, [[X(v), top], [X(v), bottom]], COL.grid); text(c, String(v), X(v), bottom + 15, {size: 10.5, align: "center", color: COL.muted}); }
      text(c, "largest KL after tick 1 (nats, log scale)", right, bottom + 27, {size: 10, align: "right", color: COL.muted});
      GROUPS.forEach(([label, test], gi) => {
        const y0 = top + gi * rowH, members = pts.map((p, i) => [p, i]).filter(([p]) => test(p));
        if (gi % 2) { c.fillStyle = "#f2f6f5"; c.fillRect(left, y0, right - left, rowH); }
        text(c, label + " (" + members.length + ")", narrow ? left + 4 : labelW, y0 + (narrow ? 13 : rowH / 2 + 4), {size: 11.5, align: narrow ? "left" : "right", weight: 650, color: COL.text});
        members.forEach(([p, i]) => {
          const jitter = ((i * 37) % 17) / 16 - .5, y = y0 + rowH / 2 + (narrow ? 6 : 0) + jitter * rowH * (narrow ? .45 : .62);
          dot(c, X(p[0]), y, 2.6, p[1] ? "#b23b25" : "#1f8a6d");
        });
        const fails = members.filter(([p]) => p[1]).length, flagged = members.filter(([p]) => p[0] > thr).length;
        const med = members.map(([p]) => p[0]).sort((a, b) => a - b)[Math.floor(members.length / 2)];
        region(cv, 0, y0, w, rowH, label + " · " + members.length + " carries · " + fails + " failed · median max KL " + n(med, 1) + " · " + flagged + " above the threshold");
      });
      line(c, [[X(thr), top - 2], [X(thr), bottom]], "#2b3f45", 2);
    }
    const fail = pts.filter(p => p[1]), ok = pts.filter(p => !p[1]);
    const caught = fail.filter(p => p[0] > thr).length, falseAlarm = ok.filter(p => p[0] > thr).length;
    const occFalse = ok.filter(p => p[0] > thr && p[3]).length;
    $("mon-read").textContent = "Alarm above " + n(thr, 1) + " nats: " + caught + " of " + fail.length + " failed carries caught, " + (fail.length - caught) + " missed · " + falseAlarm + " of " + ok.length + " successful carries flagged (" + occFalse + " of them because the wrist covered the block). ROC-AUC " + n(sv.auc) + ".";
  }
  th.addEventListener("input", draw);
  redraws.push(draw);
})();

// ---------------------------------------------------------------- redraw on resize and when the reader shows a page
let widths = new Map();
const ro = new ResizeObserver(entries => {
  let changed = false;
  for (const e of entries) { const w = Math.round(e.contentRect.width); if (widths.get(e.target) !== w) { widths.set(e.target, w); changed = true; } }
  if (changed) scheduleRedraw();
});
document.querySelectorAll("canvas.dm-canvas").forEach(cv => ro.observe(cv));
window.addEventListener("resize", scheduleRedraw);
redraws.forEach(f => f());
})();
