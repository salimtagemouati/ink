"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
let state,
  probe,
  submitted,
  busy = false,
  pending = false,
  requestId = 0;
let selected = -1,
  cell = null,
  historyRows = [],
  chartArea,
  mapArea;
const trainColor = "#d75225",
  valColor = "#2966c3";
function error(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}
async function api(path, body) {
  const response = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Model unavailable");
  return data;
}
function options(id, n, name) {
  const el = $(id);
  if (el.length === n) return;
  el.replaceChildren(
    ...Array.from({ length: n }, (_, i) => new Option(name + " " + (i + 1), i)),
  );
}
function buttons() {
  $("train").disabled = !state || state.training || pending;
  $("steps").disabled = $("train").disabled;
  $("train").querySelector("span").textContent =
    pending || state?.training ? "Training…" : "Continue training";
  $("generate").disabled = !state || busy;
  for (const key of ["layer", "head"]) $(key).disabled = !state || busy;
}
function render() {
  const s = state;
  $("name").textContent = s.name;
  $("meta").textContent =
    fmt(s.params) +
    " parameters  ·  " +
    s.layers +
    " layers  ·  " +
    s.heads +
    " heads  ·  " +
    s.context +
    " token context";
  $("detail").textContent =
    "BPE " +
    fmt(s.vocab) +
    "  ·  Width " +
    s.width +
    "  ·  Batch " +
    s.batch +
    "  ·  " +
    s.optimizer +
    "  ·  Learning rate " +
    s.lr;
  options("layer", s.layers, "Layer");
  options("head", s.heads, "Head");
  buttons();
  $("status").textContent = s.training ? "Training locally" : "Local CPU";
  $("dot").className = s.training ? "active" : "ok";
  if (s.error) error(s.error);
  drawChart();
}
async function poll() {
  try {
    const before = state;
    const next = await api("state");
    state = next;
    if (
      !before ||
      next.step !== before.step ||
      next.training !== before.training ||
      next.error !== before.error ||
      next.name !== before.name
    ) {
      if (!before) error("");
      selected = -1;
      render();
      if (!before) document.querySelector("form").requestSubmit();
    }
  } catch (e) {
    state = null;
    $("status").textContent = "Disconnected";
    $("dot").className = "";
    buttons();
    error("Unable to read checkpoint. " + e.message);
  }
  setTimeout(poll, state?.training || pending ? 160 : 850);
}
$("train").onclick = async () => {
  pending = true;
  buttons();
  error("");
  try {
    await api("train", { steps: +$("steps").value });
    if (state) {
      state.training = true;
      render();
    }
  } catch (e) {
    error(e.message);
  } finally {
    pending = false;
    buttons();
  }
};
async function submit(generate) {
  const id = ++requestId;
  busy = true;
  buttons();
  error("");
  const args = {
    ...submitted,
    layer: +$("layer").value,
    head: +$("head").value,
  };
  if (!generate) args.tokens = 0;
  try {
    const result = await api("probe", args);
    if (id !== requestId) return;
    if (generate) {
      $("prefix").textContent = args.prompt;
      $("completion").textContent = result.completion;
      $("sampleInfo").textContent =
        args.tokens + " tokens · Step " + fmt(result.step);
    }
    probe = result;
    cell = null;
    drawMap();
  } catch (e) {
    error(e.message);
    probe = null;
    drawMap();
  } finally {
    if (id === requestId) {
      busy = false;
      buttons();
    }
  }
}
document.querySelector("form").onsubmit = (event) => {
  event.preventDefault();
  if (!$("prompt").value.trim()) {
    error("Enter a prompt to generate text.");
    return;
  }
  submitted = {
    prompt: $("prompt").value,
    temp: +$("temp").value,
    tokens: +$("tokens").value,
    k: +$("k").value,
    seed: +$("seed").value,
  };
  submit(true);
};
$("head").onchange = $("layer").onchange = () => {
  if (submitted) submit(false);
};
$("range").onchange = () => {
  selected = -1;
  drawChart();
};

function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  el.width = w * ratio;
  el.height = h * ratio;
  const c = el.getContext("2d");
  c.scale(ratio, ratio);
  c.font = "11px Menlo, monospace";
  c.textBaseline = "middle";
  return { c, w, h };
}
function line(c, x, y, xx, yy, color) {
  c.strokeStyle = color;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(xx, yy);
  c.stroke();
}
function drawChart() {
  if (!state) return;
  const { c, w, h } = canvas("chart");
  const span = +$("range").value;
  const rows = (historyRows = state.history.filter(
    (row) => !span || row[0] >= state.step - span,
  ));
  if (!rows.length) return;
  const first = rows[0][0],
    last = rows.at(-1)[0];
  const [step, train, val, speed] = rows[selected] || rows.at(-1);
  $("tr").textContent = train.toFixed(3);
  $("va").textContent = val.toFixed(3);
  $("step").textContent = fmt(step);
  $("speed").textContent = speed
    ? fmt(Math.round(speed)) + " tok/s"
    : "Initial evaluation";
  $("reading").textContent =
    selected < 0
      ? "Nats per token"
      : "Step " + fmt(step) + " · " + train.toFixed(3) + " / " + val.toFixed(3);
  const values = rows.flatMap((r) => [r[1], r[2]]);
  let lo = Infinity,
    hi = -Infinity;
  for (const v of values) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  const inc =
    [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 100].find(
      (v) => (hi - lo) / v <= 5,
    ) || (hi - lo) / 4;
  lo = Math.floor(lo / inc) * inc;
  hi = Math.max(lo + inc, Math.ceil(hi / inc) * inc);
  const left = 37,
    right = w - 16,
    top = 10,
    bottom = h - 24;
  const x = (step) =>
    left + ((right - left) * (step - first)) / Math.max(1, last - first);
  const y = (value) => top + ((bottom - top) * (hi - value)) / (hi - lo);
  chartArea = { left, right, first, last };
  c.textAlign = "right";
  c.fillStyle = "#636d79";
  for (let v = lo; v <= hi + 0.001; v += inc) {
    c.fillText(
      v.toFixed(inc >= 1 ? 0 : inc >= 0.1 && inc !== 0.25 ? 1 : 2),
      left - 9,
      y(v),
    );
    c.setLineDash([3, 3]);
    line(c, left, y(v), right, y(v), "#dce1e6");
  }
  c.setLineDash([]);
  c.textAlign = "center";
  const ticks = Math.min(w > 420 ? 6 : 3, rows.length - 1);
  for (let i = 0; i <= ticks; i++) {
    const t = Math.round(first + ((last - first) * i) / (ticks || 1));
    c.fillText(fmt(t), Math.min(w - 18, x(t)), h - 7);
  }
  for (const [idx, color] of [
    [1, trainColor],
    [2, valColor],
  ]) {
    c.beginPath();
    c.lineJoin = "round";
    c.lineWidth = 2.1;
    c.strokeStyle = color;
    for (const r of rows) c.lineTo(x(r[0]), y(r[idx]));
    c.stroke();
    if (selected >= 0) {
      c.lineWidth = 1;
      line(c, x(step), top, x(step), bottom, "#89929e");
    }
    c.fillStyle = color;
    c.beginPath();
    c.arc(x(step), y(idx === 1 ? train : val), 4, 0, 2 * Math.PI);
    c.fill();
    c.lineWidth = 1.5;
    c.strokeStyle = "white";
    c.stroke();
  }
}
$("chart").onpointermove = (e) => {
  if (!chartArea) return;
  const { left, right, first, last } = chartArea;
  const target = first + ((last - first) * (e.offsetX - left)) / (right - left);
  selected = historyRows.reduce(
    (a, r, i) =>
      Math.abs(r[0] - target) < Math.abs(historyRows[a][0] - target) ? i : a,
    0,
  );
  drawChart();
};
$("chart").onkeydown = (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  if (selected < 0) selected = historyRows.length - 1;
  selected = Math.max(
    0,
    Math.min(
      historyRows.length - 1,
      selected + (e.key === "ArrowLeft" ? -1 : 1),
    ),
  );
  drawChart();
};
$("chart").onblur = $("chart").onpointerleave = () => {
  selected = -1;
  drawChart();
};
function label(token) {
  return token.replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥");
}
function drawMap() {
  const { c, w, h } = canvas("map");
  if (!probe) {
    $("weight").textContent = "No prompt loaded";
    mapArea = null;
    return;
  }
  const n = probe.tokens.length,
    margin = 37;
  const size = Math.min((w - margin - 4) / n, (h - margin - 4) / n);
  const left = margin + (w - margin - n * size) / 2,
    top = margin + (h - margin - n * size) / 2;
  mapArea = { n, left, top, size };
  c.textAlign = "right";
  const gap = size > 10 ? 2 : Math.min(size * 0.15, 0.7);
  for (let i = 0; i < n; i++) {
    const text = label(probe.tokens[i]).slice(0, 5);
    if (i % Math.ceil(12 / size) === 0) {
      c.fillStyle = "#48535f";
      c.fillText(text, left - 6, top + (i + 0.5) * size);
      c.save();
      c.translate(left + (i + 0.5) * size, top - 6);
      c.rotate(Math.PI / 2);
      c.fillText(text, 0, 0);
      c.restore();
    }
    for (let j = 0; j < n; j++) {
      const v = probe.attention[i * n + j],
        t = Math.sqrt(v);
      c.fillStyle =
        j > i
          ? "#f7f8f9"
          : "rgb(" +
            [237 - 221 * t, 244 - 187 * t, 252 - 137 * t].join(",") +
            ")";
      const x = left + j * size,
        y = top + i * size;
      c.fillRect(x + gap / 2, y + gap / 2, size - gap, size - gap);
      if (cell && i === cell[0] && j === cell[1]) {
        c.strokeStyle = "#d75225";
        c.lineWidth = 2;
        c.strokeRect(x, y, size, size);
      }
    }
  }
  if (cell) {
    const [i, j] = cell;
    $("weight").textContent =
      label(probe.tokens[i]) +
      " → " +
      label(probe.tokens[j]) +
      "  " +
      (j > i ? "Masked" : (100 * probe.attention[i * n + j]).toFixed(2) + "%");
  } else $("weight").textContent = n + " tokens · Step " + fmt(probe.step);
}
$("map").onpointermove = $("map").onpointerdown = (e) => {
  if (!mapArea) return;
  const { n, left, top, size } = mapArea;
  const i = Math.floor((e.offsetY - top) / size),
    j = Math.floor((e.offsetX - left) / size);
  cell = i >= 0 && j >= 0 && i < n && j < n ? [i, j] : null;
  drawMap();
};
$("map").onkeydown = (e) => {
  if (!mapArea || !e.key.startsWith("Arrow")) return;
  e.preventDefault();
  const n = mapArea.n;
  const [i, j] = cell || [n - 1, 0];
  const limit = (v) => Math.max(0, Math.min(n - 1, v));
  cell = [
    limit(i + (e.key === "ArrowDown") - (e.key === "ArrowUp")),
    limit(j + (e.key === "ArrowRight") - (e.key === "ArrowLeft")),
  ];
  drawMap();
};
$("map").onblur = $("map").onpointerleave = () => {
  cell = null;
  drawMap();
};
new ResizeObserver(drawChart).observe($("chart").parentElement);
new ResizeObserver(drawMap).observe($("map").parentElement);
poll();
