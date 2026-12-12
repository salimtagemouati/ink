"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
let state,
  probe,
  submitted,
  busy = false,
  pending = false,
  requestId = 0;
let nextTimer,
  revision = 0;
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
          body: JSON.stringify({ ...body, active: state?.active }),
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
  const locked = !state || state.training || pending || state.profiling;
  for (const key of [
    "create",
    "snapshot",
    "compare",
    "profile",
    "runs",
    "manifest",
  ])
    $(key).disabled = locked;
  $("train").disabled = locked || state.readonly;
  $("stop").hidden = !state?.training;
  $("train").hidden = $("steps").hidden =
    !!state?.training || !!state?.readonly;
  $("steps").disabled = $("train").disabled;
  $("train").querySelector("span").textContent =
    pending || state?.training ? "Training…" : "Continue training";
  $("generate").disabled = !state?.ready || busy;
  for (const key of ["layer", "head"]) $(key).disabled = !state?.ready || busy;
}
function render() {
  const s = state;
  $("name").textContent = s.name;
  if (!s.catalog.includes(s.active)) s.catalog.push(s.active);
  populate($("runs"), s.catalog, s.active);
  $("notice").textContent = !s.ready
    ? "Preparing the tokenizer and first checkpoint…"
    : s.readonly
      ? "Read-only checkpoint. Select a working experiment to train."
      : "";
  document.querySelector(".grid").hidden = !s.ready;
  if (!s.ready) {
    $("meta").textContent = "";
    $("detail").textContent = "";
    buttons();
    return;
  }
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
    " × " +
    s.accum +
    "  ·  Peak learning rate " +
    s.lr;
  options("layer", s.layers, "Layer");
  options("head", s.heads, "Head");
  buttons();
  $("status").textContent = s.training
    ? "Training locally"
    : s.profiling
      ? "Profiling CPU"
      : "Local CPU";
  $("dot").className = s.training ? "active" : "ok";
  if (s.error) error(s.error);
  drawChart();
}
async function poll() {
  const rev = ++revision;
  clearTimeout(nextTimer);
  try {
    const before = state;
    const next = await api("state");
    if (rev !== revision) return;
    state = next;
    const changed =
      !before || before.active !== next.active || before.ready !== next.ready;
    if (
      changed ||
      before.profiling !== next.profiling ||
      before.catalog.join() !== next.catalog.join() ||
      next.step !== before.step ||
      next.training !== before.training ||
      next.error !== before.error ||
      next.name !== before.name
    ) {
      if (changed || (!next.error && before?.error)) error("");
      if (changed) {
        requestId++;
        busy = false;
        probe = null;
        submitted = null;
        for (const key of [
          "pieces",
          "predictions",
          "probeStep",
          "tokenNote",
          "predict",
          "prefix",
          "completion",
          "sampleInfo",
        ])
          $(key).replaceChildren();
        drawMap();
      }
      selected = -1;
      render();
      if (changed && next.ready && !next.error)
        document.querySelector("form").requestSubmit();
    }
  } catch (e) {
    if (rev !== revision) return;
    state = null;
    $("status").textContent = "Disconnected";
    $("dot").className = "";
    buttons();
    error("Unable to read checkpoint. " + e.message);
  }
  nextTimer = setTimeout(poll, state?.training || pending ? 160 : 850);
}
$("train").onclick = async () => {
  pending = true;
  buttons();
  error("");
  try {
    await api("train", { steps: +$("steps").value });
    await poll();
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
    tokenView();
    cell = null;
    drawMap();
  } catch (e) {
    if (id !== requestId) return;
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
  if (!state?.ready) return;
  const { c, w, h } = canvas("chart");
  const span = +$("range").value;
  const rows = (historyRows = state.history.filter(
    (row) => !span || row[0] >= state.step - span,
  ));
  if (!rows.length) return;
  const first = rows[0][0],
    last = rows.at(-1)[0];
  const [step, train, val, speed] = rows[selected] || rows.at(-1);
  diagnostics(rows[selected] || rows.at(-1));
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

function populate(el, keys, value) {
  el.replaceChildren(
    ...keys.map(
      (k) =>
        new Option(
          k === "working"
            ? "Working copy"
            : k === "baseline"
              ? "Bundled baseline"
              : k,
          k,
        ),
    ),
  );
  if (value) el.value = value;
}
function node(tag, text) {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
}
function diagnostics(row) {
  const [step, , , , grad, rms, rate, f, b, u, mem] = row;
  $("diagStep").textContent = "Step " + fmt(step);
  const data = [
    ["Gradient norm", step ? grad.toFixed(3) : "—"],
    ["Residual RMS", f ? rms.toFixed(3) : "—"],
    ["Learning rate", step ? rate.toPrecision(3) : "—"],
    ["Forward", f ? f.toFixed(2) + " ms" : "—"],
    ["Backward", b ? b.toFixed(2) + " ms" : "—"],
    ["Update", u ? u.toFixed(2) + " ms" : "—"],
    ["Peak RSS", mem ? mem.toFixed(1) + " MiB" : "—"],
  ];
  $("metrics").replaceChildren(
    ...data.map(([label, value]) => {
      const e = node("div", label);
      e.append(node("strong", value));
      return e;
    }),
  );
  $("metricNote").textContent =
    (f
      ? "Pre-clip norm over the update. Residual RMS on the final microbatch. Phase times are means per update since launch."
      : "The original checkpoint or initial evaluation has no phase timings or training activations.") +
    " Chart speed excludes evaluation and saves.";
}
function tokenView() {
  $("probeStep").textContent =
    "Step " + fmt(probe.step) + " · Prompt RMS " + probe.rms.toFixed(3);
  const pieces = probe.tokens.map((piece, i) => {
    const el = node("button", label(piece) + " ");
    el.append(node("small", probe.ids[i]));
    el.onclick = () => choose(i);
    return el;
  });
  function choose(i) {
    pieces.forEach((p, j) => p.setAttribute("aria-pressed", String(i === j)));
    $("predict").textContent =
      "After " + label(probe.tokens[i]) + " · Position " + (i + 1);
    $("predictions").replaceChildren(
      ...probe.predictions[i].map(([id, token, p]) => {
        const el = document.createElement("div");
        const m = document.createElement("meter");
        m.value = p;
        m.max = 1;
        m.setAttribute("aria-label", label(token));
        el.append(
          node("span", label(token) + "  #" + id),
          m,
          node("span", (p * 100).toFixed(2) + "%"),
        );
        return el;
      }),
    );
  }
  $("pieces").replaceChildren(...pieces);
  $("tokenNote").textContent =
    pieces.length +
    " BPE tokens shown · Last " +
    state.context +
    " positions at most. Each chip shows its byte-pair token and ID.";
  choose(pieces.length - 1);
}
document
  .querySelectorAll(".close")
  .forEach((el) => (el.onclick = () => el.closest("dialog").close()));
$("create").onclick = () => {
  $("configError").textContent = "";
  $("setup").showModal();
};
$("architecture").onsubmit = async (event) => {
  event.preventDefault();
  $("start").disabled = true;
  try {
    const cfg = Object.fromEntries(new FormData(event.target));
    for (const k of Object.keys(cfg))
      if (!["name", "optimizer"].includes(k)) cfg[k] = Number(cfg[k]);
    const file = $("dataset").files[0];
    if (file) {
      if (file.size > 4194304) throw Error("Choose a file up to 4 MiB.");
      cfg.text = new TextDecoder("utf-8", {
        fatal: true,
        ignoreBOM: true,
      }).decode(await file.arrayBuffer());
    }
    await api("create", cfg);
    $("setup").close();
    await poll();
  } catch (e) {
    $("configError").textContent = e.message;
  } finally {
    $("start").disabled = false;
  }
};
async function action(key, args = {}) {
  error("");
  pending = true;
  buttons();
  try {
    const res = await api(key, args);
    await poll();
    if (key === "snapshot")
      $("notice").textContent =
        "Saved " + res.name + " in the experiment list.";
  } catch (e) {
    error(e.message);
    if (state) $("runs").value = state.active;
  } finally {
    pending = false;
    buttons();
  }
}
$("runs").onchange = () => action("select", { name: $("runs").value });
$("snapshot").onclick = () => action("snapshot");
$("stop").onclick = () => action("stop");
$("manifest").onclick = async () => {
  try {
    const info = await api("manifest", { name: state.active });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(info, null, 2)], { type: "application/json" }),
    );
    a.download = state.active + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  } catch (e) {
    error(e.message);
  }
};
function table(rows) {
  const t = document.createElement("table");
  rows.forEach((cells, i) => {
    const tr = document.createElement("tr");
    cells.forEach((val, j) => tr.append(node(!i || !j ? "th" : "td", val)));
    t.append(tr);
  });
  $("outputTable").replaceChildren(t);
}
function dialog(title, compare) {
  $("resTitle").textContent = title;
  $("versus").hidden = !compare;
  $("caption").textContent = "Measuring…";
  $("outputTable").replaceChildren();
  $("results").showModal();
}
$("profile").onclick = async () => {
  dialog("CPU benchmark", false);
  try {
    const data = await api("profile", {});
    table([
      ["Backend", "Forward ms", "Backward ms", "Update ms", "Tokens/s"],
      ...data.rows.map((r) => [
        r.backend,
        r.forward_ms,
        r.backward_ms,
        r.update_ms,
        fmt(Math.round(+r.tokens_s)),
      ]),
    ]);
    $("caption").textContent =
      data.machine +
      " · Fixed 167,552-parameter workload. Three warmups and 20 timed synthetic training updates per backend. No evaluation or checkpoint writes.";
  } catch (e) {
    $("caption").textContent = e.message;
  }
};
let comparison = 0;
$("other").onchange = async () => {
  const ticket = ++comparison;
  $("outputTable").replaceChildren();
  $("caption").textContent = "Loading checkpoint…";
  try {
    const a = state,
      b = await api("compare", { name: $("other").value });
    if (ticket !== comparison) return;
    const metrics = (s) => s.history.at(-1);
    table([
      ["Checkpoint", a.name, $("other").value],
      ...[
        ["Parameters", (s) => fmt(s.params)],
        ["Layers × width", (s) => s.layers + " × " + s.width],
        ["Heads", (s) => s.heads],
        ["Context", (s) => s.context],
        ["Vocabulary", (s) => s.vocab],
        ["Tied", (s) => (s.tied ? "Yes" : "No")],
        ["Optimizer", (s) => s.optimizer],
        ["Steps", (s) => fmt(s.step)],
        ["Targets", (s) => fmt(s.step * s.batch * s.accum * s.context)],
        ["Train loss", (s) => metrics(s)[1].toFixed(4)],
        ["Monitor loss", (s) => metrics(s)[2].toFixed(4)],
        ["Last train tok/s", (s) => fmt(Math.round(metrics(s)[3]))],
        ["Data encoding", (s) => (s.chunked ? "1 MiB chunks" : "Whole split")],
        ["Corpus ID", (s) => s.hash],
      ].map(([k, fn]) => [k, fn(a), fn(b)]),
    ]);
    $("caption").textContent =
      a.hash === b.hash &&
      a.context === b.context &&
      a.tokenizer === b.tokenizer
        ? "Same corpus, merges and context. Check target budgets and, for datasets above 1 MiB, the chunking policy."
        : "Corpus, tokenizer or context differs. Avoid direct loss comparisons.";
  } catch (e) {
    $("caption").textContent = e.message;
  }
};
$("compare").onclick = () => {
  dialog("Compare checkpoints", true);
  populate(
    $("other"),
    state.catalog.filter((k) => k !== state.active),
  );
  $("other").onchange();
};
poll();
