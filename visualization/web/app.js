"use strict";
const $ = (id) => document.getElementById(id),
  text = (id, v) => ($(id).textContent = v);
const fmt = (v, n = 1) => Number(v).toLocaleString("en-US", { maximumFractionDigits: n });
const nameOf = (k) =>
  ({ fixed: "Fixed time", queue: "Queue rule", 0: "Untrained DQN" })[k] || "DQN · Epoch " + k;
const fields = {
  gamma: "Discount factor",
  batch_size: "Batch size",
  epsilon_start: "Initial exploration",
  epsilon_end: "Final exploration",
  epsilon_decay_steps: "Decay steps",
  warmup_steps: "Warm-up steps",
  learn_every: "Learn every (decisions)",
  target_interval: "Target update interval",
};
const metrics = [
  ["stopped", "Mean stopped cars", -1],
  ["exited", "Cars exited", 1],
  ["wait", "Wait / car (ticks)", -1],
  ["reward", "Total reward", 1],
];
let state = null,
  film = null,
  filmKey = "",
  wanted = "",
  tick = 0,
  playing = true,
  tab = "reward",
  hidden = new Set();
let serial = 0,
  shown = 0,
  closed = false,
  commanding = false,
  lastChart = "",
  lastTick = -1;
for (const [id, label] of Object.entries(fields)) {
  const l = document.createElement("label"),
    i = document.createElement("input");
  i.id = id;
  i.type = "number";
  i.step = "any";
  l.append(label, i);
  $("advanced").append(l);
}
function options(id, items, value) {
  const node = $(id);
  node.replaceChildren(...items.map(([k, v]) => new Option(v, k)));
  node.value = value;
}
function error(msg) {
  text("message", msg);
  $("message").hidden = !msg;
}
$("message").onclick = () => error("");
async function request(key, data) {
  const res = await fetch(
    key,
    data === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) },
  );
  const body = await res.json();
  if (!res.ok) throw Error(body.error || res.statusText);
  return body;
}
async function refresh(op, values) {
  if (closed || (!op && commanding)) return;
  if (op && commanding) return;
  const n = ++serial;
  if (op) {
    commanding = true;
    error("");
    $("train").disabled = true;
  }
  try {
    const s = await request(op || "state", values);
    if (n > shown) {
      shown = n;
      render(s);
    }
  } catch (e) {
    error(e.message === "Failed to fetch" ? "Connection lost. Check the PowerShell window." : e.message);
  } finally {
    if (op) {
      commanding = false;
      $("train").disabled = false;
    }
  }
}
function render(s) {
  const prev = state,
    c = s.cfg,
    fresh = !prev || prev.revision !== s.revision;
  state = s;
  if (fresh || prev.generation !== s.generation) {
    options(
      "scenario",
      [...Object.keys(c.rates), "dynamic"].map((k) => [k, k]),
      c.panel_scenario,
    );
    $("demand").value = c.panel_demand;
    $("seed").value = c.eval_seed;
  }
  if (fresh) {
    if (prev) playback(true);
    text(
      "algorithm",
      c.algorithm === "shared_double"
        ? "Shared Double DQN · One local decision every 5 ticks"
        : "Joint DQN · One network-wide decision per tick",
    );
    text(
      "architecture",
      (c.algorithm === "shared_double"
        ? "12 local inputs → hidden layers → Hold or Switch."
        : "56 inputs → hidden layers → 16 joint requests.") + " Start a new run to change layer sizes.",
    );
    hidden.clear();
    $("count").value = 1;
    caption();
    for (const k of ["learning_rate", "episodes_per_epoch", "hidden_sizes", ...Object.keys(fields)])
      $(k).value = c[k];
    $("mix").value = s.mix;
  }
  if (fresh || prev.models.join() !== s.models.join()) {
    options(
      "actionModel",
      [["latest", "Follow latest"], ...s.models.map((k) => [k, nameOf(k)])],
      fresh ? "latest" : $("actionModel").value,
    );
    options(
      "left",
      s.models.map((k) => [k, nameOf(k)]),
      fresh ? "fixed" : $("left").value,
    );
  }
  for (const id of ["settings", "new", "load", "apply", "scenario", "demand", "seed", "compare"])
    $(id).disabled = s.busy;
  $("hidden_sizes").disabled = s.epoch > 0;
  $("save").disabled = !s.path;
  $("running").hidden = !s.busy;
  $("ready").hidden = s.busy;
  $("pause").disabled = $("stop").disabled = s.stopping;
  text("pause", s.paused ? "Resume training" : "Pause training");
  text("epochs", s.epoch + " epoch" + (s.epoch === 1 ? "" : "s") + " complete");
  text(
    "progress",
    s.stopping
      ? "Stopping…"
      : s.busy
        ? (s.paused ? "Paused · " : "") + s.progress
        : s.progress ||
          (!s.epoch
            ? "No training until you click Train."
            : "Ready to continue from epoch " + s.epoch + "."),
  );
  text(
    "location",
    s.path ? "Latest checkpoint  ·  " + s.path : "Each completed epoch will be saved automatically.",
  );
  if (s.error) error(s.error);
  const key = JSON.stringify([
    s.history.length,
    s.history.at(-1),
    s.scores,
    s.generation,
    s.epoch,
    tab,
    $("left").value,
    [...hidden],
  ]);
  if (key !== lastChart) {
    lastChart = key;
    const a = s.scores[s.epoch]?.actions;
    const repeated =
      a &&
      (Math.max(...a.counts) >= 0.95 * a.total ||
        (c.algorithm === "shared_double" &&
          a.lights.some((r) => Math.max(r.hold, a.total - r.hold) >= 0.95 * a.total)));
    $("warning").innerHTML =
      s.epoch && repeated
        ? '<a href="#actions">Repeated choices detected · Inspect action frequencies</a>'
        : "";
    actionPanel();
    charts();
    table();
  }
  syncFilm();
}
async function syncFilm() {
  if (!state) return;
  const left = $("left").value,
    generation = state.generation,
    epoch = state.epoch;
  const key = JSON.stringify([generation, left, epoch]);
  if (key === wanted) return;
  wanted = key;
  const restart = !film || film.generation !== generation;
  if (restart) {
    film = null;
    for (const id of ["a", "b"]) $(id).getContext("2d").drawImage(ground, 0, 0);
    for (const id of ["as", "bs", "pair", "arrivals", "clock", "metrics", "timeline"]) text(id, "");
    text("current", "Preparing");
    text("pin", "Loading replay");
  }
  text("playing", "Updating both maps…");
  try {
    const result = await request("films", { left, generation, epoch });
    if (wanted !== key) return;
    if (!result) {
      wanted = "";
      return;
    }
    film = { ...result, generation, epoch, ref: left };
    filmKey = key;
    $("tick").max = film.left.length - 1;
    if (restart) tick = Math.min(20, Math.floor((film.left.length - 1) * 0.1));
    text("current", epoch ? nameOf(String(epoch)) : "Fixed time");
    text("pin", epoch ? "Latest epoch" : "No training yet");
    text("leftTitle", left === "fixed" ? "BEFORE TRAINING" : "REFERENCE");
    text("changeTitle", left === "fixed" ? "Before and after training" : "Reference and current model");
    lastTick = -1;
    playback(playing);
    draw();
    table();
  } catch (e) {
    if (wanted === key) {
      wanted = "";
      error(e.message);
    }
  }
}
function change(a, b, dir, absolute = false) {
  const d = b - a;
  if (!d) return '<span class="delta neutral">No change</span>';
  const unit = absolute || !a ? fmt(Math.abs(d), 2) : fmt(Math.abs(d / a) * 100) + "%";
  return (
    '<span class="delta ' +
    (d * dir > 0 ? "green" : "red") +
    '">' +
    (d > 0 ? "↑ " : "↓ ") +
    unit +
    " · " +
    (d * dir > 0 ? "better" : "worse") +
    "</span>"
  );
}
function values(m) {
  return [m.stopped, m.vehicles_exited, m.average_waiting_time, -m.total_waiting_time];
}
function draw() {
  if (!film) return;
  const i = Math.min(Math.floor(tick), film.left.length - 1),
    t = tick - i;
  for (const [id, frames] of [
    ["a", film.left],
    ["b", film.right],
  ])
    drawMap($(id), frames[i], frames[i + 1] || frames[i], t);
  if (i === lastTick) return;
  lastTick = i;
  $("tick").value = i;
  text("clock", "Tick " + i + " / " + (film.left.length - 1));
  const a = film.left[i].metrics,
    b = film.right[i].metrics;
  for (const [id, m] of [
    ["as", a],
    ["bs", b],
  ])
    text(
      id,
      m.in_network +
        " on road   ·   " +
        m.pending +
        " waiting to enter   ·   " +
        (m.stopped - m.pending) +
        " stopped on road" +
        "\n" +
        m.vehicles_exited +
        " exited   ·   " +
        fmt(m.average_waiting_time, 2) +
        " ticks / car   ·   " +
        fmt(-m.total_waiting_time) +
        " reward",
    );
  text("arrivals", "Identical arrivals  ·  " + a.generated + " generated per map");
  text(
    "pair",
    nameOf(film.ref) +
      " → " +
      (film.epoch ? nameOf(String(film.epoch)) : "Fixed time") +
      "   /   Tick " +
      i,
  );
  $("metrics").innerHTML = metrics
    .map(([, label, dir], k) => {
      const x = values(a)[k],
        y = values(b)[k];
      return (
        "<div><b>" +
        (k ? label : "Stopped now, including entry") +
        '</b><div class="metric"><span>' +
        fmt(x, 2) +
        " → </span>" +
        fmt(y, 2) +
        "</div>" +
        change(x, y, dir, k === 3) +
        "</div>"
      );
    })
    .join("");
  if ($("timeline").parentElement.open) timeline();
}
function timeline() {
  if (!film) return;
  const series = (frames) => frames.slice(0, lastTick + 1).map((f) => values(f.metrics));
  const a = series(film.left),
    b = series(film.right);
  $("timeline").innerHTML = metrics
    .map(
      ([, label], k) =>
        "<div><b>" +
        (k ? label : "Stopped now") +
        "</b>" +
        plot(
          b.map((v, i) => [i, v[k]]),
          "Tick · gray reference, blue current",
          a.map((v, i) => [i, v[k]]),
        ) +
        "</div>",
    )
    .join("");
}
$("timeline").parentElement.ontoggle = timeline;
let last = performance.now();
function animate(now) {
  const dt = Math.min(0.25, (now - last) / 1000);
  last = now;
  if (film && playing) {
    tick += dt * 8 * Number($("speed").value);
    if (tick >= film.left.length + 6) tick = 0;
    draw();
  }
  requestAnimationFrame(animate);
}
function playback(v) {
  playing = v;
  text("play", v ? "Ⅱ Pause" : "▶ Play");
  text("playing", filmKey !== wanted ? "Updating both maps…" : v ? "Playing" : "Paused");
}
$("play").onclick = () => playback(!playing);
$("step").onclick = () => {
  if (film) {
    playback(false);
    tick = (lastTick + 1) % film.left.length;
    draw();
  }
};
$("replay").onclick = () => {
  tick = 0;
  playback(true);
  draw();
};
$("tick").oninput = () => {
  playback(false);
  tick = Number($("tick").value);
  draw();
};
$("left").onchange = () => {
  syncFilm();
  table();
};
document
  .querySelectorAll(".expand")
  .forEach(
    (b) =>
      (b.onclick = () =>
        document.fullscreenElement
          ? document.exitFullscreen()
          : b.closest("article").requestFullscreen()),
  );

// Each point uses its actual episode or epoch number, including sparse restored histories.
function plot(points, axis, other = [], baseline = null) {
  const data = [...points, ...other].filter((p) => p[1] != null);
  if (!data.length)
    return (
      '<div class="empty">' +
      (baseline == null
        ? "Waiting for observations"
        : "Fixed time  " + fmt(baseline, 2) + " · Awaiting first epoch") +
      "</div>"
    );
  let lo = Infinity,
    hi = -Infinity,
    start = Infinity,
    end = -Infinity;
  for (const [x, y] of data) {
    lo = Math.min(lo, y);
    hi = Math.max(hi, y);
    start = Math.min(start, x);
    end = Math.max(end, x);
  }
  if (baseline != null) {
    lo = Math.min(lo, baseline);
    hi = Math.max(hi, baseline);
  }
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.12;
  const nonnegative = lo >= 0;
  lo = nonnegative ? Math.max(0, lo - pad) : lo - pad;
  hi = !nonnegative && hi <= 0 ? Math.min(0, hi + pad) : hi + pad;
  const X = (x) => (start === end ? 213 : 68 + (290 * (x - start)) / (end - start)),
    Y = (y) => 135 - (119 * (y - lo)) / (hi - lo);
  let svg = '<svg viewBox="0 0 378 188" role="img" aria-label="' + axis + '">';
  const label = (x, y, v, anchor = "middle") =>
    '<text x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + v + "</text>";
  for (const y of [lo, (lo + hi) / 2, hi]) {
    svg +=
      '<path d="M68 ' +
      Y(y) +
      'H358" stroke="#dfe7eb"/>' +
      label(
        60,
        Y(y) + 5,
        Math.abs(y) >= 10000 ? fmt(y / 1000) + "k" : fmt(y, Math.abs(y) < 0.1 ? 5 : 2),
        "end",
      );
  }
  const stride = Math.max(1, Math.ceil((end - start) / 6));
  for (let i = start; i <= end; i += stride)
    if (i === end || end - i >= stride * 0.55) svg += label(X(i), 156, i);
  if ((end - start) % stride) svg += label(X(end), 156, end);
  if (baseline != null)
    svg +=
      '<path d="M68 ' +
      Y(baseline) +
      'H358" stroke="#768493" stroke-width="2" stroke-dasharray="6 5"><title>Fixed time ' +
      fmt(baseline, 3) +
      "</title></path>";
  for (const [series, color, w] of [
    [other, "#99afc1", 1.8],
    [points, "#2167c4", 2.8],
  ]) {
    const valid = series.filter((p) => p[1] != null);
    if (!valid.length) continue;
    svg +=
      '<polyline fill="none" stroke="' +
      color +
      '" stroke-width="' +
      w +
      '" points="' +
      valid.map(([x, y]) => X(x) + "," + Y(y)).join(" ") +
      '"/>';
    for (const [x, y] of valid)
      svg +=
        '<circle cx="' +
        X(x) +
        '" cy="' +
        Y(y) +
        '" r="' +
        (valid.length > 60 ? 1.6 : 3.8) +
        '" fill="' +
        color +
        '"><title>' +
        x +
        " · " +
        fmt(y, 6) +
        "</title></circle>";
  }
  return svg + label(213, 181, axis) + "</svg>";
}
function charts() {
  const { history: h, scores: s, cfg: c } = state;
  const raw = h.map((p) => [p.episode, p[tab]]);
  const smooth = raw.map(([x], i) => {
    const ys = raw
      .slice(Math.max(0, i - 3), i + 1)
      .map((p) => p[1])
      .filter((y) => y != null);
    return [x, ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : null];
  });
  $("learning").innerHTML = plot(smooth, "Training episode", raw);
  text(
    "learnNote",
    !h.length
      ? "Curves appear after the first training episode."
      : tab === "loss" && !raw.some((p) => p[1] != null)
        ? "No optimizer updates yet."
        : "Gray shows each episode. Blue shows the last four episodes’ mean. Latest " +
          tab +
          "  " +
          (raw.at(-1)[1] == null ? "—" : fmt(raw.at(-1)[1], 5)),
  );
  text(
    "protocol",
    c.panel_scenario +
      " · " +
      c.panel_demand +
      " · " +
      c.eval_episodes +
      " matched runs from seed " +
      c.eval_seed +
      " · " +
      c.max_steps +
      " ticks each",
  );
  $("charts").innerHTML = metrics
    .map(([key, label, dir]) => {
      const pts = Object.keys(s)
        .filter((k) => Number(k) > 0)
        .map((k) => [+k, s[k][key]]);
      const previous = pts.at(-2),
        latest = pts.at(-1);
      const delta =
        previous && latest[0] === state.epoch
          ? "<p>vs epoch " +
            previous[0] +
            " " +
            change(previous[1], latest[1], dir, key === "reward") +
            "</p>"
          : "";
      return (
        "<div><b>" +
        label +
        "</b><p>" +
        (dir > 0 ? "Higher" : "Lower") +
        " is better</p>" +
        plot(pts, "Epoch", [], s.fixed?.[key] ?? null) +
        delta +
        "</div>"
      );
    })
    .join("");
}
// Aggregate independent evaluation runs, not exploratory training or repeated held ticks.
function actionPanel() {
  const selected = $("actionModel").value || "latest";
  const key = selected === "latest" ? String(state.epoch) : selected;
  const a = state.scores[key]?.actions;
  const area = $("actionBody");
  const expanded = area.querySelector("details")?.open;
  if (!a) {
    area.textContent = "Waiting for the matched evaluation of " + nameOf(key) + ".";
    return;
  }
  const pct = (x) => fmt(100 * x, 1) + "%";
  const peak = Math.max(...a.counts),
    index = a.counts.indexOf(peak);
  const share = peak / a.total;
  const split = (first, second, total, label) => {
    const x = (100 * first) / total,
      y = (100 * second) / total;
    return (
      '<svg class="split" viewBox="0 0 100 7" role="img" aria-label="' +
      label +
      '"><rect width="100" height="7" fill="#d5dee6"/><rect width="' +
      x +
      '" height="7" fill="#2368c4"/><rect x="' +
      x +
      '" width="' +
      y +
      '" height="7" fill="#008876"/></svg>'
    );
  };
  const dominant = a.lights
    .map((r, i) => (Math.max(r.hold, a.total - r.hold) >= 0.95 * a.total ? "I" + (i + 1) : null))
    .filter(Boolean);
  const local = state.cfg.algorithm === "shared_double" && !isNaN(Number(key));
  let note = share >= 0.95 ? "One direction pattern accounts for at least 95% of decisions. " : "";
  if (local && dominant.length)
    note += "One local choice accounts for at least 95% at " + dominant.join(", ") + ". ";
  const patterns = a.counts
    .map((n, i) => {
      const axes = [0, 1, 2, 3].map((j) => ((i >> j) & 1 ? "EW" : "NS")).join(" / ");
      return (
        "<g><title>" +
        axes +
        " · " +
        n +
        ' decisions</title><rect x="' +
        (12 + 35 * i) +
        '" y="' +
        (116 - (100 * n) / a.total) +
        '" width="23" height="' +
        (100 * n) / a.total +
        '" rx="2" fill="' +
        (i === index ? "#00796c" : "#2368c4") +
        '"/><text x="' +
        (23 + 35 * i) +
        '" y="137" text-anchor="middle">' +
        i +
        "</text></g>"
      );
    })
    .join("");
  area.innerHTML =
    "<p><b>" +
    nameOf(key) +
    "</b> · " +
    fmt(a.total) +
    " decisions per intersection across " +
    a.runs +
    " complete evaluation runs · " +
    fmt(a.switches / a.runs) +
    " actual signal changes per run across all lights</p>" +
    (note
      ? '<p class="alert">' +
        note +
        "Check the green split and waiting time. A frequent choice alone does not establish policy collapse.</p>"
      : "") +
    '<div class="four">' +
    a.lights
      .map(
        (r, i) =>
          "<div><b>Intersection " +
          (i + 1) +
          "</b><p>" +
          (local ? "Hold / Switch" : "Keep axis / Request other") +
          "</p>" +
          split(r.hold, a.total - r.hold, a.total, "Keep or change") +
          "<b>" +
          pct(r.hold / a.total) +
          " / " +
          pct(1 - r.hold / a.total) +
          "</b>" +
          "<p>Requested NS / EW</p>" +
          split(r.ns, a.total - r.ns, a.total, "Requested axes") +
          pct(r.ns / a.total) +
          " / " +
          pct(1 - r.ns / a.total) +
          "<p>Actual green NS / EW</p>" +
          split(r.green_ns, r.green_ew, a.ticks, "Actual green time") +
          pct(r.green_ns / a.ticks) +
          " / " +
          pct(r.green_ew / a.ticks) +
          "</div>",
      )
      .join("") +
    "</div>" +
    "<p>Blue and teal follow the label order. Gray is yellow or all-red time. During clearance, Hold refers to the next green. Signal timing rules can delay or override requests.</p>" +
    "<details><summary>All 16 direction patterns · Most frequent is " +
    index +
    " (" +
    pct(share) +
    ")</summary>" +
    '<svg class="patterns" viewBox="0 0 570 148" role="img" aria-label="Pattern frequency, zero to 100 percent"><path d="M6 16H567 M6 66H567 M6 116H567" stroke="#d5dee6"/>' +
    patterns +
    "</svg>" +
    "<p>Bars range from 0 to 100%. Hover for I1–I4 directions and counts. Each pattern combines four requests. Pattern 0 requests north–south everywhere and 15 requests east–west everywhere.</p></details>";
  area.querySelector("details").open = !!expanded;
}
$("actionModel").onchange = actionPanel;

function table() {
  if (!state) return;
  const { scores: s, models, epoch } = state,
    trained = models.filter((k) => Number(k) > 0 && s[k]);
  const best = trained.reduce((b, k) => (!b || s[k].wait < s[b].wait ? k : b), null);
  const now = s[epoch],
    prev = s[trained.at(-2)];
  $("insight").innerHTML =
    epoch && now && prev && trained.at(-1) === String(epoch)
      ? "Mean wait at epoch " +
        epoch +
        " versus epoch " +
        trained.at(-2) +
        "  " +
        change(prev.wait, now.wait, -1)
      : "Compare full runs under matching traffic. Replay any reference on the left.";
  $("rows").replaceChildren();
  for (const k of models.filter((k) => !hidden.has(k))) {
    const r = s[k],
      tr = $("rows").insertRow(),
      current = epoch > 0 && k === String(epoch);
    if (current) tr.className = "latest";
    tr.insertCell().textContent =
      nameOf(k) + (k === best ? " · Best DQN wait" : "") + (current ? " · Current" : "");
    for (const key of ["stopped", "exited", "wait", "delta", "queue", "reward"]) {
      const td = tr.insertCell();
      if (key === "delta")
        td.innerHTML =
          k === "fixed" ? "Baseline" : r && s.fixed ? change(s.fixed.wait, r.wait, -1) : "—";
      else td.textContent = r ? fmt(r[key], 2) : "—";
    }
    const b = document.createElement("button");
    b.disabled = k === $("left").value;
    b.textContent = b.disabled ? "Selected" : "Replay";
    b.onclick = () => {
      $("left").value = k;
      tick = 0;
      playback(true);
      syncFilm();
      table();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    tr.insertCell().append(b);
  }
  const n = Object.keys(s).length,
    done = n === models.length;
  text(
    "evalStatus",
    (done ? "Comparison complete." : "Evaluating " + n + " / " + models.length + " controllers…") +
      " Values are means. CSV includes every available controller and individual seed.",
  );
  $("export").disabled = !done;
}
for (const b of $("tabs").children)
  b.onclick = () => {
    tab = b.dataset.key;
    for (const t of $("tabs").children) t.classList.toggle("active", t === b);
    charts();
  };
function caption() {
  const n = Number($("count").value);
  text("train", "▶ Train " + n + " epoch" + (n === 1 ? "" : "s"));
}
$("count").oninput = caption;
for (const [id, d] of [
  ["minus", -1],
  ["plus", 1],
])
  $(id).onclick = () => {
    $("count").value = Math.max(1, Number($("count").value) + d);
    caption();
  };
$("train").onclick = () => {
  if (commanding || state.busy) return;
  const v = { mix: $("mix").value, hidden_sizes: $("hidden_sizes").value.split(",").map(Number) };
  for (const k of ["count", "learning_rate", "episodes_per_epoch", ...Object.keys(fields)]) {
    if (!$(k).value) return error("Enter a value for " + k);
    v[k] = Number($(k).value);
  }
  if (
    $("scenario").value !== state.cfg.panel_scenario ||
    $("demand").value !== state.cfg.panel_demand ||
    Number($("seed").value) !== state.cfg.eval_seed
  )
    return error("Click Apply to use your traffic settings before training.");
  refresh("train", v);
};
$("apply").onclick = () =>
  refresh("apply", {
    scenario: $("scenario").value,
    demand: $("demand").value,
    seed: $("seed").valueAsNumber,
  });
$("pause").onclick = () => refresh(state.paused ? "resume" : "pause", {});
$("stop").onclick = () => {
  if (confirm("Stop training and discard any unfinished epoch? Completed checkpoints remain saved."))
    refresh("stop", {});
};
$("new").onclick = () => {
  if (confirm("Return to zero epochs and default settings? Saved runs remain on disk."))
    refresh("new", {});
};
$("compare").onclick = () => refresh("compare", {});
$("save").onclick = () => (location.href = "save");
$("export").onclick = () => (location.href = "export");
$("load").onclick = async () => {
  try {
    options("files", [["", "Choose a saved epoch"], ...(await request("files")).map((p) => [p, p])], "");
    $("path").value = "";
    $("loader").showModal();
  } catch (e) {
    error(e.message);
  }
};
$("restore").onclick = () => {
  $("loader").close();
  refresh("load", {
    path:
      $("path")
        .value.trim()
        .replace(/^["']|["']$/g, "") || $("files").value,
  });
};
$("choose").onclick = () => {
  $("checks").replaceChildren();
  for (const k of state.models) {
    const l = document.createElement("label"),
      b = document.createElement("input");
    b.type = "checkbox";
    b.checked = !hidden.has(k);
    b.onchange = () => {
      if (b.checked) hidden.delete(k);
      else hidden.add(k);
      table();
    };
    l.append(b, " " + nameOf(k));
    $("checks").append(l);
  }
  $("chooser").showModal();
};
$("all").onclick = () => {
  hidden.clear();
  table();
  $("chooser").close();
};
document
  .querySelectorAll("[data-close]")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("quit").onclick = async () => {
  if (!confirm("Exit the dashboard? Any unfinished epoch will be discarded.")) return;
  closed = true;
  await request("quit", {});
  playing = false;
  document.querySelector("main").textContent = "Dashboard closed. You can close this tab.";
};
async function poll() {
  if (closed) return;
  await refresh();
  setTimeout(poll, 400);
}
caption();
poll();
requestAnimationFrame(animate);
