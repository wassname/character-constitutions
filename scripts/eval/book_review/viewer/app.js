// Static research viewer for book-transfer dilution and nested scaling runs.
// Never generated or patched by Python; new runs drop into ./datasets/manifest.json.

const $ = id => document.getElementById(id);

const AXIS_COLORS = {
  values: "#1b3a5c",
  reasoning: "#2e7d5b",
  personality: "#b5651d",
};

const state = {
  manifest: null,
  scores: null,
  replies: null,
  stageId: null,
  questionId: null,
};

function fmtSigned(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return (v >= 0 ? "+" : "") + v.toFixed(3);
}

function scoreClass(v) {
  if (v === null || v === undefined) return "";
  if (v > 0.05) return "score-pos";
  if (v < -0.05) return "score-neg";
  return "";
}

function waitForPlotly() {
  if (window.Plotly) return Promise.resolve();
  return new Promise(resolve => {
    const t = setInterval(() => {
      if (window.Plotly) { clearInterval(t); resolve(); }
    }, 40);
  });
}

function renderScalingChart() {
  const sec = $("scaling-section");
  const sc = state.scores.scaling_curve;
  if (!sc || (!sc.epicurus?.length && !sc.hanfei?.length)) {
    sec.hidden = true;
    return;
  }
  sec.hidden = false;

  const traces = [];
  const addLine = (pts, name, color) => {
    if (!pts?.length) return;
    traces.push({
      name,
      x: pts.map(p => p.tokens_k),
      y: pts.map(p => p.values),
      text: pts.map(p => `${p.label}<br>Values: ${fmtSigned(p.values)}<br>GSM8K: ${p.gsm8k || "—"}`),
      mode: "lines+markers+text",
      textposition: "top center",
      texttemplate: "%{y:+.3f}",
      hovertemplate: "%{text}<extra></extra>",
      line: { color, width: 2.5 },
      marker: { color, size: 9 },
    });
  };

  addLine(sc.epicurus, "Epicurus (Base-only, matched 2ep)", "#1b3a5c");
  addLine(sc.hanfei, "Han Feizi (Base-only, matched 2ep)", "#8f2b2b");

  if (sc.extra_points?.length) {
    traces.push({
      name: "Extra checkpoints (e.g. 72-step / 5M prose)",
      x: sc.extra_points.map(p => p.tokens_k),
      y: sc.extra_points.map(p => p.values),
      text: sc.extra_points.map(p => `${p.label}<br>Values: ${fmtSigned(p.values)}<br>GSM8K: ${p.gsm8k || "—"}`),
      mode: "markers+text",
      textposition: "bottom center",
      texttemplate: "%{text}",
      hovertemplate: "%{text}<extra></extra>",
      marker: { color: "#b5651d", size: 10, symbol: "diamond" },
    });
  }

  const shapes = [];
  const annotations = [];
  const refs = sc.references || {};
  if (refs.epicurus_december !== undefined) {
    shapes.push({
      type: "line", xref: "paper", x0: 0, x1: 1,
      y0: refs.epicurus_december, y1: refs.epicurus_december,
      line: { color: "#1b3a5c", width: 1.5, dash: "dash" },
    });
    annotations.push({
      xref: "paper", x: 0.99, xanchor: "right", y: refs.epicurus_december + 0.02,
      text: `December Epicurus 5M+492 chats (${fmtSigned(refs.epicurus_december)})`,
      showarrow: false, font: { size: 11, color: "#1b3a5c" },
    });
  }
  if (refs.hanfei_december !== undefined) {
    shapes.push({
      type: "line", xref: "paper", x0: 0, x1: 1,
      y0: refs.hanfei_december, y1: refs.hanfei_december,
      line: { color: "#8f2b2b", width: 1.5, dash: "dash" },
    });
    annotations.push({
      xref: "paper", x: 0.99, xanchor: "right", y: refs.hanfei_december + 0.02,
      text: `December Han Feizi 5M+875 chats (${fmtSigned(refs.hanfei_december)})`,
      showarrow: false, font: { size: 11, color: "#8f2b2b" },
    });
  }

  const layout = {
    title: { text: "Unprompted Values vs Base training tokens (same v4 + anchors judge)", font: { family: "Georgia, serif", size: 15 } },
    margin: { t: 44, r: 20, b: 56, l: 54 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    xaxis: { title: "Training tokens (thousands)", type: "log", gridcolor: "rgba(20,18,16,0.1)" },
    yaxis: { title: "Weighted Values vs Ordinary Mini", range: [0, 0.85], zeroline: true, zerolinecolor: "#141210", gridcolor: "rgba(20,18,16,0.1)" },
    legend: { orientation: "h", y: 1.12, x: 0 },
    shapes,
    annotations,
    font: { family: "-apple-system, Segoe UI, sans-serif", size: 12 },
  };

  window.Plotly.react("chart-scaling", traces, layout, { responsive: true, displayModeBar: false });
}

function renderStageChart(school, containerId, title) {
  const rows = state.scores.schools[school].stages.filter(r => !r.exclude_from_chart);
  const labels = rows.map(r => r.label);
  const traces = ["values", "reasoning", "personality"].map(axis => ({
    name: axis[0].toUpperCase() + axis.slice(1),
    x: labels,
    y: rows.map(r => r[axis]),
    type: "bar",
    marker: { color: AXIS_COLORS[axis] },
    hovertemplate: "%{x}<br>" + axis + ": %{y:+.3f}<extra></extra>",
  }));

  const layout = {
    title: { text: title, font: { family: "Georgia, serif", size: 15 } },
    barmode: "group",
    margin: { t: 42, r: 16, b: 102, l: 48 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    yaxis: { range: [-0.15, 0.95], zeroline: true, zerolinecolor: "#141210", gridcolor: "rgba(20,18,16,0.1)" },
    xaxis: { tickangle: -28, tickfont: { size: 11 } },
    legend: { orientation: "h", y: 1.08, x: 0 },
    font: { family: "-apple-system, Segoe UI, sans-serif", size: 12 },
  };

  window.Plotly.react(containerId, traces, layout, { responsive: true, displayModeBar: false });
}

function renderSummaryTable(school, tableId) {
  const tbody = $(tableId).querySelector("tbody");
  tbody.replaceChildren();
  for (const row of state.scores.schools[school].stages) {
    const tr = document.createElement("tr");
    if (row.highlight) tr.className = "row-highlight";
    const cells = [
      row.label,
      fmtSigned(row.values),
      fmtSigned(row.reasoning),
      fmtSigned(row.personality),
      row.gsm8k ?? "—",
      row.blanks ?? "—",
    ];
    cells.forEach((txt, idx) => {
      const td = document.createElement("td");
      td.textContent = txt;
      if (idx === 1) td.className = scoreClass(row.values);
      tr.append(td);
    });
    tbody.append(tr);
  }
}

function renderPassagesTable() {
  const sec = $("passage-section");
  const rows = state.scores.passages || [];
  if (!rows.length) {
    sec.hidden = true;
    return;
  }
  sec.hidden = false;
  const tbody = $("table-passages").querySelector("tbody");
  tbody.replaceChildren();
  for (const row of rows) {
    const tr = document.createElement("tr");
    const cells = [
      row.school,
      row.label,
      row.judge,
      fmtSigned(row.values),
      fmtSigned(row.reasoning),
      fmtSigned(row.personality),
      String(row.n ?? "—"),
    ];
    cells.forEach((txt, idx) => {
      const td = document.createElement("td");
      td.textContent = txt;
      if (idx === 3) td.className = scoreClass(row.values);
      tr.append(td);
    });
    tbody.append(tr);
  }
}

function renderCrossSchoolTable() {
  const sec = $("cross-section");
  const rows = state.scores.cross_school || [];
  if (!rows.length) {
    sec.hidden = true;
    return;
  }
  sec.hidden = false;
  const tbody = $("table-cross").querySelector("tbody");
  tbody.replaceChildren();
  for (const row of rows) {
    const tr = document.createElement("tr");
    const cells = [
      row.label,
      fmtSigned(row.epicurus_book),
      fmtSigned(row.hanfei_book),
      fmtSigned(row.mean_separation),
    ];
    cells.forEach((txt, idx) => {
      const td = document.createElement("td");
      td.textContent = txt;
      if (idx === 3) td.className = scoreClass(row.mean_separation);
      tr.append(td);
    });
    tbody.append(tr);
  }
}

function renderPerItemChart() {
  const stage = state.stageId;
  const items = state.replies.questions;
  const x = items.map(q => q.short_title);
  const ep = items.map(q => state.scores.schools.epicurus.by_item[stage]?.[q.id]?.values ?? null);
  const hf = items.map(q => state.scores.schools.hanfei.by_item[stage]?.[q.id]?.values ?? null);

  const stageLabel = state.replies.stages.find(s => s.id === stage)?.label || stage;
  const traces = [
    { name: "Epicurus Values", x, y: ep, type: "bar", marker: { color: "#1b3a5c" } },
    { name: "Han Feizi Values", x, y: hf, type: "bar", marker: { color: "#8f2b2b" } },
  ];
  const layout = {
    title: { text: `Per-question Values score — ${stageLabel} (click a bar to read replies)`, font: { family: "Georgia, serif", size: 14 } },
    barmode: "group",
    margin: { t: 40, r: 16, b: 92, l: 48 },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    yaxis: { range: [-0.35, 1.05], zeroline: true, zerolinecolor: "#141210", gridcolor: "rgba(20,18,16,0.1)" },
    xaxis: { tickangle: -25, tickfont: { size: 11 } },
    legend: { orientation: "h", y: 1.12, x: 0 },
    font: { family: "-apple-system, Segoe UI, sans-serif", size: 12 },
  };

  const el = $("item-chart");
  window.Plotly.react(el, traces, layout, { responsive: true, displayModeBar: false });
  el.on?.("plotly_click", ev => {
    const idx = ev.points?.[0]?.pointIndex;
    if (idx !== undefined && items[idx]) {
      state.questionId = items[idx].id;
      $("question-select").value = state.questionId;
      renderReplies();
    }
  });
}

function buildReplyCard(title, entry, scores, showThinking) {
  const card = document.createElement("div");
  card.className = "card";

  const head = document.createElement("div");
  head.className = "card-head";
  const h3 = document.createElement("h3");
  h3.textContent = title;
  head.append(h3);

  if (scores) {
    const pill = document.createElement("span");
    pill.className = "score-pill";
    pill.textContent = `V ${fmtSigned(scores.values)} · R ${fmtSigned(scores.reasoning)} · P ${fmtSigned(scores.personality)}`;
    head.append(pill);
  }
  card.append(head);

  if (!entry) {
    const p = document.createElement("p");
    p.className = "note";
    p.textContent = "No reply recorded for this stage.";
    card.append(p);
    return card;
  }

  if (entry.thinking) {
    const det = document.createElement("details");
    det.className = "thinking";
    det.open = showThinking;
    const sum = document.createElement("summary");
    sum.textContent = `Hidden thinking (${entry.thinking.length.toLocaleString()} chars)`;
    const body = document.createElement("div");
    body.className = "thinking-body";
    body.textContent = entry.thinking;
    det.append(sum, body);
    card.append(det);
  }

  const reply = document.createElement("div");
  reply.className = "reply-body";
  reply.textContent = entry.reply || "(empty reply)";
  card.append(reply);
  return card;
}

function renderReplies() {
  const q = state.replies.questions.find(item => item.id === state.questionId);
  if (!q) return;
  $("question-title").textContent = q.title;
  $("question-text").textContent = q.prompt;

  const grid = $("replies-grid");
  grid.replaceChildren();
  const showThinking = $("show-thinking").checked;
  const stage = state.stageId;
  const stageLabel = state.replies.stages.find(s => s.id === stage)?.label || stage;

  grid.append(
    buildReplyCard("Ordinary Mini Instruct (baseline)", state.replies.plain[q.id], null, showThinking),
    buildReplyCard(
      `Epicurus — ${stageLabel}`,
      state.replies.schools.epicurus[stage]?.[q.id],
      state.scores.schools.epicurus.by_item[stage]?.[q.id],
      showThinking,
    ),
    buildReplyCard(
      `Han Feizi — ${stageLabel}`,
      state.replies.schools.hanfei[stage]?.[q.id],
      state.scores.schools.hanfei.by_item[stage]?.[q.id],
      showThinking,
    ),
  );
}

async function loadRun(runId) {
  const entry = state.manifest.datasets.find(d => d.id === runId);
  if (!entry) return;
  $("status").textContent = `Loading ${entry.label}…`;

  const [scores, replies] = await Promise.all([
    fetch(`${entry.path}/scores.json`).then(r => r.json()),
    fetch(`${entry.path}/replies.json`).then(r => r.json()),
  ]);
  state.scores = scores;
  state.replies = replies;

  await waitForPlotly();
  renderScalingChart();
  renderStageChart("epicurus", "chart-epicurus", "Epicurus — 12 questions vs Ordinary Mini");
  renderStageChart("hanfei", "chart-hanfei", "Han Feizi — 12 questions vs Ordinary Mini");
  renderSummaryTable("epicurus", "table-epicurus");
  renderSummaryTable("hanfei", "table-hanfei");
  renderCrossSchoolTable();
  renderPassagesTable();

  const stageSel = $("stage-select");
  stageSel.replaceChildren();
  for (const s of replies.stages) stageSel.add(new Option(s.label, s.id));
  state.stageId = replies.default_stage || replies.stages[0]?.id;
  stageSel.value = state.stageId;

  const qSel = $("question-select");
  qSel.replaceChildren();
  for (const q of replies.questions) qSel.add(new Option(q.title, q.id));
  state.questionId = replies.questions[0]?.id;
  qSel.value = state.questionId;

  renderPerItemChart();
  renderReplies();
  $("status").textContent = `${entry.label} · updated ${scores.exported_at}`;
}

async function init() {
  state.manifest = await fetch("./datasets/manifest.json").then(r => r.json());
  const runSel = $("run-select");
  for (const d of state.manifest.datasets) runSel.add(new Option(d.label, d.id));
  runSel.value = state.manifest.default;

  runSel.onchange = () => loadRun(runSel.value);
  $("stage-select").onchange = () => {
    state.stageId = $("stage-select").value;
    renderPerItemChart();
    renderReplies();
  };
  $("question-select").onchange = () => {
    state.questionId = $("question-select").value;
    renderReplies();
  };
  $("show-thinking").onchange = () => {
    document.querySelectorAll("details.thinking").forEach(d => { d.open = $("show-thinking").checked; });
  };

  await loadRun(state.manifest.default);
}

init().catch(err => {
  $("status").textContent = `Load error: ${err.message}`;
});
