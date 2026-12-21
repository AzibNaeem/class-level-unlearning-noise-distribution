"""Write a self-contained progress dashboard to experiments/dashboard.html.

The page carries its data inline and reloads itself on a timer, so it works when opened
directly from disk with no server, no network and no sign-in. Run it once for a snapshot,
or with --watch to keep regenerating while the grid runs.

    python scripts/build_dashboard.py
    python scripts/build_dashboard.py --watch 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlearning.config import EXPERIMENTS_DIR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from progress_snapshot import build  # noqa: E402
from unlearning.config import RESULTS_DIR  # noqa: E402

DESTINATION = EXPERIMENTS_DIR / "dashboard.html"

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Unlearning Run Monitor</title>
<style>
:root {
  --bg: #f4f6f5; --surface: #ffffff; --surface-2: #eceff0;
  --ink: #12171a; --ink-2: #4e5a5f; --ink-3: #7b878c; --line: #dde3e3;
  --accent: #0d6e66; --done: #11793c; --done-soft: #d2ebd9;
  --running: #a35a06; --running-soft: #f7e6cd; --pending: #9aa6aa; --track: #e4e9e9;
  --font-ui: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --font-data: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1112; --surface: #151a1c; --surface-2: #1c2325;
    --ink: #e9eeed; --ink-2: #a7b4b6; --ink-3: #78868a; --line: #262f31;
    --accent: #3fc9ba; --done: #45c97a; --done-soft: #15301f;
    --running: #e8a33c; --running-soft: #33250f; --pending: #5a676b; --track: #232b2d;
    color-scheme: dark;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--font-ui);
       font-size: 15px; line-height: 1.5; -webkit-font-smoothing: antialiased; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 28px max(16px, 3vw) 56px; }
h1, h2, h3 { margin: 0; text-wrap: balance; }
.num { font-family: var(--font-data); font-variant-numeric: tabular-nums; }
header { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start;
         justify-content: space-between; margin-bottom: 26px; }
.eyebrow { font-size: 11px; letter-spacing: .13em; text-transform: uppercase;
           color: var(--ink-3); font-weight: 600; }
h1 { font-size: clamp(22px, 4.4vw, 31px); font-weight: 700; letter-spacing: -.02em; margin-top: 4px; }
.sub { color: var(--ink-2); font-size: 14px; margin-top: 6px; max-width: 56ch; }
.livebox { display: flex; flex-direction: column; gap: 6px; align-items: flex-start; }
.pill { display: inline-flex; align-items: center; gap: 7px; font-size: 12.5px; font-weight: 600;
        padding: 5px 11px; border-radius: 999px; border: 1px solid transparent; }
.pill.live { background: var(--done-soft); color: var(--done); }
.pill.idle { background: var(--surface-2); color: var(--ink-2); border-color: var(--line); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; flex: none; }
.pill.live .dot { animation: pulse 2.1s ease-in-out infinite; }
@keyframes pulse { 0%,100% { opacity: 1 } 50% { opacity: .28 } }
@media (prefers-reduced-motion: reduce) { .pill.live .dot { animation: none } }
.updated { font-size: 12px; color: var(--ink-3); font-family: var(--font-data); }
.figures { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
@media (max-width: 760px) { .figures { grid-template-columns: repeat(2, 1fr) } }
.fig { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
       padding: 15px 16px 14px; min-width: 0; }
.fig .label { font-size: 11px; letter-spacing: .09em; text-transform: uppercase;
              color: var(--ink-3); font-weight: 600; }
.fig .value { font-family: var(--font-data); font-variant-numeric: tabular-nums;
              font-size: clamp(23px, 4.6vw, 30px); font-weight: 600; letter-spacing: -.02em;
              margin-top: 7px; line-height: 1.1; }
.fig .note { font-size: 12px; color: var(--ink-2); margin-top: 5px; }
.fig.accent .value { color: var(--accent); }
.overall { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
           padding: 16px; margin-bottom: 26px; }
.overall-head { display: flex; justify-content: space-between; align-items: baseline;
                gap: 12px; flex-wrap: wrap; margin-bottom: 11px; }
.overall-head h2 { font-size: 13px; letter-spacing: .07em; text-transform: uppercase;
                   color: var(--ink-3); font-weight: 600; }
.segbar { display: flex; height: 16px; border-radius: 4px; overflow: hidden;
          background: var(--track); gap: 2px; }
.seg { min-width: 0; flex-basis: 0; }
.seglegend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 11px;
             font-size: 12px; color: var(--ink-2); }
.seglegend span { display: inline-flex; align-items: center; gap: 6px; }
.swatch { width: 9px; height: 9px; border-radius: 2px; flex: none; display: inline-block; }
section.block { margin-bottom: 30px; }
.block > h2 { font-size: 13px; letter-spacing: .07em; text-transform: uppercase;
              color: var(--ink-3); font-weight: 600; margin-bottom: 12px; }
.ledger { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--surface); }
.row { display: grid; grid-template-columns: 52px minmax(0,1fr) 150px 112px 84px; gap: 14px;
       align-items: center; padding: 13px 16px; border-bottom: 1px solid var(--line); }
.row:last-child { border-bottom: none; }
.row.is-running { background: var(--running-soft); }
@media (max-width: 860px) {
  .row { grid-template-columns: 44px minmax(0,1fr) 92px; row-gap: 9px; }
  .row .barcell { grid-column: 1 / -1; }
  .row .hours { display: none; }
}
.sid { font-family: var(--font-data); font-weight: 600; font-size: 13px; color: var(--accent); }
.sname { font-weight: 600; font-size: 14px; min-width: 0; }
.squestion { font-size: 12px; color: var(--ink-3); margin-top: 2px; font-weight: 400; }
.barcell { min-width: 0; }
.bar { height: 7px; border-radius: 4px; background: var(--track); overflow: hidden; }
.bar > i { display: block; height: 100%; border-radius: 4px; background: var(--accent); }
.row.is-done .bar > i { background: var(--done); }
.row.is-running .bar > i { background: var(--running); }
.counts { font-family: var(--font-data); font-variant-numeric: tabular-nums;
          font-size: 12.5px; color: var(--ink-2); margin-top: 6px; }
.hours { font-family: var(--font-data); font-variant-numeric: tabular-nums;
         font-size: 12.5px; color: var(--ink-2); text-align: right; }
.chip { font-size: 11px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
        padding: 3px 9px; border-radius: 5px; text-align: center; white-space: nowrap; }
.chip.done { background: var(--done-soft); color: var(--done); }
.chip.running { background: var(--running-soft); color: var(--running); }
.chip.pending { background: var(--surface-2); color: var(--ink-3); }
.est { font-size: 10.5px; color: var(--running); font-weight: 600; }
.charts { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 760px) { .charts { grid-template-columns: 1fr } }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
        padding: 16px; min-width: 0; }
.card h3 { font-size: 14px; font-weight: 600; }
.card .caption { font-size: 12px; color: var(--ink-2); margin-top: 4px; margin-bottom: 14px; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
.axis { stroke: var(--line); stroke-width: 1; }
.glabel { fill: var(--ink-2); font-family: var(--font-ui); font-size: 11px; }
.gvalue { fill: var(--ink); font-family: var(--font-data); font-size: 11px; font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: right; font-size: 11px; letter-spacing: .06em; text-transform: uppercase;
     color: var(--ink-3); font-weight: 600; padding: 0 0 8px; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { text-align: left; }
td { padding: 7px 0; border-bottom: 1px solid var(--line); text-align: right;
     font-family: var(--font-data); font-variant-numeric: tabular-nums; }
td:first-child { font-family: var(--font-ui); }
tr:last-child td { border-bottom: none; }
.flag { color: var(--running); font-weight: 600; }
.scroller { overflow-x: auto; }
.empty { color: var(--ink-3); font-size: 13px; padding: 22px 4px; text-align: center; }
footer { margin-top: 30px; padding-top: 16px; border-top: 1px solid var(--line);
         font-size: 12.5px; color: var(--ink-3); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">Research Study &middot; experiment grid</div>
      <h1>Unlearning Run Monitor</h1>
      <p class="sub">Class-level machine unlearning under seven variance-matched noise
      distributions. Progress is counted from run records and checkpoints on disk;
      remaining time is projected from measured rates.</p>
    </div>
    <div class="livebox">
      <span class="pill" id="statePill"><span class="dot"></span><span id="stateText">Snapshot</span></span>
      <span class="updated" id="updatedText">&mdash;</span>
    </div>
  </header>

  <div class="figures">
    <div class="fig accent"><div class="label">Complete</div>
      <div class="value num" id="pctValue">&mdash;</div><div class="note" id="pctNote"></div></div>
    <div class="fig"><div class="label">Runs</div>
      <div class="value num" id="runsValue">&mdash;</div><div class="note" id="runsNote"></div></div>
    <div class="fig"><div class="label">Models trained</div>
      <div class="value num" id="modelsValue">&mdash;</div><div class="note" id="modelsNote"></div></div>
    <div class="fig"><div class="label">GPU time left</div>
      <div class="value num" id="etaValue">&mdash;</div><div class="note" id="etaNote"></div></div>
  </div>

  <div class="overall" id="activityCard" style="display:none">
    <div class="overall-head"><h2 id="activityTitle">Now training</h2><span class="updated" id="activityEta"></span></div>
    <div id="activityLabel" style="font-weight:600;font-size:14px;margin-bottom:9px"></div>
    <div class="bar"><i id="activityBar" style="background:var(--running)"></i></div>
    <div class="counts" id="activityCounts"></div>
    <p class="caption" style="margin:10px 0 0;font-size:12px;color:var(--ink-3)">
      Training a model produces no unlearning runs, so the run counter below stays put
      while this bar moves.</p>
  </div>

  <div class="overall">
    <div class="overall-head"><h2>Budget by stage</h2><span class="updated" id="budgetText"></span></div>
    <div class="segbar" id="segbar"></div>
    <div class="seglegend">
      <span><i class="swatch" style="background:var(--done)"></i>finished</span>
      <span><i class="swatch" style="background:var(--running)"></i>in progress</span>
      <span><i class="swatch" style="background:var(--track)"></i>queued</span>
    </div>
  </div>

  <section class="block"><h2>Stages</h2><div class="ledger" id="ledger"></div></section>

  <section class="block"><h2>Measured costs</h2>
    <div class="charts">
      <div class="card"><h3>Unlearning cost per run</h3>
        <p class="caption">One run on CIFAR-10 / ResNet-18, split into noise construction, impair and repair.</p>
        <div id="chartUnlearn"></div></div>
      <div class="card"><h3>Training throughput</h3>
        <p class="caption">Seconds per epoch with deterministic cuDNN and mixed precision.</p>
        <div id="chartTrain"></div></div>
    </div>
  </section>

  <section class="block"><h2>Noise sampler verification</h2>
    <div class="card">
      <p class="caption">Each family drawn at a target of &sigma;&nbsp;=&nbsp;1.0 and checked against
      its theoretical shape. A flagged row means the realised tensor departs from the planned statistic.</p>
      <div class="scroller" id="noiseTable"></div>
    </div>
  </section>

  <footer id="footnote"></footer>
</div>

<script>
var DATA = __DATA__;
var REFRESH_SECONDS = __REFRESH__;

(function () {
  "use strict";
  function el(id) { return document.getElementById(id); }

  function fmtHours(h) {
    if (h === null || h === undefined || isNaN(h)) return "—";
    if (h < 1) return Math.round(h * 60) + "m";
    var whole = Math.floor(h), mins = Math.round((h - whole) * 60);
    if (mins === 60) { whole += 1; mins = 0; }
    return mins ? whole + "h " + mins + "m" : whole + "h";
  }
  function fmtAgo(iso) {
    var secs = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (secs < 60) return "updated " + Math.round(secs) + "s ago";
    if (secs < 3600) return "updated " + Math.round(secs / 60) + "m ago";
    return "updated " + Math.round(secs / 3600) + "h ago";
  }
  function statusColor(s) {
    return s === "done" ? "var(--done)" : s === "running" ? "var(--running)" : "var(--track)";
  }
  function svg(tag, attrs) {
    var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    return n;
  }

  var d = DATA;
  var anyRunning = (d.stages || []).some(function (s) { return s.status === "running"; });
  var pill = el("statePill");
  pill.className = "pill " + (anyRunning ? "live" : "idle");
  el("stateText").textContent = anyRunning ? "Running" : "Idle";
  el("updatedText").textContent = fmtAgo(d.updatedAt);
  setInterval(function () { el("updatedText").textContent = fmtAgo(d.updatedAt); }, 15000);

  var act = d.activity;
  if (act) {
    el("activityCard").style.display = "";
    el("activityLabel").textContent = act.label;
    el("activityBar").style.width = (100 * (act.fraction || 0)).toFixed(1) + "%";
    el("activityTitle").textContent = act.source === "runs" ? "Now running"
      : act.source === "calibration" ? "Now calibrating" : "Now training";
    var counts = (act.unit || "epoch") + " " + (act.epoch || 0) + " / " + act.totalEpochs;
    if (act.valAccuracy !== null && act.valAccuracy !== undefined) {
      counts += "  ·  val " + act.valAccuracy.toFixed(2) + "%";
    }
    el("activityCounts").textContent = counts;
    el("activityEta").textContent = act.etaSeconds
      ? "~" + fmtHours(act.etaSeconds / 3600) + " left on this model"
      : (act.source === "log" ? "from driver log" : "");
  }

  var pct = d.overallPercent !== undefined ? d.overallPercent
            : (d.totalRuns ? (100 * d.doneRuns / d.totalRuns) : 0);
  el("pctValue").textContent = pct.toFixed(1) + "%";
  el("pctNote").textContent = (d.elapsedHours !== undefined ? fmtHours(d.elapsedHours) + " elapsed" : "")
    + " · " + fmtHours(d.totalHours) + " budgeted";
  el("runsValue").textContent = d.doneRuns.toLocaleString() + " / " + d.totalRuns.toLocaleString();
  el("runsNote").textContent = d.sweepRuns.toLocaleString() + " of them the noise sweep proper";
  var m = d.models || {};
  el("modelsValue").textContent = (m.total || 0) + " / " + (m.expected || 0);
  el("modelsNote").textContent = (m.original || 0) + " original · " + (m.gold || 0) + " gold standard";
  el("etaValue").textContent = fmtHours(d.remainingHours);
  var finish = new Date(new Date(d.updatedAt).getTime() + d.remainingHours * 3600000);
  el("etaNote").textContent = isNaN(finish.getTime()) ? "resumable at any point"
    : "straight through, done " + finish.toLocaleString(undefined,
        { weekday: "short", hour: "numeric", minute: "2-digit" });

  var bar = el("segbar");
  (d.stages || []).forEach(function (s) {
    var seg = document.createElement("div");
    seg.className = "seg";
    seg.style.flexGrow = String(Math.max(s.hours, 0.02));
    seg.style.background = statusColor(s.status);
    seg.title = s.id + " " + s.name + " — " + fmtHours(s.hours);
    bar.appendChild(seg);
  });
  el("budgetText").textContent = fmtHours(d.doneHours) + " used · " + fmtHours(d.remainingHours) + " left";

  var ledger = el("ledger");
  (d.stages || []).forEach(function (s) {
    var row = document.createElement("div");
    row.className = "row" + (s.status === "done" ? " is-done" : s.status === "running" ? " is-running" : "");
    var sid = document.createElement("div"); sid.className = "sid"; sid.textContent = s.id;
    var name = document.createElement("div"); name.className = "sname"; name.textContent = s.name;
    var q = document.createElement("div"); q.className = "squestion"; q.textContent = s.question || "";
    name.appendChild(q);
    var cell = document.createElement("div"); cell.className = "barcell";
    var b = document.createElement("div"); b.className = "bar";
    var fill = document.createElement("i"); fill.style.width = (100 * (s.fraction || 0)).toFixed(1) + "%";
    b.appendChild(fill);
    var counts = document.createElement("div"); counts.className = "counts";
    counts.textContent = (s.done || 0).toLocaleString() + " / " + s.runs.toLocaleString() + " runs";
    cell.appendChild(b); cell.appendChild(counts);
    var hours = document.createElement("div"); hours.className = "hours"; hours.textContent = fmtHours(s.hours);
    if (s.rateEstimated) { var e = document.createElement("div"); e.className = "est"; e.textContent = "estimated"; hours.appendChild(e); }
    var chip = document.createElement("div"); chip.className = "chip " + s.status;
    chip.textContent = s.status === "done" ? "done" : s.status === "running" ? "running" : "queued";
    row.appendChild(sid); row.appendChild(name); row.appendChild(cell);
    row.appendChild(hours); row.appendChild(chip);
    ledger.appendChild(row);
  });

  var measured = d.measured || {};
  var urows = measured.unlearning || [];
  var host = el("chartUnlearn");
  if (!urows.length) { host.innerHTML = '<div class="empty">No measurement yet</div>'; }
  else {
    var labels = { dnf: "DNF", usifr: "USI(F)R", unsir: "UNSIR" };
    var parts = [
      { key: "noise_seconds", name: "noise", color: "var(--accent)" },
      { key: "impair_seconds", name: "impair", color: "var(--running)" },
      { key: "repair_seconds", name: "repair", color: "var(--pending)" }];
    var max = Math.max.apply(null, urows.map(function (r) { return r.total_seconds || 0; })) || 1;
    var W = 300, left = 66, right = 46, rowH = 34, H = urows.length * rowH + 26, plot = W - left - right;
    var s1 = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img" });
    urows.forEach(function (r, i) {
      var y = i * rowH + 6;
      var t = svg("text", { x: left - 9, y: y + 13, "text-anchor": "end", class: "glabel" });
      t.textContent = labels[r.method] || r.method; s1.appendChild(t);
      var x = left;
      parts.forEach(function (p) {
        var v = r[p.key] || 0; if (v <= 0) return;
        var w = Math.max((v / max) * plot, 1.2);
        s1.appendChild(svg("rect", { x: x, y: y, width: w, height: 15, rx: 2, fill: p.color }));
        x += w + 1.5;
      });
      var val = svg("text", { x: Math.min(x + 6, W - 2), y: y + 12, class: "gvalue" });
      val.textContent = (r.total_seconds || 0).toFixed(2) + "s"; s1.appendChild(val);
    });
    s1.appendChild(svg("line", { x1: left, y1: 0, x2: left, y2: urows.length * rowH + 2, class: "axis" }));
    var lx = left;
    parts.forEach(function (p) {
      s1.appendChild(svg("rect", { x: lx, y: H - 15, width: 8, height: 8, rx: 2, fill: p.color }));
      var lt = svg("text", { x: lx + 12, y: H - 8, class: "glabel" });
      lt.textContent = p.name; s1.appendChild(lt); lx += p.name.length * 6 + 26;
    });
    host.appendChild(s1);
  }

  var trows = measured.training || [];
  var thost = el("chartTrain");
  if (!trows.length) { thost.innerHTML = '<div class="empty">No measurement yet</div>'; }
  else {
    var tmax = Math.max.apply(null, trows.map(function (r) { return r.seconds_per_epoch || 0; })) || 1;
    var W2 = 300, l2 = 118, r2 = 44, rh = 32, H2 = trows.length * rh + 10, p2 = W2 - l2 - r2;
    var s2 = svg("svg", { viewBox: "0 0 " + W2 + " " + H2, role: "img" });
    trows.forEach(function (r, i) {
      var y = i * rh + 6;
      var t = svg("text", { x: l2 - 9, y: y + 12, "text-anchor": "end", class: "glabel" });
      t.textContent = r.dataset.replace("fashion_mnist", "F-MNIST").replace("cifar", "CIFAR-")
        + " / " + r.architecture;
      s2.appendChild(t);
      var w = Math.max((r.seconds_per_epoch / tmax) * p2, 1.5);
      s2.appendChild(svg("rect", { x: l2, y: y, width: w, height: 14, rx: 2, fill: "var(--accent)" }));
      var v = svg("text", { x: l2 + w + 7, y: y + 11, class: "gvalue" });
      v.textContent = r.seconds_per_epoch.toFixed(2) + "s"; s2.appendChild(v);
      var sub = svg("text", { x: l2 + w + 7, y: y + 23, class: "glabel" });
      sub.textContent = (r.converged_minutes || 0).toFixed(0) + " min/model"; s2.appendChild(sub);
    });
    s2.appendChild(svg("line", { x1: l2, y1: 0, x2: l2, y2: trows.length * rh, class: "axis" }));
    thost.appendChild(s2);
  }

  var nrows = measured.noise || [];
  var nhost = el("noiseTable");
  if (!nrows.length) { nhost.innerHTML = '<div class="empty">No measurement yet</div>'; }
  else {
    var table = document.createElement("table");
    var head = document.createElement("tr");
    ["Family", "Realised σ", "Mean", "Measured kurtosis", "Theoretical"].forEach(function (h) {
      var th = document.createElement("th"); th.textContent = h; head.appendChild(th);
    });
    table.appendChild(head);
    nrows.forEach(function (r) {
      var tr = document.createElement("tr");
      var exp = r.expected_excess_kurtosis;
      var off = exp !== null && exp !== undefined && Math.abs((r.excess_kurtosis || 0) - exp) > 0.5;
      [r.family.replace(/_/g, " "), (r.std || 0).toFixed(4), (r.mean || 0).toFixed(4),
       (r.excess_kurtosis || 0).toFixed(2),
       (exp === null || exp === undefined) ? "—" : exp.toFixed(2)].forEach(function (c, i) {
        var td = document.createElement("td"); td.textContent = c;
        if (off && (i === 3 || i === 4)) td.className = "flag";
        tr.appendChild(td);
      });
      table.appendChild(tr);
    });
    nhost.appendChild(table);
  }

  var env = measured.environment || {};
  el("footnote").textContent = (env.gpu_name
      ? "Measured on " + env.gpu_name + " · torch " + env.torch + " · CUDA " + env.cuda_version + ". "
      : "")
    + "This page is generated from the run records on disk and reloads every "
    + REFRESH_SECONDS + "s while the grid is running.";

  try {
    var key = "unlearn-monitor-scroll";
    var saved = sessionStorage.getItem(key);
    if (saved) window.scrollTo(0, parseInt(saved, 10) || 0);
    window.addEventListener("beforeunload", function () {
      try { sessionStorage.setItem(key, String(window.scrollY)); } catch (e) {}
    });
  } catch (e) {}

  if (REFRESH_SECONDS > 0) {
    setTimeout(function () { location.reload(); }, REFRESH_SECONDS * 1000);
  }
})();
</script>
</body>
</html>
"""


def write_dashboard(refresh_seconds: int) -> Path:
    snapshot = build()
    # The snapshot file is read by anything that wants the numbers without the page.
    # Leaving it behind while the dashboard moves on makes it a stale second source.
    (RESULTS_DIR / "progress_snapshot.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8")
    html = TEMPLATE.replace("__DATA__", json.dumps(snapshot)).replace(
        "__REFRESH__", str(refresh_seconds)
    )
    DESTINATION.write_text(html, encoding="utf-8")
    return DESTINATION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", type=int, default=0,
                        help="regenerate every N seconds until interrupted")
    parser.add_argument("--refresh", type=int, default=30,
                        help="seconds between page self-reloads (0 disables)")
    args = parser.parse_args()

    path = write_dashboard(args.refresh)
    print(f"wrote {path}")
    if not args.watch:
        return

    print(f"watching: regenerating every {args.watch}s (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(args.watch)
            snapshot = build()
            write_dashboard(args.refresh)
            done = snapshot["doneRuns"]
            total = snapshot["totalRuns"]
            print(f"  {time.strftime('%H:%M:%S')}  {done}/{total} runs  "
                  f"{snapshot['models']['total']}/{snapshot['models']['expected']} models  "
                  f"{snapshot['remainingHours']:.2f}h left", flush=True)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
