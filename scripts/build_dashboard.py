"""Build self-contained interactive HTML observatory dashboard strictly from measured JSON artifacts.

Renders ONLY real experimental measurements from summary_report.json and supervision logs:
- Host neural activity heatmaps & step traces
- Virtual substrate activity & subspace distinctness
- State trajectories vs ground-truth independent correctness
- Cross-substrate message channels & causal disconnection effects
- Resource allocation (parameters, MACs/step, CSR memory, wall-clock latency)
- Neural VM & Compiler generalization + Active Antigravity Supervision audit trail
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NEURO-VIRTUAL Research Observatory — Measured Experimental Results</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131b33;
    --panel-alt: #192342;
    --border: #2a3968;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    padding: 1.25rem 2rem;
    background: linear-gradient(90deg, #0f172a 0%, #1e1b4b 100%);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
  }
  header h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.02em; }
  header .sub { color: var(--muted); font-size: 0.85rem; margin-top: 0.2rem; }
  .badge-row { display: flex; gap: 0.5rem; flex-wrap: wrap; }
  .badge {
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--accent);
  }
  main { max-width: 1440px; margin: 0 auto; padding: 1.5rem; display: grid; gap: 1.25rem; }
  .banner {
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    font-size: 0.84rem;
    color: #cbd5e1;
  }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 1.25rem; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
  }
  .card h2 { margin: 0 0 0.65rem 0; font-size: 1.02rem; color: #f8fafc; }
  .kpi-val { font-size: 1.65rem; font-weight: 700; color: var(--accent); }
  .kpi-lbl { font-size: 0.8rem; color: var(--muted); }
  .controls { display: flex; gap: 0.75rem; align-items: center; flex-wrap: wrap; margin-bottom: 0.75rem; }
  select, input[type="range"], button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.35rem 0.65rem;
    font-size: 0.84rem;
  }
  button { cursor: pointer; font-weight: 600; }
  button:hover { border-color: var(--accent); }
  canvas {
    width: 100%;
    height: 230px;
    background: #090d1a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    display: block;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
  th, td {
    padding: 0.45rem 0.55rem;
    border-bottom: 1px solid #1e293b;
    text-align: left;
  }
  th { color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }
  .mode-pill {
    display: inline-block;
    padding: 0.12rem 0.45rem;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
  }
  .m-mono { background: rgba(148,163,184,0.2); color: #cbd5e1; }
  .m-ora { background: rgba(245,158,11,0.2); color: #fcd34d; }
  .m-ext { background: rgba(16,185,129,0.2); color: #6ee7b7; }
  .m-int { background: rgba(167,139,250,0.2); color: #ddd6fe; }
</style>
</head>
<body>
<header>
  <div>
    <h1>NEURO-VIRTUAL Research Observatory</h1>
    <div class="sub">Cognitive Substrate Virtualisation, Neural Virtual Machine &amp; Coupled Connectome Telemetry (100% Measured Data)</div>
  </div>
  <div class="badge-row" id="header-badges"></div>
</header>

<main>
  <div class="banner">
    <strong>Scientific Integrity &amp; Scope Notice:</strong> Every metric, table row, and state trajectory rendered in this interface is loaded directly from measured experimental artifacts (<code id="stage-name"></code>). Modes A/B (learned internal neural emulation) are strictly separated from Mode C (concurrent external neural simulation) and Conventional Oracle/Tool baselines (<code>ReferenceVM</code> / <code>C3_external_oracle_tool</code>). Partial/synthetic connectome models are never presented as a complete neuron-resolution human connectome or mind uploading.
  </div>

  <div class="grid-4" id="kpi-cards"></div>

  <div class="card">
    <h2>Interactive Telemetry Replay: Host Activity, Virtual Substrate Activity, Cross-Substrate Messages &amp; Independent Correctness</h2>
    <div class="controls">
      <label>Condition:
        <select id="cond-select"></select>
      </label>
      <button id="play-btn">Play Stepper</button>
      <label>Tick: <span id="tick-label">0</span>
        <input type="range" id="tick-slider" min="0" max="31" value="0" style="width:200px;vertical-align:middle;" />
      </label>
      <span id="telem-summary" style="color:var(--muted);font-size:0.82rem;"></span>
    </div>
    <div class="grid-2">
      <div>
        <div class="kpi-lbl" style="margin-bottom:4px;">Host Recurrent Units (top 8 channels) &amp; Virtual Substrate Units (top 8 channels)</div>
        <canvas id="canvas-activity" width="640" height="230"></canvas>
      </div>
      <div>
        <div class="kpi-lbl" style="margin-bottom:4px;">Task Readout Trajectory vs Independent Ground Truth + Cross-Substrate Messages</div>
        <canvas id="canvas-trajectory" width="640" height="230"></canvas>
      </div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>8-Condition Cognitive Integration &amp; Resource Allocation</h2>
      <div style="overflow-x:auto;">
        <table id="table-mode-c"></table>
      </div>
    </div>
    <div class="card">
      <h2>Preregistered Paired Hypothesis Tests (Holm–Bonferroni Adjusted)</h2>
      <div style="overflow-x:auto;">
        <table id="table-stats"></table>
      </div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Neural Virtual Machine (NVM v1.0) &amp; Nested Execution</h2>
      <div style="overflow-x:auto;">
        <table id="table-nvm"></table>
      </div>
    </div>
    <div class="card">
      <h2>5-Tier Virtual Connectome Hierarchy: Microstate vs Behaviour</h2>
      <div style="overflow-x:auto;">
        <table id="table-connectome"></table>
      </div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Mode A Autonomous Emulation Fidelity (Open-Loop, Future State Withheld)</h2>
      <div style="overflow-x:auto;">
        <table id="table-mode-a"></table>
      </div>
    </div>
    <div class="card">
      <h2>Mode B Internal Virtual Substrate &amp; Active Antigravity Supervision Audit</h2>
      <div id="panel-mode-b-sup" style="font-size:0.83rem;"></div>
    </div>
  </div>

  <div class="card" id="card-confirmation" style="display:none;">
    <h2>Follow-Up Confirmation Study (n = 20 Paired Seeds) &amp; Differentiable Operand-Attention VM</h2>
    <div class="grid-2">
      <div>
        <div id="conf-summary" style="font-size:0.84rem;margin-bottom:0.6rem;"></div>
        <div style="overflow-x:auto;">
          <table id="table-conf-stats"></table>
        </div>
      </div>
      <div>
        <div class="kpi-lbl" style="margin-bottom:0.4rem;">Live Unseen Loop + Indirect-RAM Bytecode Trace (Oracle vs ReLU Circuit vs Learned Attention VM)</div>
        <div style="overflow-x:auto;max-height:240px;overflow-y:auto;">
          <table id="table-live-trace"></table>
        </div>
      </div>
    </div>
  </div>
</main>

<script>
const REPORT = __REPORT_JSON__;
const SUPERVISION = __SUPERVISION_JSON__;
const CONFIRMATION = __CONFIRMATION_JSON__;

document.getElementById("stage-name").textContent = `stage=${REPORT.stage}, n=${REPORT.n_replicates} independent seeds`;

const badges = [
  `Protocol: ${REPORT.protocol_version}`,
  `Seeds: [${REPORT.seeds.join(", ")}]`,
  `Wall Time: ${REPORT.resource_usage.wall_clock_seconds}s`,
  `Peak Traced RAM: ${REPORT.resource_usage.peak_traced_ram_mb} MB`,
  `Arch: ${REPORT.environment.machine}`
];
document.getElementById("header-badges").innerHTML = badges.map(b => `<span class="badge">${b}</span>`).join("");

// KPI cards
const nvmUnseenComp = (REPORT.neural_vm_and_compiler.unseen_programs.compiled_circuit_step_exact_acc.mean * 100).toFixed(1) + "%";
const nvmUnseenHyb = (REPORT.neural_vm_and_compiler.unseen_programs.hybrid_vm_step_exact_acc.mean * 100).toFixed(1) + "%";
const c6T3 = REPORT.mode_c_cognitive_integration.tasks.T3_nonstationary_adaptation.C6_shared_plasticity.r2.mean.toFixed(3);
const c2T3 = REPORT.mode_c_cognitive_integration.tasks.T3_nonstationary_adaptation.C2_matched_monolith.r2.mean.toFixed(3);
const mbPause = REPORT.mode_b_internal_virtual.pause_zero_drift_max_err.mean.toExponential(2);

const kpis = [
  { val: nvmUnseenComp, lbl: "Compiled Neural Circuit Exactness (Unseen Programs)" },
  { val: nvmUnseenHyb, lbl: "Hybrid Learned+ECC VM Step Accuracy (Unseen)" },
  { val: `${c6T3} vs ${c2T3}`, lbl: "T3 Nonstationary R²: C6 Shared Plasticity vs C2 Monolith" },
  { val: mbPause, lbl: "Mode B Paused Virtual Lease Max State Drift" }
];
document.getElementById("kpi-cards").innerHTML = kpis.map(k =>
  `<div class="card"><div class="kpi-val">${k.val}</div><div class="kpi-lbl">${k.lbl}</div></div>`
).join("");

// Populate Mode C Table
const t1 = REPORT.mode_c_cognitive_integration.tasks.T1_working_memory_alu;
const t2 = REPORT.mode_c_cognitive_integration.tasks.T2_spatial_path_integration;
const t3 = REPORT.mode_c_cognitive_integration.tasks.T3_nonstationary_adaptation;
function modeBadge(m) {
  if (m.includes("oracle")) return `<span class="mode-pill m-ora">Oracle Tool</span>`;
  if (m.includes("mode_c")) return `<span class="mode-pill m-ext">Mode C External</span>`;
  if (m.includes("mode_b")) return `<span class="mode-pill m-int">Mode B Internal</span>`;
  return `<span class="mode-pill m-mono">Host Monolith</span>`;
}
let mcRows = `<tr><th>Condition</th><th>Class</th><th>Total Neural Params</th><th>T1 ALU R²</th><th>T2 Spatial R²</th><th>T3 Adapt R²</th><th>Latency (ms)</th></tr>`;
for (const cond of Object.keys(t1)) {
  const res = t1[cond].resources;
  mcRows += `<tr>
    <td><code>${cond}</code></td>
    <td>${modeBadge(res.execution_mode)}</td>
    <td>${res.total_neural_parameters.toLocaleString()}</td>
    <td>${t1[cond].r2.mean.toFixed(3)} ± ${t1[cond].r2.sd.toFixed(3)}</td>
    <td>${t2[cond].r2.mean.toFixed(3)} ± ${t2[cond].r2.sd.toFixed(3)}</td>
    <td>${t3[cond].r2.mean.toFixed(3)} ± ${t3[cond].r2.sd.toFixed(3)}</td>
    <td>${t2[cond].eval_latency_ms.mean.toFixed(2)}</td>
  </tr>`;
}
document.getElementById("table-mode-c").innerHTML = mcRows;

// Populate Statistical Hypothesis Table
let stRows = `<tr><th>Task</th><th>Paired Comparison</th><th>Δ R²</th><th>Hedges' g</th><th>p (paired-t)</th><th>p (Holm)</th></tr>`;
for (const pt of REPORT.mode_c_cognitive_integration.primary_hypothesis_tests.slice(0, 12)) {
  const shortTask = pt.task.split("_")[0];
  stRows += `<tr>
    <td><strong>${shortTask}</strong></td>
    <td><code>${pt.comparison}</code></td>
    <td style="color:${pt.mean_diff >= 0 ? '#10b981' : '#f43f5e'}">${pt.mean_diff >= 0 ? '+' : ''}${pt.mean_diff.toFixed(3)}</td>
    <td>${pt.hedges_g.toFixed(2)}</td>
    <td>${pt.p_paired_t.toExponential(2)}</td>
    <td>${pt.p_holm_adjusted.toExponential(2)}</td>
  </tr>`;
}
document.getElementById("table-stats").innerHTML = stRows;

// Populate NVM Table
const nvm = REPORT.neural_vm_and_compiler;
let nvmRows = `<tr><th>Evaluation Split</th><th>Compiled Neural Circuit</th><th>Learned Recurrent Emu</th><th>Hybrid Attractor+ECC VM</th></tr>`;
for (const [k, label] of [
  ["seen_programs", "Seen Templates (Step Acc)"],
  ["unseen_programs", "Unseen Held-Out Programs (Step Acc)"],
  ["longer_horizon_unseen", "Longer Horizon Unseen (Step Acc)"],
  ["ood_initial_unseen", "OOD Initial State Unseen (Step Acc)"],
  ["mid_run_corruption_ecc", "Mid-Run Register Corruption (Step Acc)"]
]) {
  nvmRows += `<tr>
    <td>${label}</td>
    <td>${(nvm[k].compiled_circuit_step_exact_acc.mean * 100).toFixed(1)}%</td>
    <td>${(nvm[k].learned_emulator_step_exact_acc.mean * 100).toFixed(1)}%</td>
    <td><strong>${(nvm[k].hybrid_vm_step_exact_acc.mean * 100).toFixed(1)}%</strong></td>
  </tr>`;
}
nvmRows += `<tr>
  <td>Nested Depth-2 Bit-VM Accuracy</td>
  <td>100.0% (Reference)</td>
  <td>${(nvm.nested_execution.depth2_bitvm_acc_flat.mean * 100).toFixed(1)}% (Flat)</td>
  <td><strong>${(nvm.nested_execution.depth2_bitvm_acc_nested.mean * 100).toFixed(1)}% (Nested)</strong></td>
</tr>`;
document.getElementById("table-nvm").innerHTML = nvmRows;

// Populate Connectome Table
const ch = REPORT.connectome_hierarchy.granularity_comparisons;
let chRows = `<tr><th>Connectome Tier</th><th>N / Edges</th><th>CSR Memory</th><th>Full Micro R²</th><th>Comp. Micro R²</th><th>Comp. Behav R²</th><th>Distilled Behav R²</th></tr>`;
for (const [ck, cv] of Object.entries(ch)) {
  chRows += `<tr>
    <td><code>${ck}</code></td>
    <td>${cv.n_neurons.toLocaleString()} / ${cv.n_edges.toLocaleString()}</td>
    <td>${(cv.csr_memory_bytes / 1024).toFixed(1)} KB</td>
    <td>${cv.full_state_microstate_r2.mean.toFixed(3)}</td>
    <td>${cv.compressed_microstate_r2.mean.toFixed(3)}</td>
    <td><strong>${cv.compressed_behaviour_r2.mean.toFixed(3)}</strong></td>
    <td><strong>${cv.distilled_behaviour_r2.mean.toFixed(3)}</strong></td>
  </tr>`;
}
const sb = REPORT.connectome_hierarchy.scale_benchmarks;
if (sb && sb.tier4_flywire_scale_proxy) {
  const fw = sb.tier4_flywire_scale_proxy;
  chRows += `<tr>
    <td><code>tier4_flywire_scale_proxy</code> (Synthetic Scale)</td>
    <td>${fw.neurons.toLocaleString()} / ${fw.edges.toLocaleString()}</td>
    <td>${(fw.csr_ram_mb * 1024).toFixed(0)} KB (${fw.ms_per_step} ms/step)</td>
    <td colspan="4">External Sparse CSR Execution Profile (No dense N×N allocation)</td>
  </tr>`;
}
document.getElementById("table-connectome").innerHTML = chRows;

// Populate Mode A Table
const ma = REPORT.mode_a_emulation;
let maRows = `<tr><th>Target System</th><th>Domain</th><th>Linear RMSE</th><th>Scheduled RNN RMSE</th><th>BPTT GRU RMSE</th><th>Long-Horizon RNN RMSE</th></tr>`;
for (const [tk, tv] of Object.entries(ma)) {
  const std = tv.regimes.standard_horizon;
  const lng = tv.regimes.long_horizon;
  maRows += `<tr>
    <td><code>${tk}</code></td>
    <td>${tv.domain_type}</td>
    <td>${std.linear_state_rmse.mean.toFixed(3)}</td>
    <td><strong>${std.scheduled_rnn_state_rmse.mean.toFixed(3)}</strong></td>
    <td>${std.bptt_gru_state_rmse.mean.toFixed(3)}</td>
    <td>${lng.scheduled_rnn_state_rmse.mean.toFixed(3)}</td>
  </tr>`;
}
document.getElementById("table-mode-a").innerHTML = maRows;

// Populate Mode B & Supervision Panel
const mb = REPORT.mode_b_internal_virtual;
let supHtml = `
  <p><strong>Mode B Subspace Distinctness &amp; Repair:</strong> Partitioned host-to-virtual linear leakage R² = <code>${mb.partitioned_leakage_r2.mean.toFixed(4)}</code> (min subspace angle <code>${mb.partitioned_min_angle_deg.mean.toFixed(1)}°</code>) vs entangled leakage R² = <code>${mb.entangled_leakage_r2.mean.toFixed(4)}</code>. Post-corruption exact recovery accuracy: <strong>${(mb.corruption_repair.post_shock_repair_exact_acc.mean * 100).toFixed(1)}%</strong> (Denoising Attractor VM) vs ${(mb.corruption_repair.post_shock_naive_exact_acc.mean * 100).toFixed(1)}% (Unrepaired).</p>
  <p><strong>Dynamic 1-VM/Tick Routing RMSE:</strong> Dynamic Task Router = <code>${mb.dynamic_routing.dynamic_router_rmse.mean.toFixed(3)}</code> vs Round-Robin = <code>${mb.dynamic_routing.round_robin_rmse.mean.toFixed(3)}</code> vs Static = <code>${mb.dynamic_routing.static_single_vm_rmse.mean.toFixed(3)}</code>.</p>
`;
if (SUPERVISION && SUPERVISION.length > 0) {
  const s0 = SUPERVISION[0];
  const st = s0.sealed_test_post_teacher_removal;
  supHtml += `<hr style="border:0;border-top:1px solid #1e293b;margin:0.65rem 0;" />
  <p><strong>Active Antigravity Event-Batch Supervision (${s0.supervisor_id}, genuine_ai_reviewed=${s0.genuine_ai_reviewed}):</strong> Reviewed <code>${s0.events_reviewed}</code> high-uncertainty events; executable validation committed = <code>${s0.executable_validation_committed}</code> (sparse delta nnz = <code>${s0.sparse_delta_nnz}</code>). Sealed test accuracy after teacher removal: <strong>${(st.ai_supervised_exact_acc * 100).toFixed(1)}%</strong> (AI Supervised) vs ${(st.auto_heuristic_filter_exact_acc * 100).toFixed(1)}% (Auto Heuristic Filter) vs ${(st.unreviewed_base_exact_acc * 100).toFixed(1)}% (Unreviewed Base).</p>`;
}
document.getElementById("panel-mode-b-sup").innerHTML = supHtml;

// Interactive Telemetry Canvas Drawing
const telemMap = REPORT.mode_c_cognitive_integration.sample_telemetry_seed0 || {};
const condSelect = document.getElementById("cond-select");
const availConds = Object.keys(telemMap).filter(k => telemMap[k]);
availConds.forEach(c => {
  const opt = document.createElement("option");
  opt.value = c;
  opt.textContent = c;
  if (c === "C5_learned_bidirectional") opt.selected = true;
  condSelect.appendChild(opt);
});

const slider = document.getElementById("tick-slider");
const tickLbl = document.getElementById("tick-label");
const cAct = document.getElementById("canvas-activity");
const cTraj = document.getElementById("canvas-trajectory");

function drawTelemetry() {
  const cond = condSelect.value;
  const data = telemMap[cond];
  if (!data) return;
  const T = data.pred.length;
  slider.max = T - 1;
  const curTick = Math.min(parseInt(slider.value, 10), T - 1);
  tickLbl.textContent = `${curTick} / ${T - 1}`;

  // Canvas 1: Host + Virtual heatmap strips + current tick cursor
  const ctx1 = cAct.getContext("2d");
  ctx1.clearRect(0, 0, cAct.width, cAct.height);
  const rowsH = data.host_trace[0].length;
  const rowsV = data.virtual_trace[0].length;
  const totalRows = rowsH + rowsV + 1;
  const cellW = (cAct.width - 70) / T;
  const cellH = (cAct.height - 24) / totalRows;

  ctx1.fillStyle = "#94a3b8";
  ctx1.font = "11px sans-serif";
  ctx1.fillText("Host", 8, 22);
  ctx1.fillText("Virtual", 8, 22 + (rowsH + 1) * cellH);

  for (let t = 0; t < T; t++) {
    for (let r = 0; r < rowsH; r++) {
      const v = Math.max(-1, Math.min(1, data.host_trace[t][r]));
      const intensity = Math.floor(Math.abs(v) * 215 + 25);
      ctx1.fillStyle = v >= 0 ? `rgb(16, ${intensity}, 220)` : `rgb(${intensity}, 45, 95)`;
      ctx1.fillRect(62 + t * cellW, 10 + r * cellH, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
    }
    for (let r = 0; r < rowsV; r++) {
      const v = Math.max(-1, Math.min(1, data.virtual_trace[t][r]));
      const intensity = Math.floor(Math.abs(v) * 215 + 25);
      ctx1.fillStyle = v >= 0 ? `rgb(16, ${intensity}, 130)` : `rgb(${intensity}, 120, 30)`;
      ctx1.fillRect(62 + t * cellW, 10 + (r + rowsH + 1) * cellH, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
    }
  }
  // Cursor line
  ctx1.strokeStyle = "#facc15";
  ctx1.lineWidth = 2;
  ctx1.beginPath();
  ctx1.moveTo(62 + (curTick + 0.5) * cellW, 6);
  ctx1.lineTo(62 + (curTick + 0.5) * cellW, cAct.height - 6);
  ctx1.stroke();

  // Canvas 2: Predicted vs Ground Truth Channel 0 + Cross-Substrate Message Norm
  const ctx2 = cTraj.getContext("2d");
  ctx2.clearRect(0, 0, cTraj.width, cTraj.height);
  const padL = 42, padR = 14, padT = 16, padB = 24;
  const plotW = cTraj.width - padL - padR;
  const plotH = cTraj.height - padT - padB;
  const mapX = t => padL + (t / Math.max(1, T - 1)) * plotW;
  const mapY = y => padT + ((1.25 - Math.max(-1.25, Math.min(1.25, y))) / 2.5) * plotH;

  // Zero line & blackout boundary (T/4)
  ctx2.strokeStyle = "#1e293b";
  ctx2.lineWidth = 1;
  ctx2.beginPath();
  ctx2.moveTo(padL, mapY(0)); ctx2.lineTo(cTraj.width - padR, mapY(0));
  ctx2.stroke();

  const boX = mapX(Math.floor(T / 4));
  ctx2.fillStyle = "rgba(244, 63, 94, 0.07)";
  ctx2.fillRect(boX, padT, cTraj.width - padR - boX, plotH);
  ctx2.fillStyle = "#94a3b8";
  ctx2.font = "10px sans-serif";
  ctx2.fillText("Sensory Blackout Zone ->", boX + 6, padT + 12);

  function plotSeries(vals, color, dashed) {
    ctx2.strokeStyle = color;
    ctx2.lineWidth = 2;
    ctx2.setLineDash(dashed ? [5, 4] : []);
    ctx2.beginPath();
    vals.forEach((v, idx) => {
      const x = mapX(idx), y = mapY(v);
      if (idx === 0) ctx2.moveTo(x, y); else ctx2.lineTo(x, y);
    });
    ctx2.stroke();
    ctx2.setLineDash([]);
  }

  plotSeries(data.truth.map(v => v[0]), "#10b981", true);
  plotSeries(data.pred.map(v => v[0]), "#38bdf8", false);
  plotSeries(data.message_trace.map(m => m[0] || 0), "#a78bfa", false);

  // Current tick marker
  ctx2.strokeStyle = "#facc15";
  ctx2.beginPath();
  ctx2.moveTo(mapX(curTick), padT);
  ctx2.lineTo(mapX(curTick), padT + plotH);
  ctx2.stroke();

  const curErr = Math.abs(data.pred[curTick][0] - data.truth[curTick][0]).toFixed(3);
  const msgVal = (data.message_trace[curTick][0] || 0).toFixed(3);
  document.getElementById("telem-summary").textContent =
    `Green dashed = Ground Truth | Cyan = Host Output | Violet = Cross-Msg[0] (${msgVal}) | |Err|@tick = ${curErr}`;
}

condSelect.addEventListener("change", drawTelemetry);
slider.addEventListener("input", drawTelemetry);

let timer = null;
document.getElementById("play-btn").addEventListener("click", (e) => {
  if (timer) {
    clearInterval(timer);
    timer = null;
    e.target.textContent = "Play Stepper";
  } else {
    e.target.textContent = "Pause";
    timer = setInterval(() => {
      const mx = parseInt(slider.max, 10);
      slider.value = (parseInt(slider.value, 10) + 1) % (mx + 1);
      drawTelemetry();
    }, 180);
  }
});

drawTelemetry();

if (CONFIRMATION && CONFIRMATION.n_replicates) {
  document.getElementById("card-confirmation").style.display = "block";
  const da = CONFIRMATION.differentiable_attention_nvm;
  const pv = da.paired_vs_ridge_hybrid;
  document.getElementById("conf-summary").innerHTML = `
    <p><strong>Differentiable Operand-Attention BPTT Neural VM (n=${CONFIRMATION.n_replicates} seeds, ${CONFIRMATION.wall_clock_seconds}s):</strong>
    Unseen Held-Out Program Exact Step Accuracy rose from <code>${(da.ridge_hybrid_unseen_step_acc.mean*100).toFixed(1)}%</code> (Ridge Hybrid)
    to <strong><code>${(da.diff_attention_unseen_step_acc.mean*100).toFixed(1)}%</code></strong> (Final State Exactness: <strong><code>${(da.diff_attention_unseen_final_acc.mean*100).toFixed(1)}%</code></strong>;
    Hedges' g = <code>${pv.hedges_g.toFixed(2)}</code>, p = <code>${pv.p_paired_t.toExponential(2)}</code>).</p>
  `;
  let csRows = `<tr><th>Task</th><th>Comparison (n=20)</th><th>Δ R²</th><th>Hedges' g</th><th>p (Holm)</th><th>Breakthrough</th></tr>`;
  for (const ht of CONFIRMATION.mode_c_n20_hypothesis_tests.filter(x => x.task.includes("T2") || x.candidate_breakthrough_flag)) {
    csRows += `<tr>
      <td><strong>${ht.task.split("_")[0]}</strong></td>
      <td><code>${ht.comparison}</code></td>
      <td style="color:${ht.mean_diff >= 0 ? '#10b981' : '#f43f5e'}">${ht.mean_diff >= 0 ? '+' : ''}${ht.mean_diff.toFixed(3)}</td>
      <td>${ht.hedges_g.toFixed(2)}</td>
      <td><strong>${ht.p_holm_adjusted.toExponential(2)}</strong></td>
      <td>${ht.candidate_breakthrough_flag ? '<span class="mode-pill m-ext">YES (p_Holm &lt; 0.05)</span>' : 'No'}</td>
    </tr>`;
  }
  document.getElementById("table-conf-stats").innerHTML = csRows;

  let trRows = `<tr><th>Tick</th><th>PC</th><th>Oracle Regs</th><th>Oracle RAM</th><th>ReLU Circuit</th><th>Learned Attn VM</th></tr>`;
  for (const st of CONFIRMATION.live_demo_trace) {
    trRows += `<tr>
      <td><code>${st.t}</code></td>
      <td><code>${st.oracle_pc}</code></td>
      <td><code>[${st.oracle_regs.join(",")}]</code></td>
      <td><code>[${st.oracle_ram.join(",")}]</code></td>
      <td>${st.compiled_exact ? '✅ Exact' : '❌'}</td>
      <td>${st.attention_vm_exact ? '✅ <code>[' + st.attention_vm_regs.join(",") + ']</code>' : '⚠️ <code>[' + st.attention_vm_regs.join(",") + ']</code>'}</td>
    </tr>`;
  }
  document.getElementById("table-live-trace").innerHTML = trRows;
}
</script>
</body>
</html>
"""


def build_dashboard(
    report_path: Path,
    out_html: Path,
    supervision_dir: Path | None = None,
    confirmation_path: Path | None = None,
) -> str:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    sup_docs: List[Dict[str, Any]] = []
    if supervision_dir and Path(supervision_dir).exists():
        for f in sorted(Path(supervision_dir).glob("supervision_result_seed*.json")):
            sup_docs.append(json.loads(f.read_text(encoding="utf-8")))
    conf_doc: Dict[str, Any] = {}
    default_conf = Path(report_path).resolve().parents[1] / "confirmation_n20" / "confirmation_n20_report.json"
    cpath = confirmation_path or default_conf
    if cpath and Path(cpath).exists():
        conf_doc = json.loads(Path(cpath).read_text(encoding="utf-8"))

    html = (
        HTML_TEMPLATE.replace("__REPORT_JSON__", json.dumps(report))
        .replace("__SUPERVISION_JSON__", json.dumps(sup_docs))
        .replace("__CONFIRMATION_JSON__", json.dumps(conf_doc))
    )
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return str(out_html)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive NEURO-VIRTUAL HTML observatory from measured JSON.")
    parser.add_argument("--report", type=Path, default=Path("results/primary/summary_report.json"))
    parser.add_argument("--supervision-dir", type=Path, default=Path("results/supervision"))
    parser.add_argument("--out", type=Path, default=Path("dashboard/index.html"))
    args = parser.parse_args()
    out = build_dashboard(args.report, args.out, args.supervision_dir)
    print(json.dumps({"dashboard_html": out}, indent=2))


if __name__ == "__main__":
    main()
