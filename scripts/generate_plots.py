"""Generate publication-grade scientific figures directly from measured JSON experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _err_bars(means: List[float], cis: List[List[float]]) -> np.ndarray:
    lo = [max(0.0, m - c[0]) for m, c in zip(means, cis)]
    hi = [max(0.0, c[1] - m) for m, c in zip(means, cis)]
    return np.array([lo, hi])


def generate_all_plots(report_path: Path, out_dir: Path, supervision_dir: Path | None = None) -> List[str]:
    report: Dict[str, Any] = json.loads(Path(report_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Mode A Autonomous State Emulation across Target Ladder
    # ------------------------------------------------------------------
    ma = report["mode_a_emulation"]
    targets = list(ma.keys())
    x = np.arange(len(targets))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for ax_idx, (regime, title) in enumerate([
        ("standard_horizon", "Standard Open-Loop Horizon"),
        ("long_horizon", "Extended 2x Open-Loop Horizon (Drift Test)"),
    ]):
        ax = axes[ax_idx]
        for i, (mkey, label, color) in enumerate([
            ("linear_state_rmse", "Linear State-Space", "#94a3b8"),
            ("scheduled_rnn_state_rmse", "Scheduled-Sampling RNN", "#2563eb"),
            ("bptt_gru_state_rmse", "Open-Loop BPTT GRU", "#0d9488"),
        ]):
            means = [ma[t]["regimes"][regime][mkey]["mean"] for t in targets]
            cis = [ma[t]["regimes"][regime][mkey]["ci95"] for t in targets]
            ax.bar(x + (i - 1) * w, means, width=w, label=label, color=color, yerr=_err_bars(means, cis), capsize=2.5)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("_", "\n") for t in targets], fontsize=8)
        ax.set_ylabel("Autonomous State RMSE (lower is better)")
        ax.set_title(f"Mode A — {title} (n={report['n_replicates']} seeds)")
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    p1 = out_dir / "fig1_mode_a_emulation_fidelity.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # ------------------------------------------------------------------
    # Fig 2: Neural VM & Compiler Generalization + Nested Depth
    # ------------------------------------------------------------------
    nvm = report["neural_vm_and_compiler"]
    splits = [
        ("seen_programs", "Seen\nTemplates"),
        ("unseen_programs", "Unseen\nPrograms"),
        ("longer_horizon_unseen", "Unseen\nLong Horizon"),
        ("ood_initial_unseen", "Unseen +\nOOD Init"),
        ("mid_run_corruption_ecc", "Mid-Run\nCorruption"),
    ]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.0, 4.5), gridspec_kw={"width_ratios": [1.65, 1.0]})
    xs = np.arange(len(splits))
    for i, (mkey, lbl, col) in enumerate([
        ("compiled_circuit_step_exact_acc", "Compiled Neural Circuit (ReLU)", "#059669"),
        ("learned_emulator_step_exact_acc", "Learned Recurrent Emulator", "#dc2626"),
        ("hybrid_vm_step_exact_acc", "Hybrid Neural VM (Attractor+ECC)", "#4f46e5"),
    ]):
        means = [nvm[sp][mkey]["mean"] for sp, _ in splits]
        cis = [nvm[sp][mkey]["ci95"] for sp, _ in splits]
        ax_a.bar(xs + (i - 1) * w, means, width=w, label=lbl, color=col, yerr=_err_bars(means, cis), capsize=2.5)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in splits])
    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_ylabel("Step-Wise Exact Full-VM State Accuracy")
    ax_a.set_title("Neural VM Execution: Circuit vs Learned vs Hybrid")
    ax_a.legend(frameon=False, fontsize=8)

    nest = nvm["nested_execution"]
    nest_labels = ["Depth 0 Host\n1/(1+RMSE)", "Depth 1 VRNN\n1/(1+RMSE)", "Depth 2\nBit-VM Acc"]
    flat_vals = [
        1.0 / (1.0 + nest["depth0_host_rmse_flat"]["mean"]),
        1.0 / (1.0 + nest["depth1_vrnn_rmse_flat"]["mean"]),
        nest["depth2_bitvm_acc_flat"]["mean"],
    ]
    hier_vals = [
        1.0 / (1.0 + nest["depth0_host_rmse_nested"]["mean"]),
        1.0 / (1.0 + nest["depth1_vrnn_rmse_nested"]["mean"]),
        nest["depth2_bitvm_acc_nested"]["mean"],
    ]
    xn = np.arange(3)
    ax_b.bar(xn - 0.17, flat_vals, width=0.34, label="Flat Unstabilized Host", color="#f59e0b")
    ax_b.bar(xn + 0.17, hier_vals, width=0.34, label="Nested Stabilized Host", color="#7c3aed")
    ax_b.set_xticks(xn)
    ax_b.set_xticklabels(nest_labels)
    ax_b.set_ylim(0.0, 1.08)
    ax_b.set_ylabel("Fidelity / Bit Accuracy")
    ax_b.set_title("Nested Execution (Depth 0 -> 1 -> 2)")
    ax_b.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    p2 = out_dir / "fig2_nvm_compiler_and_generalization.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # ------------------------------------------------------------------
    # Fig 3: Mode B Internal Virtual Substrate (Interference, Routing, Repair)
    # ------------------------------------------------------------------
    mb = report["mode_b_internal_virtual"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    m_keys = sorted(mb["multi_vm_interference"].keys())
    m_nums = [int(k.split("_")[1]) for k in m_keys]
    part_m = [mb["multi_vm_interference"][k]["partitioned_rmse"]["mean"] for k in m_keys]
    shar_m = [mb["multi_vm_interference"][k]["shared_bottleneck_rmse"]["mean"] for k in m_keys]
    ax1.plot(m_nums, part_m, "o-", color="#059669", linewidth=2, label="Partitioned Leases")
    ax1.plot(m_nums, shar_m, "s--", color="#e11d48", linewidth=2, label="Shared Fixed Bottleneck")
    ax1.set_xticks(m_nums)
    ax1.set_xlabel("Concurrent Virtual Machines (M)")
    ax1.set_ylabel("Virtual Trajectory RMSE")
    ax1.set_title("B1: Multi-VM Interference")
    ax1.legend(frameon=False, fontsize=8)

    rt = mb["dynamic_routing"]
    r_names = ["Dynamic\nTask Router", "Round-Robin\nSchedule", "Static\nSingle-VM"]
    r_keys = ["dynamic_router_rmse", "round_robin_rmse", "static_single_vm_rmse"]
    r_means = [rt[k]["mean"] for k in r_keys]
    r_cis = [rt[k]["ci95"] for k in r_keys]
    ax2.bar(np.arange(3), r_means, color=["#2563eb", "#64748b", "#94a3b8"], yerr=_err_bars(r_means, r_cis), capsize=3, width=0.55)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(r_names)
    ax2.set_ylabel("Active-VM Tracking RMSE")
    ax2.set_title("B2: 1-VM/Tick Compute Routing")

    cr = mb["corruption_repair"]
    c_names = ["Unrepaired\nLatent VM", "Denoising\nAttractor VM", "Part. Subspace\nLeak R²", "Entangled\nLeak R²"]
    c_vals = [
        cr["post_shock_naive_exact_acc"]["mean"],
        cr["post_shock_repair_exact_acc"]["mean"],
        mb["partitioned_leakage_r2"]["mean"],
        mb["entangled_leakage_r2"]["mean"],
    ]
    ax3.bar(np.arange(4), c_vals, color=["#ef4444", "#10b981", "#3b82f6", "#f97316"], width=0.58)
    ax3.set_xticks(np.arange(4))
    ax3.set_xticklabels(c_names, fontsize=8)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel("Post-Shock Acc / Leakage R²")
    ax3.set_title("B3: Autonomous Repair & Distinctness")

    fig.tight_layout()
    p3 = out_dir / "fig3_mode_b_interference_routing_repair.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # ------------------------------------------------------------------
    # Fig 4: Connectome Hierarchy Granularity & Scaling
    # ------------------------------------------------------------------
    ch = report["connectome_hierarchy"]["granularity_comparisons"]
    cnames = list(ch.keys())
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    xc = np.arange(len(cnames))
    w4 = 0.18
    series = [
        ("full_state_microstate_r2", "Full-State Micro R²", "#dc2626"),
        ("compressed_microstate_r2", "Compressed Micro R²", "#f59e0b"),
        ("compressed_behaviour_r2", "Compressed Behaviour R²", "#2563eb"),
        ("distilled_behaviour_r2", "Distilled Behaviour R²", "#059669"),
    ]
    for i, (sk, slbl, scol) in enumerate(series):
        vals = [max(-0.2, ch[cn][sk]["mean"]) for cn in cnames]
        ax_l.bar(xc + (i - 1.5) * w4, vals, width=w4, label=slbl, color=scol)
    ax_l.axhline(0.0, color="black", linewidth=0.8)
    ax_l.set_xticks(xc)
    ax_l.set_xticklabels([f"{cn.split('_')[0]}\n(N={ch[cn]['n_neurons']})" for cn in cnames], fontsize=8.5)
    ax_l.set_ylabel("Out-of-Sample R² (clipped at -0.2)")
    ax_l.set_title("Connectome Emulation: Microstate Loss vs Behavioural Retention")
    ax_l.legend(frameon=False, fontsize=8)

    # Scaling curve across Tiers
    sb = report["connectome_hierarchy"]["scale_benchmarks"]
    scale_points_n = [ch[cn]["n_neurons"] for cn in cnames]
    scale_mem_kb = [ch[cn]["csr_memory_bytes"] / 1024.0 for cn in cnames]
    if sb and "tier5_human_synthetic_hierarchical" in sb:
        scale_points_n.append(sb["tier5_human_synthetic_hierarchical"]["units"])
        scale_mem_kb.append(sb["tier5_human_synthetic_hierarchical"]["csr_ram_mb"] * 1024.0)
    if sb and "tier4_flywire_scale_proxy" in sb:
        scale_points_n.append(sb["tier4_flywire_scale_proxy"]["neurons"])
        scale_mem_kb.append(sb["tier4_flywire_scale_proxy"]["csr_ram_mb"] * 1024.0)

    order = np.argsort(scale_points_n)
    sn_sorted = np.array(scale_points_n)[order]
    sm_sorted = np.array(scale_mem_kb)[order]
    dense_equiv_kb = (sn_sorted.astype(np.float64) ** 2 * 4.0) / 1024.0

    ax_r.loglog(sn_sorted, sm_sorted, "o-", color="#0d9488", linewidth=2.2, label="Measured Sparse CSR Memory")
    ax_r.loglog(sn_sorted, dense_equiv_kb, "--", color="#ef4444", linewidth=1.6, label="Dense N×N float32 Matrix (Avoided)")
    ax_r.set_xlabel("Substrate Neuron / Unit Count (N, log scale)")
    ax_r.set_ylabel("Connectivity Memory (KB, log scale)")
    ax_r.set_title("Sparse Connectome Memory Scaling (up to Adult Fly N=139,255)")
    ax_r.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    p4 = out_dir / "fig4_connectome_granularity_and_scaling.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    # ------------------------------------------------------------------
    # Fig 5: Mode C 8-Condition Matched Cognitive Integration
    # ------------------------------------------------------------------
    mc_tasks = report["mode_c_cognitive_integration"]["tasks"]
    task_keys = list(mc_tasks.keys())
    conds = list(mc_tasks[task_keys[0]].keys())
    short_conds = [c.split("_")[0] + "\n" + c.split("_")[1][:6] for c in conds]

    fig, axes5 = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=True)
    palette = ["#94a3b8", "#475569", "#eab308", "#f97316", "#2563eb", "#059669", "#7c3aed", "#db2777"]
    for idx, tname in enumerate(task_keys):
        ax = axes5[idx]
        means = [mc_tasks[tname][c]["r2"]["mean"] for c in conds]
        cis = [mc_tasks[tname][c]["r2"]["ci95"] for c in conds]
        ax.bar(np.arange(len(conds)), means, color=palette, yerr=_err_bars(means, cis), capsize=2.5, width=0.68)
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels(short_conds, fontsize=7.5)
        ax.set_ylim(-0.1, 1.05)
        if idx == 0:
            ax.set_ylabel("Sealed Held-Out Task R² (higher is better)")
        ax.set_title(tname.replace("_", " "))

    fig.suptitle(f"Functional Cognitive Integration: 8 Matched Architectural Conditions (n={report['n_replicates']} seeds)", y=1.02, fontsize=11)
    fig.tight_layout()
    p5 = out_dir / "fig5_mode_c_eight_conditions.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # ------------------------------------------------------------------
    # Fig 6: Causal Disconnection, Delay/Noise Robustness & AI Supervision
    # ------------------------------------------------------------------
    pert = report["mode_c_cognitive_integration"]["perturbations_and_disconnection"]["T2_spatial_path_integration"]
    fig, (ax_p1, ax_p2, ax_p3) = plt.subplots(1, 3, figsize=(14.0, 4.3))

    p_conds = ["C5_learned_bidirectional", "C6_shared_plasticity", "C7_compressed_virtual_emulator"]
    p_short = ["C5 Learned\nBidirectional", "C6 Shared\nPlasticity", "C7 Internal\nVirtual Emu"]
    intact = [pert[c]["intact_r2"]["mean"] for c in p_conds]
    severed = [pert[c]["severed_v_to_h_r2"]["mean"] for c in p_conds]
    xp = np.arange(3)
    ax_p1.bar(xp - 0.17, intact, width=0.34, label="Intact Coupling", color="#2563eb")
    ax_p1.bar(xp + 0.17, severed, width=0.34, label="Severed W_v->h", color="#ef4444")
    ax_p1.set_xticks(xp)
    ax_p1.set_xticklabels(p_short, fontsize=8)
    ax_p1.set_ylabel("T2 Path Integration R²")
    ax_p1.set_title("Causal Disconnection Assay")
    ax_p1.legend(frameon=False, fontsize=8)

    dkeys = sorted(pert["C5_learned_bidirectional"]["delay_r2"].keys(), key=lambda s: int(s.split("_")[1]))
    d_ticks = [int(k.split("_")[1]) for k in dkeys]
    for c, lbl, col in [
        ("C5_learned_bidirectional", "C5 Bidirectional", "#2563eb"),
        ("C6_shared_plasticity", "C6 Shared Plasticity", "#059669"),
    ]:
        d_vals = [pert[c]["delay_r2"][k]["mean"] for k in dkeys]
        ax_p2.plot(d_ticks, d_vals, "o-", linewidth=2, color=col, label=lbl)
    ax_p2.set_xlabel("Cross-Substrate Delay τ (ticks)")
    ax_p2.set_ylabel("T2 Path Integration R²")
    ax_p2.set_title("Stability Under Transmission Delay")
    ax_p2.legend(frameon=False, fontsize=8)

    # Panel 3: Supervision persistence if present, else noise curve
    sup_files = sorted(Path(supervision_dir).glob("supervision_result_seed*.json")) if supervision_dir and Path(supervision_dir).exists() else []
    if sup_files:
        sdocs = [json.loads(f.read_text(encoding="utf-8")) for f in sup_files]
        s_labels = ["Unreviewed\nNoisy Base", "Auto Heuristic\nFilter Only", "Antigravity\nSupervised", "OOD Sealed\nSupervised"]
        s_vals = [
            float(np.mean([d["sealed_test_post_teacher_removal"]["unreviewed_base_exact_acc"] for d in sdocs])),
            float(np.mean([d["sealed_test_post_teacher_removal"]["auto_heuristic_filter_exact_acc"] for d in sdocs])),
            float(np.mean([d["sealed_test_post_teacher_removal"]["ai_supervised_exact_acc"] for d in sdocs])),
            float(np.mean([d["sealed_test_post_teacher_removal"]["ood_ai_supervised_exact_acc"] for d in sdocs])),
        ]
        ax_p3.bar(np.arange(4), s_vals, color=["#94a3b8", "#f59e0b", "#059669", "#4f46e5"], width=0.58)
        ax_p3.set_xticks(np.arange(4))
        ax_p3.set_xticklabels(s_labels, fontsize=8)
        ax_p3.set_ylim(0.0, 1.08)
        ax_p3.set_ylabel("Exact Sealed Rollout Accuracy")
        ax_p3.set_title("Post-Teacher-Removal Persistence")
    else:
        nkeys = sorted(pert["C5_learned_bidirectional"]["noise_r2"].keys())
        n_sigmas = [float(k.split("_")[1]) for k in nkeys]
        n_vals = [pert["C5_learned_bidirectional"]["noise_r2"][k]["mean"] for k in nkeys]
        ax_p3.plot(n_sigmas, n_vals, "s-", color="#7c3aed", linewidth=2)
        ax_p3.set_xlabel("Channel Noise σ")
        ax_p3.set_ylabel("R²")
        ax_p3.set_title("Channel Noise Stability")

    fig.tight_layout()
    p6 = out_dir / "fig6_causal_perturbations_and_supervision.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scientific plots from NEURO-VIRTUAL JSON report.")
    parser.add_argument("--report", type=Path, default=Path("results/primary/summary_report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    parser.add_argument("--supervision-dir", type=Path, default=Path("results/supervision"))
    args = parser.parse_args()
    saved = generate_all_plots(args.report, args.out_dir, args.supervision_dir)
    print(json.dumps({"generated_plots": saved}, indent=2))


if __name__ == "__main__":
    main()
