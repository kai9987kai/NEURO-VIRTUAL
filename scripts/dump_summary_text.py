"""Print concise plain-text digest of primary summary_report.json and supervision_aggregate_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "primary" / "summary_report.json").read_text(encoding="utf-8"))
sup = json.loads((ROOT / "results" / "supervision" / "supervision_aggregate_summary.json").read_text(encoding="utf-8"))

print("=== RESOURCE USAGE ===")
print(json.dumps(r["resource_usage"], indent=2))

print("\n=== MODE A SUMMARY ===")
for tk, tv in r["mode_a_emulation"].items():
    std = tv["regimes"]["standard_horizon"]
    lng = tv["regimes"]["long_horizon"]
    ood = tv["regimes"]["ood_regime"]
    ps = tv["paired_scheduled_vs_linear_rmse"]
    pg = tv["paired_bptt_gru_vs_linear_rmse"]
    print(f"{tk} ({tv['domain_type']}, d={tv['state_dim']}, params={tv['params']}):")
    print(f"  Std RMSE: lin={std['linear_state_rmse']['mean']:.4f}±{std['linear_state_rmse']['sd']:.4f} | sch={std['scheduled_rnn_state_rmse']['mean']:.4f}±{std['scheduled_rnn_state_rmse']['sd']:.4f} | gru={std['bptt_gru_state_rmse']['mean']:.4f}±{std['bptt_gru_state_rmse']['sd']:.4f}")
    if "scheduled_rnn_exact_state_acc" in std:
        print(f"  Std Exact Acc: lin={std['linear_exact_state_acc']['mean']:.4f} | sch={std['scheduled_rnn_exact_state_acc']['mean']:.4f} | gru={std['bptt_gru_exact_state_acc']['mean']:.4f}")
    elif "scheduled_rnn_spike_f1" in std:
        print(f"  Spike F1: sch={std['scheduled_rnn_spike_f1']['mean']:.4f} | gru={std['bptt_gru_spike_f1']['mean']:.4f}")
    else:
        print(f"  Std R2: sch={std['scheduled_rnn_state_r2']['mean']:.4f} | gru={std['bptt_gru_state_r2']['mean']:.4f}")
    print(f"  Long RMSE: sch={lng['scheduled_rnn_state_rmse']['mean']:.4f} | gru={lng['bptt_gru_state_rmse']['mean']:.4f} || OOD RMSE: sch={ood['scheduled_rnn_state_rmse']['mean']:.4f} | gru={ood['bptt_gru_state_rmse']['mean']:.4f}")
    print(f"  Paired sch-lin: diff={ps['mean_diff']:.4f}, g={ps['hedges_g']:.2f}, p={ps['p_paired_t']:.3e} | gru-lin: diff={pg['mean_diff']:.4f}, g={pg['hedges_g']:.2f}, p={pg['p_paired_t']:.3e}")

print("\n=== NEURAL VM & COMPILER ===")
nvm = r["neural_vm_and_compiler"]
print("Params:", nvm["parameters"])
for sp in ["seen_programs", "unseen_programs", "longer_horizon_unseen", "ood_initial_unseen", "mid_run_corruption_ecc"]:
    sm = nvm[sp]
    print(f"  {sp}: comp_step={sm['compiled_circuit_step_exact_acc']['mean']:.4f} | lrn_step={sm['learned_emulator_step_exact_acc']['mean']:.4f} (slot={sm['learned_emulator_slot_acc']['mean']:.4f}) | hyb_step={sm['hybrid_vm_step_exact_acc']['mean']:.4f} (slot={sm['hybrid_vm_slot_acc']['mean']:.4f}, final={sm['hybrid_vm_final_exact_acc']['mean']:.4f})")
print("  Nested:", {k: round(v["mean"], 4) for k, v in nvm["nested_execution"].items()})
print("  Paired hyb vs lrn unseen:", nvm["paired_hybrid_vs_learned_unseen_step_acc"])
print("  Paired ECC:", nvm["paired_ecc_repair_vs_unrepaired_step_acc"])

print("\n=== MODE B INTERNAL VIRTUAL SUBSTRATE ===")
mb = r["mode_b_internal_virtual"]
print("  Pause drift max:", mb["pause_zero_drift_max_err"]["mean"])
print("  Resumed RMSE:", round(mb["resumed_virtual_rmse"]["mean"], 4), "±", round(mb["resumed_virtual_rmse"]["sd"], 4))
print("  Downstream R2 with VM vs Host-only:", round(mb["downstream_r2_with_vm"]["mean"], 4), "vs", round(mb["downstream_r2_host_only"]["mean"], 4))
print("  Leakage R2 part vs entangled:", round(mb["partitioned_leakage_r2"]["mean"], 4), "vs", round(mb["entangled_leakage_r2"]["mean"], 4), "| min angle deg:", round(mb["partitioned_min_angle_deg"]["mean"], 2))
for mk, mv in mb["multi_vm_interference"].items():
    print(f"  Interference {mk}: part={mv['partitioned_rmse']['mean']:.4f} vs shared={mv['shared_bottleneck_rmse']['mean']:.4f} (pen={mv['interference_penalty']['mean']:.4f})")
print("  Dynamic routing:", {k: round(v["mean"], 4) for k, v in mb["dynamic_routing"].items()})
print("  Corruption repair:", {k: round(v["mean"], 4) for k, v in mb["corruption_repair"].items()})
print("  Paired repair vs naive:", mb["paired_repair_vs_naive_rmse"])

print("\n=== CONNECTOME HIERARCHY ===")
ch = r["connectome_hierarchy"]
for ck, cv in ch["granularity_comparisons"].items():
    print(f"  {ck} (N={cv['n_neurons']}, E={cv['n_edges']}, mem={cv['csr_memory_bytes']}B, pca_var={cv['pca_variance_retained_frac']['mean']:.4f}):")
    print(f"    Full micro R2={cv['full_state_microstate_r2']['mean']:.4f}, Full behav R2={cv['full_state_behaviour_r2']['mean']:.4f}")
    print(f"    Comp latent R2={cv['compressed_latent_r2']['mean']:.4f}, Comp micro R2={cv['compressed_microstate_r2']['mean']:.4f}, Comp behav R2={cv['compressed_behaviour_r2']['mean']:.4f}")
    print(f"    Dist micro R2={cv['distilled_microstate_r2']['mean']:.4f}, Dist behav R2={cv['distilled_behaviour_r2']['mean']:.4f}")
print("  Scale bench:", json.dumps(ch["scale_benchmarks"], indent=2))

print("\n=== MODE C COGNITIVE INTEGRATION ===")
mc = r["mode_c_cognitive_integration"]
for tk, cmap in mc["tasks"].items():
    print(f"  Task {tk}:")
    for cond, cv in cmap.items():
        ci = [round(x, 4) for x in cv["r2"]["ci95"]]
        print(f"    {cond}: R2={cv['r2']['mean']:.4f}±{cv['r2']['sd']:.4f} CI={ci} | RMSE={cv['rmse']['mean']:.4f} | lat={cv['eval_latency_ms']['mean']:.2f}ms | params={cv['resources']['total_neural_parameters']}")

print("\n  Primary Hypothesis Tests (Holm-Bonferroni):")
for pt in mc["primary_hypothesis_tests"]:
    ci = [round(x, 4) for x in pt["diff_ci95"]]
    print(f"    {pt['task']} | {pt['comparison']}: diff={pt['mean_diff']:+.4f} CI={ci} | g={pt['hedges_g']:.2f} | p_t={pt['p_paired_t']:.3e} | p_holm={pt['p_holm_adjusted']:.3e} | perm_p={pt['p_exact_sign_perm']:.4f} | breakthrough={pt['candidate_breakthrough_flag']}")

print("\n  Perturbations & Disconnection:")
for tk, pmap in mc["perturbations_and_disconnection"].items():
    for cond, pv in pmap.items():
        d_map = {k: round(v["mean"], 3) for k, v in pv["delay_r2"].items()}
        n_map = {k: round(v["mean"], 3) for k, v in pv["noise_r2"].items()}
        print(f"    {tk} | {cond}: intact={pv['intact_r2']['mean']:.4f} -> severed={pv['severed_v_to_h_r2']['mean']:.4f} (delta={pv['causal_contribution_delta_r2']['mean']:+.4f}) | delays={d_map} | noise={n_map}")

print("\n=== SUPERVISION SUMMARY ===")
print("  cont_rmse:", {k: round(v["mean"], 5) for k, v in sup["sealed_continuous_rmse"].items()})
print("  exact_acc:", {k: round(v["mean"], 5) for k, v in sup["sealed_exact_rollout_acc"].items()})
print("  paired ai vs base cont:", sup["paired_ai_vs_unreviewed_continuous_rmse"])
print("  paired ai vs auto cont:", sup["paired_ai_vs_auto_continuous_rmse"])
