"""End-to-End Resumable Experiment Runner and Statistical Aggregator for NEURO-VIRTUAL."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np

from . import get_environment_manifest, set_deterministic_seed
from .connectome import (
    benchmark_large_scale_external_execution,
    build_tier1_microcircuit,
    evaluate_connectome_emulation_granularity,
    load_larval_drosophila_json,
)
from .coupling import CONDITIONS_ORDER, run_mode_c_suite
from .emulation import build_mode_a_targets, evaluate_mode_a_target, run_mode_b_suite
from .storage import (
    append_jsonl,
    holm_bonferroni,
    paired_comparison,
    sha256_file,
    sha256_object,
    summarize_replicates,
)
from .vm import (
    LearnedVMEmulator,
    NestedVMManager,
    NeuralCompiler,
    ReferenceVM,
    VMState,
    generate_program_suite,
)


def _eval_nvm_suite_for_seed(seed: int, cfg: Dict[str, Any]) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    ref_vm = ReferenceVM()
    compiler = NeuralCompiler()

    n_train = int(cfg["train_programs"])
    n_unseen = int(cfg["eval_unseen_programs"])
    max_steps = int(cfg["max_steps"])
    long_steps = int(cfg["long_max_steps"])
    width = int(cfg["learned_width"])

    train_suite = generate_program_suite(rng, n_train, unseen_split=False)
    tr_progs = [p for _, p, _ in train_suite]
    tr_inits = [ini for _, _, ini in train_suite]

    learned_vm = LearnedVMEmulator(width=width, rng=np.random.default_rng(seed + 11), hybrid_attractor=False)
    learned_vm.fit_traces(tr_progs, tr_inits, ref_vm, rng=np.random.default_rng(seed + 12), steps_per_prog=max_steps)

    hybrid_vm = LearnedVMEmulator(width=width, rng=np.random.default_rng(seed + 11), hybrid_attractor=True)
    hybrid_vm.fit_traces(tr_progs, tr_inits, ref_vm, rng=np.random.default_rng(seed + 12), steps_per_prog=max_steps)

    eval_rng = np.random.default_rng(seed + 9000)
    seen_eval = generate_program_suite(eval_rng, n_unseen, unseen_split=False)
    unseen_eval = generate_program_suite(eval_rng, n_unseen, unseen_split=True)

    def _score_programs(
        suite: List[Any],
        steps: int,
        ood_init: bool = False,
        corrupt_step: Optional[int] = None,
    ) -> Dict[str, float]:
        comp_exact, lrn_exact, hyb_exact = [], [], []
        comp_step_acc, lrn_step_acc, hyb_step_acc = [], [], []
        lrn_slot_acc, hyb_slot_acc = [], []
        lrn_traj_rmse, hyb_traj_rmse = [], []

        def _slot_match_frac(a: VMState, b: VMState) -> float:
            matches = (
                sum(int(x == y) for x, y in zip(a.regs, b.regs))
                + int(a.pc == b.pc)
                + int(a.zf == b.zf)
                + int(a.cf == b.cf)
                + int(a.halted == b.halted)
                + sum(int(x == y) for x, y in zip(a.ram, b.ram))
            )
            return float(matches) / 12.0

        for _, prog, init in suite:
            ini = init.copy()
            if ood_init:
                ini = VMState(regs=[7, 6, 5, 7], ram=[7, 7, 6, 5]).sync_parity()
            truth = ref_vm.run(prog, initial=ini, max_steps=steps)
            truth_vecs = np.stack([s.to_neural_vector() for s in truth[1:]], axis=0)

            comp_states, _ = compiler.run(prog, initial=ini, max_steps=steps)
            lrn_states, lrn_vecs = learned_vm.run(
                prog, initial=ini, max_steps=steps, corrupt_at_step=corrupt_step, corrupt_reg=0, rng=eval_rng
            )
            hyb_states, hyb_vecs = hybrid_vm.run(
                prog, initial=ini, max_steps=steps, corrupt_at_step=corrupt_step, corrupt_reg=0, rng=eval_rng
            )

            # Final state exact match (core registers, PC, flags, RAM)
            comp_exact.append(float(comp_states[-1].exact_equals(truth[-1], ignore_parity=True)))
            lrn_exact.append(float(lrn_states[-1].exact_equals(truth[-1], ignore_parity=True)))
            hyb_exact.append(float(hyb_states[-1].exact_equals(truth[-1], ignore_parity=True)))

            # Per-step exact state match across trajectory
            comp_step_acc.append(float(np.mean([cs.exact_equals(ts, ignore_parity=True) for cs, ts in zip(comp_states[1:], truth[1:])])))
            lrn_step_acc.append(float(np.mean([ls.exact_equals(ts, ignore_parity=True) for ls, ts in zip(lrn_states[1:], truth[1:])])))
            hyb_step_acc.append(float(np.mean([hs.exact_equals(ts, ignore_parity=True) for hs, ts in zip(hyb_states[1:], truth[1:])])))

            lrn_slot_acc.append(float(np.mean([_slot_match_frac(ls, ts) for ls, ts in zip(lrn_states[1:], truth[1:])])))
            hyb_slot_acc.append(float(np.mean([_slot_match_frac(hs, ts) for hs, ts in zip(hyb_states[1:], truth[1:])])))

            lrn_traj_rmse.append(float(np.sqrt(np.mean((lrn_vecs[1:] - truth_vecs) ** 2))))
            hyb_traj_rmse.append(float(np.sqrt(np.mean((hyb_vecs[1:] - truth_vecs) ** 2))))

        return {
            "compiled_circuit_final_exact_acc": float(np.mean(comp_exact)),
            "compiled_circuit_step_exact_acc": float(np.mean(comp_step_acc)),
            "learned_emulator_final_exact_acc": float(np.mean(lrn_exact)),
            "learned_emulator_step_exact_acc": float(np.mean(lrn_step_acc)),
            "learned_emulator_slot_acc": float(np.mean(lrn_slot_acc)),
            "learned_emulator_traj_rmse": float(np.mean(lrn_traj_rmse)),
            "hybrid_vm_final_exact_acc": float(np.mean(hyb_exact)),
            "hybrid_vm_step_exact_acc": float(np.mean(hyb_step_acc)),
            "hybrid_vm_slot_acc": float(np.mean(hyb_slot_acc)),
            "hybrid_vm_traj_rmse": float(np.mean(hyb_traj_rmse)),
        }

    nested_mgr = NestedVMManager(max_depth=int(cfg.get("max_recursion_depth", 2)))
    nested_res = nested_mgr.evaluate_nested_hierarchy(seed=seed)

    return {
        "parameters": {
            "compiled_circuit": compiler.compiled_circuit_parameters,
            "learned_emulator": learned_vm.num_parameters,
            "hybrid_vm": hybrid_vm.num_parameters,
        },
        "seen_programs": _score_programs(seen_eval, steps=max_steps),
        "unseen_programs": _score_programs(unseen_eval, steps=max_steps),
        "longer_horizon_unseen": _score_programs(unseen_eval, steps=long_steps),
        "ood_initial_unseen": _score_programs(unseen_eval, steps=max_steps, ood_init=True),
        "mid_run_corruption_ecc": _score_programs(unseen_eval, steps=max_steps, corrupt_step=3),
        "nested_execution": nested_res,
    }


def aggregate_experiment_report(seed_records: List[Dict[str, Any]], config: Dict[str, Any], wall_seconds: float, peak_ram_mb: float) -> Dict[str, Any]:
    """Compute rigorous seed-replicate summaries, paired comparisons, effect sizes, and Holm-Bonferroni p-values."""
    seeds = [r["seed"] for r in seed_records]

    # 1. Aggregate Mode A
    mode_a_summary: Dict[str, Any] = {}
    target_names = list(seed_records[0]["mode_a"].keys())
    for tname in target_names:
        regimes_out = {}
        for regime in ("standard_horizon", "long_horizon", "ood_regime"):
            metrics_keys = list(seed_records[0]["mode_a"][tname][regime].keys())
            regimes_out[regime] = {
                mk: summarize_replicates([r["mode_a"][tname][regime][mk] for r in seed_records])
                for mk in metrics_keys
            }
        # Paired test: best learned emulator (min RMSE of scheduled_rnn vs bptt_gru per family) vs linear baseline
        lin_vals = [r["mode_a"][tname]["standard_horizon"]["linear_state_rmse"] for r in seed_records]
        sch_vals = [r["mode_a"][tname]["standard_horizon"]["scheduled_rnn_state_rmse"] for r in seed_records]
        gru_vals = [r["mode_a"][tname]["standard_horizon"]["bptt_gru_state_rmse"] for r in seed_records]
        mode_a_summary[tname] = {
            "domain_type": seed_records[0]["mode_a"][tname]["domain_type"],
            "state_dim": seed_records[0]["mode_a"][tname]["state_dim"],
            "params": seed_records[0]["mode_a"][tname]["params"],
            "regimes": regimes_out,
            "paired_scheduled_vs_linear_rmse": paired_comparison(sch_vals, lin_vals, "scheduled_rnn", "linear"),
            "paired_bptt_gru_vs_linear_rmse": paired_comparison(gru_vals, lin_vals, "bptt_gru", "linear"),
        }

    # 2. Aggregate NVM
    nvm_summary: Dict[str, Any] = {"parameters": seed_records[0]["nvm"]["parameters"]}
    for split in ("seen_programs", "unseen_programs", "longer_horizon_unseen", "ood_initial_unseen", "mid_run_corruption_ecc"):
        mkeys = list(seed_records[0]["nvm"][split].keys())
        nvm_summary[split] = {
            mk: summarize_replicates([r["nvm"][split][mk] for r in seed_records]) for mk in mkeys
        }
    nest_keys = [k for k, v in seed_records[0]["nvm"]["nested_execution"].items() if isinstance(v, (int, float))]
    nvm_summary["nested_execution"] = {
        nk: summarize_replicates([float(r["nvm"]["nested_execution"][nk]) for r in seed_records]) for nk in nest_keys
    }
    nvm_summary["paired_hybrid_vs_learned_unseen_step_acc"] = paired_comparison(
        [r["nvm"]["unseen_programs"]["hybrid_vm_step_exact_acc"] for r in seed_records],
        [r["nvm"]["unseen_programs"]["learned_emulator_step_exact_acc"] for r in seed_records],
        "hybrid_vm",
        "learned_emulator",
    )
    nvm_summary["paired_ecc_repair_vs_unrepaired_step_acc"] = paired_comparison(
        [r["nvm"]["mid_run_corruption_ecc"]["hybrid_vm_step_exact_acc"] for r in seed_records],
        [r["nvm"]["mid_run_corruption_ecc"]["learned_emulator_step_exact_acc"] for r in seed_records],
        "hybrid_ecc",
        "learned_no_ecc",
    )

    # 3. Aggregate Mode B
    b_pr = [r["mode_b"]["pause_resume"] for r in seed_records]
    b_dr = [r["mode_b"]["dynamic_routing"] for r in seed_records]
    b_cr = [r["mode_b"]["autonomous_corruption_repair"] for r in seed_records]
    m_keys = list(seed_records[0]["mode_b"]["multi_vm_interference"].keys())
    mode_b_summary = {
        "pause_zero_drift_max_err": summarize_replicates([x["pause_zero_drift_max_err"] for x in b_pr]),
        "resumed_virtual_rmse": summarize_replicates([x["resumed_virtual_rmse"] for x in b_pr]),
        "downstream_r2_with_vm": summarize_replicates([x["downstream_task_r2_with_vm"] for x in b_pr]),
        "downstream_r2_host_only": summarize_replicates([x["downstream_task_r2_host_only"] for x in b_pr]),
        "partitioned_leakage_r2": summarize_replicates([x["partitioned_distinctness"]["cross_leakage_r2"] for x in b_pr]),
        "entangled_leakage_r2": summarize_replicates([x["entangled_distinctness"]["cross_leakage_r2"] for x in b_pr]),
        "partitioned_min_angle_deg": summarize_replicates([x["partitioned_distinctness"]["min_principal_angle_deg"] for x in b_pr]),
        "multi_vm_interference": {
            mk: {
                "partitioned_rmse": summarize_replicates([r["mode_b"]["multi_vm_interference"][mk]["partitioned_rmse"] for r in seed_records]),
                "shared_bottleneck_rmse": summarize_replicates([r["mode_b"]["multi_vm_interference"][mk]["shared_bottleneck_rmse"] for r in seed_records]),
                "interference_penalty": summarize_replicates([r["mode_b"]["multi_vm_interference"][mk]["interference_penalty"] for r in seed_records]),
            }
            for mk in m_keys
        },
        "dynamic_routing": {
            k: summarize_replicates([x[k] for x in b_dr]) for k in b_dr[0].keys()
        },
        "corruption_repair": {
            k: summarize_replicates([x[k] for x in b_cr]) for k in b_cr[0].keys()
        },
        "paired_repair_vs_naive_rmse": paired_comparison(
            [x["post_shock_repair_rmse"] for x in b_cr],
            [x["post_shock_naive_rmse"] for x in b_cr],
            "denoising_attractor_repair",
            "naive_unrepaired",
        ),
    }

    # 4. Aggregate Connectome Hierarchy
    conn_names = list(seed_records[0]["connectomes"]["granularity"].keys())
    conn_summary: Dict[str, Any] = {}
    for cname in conn_names:
        crecs = [r["connectomes"]["granularity"][cname] for r in seed_records]
        conn_summary[cname] = {
            "n_neurons": crecs[0]["n_neurons"],
            "n_edges": crecs[0]["n_edges"],
            "csr_memory_bytes": crecs[0]["csr_memory_bytes"],
            "pca_variance_retained_frac": summarize_replicates([x["pca_variance_retained_frac"] for x in crecs]),
            "full_state_microstate_r2": summarize_replicates([x["full_state"]["microstate_r2"] for x in crecs]),
            "full_state_behaviour_r2": summarize_replicates([x["full_state"]["behaviour_r2"] for x in crecs]),
            "compressed_latent_r2": summarize_replicates([x["compressed_latent"]["latent_r2"] for x in crecs]),
            "compressed_microstate_r2": summarize_replicates([x["compressed_latent"]["reconstructed_microstate_r2"] for x in crecs]),
            "compressed_behaviour_r2": summarize_replicates([x["compressed_latent"]["behaviour_r2"] for x in crecs]),
            "distilled_microstate_r2": summarize_replicates([x["behavioural_distillation"]["recovered_microstate_r2"] for x in crecs]),
            "distilled_behaviour_r2": summarize_replicates([x["behavioural_distillation"]["behaviour_r2"] for x in crecs]),
        }

    # 5. Aggregate Mode C (8 Conditions x 3 Tasks + Primary Holm-Bonferroni Hypothesis Tests!)
    tasks = list(seed_records[0]["mode_c"]["tasks"].keys())
    mode_c_tasks: Dict[str, Any] = {}
    primary_tests: List[Dict[str, Any]] = []

    for task_name in tasks:
        cond_table: Dict[str, Any] = {}
        for cond in CONDITIONS_ORDER:
            r2_vals = [r["mode_c"]["tasks"][task_name][cond]["r2"] for r in seed_records]
            rmse_vals = [r["mode_c"]["tasks"][task_name][cond]["rmse"] for r in seed_records]
            lat_vals = [r["mode_c"]["tasks"][task_name][cond]["eval_latency_ms"] for r in seed_records]
            cond_table[cond] = {
                "r2": summarize_replicates(r2_vals),
                "rmse": summarize_replicates(rmse_vals),
                "eval_latency_ms": summarize_replicates(lat_vals),
                "resources": seed_records[0]["mode_c"]["resource_table"][cond],
            }
        mode_c_tasks[task_name] = cond_table

        # Primary preregistered comparisons per task:
        # (a) C6_shared_plasticity vs C2_matched_monolith
        # (b) C5_learned_bidirectional vs C4_fixed_two_network
        # (c) C5_learned_bidirectional vs C1_isolated_host
        # (d) C7_compressed_virtual_emulator vs C1_isolated_host
        c1 = [r["mode_c"]["tasks"][task_name]["C1_isolated_host"]["r2"] for r in seed_records]
        c2 = [r["mode_c"]["tasks"][task_name]["C2_matched_monolith"]["r2"] for r in seed_records]
        c4 = [r["mode_c"]["tasks"][task_name]["C4_fixed_two_network"]["r2"] for r in seed_records]
        c5 = [r["mode_c"]["tasks"][task_name]["C5_learned_bidirectional"]["r2"] for r in seed_records]
        c6 = [r["mode_c"]["tasks"][task_name]["C6_shared_plasticity"]["r2"] for r in seed_records]
        c7 = [r["mode_c"]["tasks"][task_name]["C7_compressed_virtual_emulator"]["r2"] for r in seed_records]

        for ca, cb, la, lb in (
            (c6, c2, "C6_shared_plasticity", "C2_matched_monolith"),
            (c5, c2, "C5_learned_bidirectional", "C2_matched_monolith"),
            (c5, c4, "C5_learned_bidirectional", "C4_fixed_two_network"),
            (c5, c1, "C5_learned_bidirectional", "C1_isolated_host"),
            (c7, c1, "C7_compressed_virtual_emulator", "C1_isolated_host"),
        ):
            comp = paired_comparison(ca, cb, la, lb)
            comp["task"] = task_name
            primary_tests.append(comp)

    # Apply Holm-Bonferroni adjustment across all Mode C primary family tests
    raw_ps = [t["p_paired_t"] for t in primary_tests]
    adj_ps = holm_bonferroni(raw_ps)
    for t_obj, p_adj in zip(primary_tests, adj_ps):
        t_obj["p_holm_adjusted"] = p_adj
        # Candidate breakthrough flag ONLY when beating C2_matched_monolith with Holm-adjusted p < 0.05 & g > 0.8
        t_obj["candidate_breakthrough_flag"] = bool(
            "C2_matched_monolith" in t_obj["comparison"]
            and t_obj["mean_diff"] > 0.03
            and p_adj < 0.05
            and t_obj["hedges_g"] > 0.8
        )

    # Perturbation & causal disconnection summary
    pert_summary: Dict[str, Any] = {}
    for task_name in tasks:
        pert_summary[task_name] = {}
        for cond in ("C5_learned_bidirectional", "C6_shared_plasticity", "C7_compressed_virtual_emulator"):
            precs = [r["mode_c"]["perturbations"][task_name][cond] for r in seed_records]
            delay_keys = list(precs[0]["delay_r2"].keys())
            noise_keys = list(precs[0]["noise_r2"].keys())
            pert_summary[task_name][cond] = {
                "intact_r2": summarize_replicates([x["intact_r2"] for x in precs]),
                "severed_v_to_h_r2": summarize_replicates([x["severed_v_to_h_r2"] for x in precs]),
                "causal_contribution_delta_r2": summarize_replicates([x["causal_contribution_delta_r2"] for x in precs]),
                "delay_r2": {dk: summarize_replicates([x["delay_r2"][dk] for x in precs]) for dk in delay_keys},
                "noise_r2": {nk: summarize_replicates([x["noise_r2"][nk] for x in precs]) for nk in noise_keys},
            }

    return {
        "stage": config["stage"],
        "protocol_version": config["protocol_version"],
        "seeds": seeds,
        "n_replicates": len(seeds),
        "environment": get_environment_manifest(),
        "resource_usage": {
            "wall_clock_seconds": round(wall_seconds, 3),
            "peak_traced_ram_mb": round(peak_ram_mb, 3),
            "budget_wall_seconds": config["budgets"]["max_wall_seconds"],
            "within_time_budget": bool(wall_seconds <= config["budgets"]["max_wall_seconds"]),
        },
        "mode_a_emulation": mode_a_summary,
        "neural_vm_and_compiler": nvm_summary,
        "mode_b_internal_virtual": mode_b_summary,
        "connectome_hierarchy": {
            "granularity_comparisons": conn_summary,
            "scale_benchmarks": seed_records[0]["connectomes"]["scale_benchmarks"],
        },
        "mode_c_cognitive_integration": {
            "tasks": mode_c_tasks,
            "primary_hypothesis_tests": primary_tests,
            "perturbations_and_disconnection": pert_summary,
            "sample_telemetry_seed0": {
                cond: seed_records[0]["mode_c"]["tasks"]["T2_spatial_path_integration"][cond].get("telemetry")
                for cond in ("C1_isolated_host", "C2_matched_monolith", "C5_learned_bidirectional", "C6_shared_plasticity", "C7_compressed_virtual_emulator")
            },
        },
    }


def _get_peak_rss_mb() -> float:
    """Query OS process Peak Working Set (RSS) in MB with zero runtime tracing overhead."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def run_experiment_stage(
    config_path: Path,
    root_dir: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute an entire stage (`smoke`, `pilot`, or `primary`) with per-seed resumable state."""
    root_dir = Path(root_dir)
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    stage = cfg["stage"]
    out_dir = root_dir / "results" / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = out_dir / "seed_runs"
    partial_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # Load biological connectome fixtures/external graphs once across seeds
    mb_core_path = root_dir / "datasets" / "fixtures" / "larva-mb-core.json"
    mb_rec_path = root_dir / "datasets" / "external" / "larva-mb-recurrent.json"
    larva_full_path = root_dir / "datasets" / "external" / "larva-full.json"

    bio_mb_core = load_larval_drosophila_json(mb_core_path) if mb_core_path.exists() else None
    bio_mb_rec = load_larval_drosophila_json(mb_rec_path) if mb_rec_path.exists() else None
    bio_larva_full = (
        load_larval_drosophila_json(larva_full_path)
        if (cfg["connectome"].get("include_larva_full", False) and larva_full_path.exists())
        else None
    )

    # Run Tier 4 & Tier 5 external sparse execution scaling benchmark once per stage
    scale_bench = (
        benchmark_large_scale_external_execution(
            flywire_scale_nodes=int(cfg["connectome"].get("flywire_scale_nodes", 139_255)),
            human_synthetic_nodes=10_000,
            steps=48,
            seed=int(cfg["seeds"][0]),
        )
        if cfg["connectome"].get("include_scale_benchmarks", True)
        else {}
    )

    seed_records: List[Dict[str, Any]] = []
    for seed in cfg["seeds"]:
        seed_i = int(seed)
        seed_file = partial_dir / f"seed_{seed_i}.json"
        if resume and seed_file.exists():
            rec = json.loads(seed_file.read_text(encoding="utf-8"))
            seed_records.append(rec)
            continue

        set_deterministic_seed(seed_i)

        # 1. Mode A
        ma_cfg = cfg["mode_a"]
        mode_a_res = {}
        for tgt in build_mode_a_targets(seed_i):
            mode_a_res[tgt.name] = evaluate_mode_a_target(
                tgt,
                seed=seed_i,
                train_trajectories=ma_cfg["train_trajectories"],
                train_steps=ma_cfg["train_steps"],
                eval_steps=ma_cfg["eval_steps"],
                long_eval_steps=ma_cfg["long_eval_steps"],
                host_width=ma_cfg["host_width"],
                gru_hidden=ma_cfg["gru_hidden"],
                gru_epochs=ma_cfg["gru_epochs"],
            )

        # 2. NVM & Compiler
        nvm_res = _eval_nvm_suite_for_seed(seed_i, cfg["nvm"])

        # 3. Mode B
        mb_cfg = cfg["mode_b"]
        mode_b_res = run_mode_b_suite(
            seed=seed_i,
            host_cells=mb_cfg["host_cells"],
            native_reserve=mb_cfg["native_reserve"],
            rollout_steps=mb_cfg["rollout_steps"],
            concurrent_vms=mb_cfg["concurrent_vms"],
            corruption_sigma=mb_cfg["corruption_sigma"],
        )

        # 4. Connectome Hierarchy Granularity
        cn_cfg = cfg["connectome"]
        tier1 = build_tier1_microcircuit(n_neurons=12, seed=seed_i)
        gran_res: Dict[str, Any] = {
            "tier1_microcircuit_12n": evaluate_connectome_emulation_granularity(
                tier1, seed=seed_i, rollout_steps=cn_cfg["rollout_steps"], latent_k=min(6, cn_cfg["latent_k"]), host_width=cn_cfg["host_width"]
            )
        }
        if bio_mb_core is not None:
            gran_res["tier2a_drosophila_larva_mb_core_76n"] = evaluate_connectome_emulation_granularity(
                bio_mb_core, seed=seed_i, rollout_steps=cn_cfg["rollout_steps"], latent_k=cn_cfg["latent_k"], host_width=cn_cfg["host_width"]
            )
        if bio_mb_rec is not None:
            gran_res["tier2b_drosophila_larva_mb_recurrent"] = evaluate_connectome_emulation_granularity(
                bio_mb_rec, seed=seed_i, rollout_steps=cn_cfg["rollout_steps"], latent_k=cn_cfg["latent_k"], host_width=cn_cfg["host_width"]
            )
        if bio_larva_full is not None:
            gran_res["tier3_drosophila_larva_whole_brain_3013n"] = evaluate_connectome_emulation_granularity(
                bio_larva_full,
                seed=seed_i,
                train_trajectories=10,
                rollout_steps=min(80, cn_cfg["rollout_steps"]),
                latent_k=cn_cfg["latent_k"],
                host_width=cn_cfg["host_width"],
            )

        # 5. Mode C Cognitive Integration
        mc_cfg = cfg["mode_c"]
        mode_c_res = run_mode_c_suite(
            seed=seed_i,
            host_hidden=mc_cfg["host_hidden"],
            aux_hidden=mc_cfg["aux_hidden"],
            episodes_train=mc_cfg["episodes_train"],
            episodes_eval=mc_cfg["episodes_eval"],
            seq_len=mc_cfg["seq_len"],
            delays=mc_cfg["delays"],
            noise_levels=mc_cfg["noise_levels"],
            bio_connectome=bio_mb_core,
        )

        rec = {
            "seed": seed_i,
            "mode_a": mode_a_res,
            "nvm": nvm_res,
            "mode_b": mode_b_res,
            "connectomes": {
                "granularity": gran_res,
                "scale_benchmarks": scale_bench if seed_i == cfg["seeds"][0] else {},
            },
            "mode_c": mode_c_res,
        }
        seed_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        seed_records.append(rec)

    wall_sec = time.perf_counter() - t_start
    peak_mb = _get_peak_rss_mb()

    report = aggregate_experiment_report(seed_records, cfg, wall_sec, peak_mb)
    report_path = out_dir / "summary_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    append_jsonl(
        root_dir / "results" / "lineage.jsonl",
        {
            "event": "experiment_stage_completed",
            "stage": stage,
            "config_sha256": sha256_file(Path(config_path)),
            "report_path": str(report_path.relative_to(root_dir)),
            "report_sha256": sha256_file(report_path),
            "seeds": cfg["seeds"],
            "wall_seconds": round(wall_sec, 3),
            "peak_ram_mb": round(peak_mb, 3),
        },
    )
    return report
