"""Export raw seed-level CSVs and processed statistical summary tables from experiment artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def export_csv_tables(stage_dir: Path) -> List[str]:
    stage_dir = Path(stage_dir)
    seed_dir = stage_dir / "seed_runs"
    report_path = stage_dir / "summary_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing summary_report.json in {stage_dir}")

    report: Dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    seed_files = sorted(seed_dir.glob("seed_*.json"))
    seed_docs = [json.loads(f.read_text(encoding="utf-8")) for f in seed_files]
    exported: List[str] = []

    # 1. Raw Mode C seed-level replicates CSV
    mc_csv = stage_dir / "raw_mode_c_replicates.csv"
    with open(mc_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "task", "condition", "execution_mode", "r2", "rmse", "eval_latency_ms", "total_neural_params", "approx_macs_per_step"])
        for doc in seed_docs:
            s = doc["seed"]
            for task_name, cond_map in doc["mode_c"]["tasks"].items():
                for cond, metrics in cond_map.items():
                    res = metrics["resources"]
                    writer.writerow([
                        s,
                        task_name,
                        cond,
                        res["execution_mode"],
                        round(metrics["r2"], 6),
                        round(metrics["rmse"], 6),
                        metrics["eval_latency_ms"],
                        res["total_neural_parameters"],
                        res["approx_macs_per_step"],
                    ])
    exported.append(str(mc_csv))

    # 2. Raw Mode A seed-level replicates CSV
    ma_csv = stage_dir / "raw_mode_a_replicates.csv"
    with open(ma_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "target", "domain", "regime", "linear_state_rmse", "scheduled_rnn_state_rmse", "bptt_gru_state_rmse"])
        for doc in seed_docs:
            s = doc["seed"]
            for tgt, tmap in doc["mode_a"].items():
                for regime in ("standard_horizon", "long_horizon", "ood_regime"):
                    rm = tmap[regime]
                    writer.writerow([
                        s,
                        tgt,
                        tmap["domain_type"],
                        regime,
                        round(rm["linear_state_rmse"], 6),
                        round(rm["scheduled_rnn_state_rmse"], 6),
                        round(rm["bptt_gru_state_rmse"], 6),
                    ])
    exported.append(str(ma_csv))

    # 3. Raw NVM seed-level replicates CSV
    nvm_csv = stage_dir / "raw_nvm_replicates.csv"
    with open(nvm_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "split", "compiled_circuit_step_acc", "learned_emulator_step_acc", "hybrid_vm_step_acc"])
        for doc in seed_docs:
            s = doc["seed"]
            for sp in ("seen_programs", "unseen_programs", "longer_horizon_unseen", "ood_initial_unseen", "mid_run_corruption_ecc"):
                sm = doc["nvm"][sp]
                writer.writerow([
                    s,
                    sp,
                    round(sm["compiled_circuit_step_exact_acc"], 6),
                    round(sm["learned_emulator_step_exact_acc"], 6),
                    round(sm["hybrid_vm_step_exact_acc"], 6),
                ])
    exported.append(str(nvm_csv))

    # 4. Raw Connectome Granularity CSV
    cn_csv = stage_dir / "raw_connectome_replicates.csv"
    with open(cn_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed", "connectome", "n_neurons", "n_edges", "pca_var_retained",
            "full_micro_r2", "full_behav_r2", "comp_micro_r2", "comp_behav_r2", "distilled_micro_r2", "distilled_behav_r2"
        ])
        for doc in seed_docs:
            s = doc["seed"]
            for cname, cm in doc["connectomes"]["granularity"].items():
                writer.writerow([
                    s,
                    cname,
                    cm["n_neurons"],
                    cm["n_edges"],
                    round(cm["pca_variance_retained_frac"], 6),
                    round(cm["full_state"]["microstate_r2"], 6),
                    round(cm["full_state"]["behaviour_r2"], 6),
                    round(cm["compressed_latent"]["reconstructed_microstate_r2"], 6),
                    round(cm["compressed_latent"]["behaviour_r2"], 6),
                    round(cm["behavioural_distillation"]["recovered_microstate_r2"], 6),
                    round(cm["behavioural_distillation"]["behaviour_r2"], 6),
                ])
    exported.append(str(cn_csv))

    # 5. Processed Holm-Bonferroni Hypothesis Tests CSV
    ht_csv = stage_dir / "processed_hypothesis_tests.csv"
    with open(ht_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "comparison", "n_pairs", "mean_a", "mean_b", "mean_diff", "ci95_lo", "ci95_hi", "hedges_g", "p_paired_t", "p_holm_adjusted", "p_exact_sign_perm", "candidate_breakthrough_flag"])
        for pt in report["mode_c_cognitive_integration"]["primary_hypothesis_tests"]:
            writer.writerow([
                pt["task"],
                pt["comparison"],
                pt["n_pairs"],
                round(pt["mean_a"], 6),
                round(pt["mean_b"], 6),
                round(pt["mean_diff"], 6),
                round(pt["diff_ci95"][0], 6),
                round(pt["diff_ci95"][1], 6),
                round(pt["hedges_g"], 4),
                round(pt["p_paired_t"], 8),
                round(pt["p_holm_adjusted"], 8),
                round(pt["p_exact_sign_perm"], 6),
                pt["candidate_breakthrough_flag"],
            ])
    exported.append(str(ht_csv))

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export raw and processed CSV tables for an experiment stage.")
    parser.add_argument("--stage-dir", type=Path, default=Path("results/primary"))
    args = parser.parse_args()
    out = export_csv_tables(args.stage_dir)
    print(json.dumps({"exported_csvs": out}, indent=2))


if __name__ == "__main__":
    main()
