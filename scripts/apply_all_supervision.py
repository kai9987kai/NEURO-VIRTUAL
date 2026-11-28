"""Apply all genuine Antigravity-reviewed event batch decisions across primary seeds and summarize H6."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuro_virtual.storage import paired_comparison, summarize_replicates
from neuro_virtual.supervision import SupervisionWorkbench


def main() -> None:
    wb = SupervisionWorkbench(ROOT)
    seeds = [101, 202, 303, 404, 505]
    per_seed = []
    for s in seeds:
        res = wb.apply_supervisor_decisions(
            ROOT / "results" / "supervision" / f"event_batch_seed{s}.json",
            ROOT / "results" / "supervision" / f"antigravity_decisions_seed{s}.json",
            genuine_ai_supervisor_id="Antigravity-Direct-Review",
        )
        per_seed.append(res)

    base_cont = [r["sealed_test_post_teacher_removal"]["unreviewed_continuous_rmse"] for r in per_seed]
    auto_cont = [r["sealed_test_post_teacher_removal"]["auto_heuristic_continuous_rmse"] for r in per_seed]
    sup_cont = [r["sealed_test_post_teacher_removal"]["ai_supervised_continuous_rmse"] for r in per_seed]

    base_acc = [r["sealed_test_post_teacher_removal"]["unreviewed_base_exact_acc"] for r in per_seed]
    auto_acc = [r["sealed_test_post_teacher_removal"]["auto_heuristic_filter_exact_acc"] for r in per_seed]
    sup_acc = [r["sealed_test_post_teacher_removal"]["ai_supervised_exact_acc"] for r in per_seed]

    agg = {
        "n_replicates": len(seeds),
        "seeds": seeds,
        "total_events_genuinely_reviewed": sum(r["events_reviewed"] for r in per_seed),
        "all_executable_validations_committed": all(r["executable_validation_committed"] for r in per_seed),
        "sealed_continuous_rmse": {
            "unreviewed_base": summarize_replicates(base_cont),
            "auto_heuristic_filter": summarize_replicates(auto_cont),
            "antigravity_supervised": summarize_replicates(sup_cont),
        },
        "sealed_exact_rollout_acc": {
            "unreviewed_base": summarize_replicates(base_acc),
            "auto_heuristic_filter": summarize_replicates(auto_acc),
            "antigravity_supervised": summarize_replicates(sup_acc),
        },
        "paired_ai_vs_unreviewed_continuous_rmse": paired_comparison(sup_cont, base_cont, "antigravity_supervised", "unreviewed_base"),
        "paired_ai_vs_auto_continuous_rmse": paired_comparison(sup_cont, auto_cont, "antigravity_supervised", "auto_heuristic"),
        "per_seed": per_seed,
    }
    out_file = ROOT / "results" / "supervision" / "supervision_aggregate_summary.json"
    out_file.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(json.dumps({
        "total_reviewed": agg["total_events_genuinely_reviewed"],
        "committed": agg["all_executable_validations_committed"],
        "base_cont_rmse": round(agg["sealed_continuous_rmse"]["unreviewed_base"]["mean"], 5),
        "auto_cont_rmse": round(agg["sealed_continuous_rmse"]["auto_heuristic_filter"]["mean"], 5),
        "ai_cont_rmse": round(agg["sealed_continuous_rmse"]["antigravity_supervised"]["mean"], 5),
        "p_ai_vs_base_cont": round(agg["paired_ai_vs_unreviewed_continuous_rmse"]["p_paired_t"], 6),
    }, indent=2))


if __name__ == "__main__":
    main()
