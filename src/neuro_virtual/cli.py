"""Command-Line Interface for NEURO-VIRTUAL Research Laboratory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .runner import run_experiment_stage
from .supervision import SupervisionWorkbench


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuro-virtual",
        description="NEURO-VIRTUAL: Cognitive Substrate Virtualisation and Nested Neural Computation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run smoke, pilot, or primary experiment config")
    p_run.add_argument("--config", type=Path, required=True, help="Path to JSON config file")
    p_run.add_argument("--root", type=Path, default=Path("."), help="Repository root directory")
    p_run.add_argument("--resume", action="store_true", help="Resume from completed per-seed artifacts")

    p_sup = sub.add_parser("supervise", help="Manage Antigravity active supervision event batches")
    sup_sub = p_sup.add_subparsers(dest="sup_action", required=True)

    p_exp = sup_sub.add_parser("export-batch", help="Export high-uncertainty compact event batch")
    p_exp.add_argument("--seed", type=int, default=41)
    p_exp.add_argument("--max-events", type=int, default=12)
    p_exp.add_argument("--root", type=Path, default=Path("."))

    p_app = sup_sub.add_parser("apply-decisions", help="Validate and apply supervisor decisions JSON")
    p_app.add_argument("--batch", type=Path, required=True)
    p_app.add_argument("--decisions", type=Path, required=True)
    p_app.add_argument("--supervisor-id", type=str, default="Antigravity-Direct-Review")
    p_app.add_argument("--root", type=Path, default=Path("."))

    p_rb = sup_sub.add_parser("rollback", help="Roll back to an immutable checkpoint ID")
    p_rb.add_argument("--checkpoint-id", type=str, required=True)
    p_rb.add_argument("--root", type=Path, default=Path("."))

    args = parser.parse_args(argv)

    if args.command == "run":
        rep = run_experiment_stage(args.config, args.root, resume=args.resume)
        print(
            json.dumps(
                {
                    "stage": rep["stage"],
                    "n_replicates": rep["n_replicates"],
                    "resource_usage": rep["resource_usage"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "supervise":
        wb = SupervisionWorkbench(args.root)
        if args.sup_action == "export-batch":
            res = wb.export_event_batch(seed=args.seed, max_events=args.max_events)
            print(json.dumps({"batch_path": res["batch_path"], "selected_events": res["batch"]["selected_event_count"]}, indent=2))
            return 0
        elif args.sup_action == "apply-decisions":
            res = wb.apply_supervisor_decisions(args.batch, args.decisions, genuine_ai_supervisor_id=args.supervisor_id)
            print(json.dumps(res, indent=2))
            return 0
        elif args.sup_action == "rollback":
            res = wb.rollback_to_checkpoint(args.checkpoint_id)
            print(json.dumps(res, indent=2))
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
