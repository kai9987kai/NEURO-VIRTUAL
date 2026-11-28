"""Active Antigravity Event-Batch Supervision, Executable Validation, and Checkpoint Rollback.

Implements the Mandatory Active AI Participation Contract:
- Exports compact high-value event summaries prioritised by uncertainty, ensemble disagreement,
  and boundary anomalies (never dumping full weight arrays).
- Retains separate `auto_rating` / `auto_judgement` and `ai_supervisor_rating` / `supervisor_decision`.
- Never claims scripted heuristics are AI supervision (`genuine_ai_reviewed` boolean tracked per event).
- Validates every supervisor suggestion via executable domain & held-out validation checks before commit.
- Preserves immutable pre/post checkpoints with sparse deltas and full rollback of weights + plasticity state.
- Evaluates post-teacher-removal persistence on the untouched sealed test split under matched budgets.
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compat.sonapse_compat import RidgeHost
from .emulation import ModuloCounterTarget, rmse
from .storage import (
    ImmutableCheckpointStore,
    append_jsonl,
    compute_sparse_delta,
    sha256_object,
)

VALID_DECISIONS = ("accept", "reject", "relabel", "bounded_edit", "demonstrate")


class SupervisionWorkbench:
    """Manages uncertainty-prioritised event batching, genuine AI review ingestion, validation, and rollback."""

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.ckpt_store = ImmutableCheckpointStore(
            self.root_dir / "checkpoints",
            journal_path=self.root_dir / "results" / "lineage.jsonl",
        )
        self.intervention_log = self.root_dir / "results" / "interventions.jsonl"
        self.batch_dir = self.root_dir / "results" / "supervision"
        self.batch_dir.mkdir(parents=True, exist_ok=True)

    def _build_noisy_dataset(
        self, seed: int, n_traj: int = 12, steps: int = 32, glitch_prob: float = 0.22
    ) -> Tuple[ModuloCounterTarget, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        target = ModuloCounterTarget(bits=3)
        s_prev_l, u_l, clean_next_l, noisy_next_l = [], [], [], []
        for _ in range(n_traj):
            s = target.initial_state(rng)
            u_seq = target.sample_inputs(rng, steps)
            for u in u_seq:
                nxt, _ = target.step(s, u)
                noisy = nxt.copy()
                if rng.random() < glitch_prob:
                    flip_bit = int(rng.integers(0, 3))
                    noisy[flip_bit] = 1.0 - noisy[flip_bit]
                s_prev_l.append(s.copy())
                u_l.append(u.copy())
                clean_next_l.append(nxt.copy())
                noisy_next_l.append(noisy)
                s = nxt
        return (
            target,
            np.asarray(s_prev_l),
            np.asarray(u_l),
            np.asarray(clean_next_l),
            np.asarray(noisy_next_l),
        )

    def export_event_batch(self, seed: int = 41, max_events: int = 12) -> Dict[str, Any]:
        """Train initial ensemble on noisy transitions and export compact high-uncertainty/disagreement events."""
        if max_events > 24:
            raise ValueError("Conservative usage guard: max_events per batch must be <= 24")
        target, s_prev, u_arr, _, noisy_next = self._build_noisy_dataset(seed)

        # Train 2-member recurrent ensemble to measure uncertainty & disagreement
        m1 = RidgeHost(3, 48, np.random.default_rng(seed + 1), input_dim=3, penalty=1e-3).fit(s_prev, u_arr, noisy_next)
        m2 = RidgeHost(3, 48, np.random.default_rng(seed + 2), input_dim=3, penalty=1e-2).fit(s_prev, u_arr, noisy_next)

        ckpt_meta = self.ckpt_store.save(
            namespace="supervision_base",
            weights_state=m1.state_dict(),
            optimizer_or_plasticity_state={"penalty": m1.penalty, "sample_weights_norm": float(len(s_prev))},
            seed=seed,
            step=0,
        )

        p1 = np.array([m1.step(s, u) for s, u in zip(s_prev, u_arr)])
        p2 = np.array([m2.step(s, u) for s, u in zip(s_prev, u_arr)])

        # Score uncertainty (distance from crisp {0,1}^3) + ensemble disagreement + prediction-label conflict
        margin_uncert = np.mean(0.5 - np.abs(np.clip(p1, 0.0, 1.0) - 0.5), axis=1)
        disagree = np.mean(np.abs(p1 - p2), axis=1)
        label_conflict = np.mean(np.abs(p1 - noisy_next), axis=1)
        priority = 0.40 * margin_uncert + 0.25 * disagree + 0.35 * label_conflict

        top_indices = np.argsort(-priority)[:max_events]
        events = []
        cmd_names = ("INC", "DEC", "RESET")
        for rank, idx in enumerate(top_indices):
            idx_i = int(idx)
            s_bits = [int(round(x)) for x in s_prev[idx_i]]
            u_bits = [int(round(x)) for x in u_arr[idx_i]]
            lbl_bits = [int(round(x)) for x in noisy_next[idx_i]]
            pred_cont = [round(float(x), 3) for x in p1[idx_i]]
            active_cmds = [cmd_names[c] for c in range(3) if u_bits[c] == 1] or ["HOLD"]
            cur_int = s_bits[0] + 2 * s_bits[1] + 4 * s_bits[2]
            lbl_int = lbl_bits[0] + 2 * lbl_bits[1] + 4 * lbl_bits[2]

            # Automatic heuristic judgement (logged strictly as automatic, never AI supervision!)
            auto_conf = float(np.clip(1.0 - label_conflict[idx_i], 0.0, 1.0))
            auto_judgement = "suspect_label_glitch" if label_conflict[idx_i] > 0.32 else "uncertain_boundary"

            events.append(
                {
                    "event_id": f"evt-s{seed}-{rank:02d}-i{idx_i}",
                    "dataset_index": idx_i,
                    "checkpoint_id": ckpt_meta.checkpoint_id,
                    "checkpoint_sha256": ckpt_meta.sha256,
                    "observation": {
                        "state_bits_lsb_first": s_bits,
                        "state_uint3": cur_int,
                        "input_bits_inc_dec_rst": u_bits,
                        "active_command": "+".join(active_cmds),
                    },
                    "noisy_logged_label": {
                        "bits_lsb_first": lbl_bits,
                        "uint3": lbl_int,
                    },
                    "model_prediction": {
                        "continuous": pred_cont,
                        "thresholded_bits": [int(x > 0.5) for x in pred_cont],
                    },
                    "priority_score": round(float(priority[idx_i]), 4),
                    "uncertainty_score": round(float(margin_uncert[idx_i]), 4),
                    "disagreement_score": round(float(disagree[idx_i]), 4),
                    "auto_judgement": auto_judgement,
                    "auto_rating": round(auto_conf, 4),
                }
            )

        batch_payload = {
            "batch_id": f"batch-s{seed}-{ckpt_meta.sha256[:8]}",
            "seed": seed,
            "target_system": target.name,
            "domain_specification": "3-bit modulo-8 counter (LSB first: val = b0 + 2*b1 + 4*b2). Input=[inc, dec, rst]. If rst==1 -> 0; else (val + inc - dec) mod 8.",
            "base_checkpoint_id": ckpt_meta.checkpoint_id,
            "base_checkpoint_sha256": ckpt_meta.sha256,
            "total_training_transitions": len(s_prev),
            "selected_event_count": len(events),
            "events": events,
        }
        out_path = self.batch_dir / f"event_batch_seed{seed}.json"
        out_path.write_text(json.dumps(batch_payload, indent=2), encoding="utf-8")
        return {"batch_path": str(out_path), "batch": batch_payload}

    def apply_supervisor_decisions(
        self,
        batch_path: Path,
        decisions_path: Path,
        genuine_ai_supervisor_id: str = "Antigravity-Direct-Review",
    ) -> Dict[str, Any]:
        """Validate and apply genuine AI supervisor decisions, evaluate persistence on sealed split, and save checkpoints."""
        batch = json.loads(Path(batch_path).read_text(encoding="utf-8"))
        decisions_doc = json.loads(Path(decisions_path).read_text(encoding="utf-8"))
        seed = int(batch["seed"])
        base_ckpt_id = batch["base_checkpoint_id"]
        base_ckpt = self.ckpt_store.load(base_ckpt_id)

        target, s_prev, u_arr, _, noisy_next = self._build_noisy_dataset(seed)
        evt_by_id = {e["event_id"]: e for e in batch["events"]}

        # Separate validation set (seed + 500) for executable validation of AI suggestions!
        val_rng = np.random.default_rng(seed + 500)
        val_s0 = target.initial_state(val_rng)
        val_u = target.sample_inputs(val_rng, 64)
        val_truth_s, _ = target.rollout(val_s0, val_u)

        def _eval_rollout_acc(host: RidgeHost, s0: np.ndarray, u_seq: np.ndarray, truth_s: np.ndarray) -> Tuple[float, float, float]:
            cur = s0.copy()
            preds_disc = []
            preds_cont_1step = []
            s_prev_true = np.vstack([s0[None, :], truth_s[:-1]])
            for t_i, u in enumerate(u_seq):
                preds_cont_1step.append(host.step(s_prev_true[t_i], u))
                cur = (host.step(cur, u) > 0.5).astype(np.float64)
                preds_disc.append(cur.copy())
            p_arr = np.stack(preds_disc, axis=0)
            p_cont = np.stack(preds_cont_1step, axis=0)
            acc = float(np.mean(np.all(p_arr == truth_s, axis=1)))
            return acc, rmse(p_arr, truth_s), rmse(p_cont, truth_s)

        base_host = RidgeHost(3, 48, np.random.default_rng(seed + 1), input_dim=3, penalty=1e-3)
        base_host.load_state_dict(base_ckpt["weights_state"])
        val_acc_before, val_rmse_before, val_cont_before = _eval_rollout_acc(base_host, val_s0, val_u, val_truth_s)

        # Build Automatic-Heuristic-Only control (drops suspect_label_glitch without AI relabel/demonstration)
        auto_mask = np.ones(len(s_prev), dtype=bool)
        for ev in batch["events"]:
            if ev["auto_judgement"] == "suspect_label_glitch":
                auto_mask[ev["dataset_index"]] = False
        auto_host = RidgeHost(3, 48, np.random.default_rng(seed + 1), input_dim=3, penalty=1e-3).fit(
            s_prev[auto_mask], u_arr[auto_mask], noisy_next[auto_mask]
        )

        # Apply genuine AI supervisor decisions with per-action executable invariant checks
        edited_labels = noisy_next.copy()
        keep_mask = np.ones(len(s_prev), dtype=bool)
        extra_s, extra_u, extra_y = [], [], []
        validated_records = []

        for item in decisions_doc.get("decisions", []):
            eid = item["event_id"]
            if eid not in evt_by_id:
                raise KeyError(f"Unknown event_id in decisions: {eid}")
            ev = evt_by_id[eid]
            idx_i = int(ev["dataset_index"])
            dec = item["supervisor_decision"]
            if dec not in VALID_DECISIONS:
                raise ValueError(f"Invalid supervisor_decision: {dec}")
            ai_rating = float(item["ai_supervisor_rating"])
            rationale = str(item["rationale"]).strip()
            if not rationale:
                raise ValueError(f"Decision for {eid} missing rationale")

            exec_valid = True
            validation_note = "passed_bounds_and_binary_domain_check"
            proposed = item.get("proposed_target_bits")

            if dec in ("relabel", "bounded_edit", "demonstrate"):
                if (
                    not isinstance(proposed, list)
                    or len(proposed) != 3
                    or not all(x in (0, 1, 0.0, 1.0) for x in proposed)
                ):
                    exec_valid = False
                    validation_note = "rejected_invalid_target_domain"
                else:
                    prop_vec = np.array(proposed, dtype=np.float64)
                    if dec == "bounded_edit" and np.sum(np.abs(prop_vec - edited_labels[idx_i])) > 2.0:
                        exec_valid = False
                        validation_note = "rejected_edit_exceeded_hamming_bound_2"
                    elif dec in ("relabel", "bounded_edit"):
                        edited_labels[idx_i] = prop_vec
                    elif dec == "demonstrate":
                        edited_labels[idx_i] = prop_vec
                        extra_s.append(s_prev[idx_i].copy())
                        extra_u.append(u_arr[idx_i].copy())
                        extra_y.append(prop_vec.copy())
            elif dec == "reject":
                keep_mask[idx_i] = False

            rec = {
                "event_id": eid,
                "checkpoint_id": base_ckpt_id,
                "observation": ev["observation"],
                "prediction": ev["model_prediction"],
                "auto_judgement": ev["auto_judgement"],
                "auto_rating": ev["auto_rating"],
                "supervisor_id": genuine_ai_supervisor_id,
                "genuine_ai_reviewed": bool(decisions_doc.get("genuine_ai_reviewed", False)),
                "supervisor_decision": dec,
                "ai_supervisor_rating": ai_rating,
                "proposed_target_bits": proposed,
                "rationale": rationale,
                "executable_validation_passed": exec_valid,
                "executable_validation_note": validation_note,
            }
            append_jsonl(self.intervention_log, rec)
            validated_records.append(rec)

        s_train_sup = s_prev[keep_mask]
        u_train_sup = u_arr[keep_mask]
        y_train_sup = edited_labels[keep_mask]
        if extra_s:
            # Prepend validated demonstrations and cap total rows to match base dataset transition budget!
            n_keep = len(s_prev)
            s_train_sup = np.concatenate([np.asarray(extra_s), s_train_sup], axis=0)[:n_keep]
            u_train_sup = np.concatenate([np.asarray(extra_u), u_train_sup], axis=0)[:n_keep]
            y_train_sup = np.concatenate([np.asarray(extra_y), y_train_sup], axis=0)[:n_keep]

        sup_host = RidgeHost(3, 48, np.random.default_rng(seed + 1), input_dim=3, penalty=1e-3).fit(
            s_train_sup, u_train_sup, y_train_sup
        )
        val_acc_after, val_rmse_after, val_cont_after = _eval_rollout_acc(sup_host, val_s0, val_u, val_truth_s)

        # Executable validation gate at model level: roll back automatically if validation continuous/rollout RMSE worsened!
        committed = (val_rmse_after <= val_rmse_before + 1e-6) and (val_cont_after <= val_cont_before + 1e-4)
        active_host = sup_host if committed else base_host
        sparse_delta = compute_sparse_delta(base_ckpt["weights_state"]["readout"], active_host.readout)

        post_ckpt_meta = self.ckpt_store.save(
            namespace="supervision_post",
            weights_state=active_host.state_dict(),
            optimizer_or_plasticity_state={
                "penalty": active_host.penalty,
                "committed": committed,
                "sparse_readout_delta_nnz": sparse_delta["nnz"],
            },
            seed=seed,
            step=1,
            parent_id=base_ckpt_id,
            extra_meta={"sparse_readout_delta": sparse_delta},
        )

        # Evaluate post-teacher-removal persistence on untouched SEALED test split (seed + 9000) AND OOD inputs!
        sealed_rng = np.random.default_rng(seed + 9000)
        sealed_s0 = target.initial_state(sealed_rng, ood=False)
        sealed_u = target.sample_inputs(sealed_rng, 128, ood=False)
        sealed_truth, _ = target.rollout(sealed_s0, sealed_u)

        ood_s0 = target.initial_state(sealed_rng, ood=True)
        ood_u = target.sample_inputs(sealed_rng, 128, ood=True)
        ood_truth, _ = target.rollout(ood_s0, ood_u)

        base_sealed_acc, base_sealed_rmse, base_cont_rmse = _eval_rollout_acc(base_host, sealed_s0, sealed_u, sealed_truth)
        auto_sealed_acc, auto_sealed_rmse, auto_cont_rmse = _eval_rollout_acc(auto_host, sealed_s0, sealed_u, sealed_truth)
        sup_sealed_acc, sup_sealed_rmse, sup_cont_rmse = _eval_rollout_acc(active_host, sealed_s0, sealed_u, sealed_truth)

        base_ood_acc, _, base_ood_cont = _eval_rollout_acc(base_host, ood_s0, ood_u, ood_truth)
        auto_ood_acc, _, auto_ood_cont = _eval_rollout_acc(auto_host, ood_s0, ood_u, ood_truth)
        sup_ood_acc, _, sup_ood_cont = _eval_rollout_acc(active_host, ood_s0, ood_u, ood_truth)

        summary = {
            "seed": seed,
            "genuine_ai_reviewed": bool(decisions_doc.get("genuine_ai_reviewed", False)),
            "supervisor_id": genuine_ai_supervisor_id,
            "events_reviewed": len(validated_records),
            "executable_validation_committed": committed,
            "base_checkpoint_id": base_ckpt_id,
            "post_checkpoint_id": post_ckpt_meta.checkpoint_id,
            "sparse_delta_nnz": sparse_delta["nnz"],
            "validation_split": {
                "before_acc": val_acc_before,
                "after_acc": val_acc_after,
                "before_rmse": val_rmse_before,
                "after_rmse": val_rmse_after,
                "before_continuous_rmse": val_cont_before,
                "after_continuous_rmse": val_cont_after,
            },
            "sealed_test_post_teacher_removal": {
                "unreviewed_base_exact_acc": base_sealed_acc,
                "auto_heuristic_filter_exact_acc": auto_sealed_acc,
                "ai_supervised_exact_acc": sup_sealed_acc,
                "unreviewed_base_rmse": base_sealed_rmse,
                "auto_heuristic_filter_rmse": auto_sealed_rmse,
                "ai_supervised_rmse": sup_sealed_rmse,
                "unreviewed_continuous_rmse": base_cont_rmse,
                "auto_heuristic_continuous_rmse": auto_cont_rmse,
                "ai_supervised_continuous_rmse": sup_cont_rmse,
                "ood_unreviewed_exact_acc": base_ood_acc,
                "ood_auto_heuristic_exact_acc": auto_ood_acc,
                "ood_ai_supervised_exact_acc": sup_ood_acc,
                "ood_unreviewed_continuous_rmse": base_ood_cont,
                "ood_ai_supervised_continuous_rmse": sup_ood_cont,
            },
        }
        out_path = self.batch_dir / f"supervision_result_seed{seed}.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def rollback_to_checkpoint(self, checkpoint_id: str) -> Dict[str, Any]:
        """Restore weights and optimizer/plasticity state from an immutable parent checkpoint."""
        payload = self.ckpt_store.load(checkpoint_id)
        restored_meta = self.ckpt_store.save(
            namespace=f"{payload['namespace']}_rollback",
            weights_state=payload["weights_state"],
            optimizer_or_plasticity_state=payload["optimizer_or_plasticity_state"],
            seed=payload["seed"],
            step=payload["step"] + 1,
            parent_id=checkpoint_id,
        )
        append_jsonl(
            self.intervention_log,
            {
                "event": "checkpoint_rollback",
                "rolled_back_to": checkpoint_id,
                "new_immutable_checkpoint_id": restored_meta.checkpoint_id,
                "restored_sha256": sha256_object(payload["weights_state"]),
            },
        )
        return {
            "rolled_back_to": checkpoint_id,
            "restored_checkpoint_id": restored_meta.checkpoint_id,
            "optimizer_or_plasticity_state": payload["optimizer_or_plasticity_state"],
        }
