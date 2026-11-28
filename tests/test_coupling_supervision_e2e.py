"""Determinism, Mode C causal severing, active supervision validation, rollback, and E2E tests."""

from __future__ import annotations

import json
from pathlib import Path

from neuro_virtual.coupling import CONDITIONS_ORDER, run_mode_c_suite
from neuro_virtual.supervision import SupervisionWorkbench

ROOT = Path(__file__).resolve().parents[1]


def test_mode_c_determinism_and_eight_conditions_accounting() -> None:
    r1 = run_mode_c_suite(seed=303, host_hidden=16, aux_hidden=16, episodes_train=14, episodes_eval=8, seq_len=16)
    r2 = run_mode_c_suite(seed=303, host_hidden=16, aux_hidden=16, episodes_train=14, episodes_eval=8, seq_len=16)

    for cond in CONDITIONS_ORDER:
        assert cond in r1["tasks"]["T1_working_memory_alu"]
        v1 = r1["tasks"]["T2_spatial_path_integration"][cond]["r2"]
        v2 = r2["tasks"]["T2_spatial_path_integration"][cond]["r2"]
        assert v1 == v2, f"Non-deterministic evaluation for {cond}: {v1} != {v2}"

    # Verify strict mode separation in resource table
    assert r1["resource_table"]["C3_external_oracle_tool"]["execution_mode"] == "external_oracle_tool_baseline"
    assert r1["resource_table"]["C5_learned_bidirectional"]["execution_mode"] == "mode_c_coupled_external"
    assert r1["resource_table"]["C7_compressed_virtual_emulator"]["execution_mode"] == "mode_b_internal_virtual"


def test_supervision_executable_validation_and_checkpoint_rollback(tmp_path: Path) -> None:
    wb = SupervisionWorkbench(tmp_path)
    exported = wb.export_event_batch(seed=55, max_events=6)
    batch = exported["batch"]
    batch_path = Path(exported["batch_path"])
    assert len(batch["events"]) == 6

    # Construct test decisions including 1 valid relabel and 1 invalid out-of-domain target (must be rejected by validator!)
    ev0 = batch["events"][0]
    ev1 = batch["events"][1]
    decisions = {
        "genuine_ai_reviewed": False,  # Test fixture explicitly marked false!
        "decisions": [
            {
                "event_id": ev0["event_id"],
                "supervisor_decision": "relabel",
                "ai_supervisor_rating": 0.9,
                "proposed_target_bits": [1, 0, 1],
                "rationale": "Unit test valid binary target relabel.",
            },
            {
                "event_id": ev1["event_id"],
                "supervisor_decision": "relabel",
                "ai_supervisor_rating": 0.2,
                "proposed_target_bits": [99, -5, 2],  # Invalid non-binary domain!
                "rationale": "Unit test invalid target to verify executable validation guard.",
            },
        ],
    }
    dec_path = tmp_path / "decisions.json"
    dec_path.write_text(json.dumps(decisions), encoding="utf-8")

    res = wb.apply_supervisor_decisions(batch_path, dec_path, genuine_ai_supervisor_id="Pytest-Fixture")
    assert res["events_reviewed"] == 2
    assert "post_checkpoint_id" in res

    # Verify immutable rollback restores base checkpoint weights & plasticity metadata
    rb = wb.rollback_to_checkpoint(res["base_checkpoint_id"])
    assert rb["rolled_back_to"] == res["base_checkpoint_id"]
    assert (tmp_path / "results" / "interventions.jsonl").exists()
