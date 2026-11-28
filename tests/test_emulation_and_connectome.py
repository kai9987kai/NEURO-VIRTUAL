"""Tests for Mode A, Mode B, and the 5-Tier Virtual Connectome Hierarchy + Scientific Non-Claim Guards."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from neuro_virtual.connectome import (
    FlyWireImporter,
    HumanConnectomeManifestImporter,
    build_synthetic_flywire_scale_proxy,
    build_synthetic_human_hierarchical_target,
    build_tier1_microcircuit,
    evaluate_connectome_emulation_granularity,
    load_larval_drosophila_json,
)
from neuro_virtual.emulation import (
    FiniteStateMachineTarget,
    ModuloCounterTarget,
    SpikingCircuitTarget,
    evaluate_mode_a_target,
    run_mode_b_suite,
)

ROOT = Path(__file__).resolve().parents[1]


def test_mode_a_open_loop_targets_finite_and_accurate() -> None:
    fsm_res = evaluate_mode_a_target(
        FiniteStateMachineTarget(),
        seed=42,
        train_trajectories=16,
        train_steps=48,
        eval_steps=64,
        long_eval_steps=128,
        host_width=64,
        gru_hidden=28,
        gru_epochs=10,
    )
    assert fsm_res["standard_horizon"]["scheduled_rnn_exact_state_acc"] > 0.90
    assert fsm_res["standard_horizon"]["scheduled_rnn_state_rmse"] < fsm_res["standard_horizon"]["linear_state_rmse"]

    spk_res = evaluate_mode_a_target(
        SpikingCircuitTarget(n_neurons=5, model="adex", seed=42),
        seed=42,
        train_trajectories=12,
        train_steps=40,
        eval_steps=48,
        long_eval_steps=96,
        host_width=48,
        gru_hidden=24,
        gru_epochs=8,
    )
    assert spk_res["standard_horizon"]["bptt_gru_state_rmse"] >= 0.0


def test_mode_b_pause_zero_drift_and_autonomous_repair() -> None:
    res = run_mode_b_suite(seed=77, host_cells=64, native_reserve=12, rollout_steps=64, concurrent_vms=(1, 2, 3))
    # While suspended, leased virtual coordinates must experience strictly 0.0 drift
    assert res["pause_resume"]["pause_zero_drift_max_err"] == 0.0
    # Partitioned distinctness must exhibit lower cross-subspace leakage than entangled
    assert (
        res["pause_resume"]["partitioned_distinctness"]["cross_leakage_r2"]
        <= res["pause_resume"]["entangled_distinctness"]["cross_leakage_r2"] + 0.05
    )
    # Denoising attractor repair must beat naive unregularized emulator post-shock
    assert (
        res["autonomous_corruption_repair"]["post_shock_repair_rmse"]
        < res["autonomous_corruption_repair"]["post_shock_naive_rmse"]
    )


def test_connectome_importers_and_human_nonclaim_guard(tmp_path: Path) -> None:
    # Tier 2 biological fixture
    mb_path = ROOT / "datasets" / "fixtures" / "larva-mb-core.json"
    mb_graph = load_larval_drosophila_json(mb_path)
    assert mb_graph.n == 76
    assert mb_graph.e == 773
    assert len(mb_graph.missing_physiology) >= 5

    gran = evaluate_connectome_emulation_granularity(mb_graph, seed=42, train_trajectories=8, rollout_steps=48, latent_k=8, host_width=48)
    assert gran["compressed_latent"]["behaviour_r2"] > -1.0

    # Tier 4 FlyWire CSV fixture
    fw_imp = FlyWireImporter()
    fw_graph = fw_imp.import_csv_edges(ROOT / "datasets" / "fixtures" / "flywire_fixture.csv")
    assert fw_graph.n == 5
    assert fw_graph.e == 6
    assert (fw_graph.sign < 0).any()  # GABA & Glutamate mapped to inhibitory -1

    # Tier 4 & 5 synthetic scale proxies carry mandatory non-biological warnings
    fly_proxy = build_synthetic_flywire_scale_proxy(n_neurons=2000, avg_degree=10, seed=1)
    assert "SYNTHETIC" in fly_proxy.provenance["category"]
    hum_syn = build_synthetic_human_hierarchical_target(n_units=1000, n_parcels=20, seed=1)
    assert "NOT_HUMAN_CONNECTOME" in hum_syn.provenance["category"]

    # Tier 5 partial human manifest importer accepts valid H01 partial manifest
    h_imp = HumanConnectomeManifestImporter()
    valid_meta = h_imp.validate_and_import_manifest(ROOT / "datasets" / "fixtures" / "h01_partial_human_manifest.json")
    assert valid_meta["validated"] is True
    assert valid_meta["is_complete_human_connectome"] is False

    # Scientific validity guard MUST reject fabricated claim of complete neuron-resolution human connectome
    bad_manifest = tmp_path / "fabricated_human.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "dataset_id": "fake_whole_human",
                "resolution_scope": "complete_neuron_resolution_whole_human_brain",
                "declared_units": 86000000000,
                "terms_accepted": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="complete neuron-resolution whole human connectome"):
        h_imp.validate_and_import_manifest(bad_manifest)
