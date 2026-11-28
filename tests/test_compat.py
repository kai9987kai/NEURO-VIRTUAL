"""Unit and regression tests for upstream compatibility layers (Sonapse, NEUROWEAVE, Aether, Graft-brain)."""

from __future__ import annotations

import numpy as np
import pytest

from neuro_virtual.compat import (
    Bank,
    ConnectomeGraph,
    EventConnectome,
    RidgeHost,
    SonapseCircuit,
    SonapseSubstrate,
    aether_scalar_step,
    export_neuroweave_package,
    validate_neuroweave_package,
)


def test_bank_hierarchical_leases_and_recursion_guard() -> None:
    bank = Bank(cells=32, reserve=4, max_depth=2)
    l1 = bank.allocate("vm1", cells=12)
    assert l1.start == 4 and l1.stop == 16
    l2 = bank.allocate("vm1_child", cells=4, parent="vm1")
    assert l2.start == 4 and l2.stop == 8

    # Exceeding max_depth=2 must raise ValueError
    with pytest.raises(ValueError, match="Recursion limit"):
        bank.allocate("vm1_grandchild", cells=2, parent="vm1_child")

    # Suspending parent disables child automatically
    bank.view("vm1_child")[:] = [1.0, 2.0, 3.0, 4.0]
    assert bank.enabled("vm1_child") is True
    bank.suspend("vm1", paused=True)
    assert bank.enabled("vm1") is False
    assert bank.enabled("vm1_child") is False
    bank.suspend("vm1", paused=False)
    assert bank.enabled("vm1_child") is True

    # Recursive remove zeroes leased slice
    bank.remove("vm1")
    assert "vm1_child" not in bank.leases
    assert np.all(bank.state[4:16] == 0.0)


def test_event_connectome_delay_and_refractory() -> None:
    edges = [(0, 1, 1.2, 2), (1, 2, 1.5, 3)]
    ev = EventConnectome(size=3, edges=edges, threshold=1.0, refractory=2)
    ev.inject(0, 0, 1.1)
    ev.inject(1, 0, 1.5)  # Within refractory window of node 0 -> should not fire at t=1!
    spikes = ev.advance(10)
    assert spikes == [(0, 0), (2, 1), (5, 2)]
    assert ev.operations > 0


@pytest.mark.parametrize("model_name", SonapseSubstrate.models)
def test_all_eight_sonapse_substrate_models_numerical_stability(model_name: str) -> None:
    rng = np.random.default_rng(42)
    circ = SonapseCircuit.random(6, rng)
    sub = SonapseSubstrate(circ, model=model_name, delay=2, plastic=True)
    for t in range(32):
        drive = 0.4 * np.sin(0.2 * t)
        out = sub.step(drive, modulation=0.25)
        assert out.shape == (6,)
        assert np.isfinite(out).all()
        assert np.isfinite(sub.weights).all()


def test_neuroweave_v12_export_and_tamper_detection() -> None:
    pkg = export_neuroweave_package(
        weights_pre=[0, 1, 2],
        weights_post=[1, 2, 0],
        weights_val=[0.5, -0.4, 0.8],
        neuron_count=4,
        seed=101,
    )
    ok, errs = validate_neuroweave_package(pkg)
    assert ok is True, f"Unexpected validation errors: {errs}"

    # Tamper with readout bias -> FNV-1a integrity check must catch it
    pkg["readout"]["bias"] = 0.999
    ok_bad, errs_bad = validate_neuroweave_package(pkg)
    assert ok_bad is False
    assert any("Integrity fingerprint mismatch" in e for e in errs_bad)


def test_aether_scalar_step_and_sparse_connectome_graph() -> None:
    rng = np.random.default_rng(7)
    params = {
        "scalar_sources": np.array([0, 1, 2]),
        "scalar_targets": np.array([1, 2, 0]),
        "scalar_degree": np.array([1.0, 1.0, 1.0]),
        "edge_weights": np.array([0.5, -0.3, 0.4]),
        "input_encoder_weight": rng.normal(0, 0.2, (4, 2)),
        "input_encoder_bias": np.zeros(4),
        "self_gain": np.full((3, 4), 0.5),
        "local_transform": np.eye(4) * 0.3,
        "input_profile": np.ones((3, 4)) * 0.2,
        "neuron_bias": np.zeros((3, 4)),
        "readout_neurons": np.array([0, 2]),
        "output_decoder_weight": rng.normal(0, 0.3, (2, 4)),
        "output_decoder_bias": np.zeros(2),
    }
    obs = rng.normal(size=(2, 2))
    st = np.zeros((2, 3, 4))
    logits, nxt = aether_scalar_step(params, 3, 4, 2, obs, st)
    assert logits.shape == (2, 2)
    assert nxt.shape == (2, 3, 4)
    assert np.all(np.abs(nxt) <= 1.0)
