"""Compatibility validator and exporter for NEUROWEAVE_MODEL_PACKAGE (v1.0.0 - v1.2.0).

Adapted from kai9987kai/NEUROWEAVE-LAB (SHA 65291a02245bd5c1b411232645d20c12cdd6738b, MIT License).
Preserves FNV-1a 32-bit integrity fingerprinting, schema validation, 8x8 fastMemory,
16x8 hashProjection, bounded neuromodulator proxies, and STDP/delay synapse records.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

NEUROWEAVE_FORMAT_ID = "NEUROWEAVE_MODEL_PACKAGE"
NEUROWEAVE_VERSION = "1.2.0"
SUPPORTED_VERSIONS = ("1.0.0", "1.1.0", "1.2.0")

NEUROMODULATOR_KEYS = (
    "da",
    "serotonin",
    "octopamine",
    "acetylcholine",
    "noradrenaline",
    "endocannabinoid",
)


def fnv1a_32(payload: str | bytes) -> str:
    """Compute canonical FNV-1a 32-bit hex digest matching NEUROWEAVE-LAB integrity checks."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    h = 0x811C9DC5
    for byte in raw:
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def _canonical_core_string(pkg: Dict[str, Any]) -> str:
    core = {
        "format": pkg.get("format"),
        "formatVersion": pkg.get("formatVersion"),
        "config": pkg.get("config"),
        "features": pkg.get("features"),
        "readout": pkg.get("readout"),
    }
    return json.dumps(core, sort_keys=True, separators=(",", ":"))


def export_neuroweave_package(
    weights_pre: Sequence[int],
    weights_post: Sequence[int],
    weights_val: Sequence[float],
    neuron_count: int,
    seed: int = 42,
    delays: Sequence[int] | None = None,
    fast_memory: np.ndarray | None = None,
    neuromodulators: Dict[str, float] | None = None,
    synthetic_disclosure: bool = True,
) -> Dict[str, Any]:
    """Export a sparse recurrent/coupled substrate snapshot in NEUROWEAVE v1.2.0 package format."""
    if neuron_count <= 0:
        raise ValueError("neuron_count must be positive")
    rng = np.random.default_rng(seed)
    pre_arr = [int(x) for x in weights_pre]
    post_arr = [int(x) for x in weights_post]
    val_arr = [float(np.clip(w, -5.0, 5.0)) for w in weights_val]
    del_arr = [1] * len(val_arr) if delays is None else [max(1, int(d)) for d in delays]

    synapses = [
        {
            "pre": u,
            "post": v,
            "weight": w,
            "delay": d,
            "eligibility": 0.0,
            "stdp_pre": 0.0,
            "stdp_post": 0.0,
            "routing_gain": 1.0,
        }
        for u, v, w, d in zip(pre_arr, post_arr, val_arr, del_arr)
    ]
    neurons = [
        {
            "id": i,
            "soma": 0.0,
            "dendrite": 0.0,
            "membrane": 0.0,
            "spike": 0,
            "calcium": 0.0,
            "temporal_memory": 0.0,
        }
        for i in range(neuron_count)
    ]
    fm = np.zeros((8, 8), dtype=float) if fast_memory is None else np.asarray(fast_memory, dtype=float)
    if fm.shape != (8, 8):
        raise ValueError("fastMemory must have shape (8, 8)")
    hp = rng.normal(0.0, 0.25, size=(16, 8))
    nm_default = {k: 0.0 for k in NEUROMODULATOR_KEYS}
    if neuromodulators:
        for k, v in neuromodulators.items():
            if k in nm_default:
                nm_default[k] = float(np.clip(v, -1.0, 1.0))

    pkg: Dict[str, Any] = {
        "format": NEUROWEAVE_FORMAT_ID,
        "formatVersion": NEUROWEAVE_VERSION,
        "config": {
            "neuronCount": int(neuron_count),
            "synapseCount": len(synapses),
            "seed": int(seed),
            "topology": "neuro_virtual_compat",
        },
        "features": {
            "fastMemory": True,
            "neuromodulation": True,
            "synapticDelays": True,
            "predictiveError": True,
            "microCollective": True,
        },
        "architecture": {
            "microCollectiveChannels": 16,
            "microCollectiveExperts": 4,
        },
        "network": {
            "neurons": neurons,
            "synapses": synapses,
            "hashProjection": hp.tolist(),
            "fastMemory": fm.tolist(),
            "episodes": [],
            "neuromodulators": nm_default,
        },
        "readout": {
            "weights": [0.125] * 8,
            "bias": 0.0,
            "activation": "linear",
        },
        "agentController": {
            "enabled": True,
            "worldState": {"tick": 0},
            "plannerState": {"depth": 0},
        },
        "provenance": {
            "syntheticData": bool(synthetic_disclosure),
            "generator": "neuro-virtual/compat/neuroweave_compat",
            "upstreamReference": "kai9987kai/NEUROWEAVE-LAB@65291a0",
        },
    }
    pkg["integrity"] = {
        "algorithm": "fnv1a-32",
        "fingerprint": fnv1a_32(_canonical_core_string(pkg)),
    }
    return pkg


def validate_neuroweave_package(pkg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate NEUROWEAVE v1.0.0 - v1.2.0 schema invariants and FNV-1a fingerprint."""
    errors: List[str] = []
    if pkg.get("format") != NEUROWEAVE_FORMAT_ID:
        errors.append("Invalid format identifier")
    ver = pkg.get("formatVersion")
    if ver not in SUPPORTED_VERSIONS:
        errors.append(f"Unsupported formatVersion: {ver}")

    cfg = pkg.get("config", {})
    n_decl = cfg.get("neuronCount", -1)
    s_decl = cfg.get("synapseCount", -1)
    net = pkg.get("network", {})
    neurons = net.get("neurons", [])
    synapses = net.get("synapses", [])

    if len(neurons) != n_decl:
        errors.append(f"Declared neuronCount {n_decl} != actual {len(neurons)}")
    if len(synapses) != s_decl:
        errors.append(f"Declared synapseCount {s_decl} != actual {len(synapses)}")

    readout = pkg.get("readout", {})
    rw = readout.get("weights", [])
    if len(rw) != 8 or not np.isfinite(rw).all() or not np.isfinite(readout.get("bias", float("nan"))):
        errors.append("Readout must have 8 finite weights and finite bias")

    for syn in synapses:
        u, v = syn.get("pre", -1), syn.get("post", -1)
        w = syn.get("weight", float("nan"))
        d = syn.get("delay", 0)
        rg = syn.get("routing_gain", 1.0)
        if not (isinstance(u, int) and isinstance(v, int) and 0 <= u < n_decl and 0 <= v < n_decl):
            errors.append("Invalid synapse endpoint")
            break
        if not (np.isfinite(w) and -10.0 <= w <= 10.0 and isinstance(d, int) and d >= 1 and 0.0 <= rg <= 10.0):
            errors.append("Out-of-bounds synapse weight, delay, or routing_gain")
            break

    if ver in ("1.1.0", "1.2.0") and "agentController" not in pkg:
        errors.append("Schemas 1.1.0 and 1.2.0 require agentController")
    if ver == "1.2.0":
        arch = pkg.get("architecture", {})
        if arch.get("microCollectiveChannels") != 16 or arch.get("microCollectiveExperts") != 4:
            errors.append("Schema 1.2.0 requires 16-channel, 4-expert Micro-Collective dimensions")

    integ = pkg.get("integrity", {})
    expected_fp = fnv1a_32(_canonical_core_string(pkg))
    if integ.get("fingerprint") != expected_fp:
        errors.append(f"Integrity fingerprint mismatch: {integ.get('fingerprint')} != {expected_fp}")

    return (len(errors) == 0, errors)
