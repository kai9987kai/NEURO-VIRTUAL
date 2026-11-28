"""Verified compatibility modules adapted from Sonapse, NEUROWEAVE, Supermix-Aether, and Graft-brain."""

from .sonapse_compat import (
    Bank,
    EventConnectome,
    Lease,
    RidgeHost,
    SonapseCircuit,
    SonapseSubstrate,
    ridge_solve,
    scheduled_fit,
)
from .neuroweave_compat import (
    NEUROWEAVE_FORMAT_ID,
    NEUROWEAVE_VERSION,
    export_neuroweave_package,
    fnv1a_32,
    validate_neuroweave_package,
)
from .aether_graft_compat import (
    FLYWIRE_RELEASE_SPEC,
    NT_SIGNS,
    ConnectomeGraph,
    aether_scalar_step,
)

__all__ = [
    "Bank",
    "EventConnectome",
    "Lease",
    "RidgeHost",
    "SonapseCircuit",
    "SonapseSubstrate",
    "ridge_solve",
    "scheduled_fit",
    "NEUROWEAVE_FORMAT_ID",
    "NEUROWEAVE_VERSION",
    "export_neuroweave_package",
    "fnv1a_32",
    "validate_neuroweave_package",
    "FLYWIRE_RELEASE_SPEC",
    "NT_SIGNS",
    "ConnectomeGraph",
    "aether_scalar_step",
]
