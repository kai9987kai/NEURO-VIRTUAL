"""Compatibility layer for Supermix-Aether (d0c8411), Graft-brain (0c00b3c), and CORTEX-ECCNR (d7170ad).

Preserves:
- aether_scalar_step: Independent NumPy degree-normalized edge-aggregation step for conformance checks.
- ConnectomeGraph: Sparse CSR-backed directed, signed, weighted connectome with full provenance.
- FLYWIRE_RELEASE_SPEC & NT_SIGNS: Verified adult Drosophila FAFB v783 release checksums and Dale's law signs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np
from scipy import sparse

FLYWIRE_RELEASE_SPEC: Dict[str, Any] = {
    "dataset_id": "flywire_fafb_v783",
    "name": "FlyWire FAFB v783 Adult Female Drosophila Whole-Brain Connectome",
    "version": "v783 (annotations v2.1.0)",
    "license": "CC-BY-NC-4.0 (FAFB v783); CC-BY-4.0 (flywire_annotations v2.1.0)",
    "citations": [
        "Dorkenwald et al. (2024). Neuronal wiring diagram of an adult brain. Nature 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y",
        "Schlegel et al. (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5",
    ],
    "zenodo_record": "https://zenodo.org/records/10676866",
    "files": {
        "weights": {
            "filename": "proofread_connections_783.feather",
            "url": "https://zenodo.org/records/10676866/files/proofread_connections_783.feather?download=1",
            "md5": "f48f972d262323a102aed49af1396b8a",
            "size_bytes": 852022274,
        },
        "neurons": {
            "filename": "proofread_root_ids_783.npy",
            "url": "https://zenodo.org/records/10676866/files/proofread_root_ids_783.npy?download=1",
            "md5": "e0e6c19732fd8c7a4e39a2d170105421",
            "size_bytes": 1114168,
        },
        "annotations": {
            "filename": "annotations_v2.1.0.tsv",
            "url": "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/v2.1.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
            "sha256": "30be6c73975a70c56d930e27911f36455d3886e15abf383b78edd2a5d679e0b6",
            "size_bytes": 27015208,
        },
    },
}

NT_SIGNS: Dict[str, int] = {
    "ach": 1,
    "acetylcholine": 1,
    "gaba": -1,
    "glut": -1,
    "glutamate": -1,
    "hist": -1,
    "histamine": -1,
    "da": 0,
    "dopamine": 0,
    "ser": 0,
    "serotonin": 0,
    "oct": 0,
    "octopamine": 0,
}


def aether_scalar_step(
    params: Dict[str, np.ndarray],
    neuron_count: int,
    state_dim: int,
    input_dim: int,
    observation: np.ndarray,
    state: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent NumPy scalar dynamics compatible with Supermix-Aether reference.scalar_step."""
    obs = np.asarray(observation, dtype=np.float64)
    st = np.asarray(state, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != input_dim:
        raise ValueError("invalid observation shape")
    if st.shape != (obs.shape[0], neuron_count, state_dim):
        raise ValueError("invalid state shape")
    aggregate = np.zeros_like(st)
    for edge_idx, (src, dst) in enumerate(zip(params["scalar_sources"], params["scalar_targets"])):
        deg = max(1.0, float(params["scalar_degree"][dst]))
        aggregate[:, dst] += st[:, src] * (float(params["edge_weights"][edge_idx]) / deg)
    sensory = obs @ params["input_encoder_weight"].T + params["input_encoder_bias"]
    drive = (
        st * params["self_gain"]
        + aggregate @ params["local_transform"]
        + sensory[:, None] * params["input_profile"]
        + params["neuron_bias"]
    )
    next_state = np.tanh(drive)
    readout = next_state[:, params["readout_neurons"]].mean(axis=1)
    logits = readout @ params["output_decoder_weight"].T + params["output_decoder_bias"]
    return logits, next_state


@dataclass
class ConnectomeGraph:
    """Directed, signed, sparse connectome compatible with Graft-brain Connectome."""

    name: str
    kind: str
    n_neurons: int
    pre: np.ndarray
    post: np.ndarray
    weight: np.ndarray
    sign: np.ndarray
    delay: np.ndarray
    cell_type: np.ndarray
    role: np.ndarray
    source_ids: np.ndarray
    provenance: Dict[str, Any] = field(default_factory=dict)
    missing_physiology: Tuple[str, ...] = field(default_factory=tuple)
    _csr_cache: sparse.csr_matrix | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.pre = np.asarray(self.pre, dtype=np.int32)
        self.post = np.asarray(self.post, dtype=np.int32)
        self.weight = np.asarray(self.weight, dtype=np.float32)
        self.sign = np.asarray(self.sign, dtype=np.float32)
        self.delay = np.asarray(self.delay, dtype=np.int32)
        if not (len(self.pre) == len(self.post) == len(self.weight) == len(self.sign) == len(self.delay)):
            raise ValueError("Edge attribute arrays must have identical length")
        if len(self.pre) > 0:
            if self.pre.min() < 0 or self.pre.max() >= self.n_neurons or self.post.min() < 0 or self.post.max() >= self.n_neurons:
                raise ValueError("Edge indices out of bounds for n_neurons")

    @property
    def n(self) -> int:
        return int(self.n_neurons)

    @property
    def e(self) -> int:
        return int(len(self.pre))

    def signed_csr(self, normalize_spectral: bool = True) -> sparse.csr_matrix:
        """Return sparse post-by-pre CSR matrix (never allocating dense N x N)."""
        if self._csr_cache is not None:
            return self._csr_cache
        eff = (self.weight * self.sign).astype(np.float32)
        # Normalize incoming weight per post-synaptic neuron for bounded stable dynamics
        mat = sparse.csr_matrix((eff, (self.post, self.pre)), shape=(self.n_neurons, self.n_neurons), dtype=np.float32)
        if normalize_spectral and mat.nnz > 0:
            row_abs = np.asarray(np.abs(mat).sum(axis=1)).ravel()
            scale = np.where(row_abs > 1e-6, 0.9 / np.maximum(1.0, row_abs), 1.0).astype(np.float32)
            mat = sparse.diags(scale) @ mat
            mat = mat.tocsr()
        self._csr_cache = mat
        return mat

    def memory_bytes(self) -> int:
        csr = self.signed_csr()
        return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)

    def summary(self) -> Dict[str, Any]:
        roles, counts = np.unique(self.role, return_counts=True)
        return {
            "name": self.name,
            "kind": self.kind,
            "neurons": self.n,
            "edges": self.e,
            "synapses": float(self.weight.sum()),
            "inhibitory_frac": float((self.sign < 0).mean()) if self.e > 0 else 0.0,
            "mean_delay_ticks": float(self.delay.mean()) if self.e > 0 else 0.0,
            "csr_memory_bytes": self.memory_bytes(),
            "roles": {str(r): int(c) for r, c in zip(roles.tolist(), counts.tolist())},
            "missing_physiology": list(self.missing_physiology),
            "provenance": self.provenance,
        }
