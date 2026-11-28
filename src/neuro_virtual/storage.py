"""Immutable checkpointing, sparse deltas, append-only lineage journals, and statistics."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize arbitrary nested dicts/arrays deterministically for hashing."""
    def _default(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return {"__ndarray__": x.tolist(), "dtype": str(x.dtype)}
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, Path):
            return str(x)
        if torch.is_tensor(x):
            return {"__tensor__": x.detach().cpu().tolist(), "dtype": str(x.dtype)}
        raise TypeError(f"Unserializable type: {type(x)}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_object(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def append_jsonl(path: Path, record: Dict[str, Any]) -> str:
    """Append an immutable timestamped record with content hash to an append-only JSONL journal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(record)
    entry.setdefault("timestamp_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    entry_hash = sha256_object(entry)
    entry["entry_sha256"] = entry_hash
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry_hash


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def compute_sparse_delta(
    base_weights: np.ndarray, updated_weights: np.ndarray, tol: float = 1e-7
) -> Dict[str, Any]:
    """Compute a compact sparse coordinate delta between two weight arrays."""
    base = np.asarray(base_weights, dtype=np.float64)
    upd = np.asarray(updated_weights, dtype=np.float64)
    if base.shape != upd.shape:
        raise ValueError(f"Shape mismatch in sparse delta: {base.shape} vs {upd.shape}")
    diff = upd - base
    mask = np.abs(diff) > tol
    indices = np.argwhere(mask)
    values = diff[mask]
    return {
        "shape": list(base.shape),
        "nnz": int(values.size),
        "total_elements": int(base.size),
        "density": float(values.size / max(1, base.size)),
        "indices": indices.tolist(),
        "values": values.tolist(),
    }


def apply_sparse_delta(base_weights: np.ndarray, delta: Dict[str, Any]) -> np.ndarray:
    """Reconstruct updated weights from a base array and a sparse delta."""
    out = np.array(base_weights, dtype=np.float64, copy=True)
    if tuple(delta["shape"]) != out.shape:
        raise ValueError("Delta shape mismatch")
    for idx, val in zip(delta["indices"], delta["values"]):
        out[tuple(idx)] += float(val)
    return out


@dataclass(frozen=True)
class CheckpointMetadata:
    checkpoint_id: str
    namespace: str
    parent_id: Optional[str]
    seed: int
    step: int
    sha256: str
    path: str
    created_utc: str


class ImmutableCheckpointStore:
    """Content-addressed checkpoint manager preserving separate namespaces and full rollback."""

    def __init__(self, root_dir: Path, journal_path: Optional[Path] = None):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = journal_path or (self.root_dir / "checkpoint_lineage.jsonl")

    def save(
        self,
        namespace: str,
        weights_state: Dict[str, Any],
        optimizer_or_plasticity_state: Dict[str, Any],
        seed: int,
        step: int,
        parent_id: Optional[str] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> CheckpointMetadata:
        if not namespace or not isinstance(namespace, str):
            raise ValueError("namespace must be a non-empty string")
        payload = {
            "namespace": namespace,
            "seed": int(seed),
            "step": int(step),
            "parent_id": parent_id,
            "weights_state": copy.deepcopy(weights_state),
            "optimizer_or_plasticity_state": copy.deepcopy(optimizer_or_plasticity_state),
            "extra_meta": copy.deepcopy(extra_meta or {}),
        }
        digest = sha256_object(payload)
        short_id = f"{namespace}-s{seed}-t{step}-{digest[:10]}"
        ckpt_path = self.root_dir / f"{short_id}.pt"
        if ckpt_path.exists():
            # Immutable guarantee: verify digest matches rather than silently overwriting
            existing = torch.load(ckpt_path, weights_only=False)
            if sha256_object(existing) != digest:
                raise FileExistsError(f"Immutable checkpoint collision at {ckpt_path}")
        else:
            torch.save(payload, ckpt_path)

        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta = CheckpointMetadata(
            checkpoint_id=short_id,
            namespace=namespace,
            parent_id=parent_id,
            seed=int(seed),
            step=int(step),
            sha256=digest,
            path=str(ckpt_path),
            created_utc=created,
        )
        append_jsonl(self.journal_path, {"event": "checkpoint_saved", **asdict(meta)})
        return meta

    def load(self, checkpoint_id_or_path: str | Path) -> Dict[str, Any]:
        p = Path(checkpoint_id_or_path)
        if not p.exists():
            p = self.root_dir / f"{checkpoint_id_or_path}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id_or_path}")
        payload = torch.load(p, weights_only=False)
        return copy.deepcopy(payload)


# ---------------------------------------------------------------------------
# Rigorous Replicate-Level Statistical Analysis Helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Tuple[float, float]:
    """Compute percentile bootstrap 95% confidence interval over independent seed replicates."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def summarize_replicates(values: Sequence[float], seed: int = 12345) -> Dict[str, Any]:
    """Summarize seed-level independent replicates (never step-level pseudoreplicates)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci95": [float("nan"), float("nan")]}
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    lo, hi = bootstrap_ci(arr, seed=seed)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": sd,
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95": [lo, hi],
        "underpowered_nonparametric_warning": bool(n < 6),
    }


def paired_comparison(
    a_values: Sequence[float],
    b_values: Sequence[float],
    label_a: str = "A",
    label_b: str = "B",
    seed: int = 12345,
) -> Dict[str, Any]:
    """Paired statistical comparison across matched random seeds (A minus B)."""
    a = np.asarray(a_values, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("Paired comparison requires 1D arrays of equal length >= 2")
    n = int(a.size)
    diff = a - b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    ci_lo, ci_hi = bootstrap_ci(diff, seed=seed)

    # Paired Hedges' g (small-sample bias corrected)
    j_corr = 1.0 - (3.0 / max(1.0, 4.0 * (n - 1) - 1.0))
    if sd_diff > 1e-12:
        hedges_g = float((mean_diff / sd_diff) * j_corr)
        t_stat, p_ttest = stats.ttest_rel(a, b)
        p_ttest = float(p_ttest)
    else:
        hedges_g = 0.0 if abs(mean_diff) <= 1e-12 else float(np.sign(mean_diff) * 99.0)
        p_ttest = 1.0 if abs(mean_diff) <= 1e-12 else 0.0

    # Exact two-sided paired sign-flip permutation test for n <= 15; 50,000-flip Monte Carlo for n > 15
    if n <= 15:
        signs = np.array(
            [[1.0 if (mask >> k) & 1 else -1.0 for k in range(n)] for mask in range(1 << n)],
            dtype=np.float64,
        )
        min_perm_p = float(2.0 / (1 << n))
    else:
        perm_rng = np.random.default_rng(seed)
        signs = perm_rng.choice([-1.0, 1.0], size=(50000, n))
        min_perm_p = 1.0 / 50000.0
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    p_exact_perm = float(np.mean(perm_means >= abs(mean_diff) - 1e-15))

    return {
        "comparison": f"{label_a} - {label_b}",
        "n_pairs": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "diff_ci95": [ci_lo, ci_hi],
        "hedges_g": hedges_g,
        "p_paired_t": p_ttest,
        "p_exact_sign_perm": p_exact_perm,
        "min_possible_exact_perm_p": min_perm_p,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
