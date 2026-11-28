"""NEURO-VIRTUAL: Cognitive Substrate Virtualisation and Nested Neural Computation."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any, Dict

import numpy as np
import torch

__version__ = "0.1.0"

# Configure PyTorch CPU threads to prevent ARM64 OpenMP spinlock contention
# (measured 1,556.8 ms -> 90.1 ms speedup on 8-core Snapdragon X Plus).
_DEFAULT_THREADS = int(os.environ.get("NEURO_VIRTUAL_TORCH_THREADS", "4"))
try:
    torch.set_num_threads(max(1, _DEFAULT_THREADS))
except RuntimeError:
    pass


def set_deterministic_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy, and PyTorch deterministically and return a dedicated Generator."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def get_environment_manifest() -> Dict[str, Any]:
    """Capture machine-readable software and hardware environment provenance."""
    import scipy

    return {
        "neuro_virtual_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
    }
