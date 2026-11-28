"""Compatibility layer for kai9987kai/SONAPSE-RECURSION (SHA 67753d7bd0156a0722649794a1dad93d6142e768, MIT).

Preserves original features:
- Bank & Lease: hierarchical host state reservation, max_depth guard, suspend/resume, zero-on-remove.
- EventConnectome: discrete min-heap threshold event propagation with delays and refractory periods.
- SonapseCircuit & SonapseSubstrate: 8 simulation-unit neuron models (rate, lif, adex, izhikevich,
  compartment, two_soma, dendritic, hybrid) with delay ring-buffer and optional three-factor plasticity.
- RidgeHost & scheduled_fit: random-feature tanh + skip recurrent transition with [-8, 8] clipping.

Intentional extensions documented in research/PROVENANCE.md:
- RidgeHost supports both original scalar drive and multi-dimensional vector drive (d_in >= 1),
  optional separate output head, and state_dict()/load_state_dict() for immutable checkpointing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Lease:
    start: int
    stop: int
    parent: Optional[str]
    active: bool = True


class Bank:
    """Finite host state bank with hierarchical leases and immediate interruption."""

    def __init__(self, cells: int = 64, reserve: int = 8, max_depth: int = 3):
        if isinstance(cells, bool) or not isinstance(cells, int) or cells <= 0:
            raise ValueError("cells must be a positive integer")
        if isinstance(reserve, bool) or not isinstance(reserve, int) or not (0 <= reserve <= cells):
            raise ValueError("Invalid reservation")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("Invalid max_depth")
        self.state = np.zeros(cells, dtype=np.float64)
        self.reserve = reserve
        self.max_depth = max_depth
        self.leases: Dict[str, Lease] = {}

    def allocate(self, name: str, cells: int, parent: Optional[str] = None) -> Lease:
        if (
            not isinstance(name, str)
            or not name
            or name in self.leases
            or type(cells) is not int
            or cells <= 0
        ):
            raise ValueError("Invalid graft allocation")
        ancestor, depth = parent, 1
        while ancestor is not None:
            if ancestor not in self.leases:
                raise KeyError(f"Unknown parent lease: {ancestor}")
            depth += 1
            ancestor = self.leases[ancestor].parent
        if depth > self.max_depth:
            raise ValueError("Recursion limit exceeded")
        low, high = self.reserve, len(self.state)
        if parent is not None:
            low, high = self.leases[parent].start, self.leases[parent].stop
        siblings = sorted(
            (g.start, g.stop) for g in self.leases.values() if g.parent == parent
        )
        for start, stop in siblings + [(high, high)]:
            if start - low >= cells:
                lease = Lease(low, low + cells, parent)
                self.leases[name] = lease
                return lease
            low = stop
        raise MemoryError("Host state reservation exhausted")

    def view(self, name: str) -> np.ndarray:
        lease = self.leases[name]
        return self.state[lease.start : lease.stop]

    def native_view(self) -> np.ndarray:
        return self.state[: self.reserve]

    def enabled(self, name: Optional[str]) -> bool:
        cur = name
        while cur is not None:
            lease = self.leases[cur]
            if not lease.active:
                return False
            cur = lease.parent
        return True

    def suspend(self, name: str, paused: bool = True) -> None:
        self.leases[name].active = not paused

    def remove(self, name: str) -> None:
        for child in [n for n, g in self.leases.items() if g.parent == name]:
            self.remove(child)
        self.view(name).fill(0.0)
        del self.leases[name]


class EventConnectome:
    """Sparse event propagation for a discrete threshold connectome."""

    def __init__(
        self,
        size: int,
        edges: Sequence[Tuple[int, int, float, int]],
        threshold: float = 1.0,
        refractory: int = 1,
    ):
        if type(size) is not int or size < 0 or threshold <= 0 or type(refractory) is not int or refractory < 0:
            raise ValueError("Invalid event substrate")
        self.size = size
        self.threshold = float(threshold)
        self.refractory = refractory
        self.outgoing: Dict[int, List[Tuple[int, float, int]]] = defaultdict(list)
        for src, dst, weight, delay in edges:
            if not (
                0 <= src < size
                and 0 <= dst < size
                and type(delay) is int
                and delay >= 1
                and np.isfinite(weight)
            ):
                raise ValueError("Invalid edge")
            self.outgoing[src].append((dst, float(weight), delay))
        self.events: Dict[int, Dict[int, float]] = defaultdict(dict)
        self._times: List[int] = []
        self.available = np.zeros(size, dtype=int)
        self.clock = 0
        self.operations = 0

    def inject(self, time: int, node: int, value: float) -> None:
        if type(time) is not int or time < self.clock or not (0 <= node < self.size) or not np.isfinite(value):
            raise ValueError("Invalid event")
        if time not in self.events:
            heappush(self._times, time)
        pending = self.events[time]
        pending[node] = pending.get(node, 0.0) + float(value)

    def advance(self, until: int) -> List[Tuple[int, int]]:
        if type(until) is not int or until < self.clock:
            raise ValueError("Cannot reverse time")
        trace: List[Tuple[int, int]] = []
        while self._times:
            tick = self._times[0]
            if tick >= until:
                break
            heappop(self._times)
            pending = self.events.pop(tick)
            self.clock = tick
            for node, value in sorted(pending.items()):
                self.operations += 1
                if value >= self.threshold and tick >= self.available[node]:
                    self.available[node] = tick + 1 + self.refractory
                    trace.append((tick, node))
                    for dst, weight, delay in self.outgoing.get(node, ()):
                        self.inject(tick + delay, dst, weight)
                        self.operations += 1
        self.clock = until
        return trace


class SonapseCircuit:
    """Reference leaky rate circuit compatible with SONAPSE-RECURSION targets.Circuit."""

    def __init__(self, weights: np.ndarray, ports: np.ndarray):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.ports = np.asarray(ports, dtype=np.float64)
        self.size = int(self.weights.shape[0])
        if self.weights.shape != (self.size, self.size):
            raise ValueError("Expected square connectivity matrix")
        if self.ports.ndim == 1 and self.ports.shape != (self.size,):
            raise ValueError("Expected ports length matching circuit size")
        if self.ports.ndim == 2 and self.ports.shape[0] != self.size:
            raise ValueError("Expected ports first dimension matching circuit size")
        if not (np.isfinite(self.weights).all() and np.isfinite(self.ports).all()):
            raise ValueError("Non-finite circuit parameters")

    @classmethod
    def random(cls, size: int, rng: np.random.Generator, input_dim: int = 0) -> "SonapseCircuit":
        w = rng.normal(size=(size, size)) * (rng.random((size, size)) < 0.55)
        norm = float(np.linalg.norm(w))
        if norm > 0:
            w /= max(1.0, norm / 0.85)
        ports = (
            rng.uniform(0.3, 1.1, size)
            if input_dim == 0
            else rng.normal(0.0, 0.65, size=(size, input_dim))
        )
        return cls(w, ports)

    def step(self, state: np.ndarray, drive: float | np.ndarray) -> np.ndarray:
        drv = np.asarray(drive, dtype=np.float64)
        ext = self.ports * drv if self.ports.ndim == 1 else self.ports @ drv
        return 0.4 * state + 0.6 * np.tanh(self.weights @ state + ext)


class SonapseSubstrate:
    """Configurable biological/phenomenological substrate supporting 8 SONAPSE neuron models."""

    models = (
        "rate",
        "lif",
        "adex",
        "izhikevich",
        "compartment",
        "two_soma",
        "dendritic",
        "hybrid",
    )

    def __init__(
        self,
        graph: SonapseCircuit,
        model: str = "rate",
        delay: int = 1,
        plastic: bool = False,
    ):
        if model not in self.models or type(delay) is not int or delay < 1:
            raise ValueError("Unknown neuron model or nonpositive delay")
        self.model = model
        self.plastic = bool(plastic)
        self.weights = graph.weights.copy()
        self.ports = graph.ports.copy()
        n = graph.size
        self.size = n
        self.v = np.full(n, -65.0, dtype=np.float64) if model == "izhikevich" else np.zeros(n, dtype=np.float64)
        self.aux = 0.2 * self.v.copy()
        self.spikes = np.zeros(n, dtype=bool)
        self.cooldown = np.zeros(n, dtype=int)
        self.history = np.zeros((delay, n), dtype=np.float64)
        self.tick = 0
        self.energy = 0.0

    def reset(self) -> None:
        self.v = np.full(self.size, -65.0, dtype=np.float64) if self.model == "izhikevich" else np.zeros(self.size, dtype=np.float64)
        self.aux = 0.2 * self.v.copy()
        self.spikes.fill(False)
        self.cooldown.fill(0)
        self.history.fill(0.0)
        self.tick = 0
        self.energy = 0.0

    def step(self, drive: float | np.ndarray, modulation: float = 0.0) -> np.ndarray:
        drv = np.asarray(drive, dtype=np.float64)
        if not np.isfinite(drv).all() or not np.isfinite(modulation):
            raise ValueError("Non-finite stimulus")
        slot = self.tick % len(self.history)
        previous = self.history[slot].copy()
        ext = self.ports * drv if self.ports.ndim == 1 else self.ports @ drv
        current = self.weights @ previous + ext
        v = self.v
        model = self.model
        if model == "rate":
            self.v = 0.4 * v + 0.6 * np.tanh(current)
        elif model in ("compartment", "two_soma", "dendritic"):
            coupling = {"two_soma": 0.35, "compartment": 0.15, "dendritic": 0.22}[model]
            branch = np.tanh(2.0 * current) if model == "dendritic" else current
            self.aux += 0.18 * (branch - self.aux + coupling * (v - self.aux))
            self.v = v + 0.2 * (-v + coupling * (self.aux - v) + current)
        elif model == "izhikevich":
            self.v = v + 0.25 * (0.04 * v * v + 5.0 * v + 140.0 - self.aux + 10.0 * current)
            self.aux += 0.005 * (0.2 * v - self.aux)
        else:
            active = self.cooldown == 0
            self.cooldown = np.maximum(0, self.cooldown - 1)
            boost = (
                0.05 * np.exp(np.clip((v - 0.7) / 0.12, -20.0, 5.0))
                if model == "adex"
                else 0.0
            )
            self.v = np.where(active, 0.86 * v + current + boost - self.aux, 0.0)
            self.aux *= 0.94

        spiking = model in ("lif", "adex", "izhikevich", "hybrid")
        thresh = 30.0 if model == "izhikevich" else 1.0
        self.spikes = (self.v >= thresh) & spiking
        if spiking:
            self.v[self.spikes] = -65.0 if model == "izhikevich" else 0.0
            self.cooldown[self.spikes] = 2
            self.aux[self.spikes] += {"adex": 0.12, "izhikevich": 8.0}.get(model, 0.0)

        output = self.spikes.astype(np.float64) if spiking else self.v.copy()
        if model == "hybrid":
            output = output + 0.2 * np.tanh(self.v)

        if self.plastic:
            mod_clamped = float(np.clip(modulation, -1.0, 1.0))
            self.weights += 0.001 * mod_clamped * np.outer(output, previous)
            np.clip(self.weights, -2.0, 2.0, out=self.weights)

        self.history[slot] = output
        self.tick += 1
        self.energy += float(np.sum(np.abs(output)))
        return output


def ridge_solve(x: np.ndarray, y: np.ndarray, penalty: float = 1e-5) -> np.ndarray:
    """Closed-form L2-regularized linear readout solver."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    gram = x_arr.T @ x_arr + float(penalty) * np.eye(x_arr.shape[1], dtype=np.float64)
    return np.linalg.solve(gram, x_arr.T @ y_arr)


class RidgeHost:
    """Fixed-width nonlinear recurrent transition compatible with SONAPSE-RECURSION Host."""

    def __init__(
        self,
        size: int,
        width: int,
        rng: np.random.Generator,
        input_dim: int = 1,
        output_dim: Optional[int] = None,
        linear: bool = False,
        penalty: float = 1e-4,
        clip_bound: float = 8.0,
    ):
        if size < 1 or input_dim < 1 or width < 0:
            raise ValueError("Invalid RidgeHost dimensions")
        self.size = int(size)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim) if output_dim is not None else int(size)
        self.width = 0 if linear else int(width)
        self.linear = bool(linear)
        self.penalty = float(penalty)
        self.clip_bound = float(clip_bound)
        raw_dim = self.size + self.input_dim + 1
        scale = 0.8 / np.sqrt(max(1.0, raw_dim / 4.0))
        self.projection = rng.normal(0.0, scale, size=(raw_dim, self.width))
        self.readout: Optional[np.ndarray] = None
        self.output_head: Optional[np.ndarray] = None

    @property
    def num_parameters(self) -> int:
        total = int(self.projection.size)
        if self.readout is not None:
            total += int(self.readout.size)
        if self.output_head is not None:
            total += int(self.output_head.size)
        return total

    def _format_drive(self, state: np.ndarray, drive: float | np.ndarray) -> np.ndarray:
        drv = np.asarray(drive, dtype=np.float64)
        if state.ndim == 1:
            drv = drv.reshape(self.input_dim)
        else:
            if drv.ndim == 1 and self.input_dim == 1:
                drv = drv[:, None]
            drv = drv.reshape(*state.shape[:-1], self.input_dim)
        return drv

    def features(self, state: np.ndarray, drive: float | np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float64)
        d = self._format_drive(s, drive)
        ones = np.ones((*s.shape[:-1], 1), dtype=np.float64)
        raw = np.concatenate((s, d, ones), axis=-1)
        if self.width == 0:
            return raw
        return np.concatenate((raw, np.tanh(raw @ self.projection)), axis=-1)

    def fit(
        self,
        states: np.ndarray,
        drives: np.ndarray,
        following: np.ndarray,
        outputs: Optional[np.ndarray] = None,
    ) -> "RidgeHost":
        feats = self.features(states, drives)
        self.readout = ridge_solve(feats, following, penalty=self.penalty)
        if outputs is not None:
            next_feats = self.features(following, drives)
            self.output_head = ridge_solve(next_feats, outputs, penalty=self.penalty)
        return self

    def step(self, state: np.ndarray, drive: float | np.ndarray) -> np.ndarray:
        if self.readout is None:
            raise RuntimeError("RidgeHost has not been fitted")
        nxt = self.features(state, drive) @ self.readout
        return np.clip(nxt, -self.clip_bound, self.clip_bound)

    def predict_output(self, next_state: np.ndarray, drive: float | np.ndarray) -> np.ndarray:
        if self.output_head is None:
            return next_state
        return self.features(next_state, drive) @ self.output_head

    def rollout(
        self,
        inputs: np.ndarray,
        initial: np.ndarray,
        perturb: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        state = np.array(initial, dtype=np.float64, copy=True)
        states_trace = []
        outputs_trace = []
        for tick, drive in enumerate(inputs):
            state = self.step(state, drive)
            if perturb is not None:
                state = np.clip(state + perturb[tick], -self.clip_bound, self.clip_bound)
            states_trace.append(state.copy())
            outputs_trace.append(self.predict_output(state, drive))
        return np.asarray(states_trace), np.asarray(outputs_trace)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "width": self.width,
            "linear": self.linear,
            "penalty": self.penalty,
            "clip_bound": self.clip_bound,
            "projection": self.projection.copy(),
            "readout": None if self.readout is None else self.readout.copy(),
            "output_head": None if self.output_head is None else self.output_head.copy(),
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.projection = np.array(sd["projection"], dtype=np.float64, copy=True)
        self.readout = None if sd["readout"] is None else np.array(sd["readout"], dtype=np.float64, copy=True)
        self.output_head = None if sd["output_head"] is None else np.array(sd["output_head"], dtype=np.float64, copy=True)


def scheduled_fit(
    host: RidgeHost,
    states: np.ndarray,
    drives: np.ndarray,
    following: np.ndarray,
    rng: np.random.Generator,
    outputs: Optional[np.ndarray] = None,
    teacher_prob: float = 0.5,
    rounds: int = 2,
) -> RidgeHost:
    """DAgger / scheduled-sampling refit mixing teacher states and student rollout contexts."""
    for r in range(rounds):
        p_teach = teacher_prob * (0.65 ** r)
        contexts = []
        for start_seq, drive_seq in zip(states, drives):
            ctx = start_seq[0].copy()
            for t_idx, (teacher_s, drv) in enumerate(zip(start_seq, drive_seq)):
                if t_idx == 0 or rng.random() < p_teach:
                    ctx = teacher_s.copy()
                contexts.append(ctx.copy())
                ctx = host.step(ctx, drv)
        ctx_arr = np.asarray(contexts, dtype=np.float64)
        drv_flat = drives.reshape(-1, host.input_dim)
        fol_flat = following.reshape(-1, host.size)
        # Mix original clean transitions with student-visited transitions for stability
        all_states = np.concatenate([states.reshape(-1, host.size), ctx_arr], axis=0)
        all_drives = np.concatenate([drv_flat, drv_flat], axis=0)
        all_next = np.concatenate([fol_flat, fol_flat], axis=0)
        all_out = None
        if outputs is not None:
            out_flat = outputs.reshape(-1, outputs.shape[-1])
            all_out = np.concatenate([out_flat, out_flat], axis=0)
        host.fit(all_states, all_drives, all_next, outputs=all_out)
    return host
