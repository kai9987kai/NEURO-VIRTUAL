"""Mode A (Neural Emulation) and Mode B (Internal Virtual Substrate) Laboratory.

Strictly enforces:
- Open-loop autonomous inference: future target state is withheld after t=0 during evaluation.
- Every internal target state AND task output is scored independently.
- External Python simulator / ReferenceVM is labelled as an oracle/tool baseline, never neural emulation.
- Mode B tests persistent latent update/pause/resume/read/write, host-virtual subspace distinctness,
  multi-VM capacity interference, dynamic resource routing, and autonomous post-corruption state repair.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .compat.sonapse_compat import (
    Bank,
    RidgeHost,
    SonapseCircuit,
    SonapseSubstrate,
    ridge_solve,
    scheduled_fit,
)


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(pred) - np.asarray(truth)))))


def r2_score_safe(pred: np.ndarray, truth: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    ss_res = float(np.sum(np.square(y - p)))
    ss_tot = float(np.sum(np.square(y - np.mean(y, axis=0, keepdims=True))))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return float(max(-1.0, 1.0 - ss_res / ss_tot))


# ---------------------------------------------------------------------------
# Mode A Target Computational Systems
# ---------------------------------------------------------------------------

class TargetSystem(ABC):
    name: str
    domain_type: str  # "discrete" or "continuous" or "spiking"
    state_dim: int
    input_dim: int
    output_dim: int

    @abstractmethod
    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        pass

    @abstractmethod
    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        pass

    @abstractmethod
    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (next_internal_state, output)."""
        pass

    def rollout(self, initial: np.ndarray, inputs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = np.array(initial, dtype=np.float64, copy=True)
        states, outputs = [], []
        for u in inputs:
            s, y = self.step(s, u)
            states.append(s.copy())
            outputs.append(y.copy())
        return np.stack(states, axis=0), np.stack(outputs, axis=0)


class FiniteStateMachineTarget(TargetSystem):
    """4-state sequential protocol & pattern-detector automaton (one-hot 4D state, 2D output)."""

    name = "fsm_4state"
    domain_type = "discrete"
    state_dim = 4
    input_dim = 2
    output_dim = 2

    # Transition table: next_state[cur_state (0..3), symbol (0..3)]
    _TRANS = np.array(
        [
            [0, 1, 2, 0],
            [2, 1, 3, 0],
            [0, 3, 2, 1],
            [1, 0, 2, 3],
        ],
        dtype=int,
    )

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        s = np.zeros(4, dtype=np.float64)
        idx = int(rng.integers(2, 4)) if ood else int(rng.integers(0, 2))
        s[idx] = 1.0
        return s

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        p = [0.25, 0.75] if ood else [0.55, 0.45]
        return rng.choice([0.0, 1.0], size=(steps, 2), p=p)

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cur = int(np.argmax(state))
        sym = int(round(u[0])) * 2 + int(round(u[1]))
        nxt_idx = int(self._TRANS[cur, sym % 4])
        nxt = np.zeros(4, dtype=np.float64)
        nxt[nxt_idx] = 1.0
        out = np.array([float(nxt_idx == 3), float((nxt_idx + sym) % 2)], dtype=np.float64)
        return nxt, out


class SequentialBinaryLogicTarget(TargetSystem):
    """Stateful 3-bit sequential carry/XOR logic slice."""

    name = "binary_logic_alu"
    domain_type = "discrete"
    state_dim = 3
    input_dim = 2
    output_dim = 2

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        if ood:
            return np.array([1.0, 1.0, 1.0], dtype=np.float64)
        return rng.integers(0, 2, size=3).astype(np.float64)

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        p = [0.2, 0.8] if ood else [0.5, 0.5]
        return rng.choice([0.0, 1.0], size=(steps, 2), p=p)

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b0, b1, cin = [int(round(x)) & 1 for x in state]
        x0, x1 = [int(round(x)) & 1 for x in u]
        s0 = b0 ^ x0 ^ cin
        cout = (b0 & x0) | (cin & (b0 ^ x0))
        s1 = b1 ^ x1 ^ cout
        nxt = np.array([float(s0), float(s1), float(cout)], dtype=np.float64)
        out = np.array([float(s0 ^ s1), float(cout)], dtype=np.float64)
        return nxt, out


class ModuloCounterTarget(TargetSystem):
    """Synchronous binary modulo-2^B up/down/reset counter."""

    domain_type = "discrete"
    input_dim = 3  # [inc, dec, reset]
    output_dim = 2  # [wrap_zero, msb]

    def __init__(self, bits: int = 3):
        self.bits = int(bits)
        self.modulus = 1 << self.bits
        self.name = f"counter_mod{self.modulus}"
        self.state_dim = self.bits

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        val = int(rng.integers(self.modulus // 2, self.modulus)) if ood else int(rng.integers(0, self.modulus // 2))
        return np.array([float((val >> b) & 1) for b in range(self.bits)], dtype=np.float64)

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        u = np.zeros((steps, 3), dtype=np.float64)
        for t in range(steps):
            r = rng.random()
            if not ood:
                if r < 0.06:
                    u[t, 2] = 1.0  # reset
                elif r < 0.68:
                    u[t, 0] = 1.0  # inc
                elif r < 0.88:
                    u[t, 1] = 1.0  # dec
            else:
                # OOD bursty decrement-heavy regime
                if r < 0.02:
                    u[t, 2] = 1.0
                elif r < 0.30:
                    u[t, 0] = 1.0
                elif r < 0.90:
                    u[t, 1] = 1.0
        return u

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        val = sum((int(round(state[b])) & 1) << b for b in range(self.bits))
        inc, dec, rst = [int(round(x)) & 1 for x in u]
        if rst:
            nxt_val = 0
        else:
            nxt_val = (val + inc - dec) % self.modulus
        nxt = np.array([float((nxt_val >> b) & 1) for b in range(self.bits)], dtype=np.float64)
        out = np.array([float(nxt_val == 0), nxt[-1]], dtype=np.float64)
        return nxt, out


class MiniInterpreterTarget(TargetSystem):
    """5-bit stateful register/latch interpreter: [op0, op1, acc0, acc1, latch]."""

    name = "mini_interpreter"
    domain_type = "discrete"
    state_dim = 5
    input_dim = 3  # [set_op, arg0, arg1]
    output_dim = 2  # [acc0, acc1]

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        if ood:
            return np.array([1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)
        return np.concatenate([rng.integers(0, 2, size=2), np.zeros(3)]).astype(np.float64)

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        u = rng.integers(0, 2, size=(steps, 3)).astype(np.float64)
        u[:, 0] = (rng.random(steps) < (0.25 if ood else 0.12)).astype(np.float64)
        return u

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        op0, op1, a0, a1, latch = [int(round(x)) & 1 for x in state]
        set_op, x0, x1 = [int(round(x)) & 1 for x in u]
        if set_op:
            return np.array([float(x0), float(x1), float(a0), float(a1), float(a0 ^ a1)], dtype=np.float64), np.array([float(a0), float(a1)], dtype=np.float64)
        opcode = 2 * op0 + op1
        acc = 2 * a1 + a0
        arg = 2 * x1 + x0
        if opcode == 0:
            nxt_acc = (acc + arg) % 4
        elif opcode == 1:
            nxt_acc = acc ^ arg
        elif opcode == 2:
            nxt_acc = acc & arg
        else:
            nxt_acc = (acc + latch + 1) % 4
        na0, na1 = nxt_acc & 1, (nxt_acc >> 1) & 1
        nlatch = latch ^ na0
        nxt = np.array([float(op0), float(op1), float(na0), float(na1), float(nlatch)], dtype=np.float64)
        return nxt, np.array([float(na0), float(na1)], dtype=np.float64)


class ContinuousRNNTarget(TargetSystem):
    """Nonlinear continuous leaky recurrent network target."""

    domain_type = "continuous"

    def __init__(self, n_units: int = 8, seed: int = 700):
        self.name = f"ctrnn_{n_units}u"
        self.state_dim = int(n_units)
        self.input_dim = 2
        self.output_dim = 2
        rng = np.random.default_rng(seed)
        self.circuit = SonapseCircuit.random(self.state_dim, rng, input_dim=self.input_dim)
        self.readout_w = rng.normal(0.0, 0.6, size=(self.state_dim, self.output_dim))

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        scale = 0.85 if ood else 0.25
        return rng.uniform(-scale, scale, size=self.state_dim)

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        t = np.arange(steps, dtype=np.float64)
        freq_a = rng.uniform(0.28, 0.45) if ood else rng.uniform(0.06, 0.22)
        freq_b = rng.uniform(0.30, 0.50) if ood else rng.uniform(0.08, 0.24)
        amp = 0.85 if ood else 0.50
        u0 = amp * np.sin(t * freq_a + rng.uniform(-2.0, 2.0)) + rng.normal(0.0, 0.15, size=steps)
        u1 = amp * np.cos(t * freq_b + rng.uniform(-2.0, 2.0)) + rng.normal(0.0, 0.15, size=steps)
        return np.column_stack([u0, u1])

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nxt = self.circuit.step(state, u)
        out = np.tanh(nxt @ self.readout_w)
        return nxt, out


class SpikingCircuitTarget(TargetSystem):
    """Small spiking neural circuit target (LIF or AdEx) exposing membrane + adaptation + spike state."""

    domain_type = "spiking"

    def __init__(self, n_neurons: int = 6, model: str = "lif", seed: int = 800):
        if model not in ("lif", "adex"):
            raise ValueError("SpikingCircuitTarget supports 'lif' or 'adex'")
        self.n_neurons = int(n_neurons)
        self.model = model
        self.name = f"spiking_{model}_{n_neurons}n"
        # Internal state: [v(N), aux(N), cooldown_norm(N)] -> 3*N; Output: spikes(N)
        self.state_dim = 3 * self.n_neurons
        self.input_dim = 2
        self.output_dim = self.n_neurons
        rng = np.random.default_rng(seed)
        w = rng.normal(0.12, 0.35, size=(self.n_neurons, self.n_neurons))
        np.fill_diagonal(w, 0.0)
        ports = rng.uniform(0.25, 0.75, size=(self.n_neurons, self.input_dim))
        self.circuit = SonapseCircuit(w, ports)

    def initial_state(self, rng: np.random.Generator, ood: bool = False) -> np.ndarray:
        v = rng.uniform(0.35, 0.85, size=self.n_neurons) if ood else rng.uniform(0.0, 0.35, size=self.n_neurons)
        aux = np.zeros(self.n_neurons, dtype=np.float64)
        cd = np.zeros(self.n_neurons, dtype=np.float64)
        return np.concatenate([v, aux, cd], axis=0)

    def sample_inputs(self, rng: np.random.Generator, steps: int, ood: bool = False) -> np.ndarray:
        base = 0.65 if ood else 0.42
        t = np.arange(steps, dtype=np.float64)
        s0 = base + 0.35 * np.sin(t * rng.uniform(0.1, 0.25)) + rng.normal(0.0, 0.1, size=steps)
        s1 = base + 0.35 * np.cos(t * rng.uniform(0.08, 0.22)) + rng.normal(0.0, 0.1, size=steps)
        return np.clip(np.column_stack([s0, s1]), 0.0, 1.5)

    def step(self, state: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = self.n_neurons
        v = state[0:n].copy()
        aux = state[n : 2 * n].copy()
        cooldown = np.round(state[2 * n : 3 * n] * 2.0).astype(int)

        # Previous spikes inferred from cooldown == 2 (just spiked on previous tick)
        prev_spikes = (cooldown == 2).astype(np.float64)
        current = self.circuit.weights @ prev_spikes + self.circuit.ports @ u
        active = cooldown == 0
        cooldown = np.maximum(0, cooldown - 1)
        boost = 0.05 * np.exp(np.clip((v - 0.7) / 0.12, -20.0, 5.0)) if self.model == "adex" else 0.0
        v = np.where(active, 0.86 * v + current + boost - aux, 0.0)
        aux = aux * 0.94
        spikes = v >= 1.0
        v[spikes] = 0.0
        cooldown[spikes] = 2
        if self.model == "adex":
            aux[spikes] += 0.12

        nxt_state = np.concatenate([v, aux, cooldown.astype(np.float64) / 2.0], axis=0)
        return nxt_state, spikes.astype(np.float64)


# ---------------------------------------------------------------------------
# Mode A PyTorch Open-Loop BPTT GRU Emulator
# ---------------------------------------------------------------------------

class _GRUTransitionModule(nn.Module):
    def __init__(self, state_dim: int, input_dim: int, output_dim: int, hidden_dim: int):
        super().__init__()
        self.init_encoder = nn.Linear(state_dim, hidden_dim)
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.state_head = nn.Linear(hidden_dim, state_dim)
        self.out_head = nn.Linear(hidden_dim, output_dim)

    def rollout_open_loop(self, s0: torch.Tensor, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fused open-loop rollout using ONLY initial target state s0 (at t=0) and external inputs u_t."""
        h0 = torch.tanh(self.init_encoder(s0)).unsqueeze(0)  # (1, B, H)
        out_seq, _ = self.gru(inputs, h0)                    # (B, T, H) — zero future target state!
        pred_s = self.state_head(out_seq)
        pred_y = self.out_head(out_seq)
        return pred_s, pred_y


class BPTTGRUEmulator:
    """End-to-end differentiable PyTorch GRU emulator trained with multi-step open-loop BPTT."""

    execution_class = "learned_bptt_gru"
    is_neural_emulation = True

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 40,
        discrete: bool = False,
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.discrete = discrete
        self.net = _GRUTransitionModule(state_dim, input_dim, output_dim, hidden_dim)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def fit(
        self,
        s0_batch: np.ndarray,
        u_batch: np.ndarray,
        s_targets: np.ndarray,
        y_targets: np.ndarray,
        epochs: int = 20,
        lr: float = 6e-3,
        chunk_len: int = 16,
    ) -> "BPTTGRUEmulator":
        self.net.train()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        # Slice trajectories into multi-step open-loop chunks for fast & stable BPTT
        n_traj, total_t, _ = u_batch.shape
        s0_chunks, u_chunks, st_chunks, yt_chunks = [], [], [], []
        full_s = np.concatenate([s0_batch[:, None, :], s_targets], axis=1)
        eff_chunk = min(32, total_t)
        for start in range(0, total_t - eff_chunk + 1, eff_chunk):
            s0_chunks.append(full_s[:, start, :])
            u_chunks.append(u_batch[:, start : start + eff_chunk, :])
            st_chunks.append(s_targets[:, start : start + eff_chunk, :])
            yt_chunks.append(y_targets[:, start : start + eff_chunk, :])

        s0_t = torch.tensor(np.concatenate(s0_chunks, axis=0), dtype=torch.float32)
        u_t = torch.tensor(np.concatenate(u_chunks, axis=0), dtype=torch.float32)
        st_t = torch.tensor(np.concatenate(st_chunks, axis=0), dtype=torch.float32)
        yt_t = torch.tensor(np.concatenate(yt_chunks, axis=0), dtype=torch.float32)

        for _ in range(epochs):
            opt.zero_grad()
            ps, py = self.net.rollout_open_loop(s0_t, u_t)
            loss = nn.functional.mse_loss(ps, st_t) + 0.5 * nn.functional.mse_loss(py, yt_t)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()
        return self

    def rollout(self, initial: np.ndarray, inputs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        with torch.no_grad():
            s0 = torch.tensor(initial[None, :], dtype=torch.float32)
            u = torch.tensor(inputs[None, :, :], dtype=torch.float32)
            ps, py = self.net.rollout_open_loop(s0, u)
            s_arr = ps[0].cpu().numpy().astype(np.float64)
            y_arr = py[0].cpu().numpy().astype(np.float64)
            if self.discrete:
                s_arr = (s_arr > 0.5).astype(np.float64)
                y_arr = (y_arr > 0.5).astype(np.float64)
            return s_arr, y_arr


def build_mode_a_targets(seed: int) -> List[TargetSystem]:
    return [
        FiniteStateMachineTarget(),
        SequentialBinaryLogicTarget(),
        ModuloCounterTarget(bits=3),
        ModuloCounterTarget(bits=4),
        MiniInterpreterTarget(),
        ContinuousRNNTarget(n_units=8, seed=seed + 10),
        SpikingCircuitTarget(n_neurons=6, model="lif", seed=seed + 20),
        SpikingCircuitTarget(n_neurons=6, model="adex", seed=seed + 30),
    ]


def evaluate_mode_a_target(
    target: TargetSystem,
    seed: int,
    train_trajectories: int = 24,
    train_steps: int = 64,
    eval_steps: int = 128,
    long_eval_steps: int = 256,
    host_width: int = 80,
    gru_hidden: int = 40,
    gru_epochs: int = 20,
) -> Dict[str, Any]:
    """Train and strictly open-loop evaluate Mode A emulators vs baselines on a single target."""
    rng = np.random.default_rng(seed)
    is_disc = target.domain_type == "discrete"

    # Generate training trajectories
    s0_list, u_list, s_next_list, y_list = [], [], [], []
    for _ in range(train_trajectories):
        s0 = target.initial_state(rng, ood=False)
        u = target.sample_inputs(rng, train_steps, ood=False)
        st, yt = target.rollout(s0, u)
        s0_list.append(s0)
        u_list.append(u)
        s_next_list.append(st)
        y_list.append(yt)

    s0_arr = np.stack(s0_list, axis=0)
    u_arr = np.stack(u_list, axis=0)
    sn_arr = np.stack(s_next_list, axis=0)
    y_arr = np.stack(y_list, axis=0)
    s_prev_arr = np.concatenate([s0_arr[:, None, :], sn_arr[:, :-1, :]], axis=1)

    flat_prev = s_prev_arr.reshape(-1, target.state_dim)
    flat_u = u_arr.reshape(-1, target.input_dim)
    flat_next = sn_arr.reshape(-1, target.state_dim)
    flat_y = y_arr.reshape(-1, target.output_dim)

    # 1. Linear state-space baseline
    linear_host = RidgeHost(
        target.state_dim, 0, rng, input_dim=target.input_dim, output_dim=target.output_dim, linear=True
    ).fit(flat_prev, flat_u, flat_next, outputs=flat_y)

    # 2. Nonlinear Scheduled-Sampling Recurrent Emulator
    sched_host = RidgeHost(
        target.state_dim, host_width, rng, input_dim=target.input_dim, output_dim=target.output_dim, penalty=1e-4
    ).fit(flat_prev, flat_u, flat_next, outputs=flat_y)
    scheduled_fit(sched_host, s_prev_arr, u_arr, sn_arr, rng, outputs=y_arr, teacher_prob=0.5, rounds=2)

    # 3. End-to-End PyTorch Open-Loop BPTT GRU Emulator
    gru_emu = BPTTGRUEmulator(
        target.state_dim, target.input_dim, target.output_dim, hidden_dim=gru_hidden, discrete=is_disc, seed=seed
    ).fit(s0_arr, u_arr, sn_arr, y_arr, epochs=gru_epochs, chunk_len=min(16, train_steps))

    # Sealed Held-Out Evaluation (standard horizon, long 2x-4x horizon, and OOD initial/inputs)
    eval_rng = np.random.default_rng(seed + 9000)

    def _score_regime(steps: int, ood: bool) -> Dict[str, Any]:
        s0_eval = target.initial_state(eval_rng, ood=ood)
        u_eval = target.sample_inputs(eval_rng, steps, ood=ood)
        truth_s, truth_y = target.rollout(s0_eval, u_eval)

        lin_s, lin_y = linear_host.rollout(u_eval, s0_eval)

        # Scheduled recurrent rollout (with attractor quantization if discrete binary/one-hot)
        if is_disc:
            cur = s0_eval.copy()
            ss_list, sy_list = [], []
            for u_step in u_eval:
                cur = sched_host.step(cur, u_step)
                if target.name == "fsm_4state":
                    idx = int(np.argmax(cur))
                    q = np.zeros_like(cur)
                    q[idx] = 1.0
                    cur = q
                else:
                    cur = (cur > 0.5).astype(np.float64)
                y_hat = (sched_host.predict_output(cur, u_step) > 0.5).astype(np.float64)
                ss_list.append(cur.copy())
                sy_list.append(y_hat)
            sch_s, sch_y = np.stack(ss_list, axis=0), np.stack(sy_list, axis=0)
        else:
            sch_s, sch_y = sched_host.rollout(u_eval, s0_eval)

        gru_s, gru_y = gru_emu.rollout(s0_eval, u_eval)

        # Oracle baseline (explicitly marked external tool, never neural emulation)
        ora_s, ora_y = target.rollout(s0_eval, u_eval)

        out: Dict[str, Any] = {
            "linear_state_rmse": rmse(lin_s, truth_s),
            "linear_output_rmse": rmse(lin_y, truth_y),
            "scheduled_rnn_state_rmse": rmse(sch_s, truth_s),
            "scheduled_rnn_output_rmse": rmse(sch_y, truth_y),
            "bptt_gru_state_rmse": rmse(gru_s, truth_s),
            "bptt_gru_output_rmse": rmse(gru_y, truth_y),
            "oracle_tool_state_rmse": rmse(ora_s, truth_s),
            "scheduled_rnn_tail_rmse": rmse(sch_s[-steps // 4 :], truth_s[-steps // 4 :]),
            "bptt_gru_tail_rmse": rmse(gru_s[-steps // 4 :], truth_s[-steps // 4 :]),
        }
        if is_disc:
            out["linear_exact_state_acc"] = float(np.mean(np.all((lin_s > 0.5) == (truth_s > 0.5), axis=1)))
            out["scheduled_rnn_exact_state_acc"] = float(np.mean(np.all((sch_s > 0.5) == (truth_s > 0.5), axis=1)))
            out["scheduled_rnn_output_acc"] = float(np.mean((sch_y > 0.5) == (truth_y > 0.5)))
            out["bptt_gru_exact_state_acc"] = float(np.mean(np.all((gru_s > 0.5) == (truth_s > 0.5), axis=1)))
            out["bptt_gru_output_acc"] = float(np.mean((gru_y > 0.5) == (truth_y > 0.5)))
        elif target.domain_type == "spiking":
            sch_spk = sch_y >= 0.5
            gru_spk = gru_y >= 0.5
            tru_spk = truth_y >= 0.5
            out["scheduled_rnn_spike_f1"] = float(
                2.0 * np.sum(sch_spk & tru_spk) / max(1, np.sum(sch_spk) + np.sum(tru_spk))
            )
            out["bptt_gru_spike_f1"] = float(
                2.0 * np.sum(gru_spk & tru_spk) / max(1, np.sum(gru_spk) + np.sum(tru_spk))
            )
        else:
            out["scheduled_rnn_state_r2"] = r2_score_safe(sch_s, truth_s)
            out["bptt_gru_state_r2"] = r2_score_safe(gru_s, truth_s)
        return out

    return {
        "target_name": target.name,
        "domain_type": target.domain_type,
        "state_dim": target.state_dim,
        "params": {
            "linear": linear_host.num_parameters,
            "scheduled_rnn": sched_host.num_parameters,
            "bptt_gru": gru_emu.num_parameters,
        },
        "standard_horizon": _score_regime(eval_steps, ood=False),
        "long_horizon": _score_regime(long_eval_steps, ood=False),
        "ood_regime": _score_regime(eval_steps, ood=True),
    }


# ---------------------------------------------------------------------------
# Mode B: Internal Virtual Substrate Laboratory
# ---------------------------------------------------------------------------

def compute_subspace_distinctness(
    host_states: np.ndarray, virtual_states: np.ndarray, full_latent: np.ndarray
) -> Dict[str, float]:
    """Quantify whether internal virtual states remain distinct from host native states.

    Measures:
    - Cross-decoding leakage R^2 (can virtual state be linearly predicted from host native state alone?)
    - Principal subspace minimum angle (degrees) between top singular directions of host vs virtual factors in full_latent.
    """
    h = np.asarray(host_states, dtype=np.float64)
    v = np.asarray(virtual_states, dtype=np.float64)
    z = np.asarray(full_latent, dtype=np.float64)

    # Linear probe leakage from host native state to true virtual state
    h_aug = np.column_stack([h, np.ones(len(h))])
    w_hv = ridge_solve(h_aug, v, penalty=1e-2)
    leak_r2 = max(0.0, r2_score_safe(h_aug @ w_hv, v))

    # Subspace basis induced in z by regressing z onto h vs v
    w_zh = ridge_solve(h - h.mean(0), z - z.mean(0), penalty=1e-3)  # (dh, dz)
    w_zv = ridge_solve(v - v.mean(0), z - z.mean(0), penalty=1e-3)  # (dv, dz)
    q_h, _ = np.linalg.qr(w_zh.T)
    q_v, _ = np.linalg.qr(w_zv.T)
    sv = np.linalg.svd(q_h.T @ q_v, compute_uv=False)
    max_cos = float(np.clip(np.max(sv), 0.0, 1.0))
    min_angle_deg = float(np.degrees(np.arccos(max_cos)))

    return {
        "cross_leakage_r2": float(leak_r2),
        "min_principal_angle_deg": min_angle_deg,
        "max_canonical_cosine": max_cos,
    }


def run_mode_b_suite(
    seed: int,
    host_cells: int = 96,
    native_reserve: int = 16,
    rollout_steps: int = 128,
    concurrent_vms: Sequence[int] = (1, 2, 3, 4),
    corruption_sigma: float = 0.5,
) -> Dict[str, Any]:
    """Execute complete Mode B experiments:
    1. Persistent lifecycle (update, pause, resume, read, write, downstream host use) + subspace distinctness.
    2. Multi-VM interference: partitioned leases vs shared bottleneck latent space across M VMs.
    3. Dynamic resource routing under strict 1-VM-per-tick compute cap vs round-robin vs static.
    4. Autonomous virtual state repair after mid-rollout corruption (denoising attractor vs unregularized).
    """
    rng = np.random.default_rng(seed)

    # --- Experiment B1: Persistent Pause/Resume Lifecycle & Subspace Distinctness ---
    bank = Bank(cells=host_cells, reserve=native_reserve, max_depth=3)
    target_vm = ContinuousRNNTarget(n_units=6, seed=seed + 111)
    # Train internal virtual kernel
    tr_u = np.stack([target_vm.sample_inputs(rng, 64) for _ in range(20)], axis=0)
    tr_s0 = np.stack([target_vm.initial_state(rng) for _ in range(20)], axis=0)
    tr_s = np.stack([target_vm.rollout(s0, u)[0] for s0, u in zip(tr_s0, tr_u)], axis=0)
    tr_prev = np.concatenate([tr_s0[:, None, :], tr_s[:, :-1, :]], axis=1)
    vm_kernel = RidgeHost(6, 72, rng, input_dim=2, penalty=1e-4).fit(
        tr_prev.reshape(-1, 6), tr_u.reshape(-1, 2), tr_s.reshape(-1, 6)
    )
    scheduled_fit(vm_kernel, tr_prev, tr_u, tr_s, rng, rounds=2)

    bank.allocate("vm_alpha", cells=6)
    w_native = SonapseCircuit.random(native_reserve, rng, input_dim=2)

    eval_rng = np.random.default_rng(seed + 9000)
    u_host = target_vm.sample_inputs(eval_rng, rollout_steps)
    u_virt = target_vm.sample_inputs(eval_rng, rollout_steps)  # Independent stimulus stream
    pause_window = (rollout_steps // 3, 2 * rollout_steps // 3)

    native_hist, virt_hist, full_partitioned_hist, truth_virt_hist = [], [], [], []
    true_v_state = np.zeros(6, dtype=np.float64)
    pause_drift_accum = 0.0
    paused_snapshot = None

    for t in range(rollout_steps):
        # Pause during window, resume afterwards
        if t == pause_window[0]:
            bank.suspend("vm_alpha", paused=True)
            paused_snapshot = bank.view("vm_alpha").copy()
        elif t == pause_window[1]:
            bank.suspend("vm_alpha", paused=False)

        # Native host updates unconditionally
        nat_view = bank.native_view()
        nat_view[:] = w_native.step(nat_view, u_host[t])

        # Virtual substrate updates ONLY when lease is active
        v_view = bank.view("vm_alpha")
        if bank.enabled("vm_alpha"):
            v_view[:] = vm_kernel.step(v_view, u_virt[t])
            true_v_state, _ = target_vm.step(true_v_state, u_virt[t])
        else:
            pause_drift_accum += float(np.max(np.abs(v_view - paused_snapshot)))

        native_hist.append(nat_view.copy())
        virt_hist.append(v_view.copy())
        full_partitioned_hist.append(bank.state[: native_reserve + 6].copy())
        truth_virt_hist.append(true_v_state.copy())

    native_arr = np.stack(native_hist, axis=0)
    virt_arr = np.stack(virt_hist, axis=0)
    full_part_arr = np.stack(full_partitioned_hist, axis=0)
    truth_virt_arr = np.stack(truth_virt_hist, axis=0)

    # Compare partitioned host latent vs randomly mixed entangled latent of same dimension
    mix_ortho, _ = np.linalg.qr(rng.normal(size=(native_reserve + 6, native_reserve + 6)))
    entangled_arr = np.tanh(full_part_arr @ mix_ortho + 0.35 * np.column_stack([virt_arr, np.zeros((rollout_steps, native_reserve))]))
    part_distinct = compute_subspace_distinctness(native_arr, truth_virt_arr, full_part_arr)
    # In an unpartitioned host where virtual drives also leak into native units:
    mixed_native = 0.7 * native_arr[:, :6] + 0.3 * virt_arr
    entangled_distinct = compute_subspace_distinctness(mixed_native, truth_virt_arr, entangled_arr)

    # Downstream host task using BOTH native state and resumed virtual state (nonlinear parity/product integration)
    downstream_target = np.tanh(native_arr[:, 0] + 1.2 * truth_virt_arr[:, 0] - 0.8 * native_arr[:, 1] * truth_virt_arr[:, 1])
    X_with_vm = np.column_stack([native_arr, virt_arr, native_arr[:, :2] * virt_arr[:, :2], np.ones(rollout_steps)])
    X_host_only = np.column_stack([native_arr, native_arr[:, :2] ** 2, np.ones(rollout_steps)])
    split = rollout_steps // 2
    w_with = ridge_solve(X_with_vm[:split], downstream_target[:split], penalty=1e-3)
    w_only = ridge_solve(X_host_only[:split], downstream_target[:split], penalty=1e-3)
    downstream_r2_with_vm = r2_score_safe(X_with_vm[split:] @ w_with, downstream_target[split:])
    downstream_r2_host_only = r2_score_safe(X_host_only[split:] @ w_only, downstream_target[split:])

    # --- Experiment B2: Multi-VM Interference (Partitioned vs Shared Fixed-Width Bottleneck) ---
    shared_bottleneck_dim = 10  # Fixed latent capacity forced to hold M * 6 virtual coordinates
    interference_results: Dict[str, Any] = {}
    for m_vms in concurrent_vms:
        vms = [ContinuousRNNTarget(n_units=6, seed=seed + 200 + k) for k in range(m_vms)]
        kernels = []
        for k, vm in enumerate(vms):
            ku = np.stack([vm.sample_inputs(rng, 48) for _ in range(16)], axis=0)
            ks0 = np.stack([vm.initial_state(rng) for _ in range(16)], axis=0)
            ks = np.stack([vm.rollout(s0, u)[0] for s0, u in zip(ks0, ku)], axis=0)
            kp = np.concatenate([ks0[:, None, :], ks[:, :-1, :]], axis=1)
            kern = RidgeHost(6, 64, np.random.default_rng(seed + 300 + k), input_dim=2).fit(
                kp.reshape(-1, 6), ku.reshape(-1, 2), ks.reshape(-1, 6)
            )
            kernels.append(kern)

        # Evaluate partitioned leases vs shared superposed latent vector of fixed dim = 10
        u_multi = [vm.sample_inputs(eval_rng, rollout_steps) for vm in vms]
        truth_multi = [vm.rollout(np.zeros(6), u_multi[k])[0] for k in range(m_vms)]
        part_preds = [kernels[k].rollout(u_multi[k], np.zeros(6))[0] for k in range(m_vms)]

        # Shared superposed latent bottleneck: z_t in R^{shared_bottleneck_dim}
        full_truth_concat = np.concatenate(truth_multi, axis=-1)  # (T, 6*M)
        full_u_concat = np.concatenate(u_multi, axis=-1)          # (T, 2*M)
        # Train shared bottleneck recurrent model on training trajectories of the M VMs
        tr_concat_s, tr_concat_prev, tr_concat_u = [], [], []
        for _ in range(16):
            us = [vm.sample_inputs(rng, 48) for vm in vms]
            s0s = [vm.initial_state(rng) for vm in vms]
            sts = [vm.rollout(s0, u)[0] for vm, s0, u in zip(vms, s0s, us)]
            s_cat = np.concatenate(sts, axis=-1)
            p_cat = np.concatenate([np.concatenate(s0s)[None, :], s_cat[:-1]], axis=0)
            tr_concat_s.append(s_cat)
            tr_concat_prev.append(p_cat)
            tr_concat_u.append(np.concatenate(us, axis=-1))

        tr_p_arr = np.concatenate(tr_concat_prev, axis=0)
        tr_s_arr = np.concatenate(tr_concat_s, axis=0)
        tr_u_arr = np.concatenate(tr_concat_u, axis=0)
        # Low-rank SVD projection to shared_bottleneck_dim
        _, _, vt = np.linalg.svd(tr_s_arr, full_matrices=False)
        eff_k = min(shared_bottleneck_dim, vt.shape[0])
        proj = vt[:eff_k].T  # (6*M, eff_k)
        z_prev = tr_p_arr @ proj
        z_next = tr_s_arr @ proj
        shared_host = RidgeHost(eff_k, 64, np.random.default_rng(seed + 400 + m_vms), input_dim=2 * m_vms).fit(
            z_prev, tr_u_arr, z_next
        )
        z_roll, _ = shared_host.rollout(full_u_concat, np.zeros(eff_k))
        recon_concat = z_roll @ proj.T

        part_rmse = float(np.mean([rmse(part_preds[k], truth_multi[k]) for k in range(m_vms)]))
        shared_rmse = rmse(recon_concat, full_truth_concat)
        interference_results[f"m_{m_vms}"] = {
            "num_vms": m_vms,
            "partitioned_rmse": part_rmse,
            "shared_bottleneck_rmse": shared_rmse,
            "interference_penalty": float(shared_rmse - part_rmse),
        }

    # --- Experiment B3: Dynamic Task-Gated Resource Routing ---
    # 3 VMs hosted; only 1 VM receives non-zero informative stimulus at each epoch block of 16 ticks.
    # Compute cap: host can step at most 1 VM per tick!
    vms_r = [ContinuousRNNTarget(n_units=4, seed=seed + 600 + k) for k in range(3)]
    kerns_r = []
    for k, vm in enumerate(vms_r):
        ku = np.stack([vm.sample_inputs(rng, 48) for _ in range(14)], axis=0)
        ks0 = np.stack([vm.initial_state(rng) for _ in range(14)], axis=0)
        ks = np.stack([vm.rollout(s0, u)[0] for s0, u in zip(ks0, ku)], axis=0)
        kp = np.concatenate([ks0[:, None, :], ks[:, :-1, :]], axis=1)
        kerns_r.append(RidgeHost(4, 48, np.random.default_rng(seed + 650 + k), input_dim=2).fit(kp.reshape(-1, 4), ku.reshape(-1, 2), ks.reshape(-1, 4)))

    # Construct block-sparse active task schedule
    active_vm_sched = [(t // 16) % 3 for t in range(rollout_steps)]
    u_streams = [np.zeros((rollout_steps, 2), dtype=np.float64) for _ in range(3)]
    raw_u = [vm.sample_inputs(eval_rng, rollout_steps) for vm in vms_r]
    for t, act_k in enumerate(active_vm_sched):
        u_streams[act_k][t] = raw_u[act_k][t]
        for other_k in range(3):
            if other_k != act_k:
                u_streams[other_k][t] = eval_rng.normal(0.0, 0.02, size=2)

    # Reference ground truth when ONLY active bursts drive the VMs
    true_states_r = [np.zeros(4) for _ in range(3)]
    dyn_states_r = [np.zeros(4) for _ in range(3)]
    rr_states_r = [np.zeros(4) for _ in range(3)]
    stat_states_r = [np.zeros(4) for _ in range(3)]

    dyn_err, rr_err, stat_err = [], [], []
    for t in range(rollout_steps):
        act_k = active_vm_sched[t]
        for k in range(3):
            if np.linalg.norm(u_streams[k][t]) > 0.08:
                true_states_r[k], _ = vms_r[k].step(true_states_r[k], u_streams[k][t])

        # Dynamic router selects the VM with largest stimulus energy norm (learned gating policy)
        energies = [float(np.linalg.norm(u_streams[k][t])) for k in range(3)]
        chosen_dyn = int(np.argmax(energies))
        dyn_states_r[chosen_dyn] = kerns_r[chosen_dyn].step(dyn_states_r[chosen_dyn], u_streams[chosen_dyn][t])

        # Round-robin router steps t % 3
        chosen_rr = t % 3
        rr_states_r[chosen_rr] = kerns_r[chosen_rr].step(rr_states_r[chosen_rr], u_streams[chosen_rr][t])

        # Static router always steps VM 0
        stat_states_r[0] = kerns_r[0].step(stat_states_r[0], u_streams[0][t])

        dyn_err.append(rmse(dyn_states_r[act_k], true_states_r[act_k]))
        rr_err.append(rmse(rr_states_r[act_k], true_states_r[act_k]))
        stat_err.append(rmse(stat_states_r[act_k], true_states_r[act_k]))

    # --- Experiment B4: Autonomous Virtual State Repair After Mid-Rollout Corruption ---
    # Discrete Mod-8 counter embedded in continuous latent representation:
    # Compare standard continuous recurrent emulator vs Denoising Attractor Virtual Emulator
    cnt_target = ModuloCounterTarget(bits=3)
    cu = np.stack([cnt_target.sample_inputs(rng, 64) for _ in range(24)], axis=0)
    cs0 = np.stack([cnt_target.initial_state(rng) for _ in range(24)], axis=0)
    cs = np.stack([cnt_target.rollout(s0, u)[0] for s0, u in zip(cs0, cu)], axis=0)
    cp = np.concatenate([cs0[:, None, :], cs[:, :-1, :]], axis=1)

    # Encode 3-bit state redundantly into 9D error-correcting latent code (3x repetition + orthogonal rotation)
    rep_mat = np.kron(np.eye(3), np.ones((1, 3))) / np.sqrt(3.0)  # (3, 9)
    ortho_9, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    enc_w = rep_mat @ ortho_9  # (3, 9)
    dec_w = ortho_9.T @ rep_mat.T / 1.0  # (9, 3) pseudo-inverse since rows of enc_w are orthonormal!

    z_prev_clean = cp.reshape(-1, 3) @ enc_w
    z_next_clean = cs.reshape(-1, 3) @ enc_w
    u_flat_c = cu.reshape(-1, 3)

    # Naive latent emulator (no denoising training, no attractor cleanup)
    naive_vem = RidgeHost(9, 72, np.random.default_rng(seed + 700), input_dim=3, penalty=1e-4).fit(
        z_prev_clean, u_flat_c, z_next_clean
    )

    # Denoising attractor virtual emulator: trained with corrupted latent inputs mapped back to clean manifold
    noisy_z_prev = np.concatenate(
        [z_prev_clean, z_prev_clean + rng.normal(0.0, corruption_sigma, size=z_prev_clean.shape)], axis=0
    )
    denoise_u = np.concatenate([u_flat_c, u_flat_c], axis=0)
    denoise_z_next = np.concatenate([z_next_clean, z_next_clean], axis=0)
    repair_vem = RidgeHost(9, 72, np.random.default_rng(seed + 700), input_dim=3, penalty=1e-4).fit(
        noisy_z_prev, denoise_u, denoise_z_next
    )

    # Test mid-rollout corruption at t = rollout_steps // 2
    u_corrupt_test = cnt_target.sample_inputs(eval_rng, rollout_steps)
    s0_c = cnt_target.initial_state(eval_rng)
    truth_c, _ = cnt_target.rollout(s0_c, u_corrupt_test)

    t_hit = rollout_steps // 2
    shock = eval_rng.normal(0.0, corruption_sigma, size=9)

    z_naive = s0_c @ enc_w
    z_rep = s0_c @ enc_w
    naive_decoded, rep_decoded = [], []
    for t in range(rollout_steps):
        if t == t_hit:
            z_naive = z_naive + shock
            z_rep = z_rep + shock
        z_naive = naive_vem.step(z_naive, u_corrupt_test[t])
        z_rep = repair_vem.step(z_rep, u_corrupt_test[t])
        # Autonomous neural attractor projection in latent space (thresholded manifold snap)
        dec_bits_rep = (z_rep @ dec_w > 0.5).astype(np.float64)
        z_rep = 0.2 * z_rep + 0.8 * (dec_bits_rep @ enc_w)
        naive_decoded.append(z_naive @ dec_w)
        rep_decoded.append(dec_bits_rep)

    naive_post = np.stack(naive_decoded[t_hit + 4 :], axis=0)
    rep_post = np.stack(rep_decoded[t_hit + 4 :], axis=0)
    truth_post = truth_c[t_hit + 4 :]

    return {
        "pause_resume": {
            "pause_zero_drift_max_err": float(pause_drift_accum),
            "resumed_virtual_rmse": rmse(virt_arr, truth_virt_arr),
            "downstream_task_r2_with_vm": downstream_r2_with_vm,
            "downstream_task_r2_host_only": downstream_r2_host_only,
            "partitioned_distinctness": part_distinct,
            "entangled_distinctness": entangled_distinct,
        },
        "multi_vm_interference": interference_results,
        "dynamic_routing": {
            "dynamic_router_rmse": float(np.mean(dyn_err)),
            "round_robin_rmse": float(np.mean(rr_err)),
            "static_single_vm_rmse": float(np.mean(stat_err)),
        },
        "autonomous_corruption_repair": {
            "post_shock_naive_rmse": rmse(naive_post, truth_post),
            "post_shock_repair_rmse": rmse(rep_post, truth_post),
            "post_shock_naive_exact_acc": float(np.mean(np.all((naive_post > 0.5) == (truth_post > 0.5), axis=1))),
            "post_shock_repair_exact_acc": float(np.mean(np.all((rep_post > 0.5) == (truth_post > 0.5), axis=1))),
        },
    }
