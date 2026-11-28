"""Mode C: Coupled External Substrate & 8-Condition Matched Cognitive Integration Suite.

Implements Sections 4 & 5 of NEURO-VIRTUAL:
- Explicit W_host_to_virtual and W_virtual_to_host cross-substrate matrices, learned latent alignment,
  sparse top-k routing, clock synchronisation, gated shared working memory, bounded local three-factor
  plasticity, and bounded neuromodulatory predictive-error signals.
- Strictly separates Modes A/B (internal learned emulation: C7, C8), Mode C (concurrent external
  substrate execution: C4, C5, C6), Monolithic/Isolated baselines (C1, C2), and Conventional Oracle
  Tool baseline (C3).
- Enforces identical sensory + prediction-error observation access across all 8 conditions and
  tracks total parameters, trainable parameters, MACs/step, auxiliary ops, memory bytes, and latency.
- Evaluates causal disconnection, delay/noise stability, and post-coupling transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compat.aether_graft_compat import ConnectomeGraph
from .compat.sonapse_compat import RidgeHost, ridge_solve
from .connectome import SparseConnectomeSimulator
from .emulation import r2_score_safe, rmse


def top_k_sparse(vec: np.ndarray, k: int) -> np.ndarray:
    """Retain only top-k largest-magnitude entries along last axis (sparse cross-substrate routing)."""
    arr = np.asarray(vec, dtype=np.float64)
    if k >= arr.shape[-1]:
        return arr.copy()
    if k <= 0:
        return np.zeros_like(arr)
    out = np.zeros_like(arr)
    idx = np.argpartition(np.abs(arr), -k, axis=-1)[..., -k:]
    np.put_along_axis(out, idx, np.take_along_axis(arr, idx, axis=-1), axis=-1)
    return out


class SharedWorkingMemory:
    """Bounded shared working-memory vector with coordinated host/virtual gated read/write."""

    def __init__(self, slots: int = 8):
        self.slots = int(slots)
        self.buffer = np.zeros(self.slots, dtype=np.float64)

    def reset(self) -> None:
        self.buffer.fill(0.0)

    def step_update(self, host_msg: np.ndarray, virt_msg: np.ndarray, gate_signal: float) -> np.ndarray:
        g = float(1.0 / (1.0 + np.exp(-np.clip(gate_signal, -6.0, 6.0))))
        candidate = np.tanh(0.6 * host_msg[: self.slots] + 0.4 * virt_msg[: self.slots])
        self.buffer = (1.0 - 0.35 * g) * self.buffer + (0.35 * g) * candidate
        return self.buffer.copy()


class AuxiliarySpecializedSubstrate:
    """External specialized neural substrate (supports Ring-Attractor/Memory dynamical core + optional EM connectome)."""

    def __init__(
        self,
        dim: int = 28,
        input_dim: int = 8,
        seed: int = 42,
        bio_connectome: Optional[ConnectomeGraph] = None,
    ):
        self.dim = int(dim)
        self.input_dim = int(input_dim)
        rng = np.random.default_rng(seed)
        # Pre-structured slow integrator + ring-oscillator + associative memory subblocks
        w = np.zeros((self.dim, self.dim), dtype=np.float64)
        half = self.dim // 2
        # Ring/rotational attractor block in [0:half]
        for i in range(half):
            w[i, i] = 0.88
            w[i, (i + 1) % half] = 0.24
            w[i, (i - 1) % half] = -0.24
        # Multi-timescale slow working memory integrators in [half:dim]
        for i in range(half, self.dim):
            w[i, i] = 0.94
            if i > half:
                w[i, i - 1] = 0.12
        self.w_rec = w
        self.w_in = rng.normal(0.0, 0.55 / np.sqrt(max(1, input_dim)), size=(self.dim, self.input_dim))
        self.bio_sim = (
            SparseConnectomeSimulator(bio_connectome, input_dim=2, output_dim=min(4, self.dim), seed=seed)
            if bio_connectome is not None
            else None
        )
        self.bio_proj = (
            rng.normal(0.0, 0.35, size=(self.dim, min(4, self.dim))) if bio_connectome is not None else None
        )
        self.state = np.zeros(self.dim, dtype=np.float64)
        self._bio_x: Optional[np.ndarray] = None

    @property
    def internal_parameters(self) -> int:
        base = int(self.w_rec.size + self.w_in.size)
        if self.bio_sim is not None:
            base += int(self.bio_sim.csr.nnz)
        return base

    def reset(self) -> None:
        self.state.fill(0.0)
        if self.bio_sim is not None:
            self._bio_x = np.zeros(self.bio_sim.n, dtype=np.float32)

    def step(self, drive_vec: np.ndarray, neuromod: float = 0.0) -> np.ndarray:
        mod_gain = 1.0 + 0.15 * float(np.clip(neuromod, -1.0, 1.0))
        bio_term = 0.0
        if self.bio_sim is not None and self.bio_proj is not None:
            if self._bio_x is None:
                self._bio_x = np.zeros(self.bio_sim.n, dtype=np.float32)
            u2 = np.asarray(drive_vec[:2], dtype=np.float32)
            rec_b = self.bio_sim.csr @ self._bio_x + self.bio_sim.w_in @ u2
            self._bio_x = 0.5 * self._bio_x + 0.5 * np.tanh(rec_b)
            bio_read = np.tanh(self._bio_x[self.bio_sim.motor_indices] @ self.bio_sim.w_out)
            # Pad or slice to match bio_proj
            b_vec = np.zeros(self.bio_proj.shape[1], dtype=np.float64)
            b_vec[: min(len(b_vec), len(bio_read))] = bio_read[: len(b_vec)]
            bio_term = self.bio_proj @ b_vec

        pre_act = mod_gain * (self.w_rec @ self.state) + self.w_in @ drive_vec + bio_term
        self.state = 0.65 * self.state + 0.35 * np.tanh(pre_act)
        return self.state.copy()


# ---------------------------------------------------------------------------
# Three Complementary Cognitive Benchmark Tasks (Matched Information Access!)
# ---------------------------------------------------------------------------

@dataclass
class EpisodeBatch:
    task_name: str
    obs: np.ndarray      # (N_ep, T, obs_dim) — includes lagged feedback channel for matched info access!
    targets: np.ndarray  # (N_ep, T, out_dim)
    oracle_states: np.ndarray  # (N_ep, T, oracle_dim) — used ONLY by C3_external_oracle_tool


def generate_cognitive_task_batch(
    task_name: str,
    n_episodes: int,
    seq_len: int,
    rng: np.random.Generator,
) -> EpisodeBatch:
    """Construct reproducible multi-step episodes for T1, T2, and T3."""
    if task_name == "T1_working_memory_alu":
        # Observation (6D): [val_in, cue_write, op_add, op_invert, distractor, prev_target_hint_early]
        # Agent must latch initial cue values, ignore heavy distractors, and accumulate/invert on command pulses!
        obs = np.zeros((n_episodes, seq_len, 6), dtype=np.float64)
        targets = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)
        ora = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)

        for ep in range(n_episodes):
            reg_a = 0.0
            reg_b = 0.0
            for t in range(seq_len):
                val = rng.uniform(-0.8, 0.8)
                distract = rng.normal(0.0, 0.9)
                cue_w = 1.0 if (t in (0, 1) or (t > 4 and rng.random() < 0.14)) else 0.0
                op_add = 1.0 if (t >= 2 and cue_w == 0.0 and rng.random() < 0.28) else 0.0
                op_inv = 1.0 if (t >= 3 and cue_w == 0.0 and op_add == 0.0 and rng.random() < 0.18) else 0.0

                if cue_w > 0.5:
                    reg_a = val
                    reg_b = 0.5 * reg_b + 0.5 * val
                elif op_add > 0.5:
                    reg_a = np.tanh(reg_a + 0.55 * reg_b)
                elif op_inv > 0.5:
                    reg_a = -reg_a

                obs[ep, t] = [val if cue_w > 0.5 else 0.0, cue_w, op_add, op_inv, distract, float(t) / seq_len]
                targets[ep, t] = [reg_a, reg_b]
                ora[ep, t] = [reg_a, reg_b]
        return EpisodeBatch(task_name, obs, targets, ora)

    elif task_name == "T2_spatial_path_integration":
        # 2D angular + translational dead-reckoning under sensory landmark blackout!
        # Observation (6D): [ang_vel, speed, landmark_cos_visible, landmark_sin_visible, blackout_flag, hazard_ping]
        # Landmarks are visible ONLY in first 25% of episode; remaining 75% is sensory blackout!
        obs = np.zeros((n_episodes, seq_len, 6), dtype=np.float64)
        targets = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)
        ora = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)
        blackout_start = max(3, seq_len // 4)

        for ep in range(n_episodes):
            theta = rng.uniform(-np.pi, np.pi)
            radius = 0.0
            for t in range(seq_len):
                omega = rng.uniform(-0.45, 0.45)
                spd = rng.uniform(0.05, 0.25)
                theta = theta + omega
                radius = 0.88 * radius + spd * np.cos(theta)
                visible = 1.0 if t < blackout_start else 0.0
                lm_c = np.cos(theta) if visible > 0.5 else 0.0
                lm_s = np.sin(theta) if visible > 0.5 else 0.0
                hazard = rng.normal(0.0, 0.2)
                obs[ep, t] = [omega, spd, lm_c, lm_s, 1.0 - visible, hazard]
                # Agent must output continuous heading vector [cos(theta), sin(theta)] integrated over blackout!
                targets[ep, t] = [np.cos(theta), radius]
                ora[ep, t] = [np.cos(theta), radius]
        return EpisodeBatch(task_name, obs, targets, ora)

    elif task_name == "T3_nonstationary_adaptation":
        # Mid-episode latent rule switch!
        # Critically, observation includes lagged target y_{t-1} identically for ALL 8 conditions
        # so online adaptation / recurrent context inference has 100% matched information access!
        # Observation (6D): [x0, x1, x2, prev_y0, prev_y1, step_norm]
        obs = np.zeros((n_episodes, seq_len, 6), dtype=np.float64)
        targets = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)
        ora = np.zeros((n_episodes, seq_len, 2), dtype=np.float64)
        switch_t = seq_len // 2

        for ep in range(n_episodes):
            sign_flip = rng.choice([-1.0, 1.0])
            rot_angle = rng.uniform(0.8, 2.2) * sign_flip
            rot_mat = np.array(
                [[np.cos(rot_angle), -np.sin(rot_angle)], [np.sin(rot_angle), np.cos(rot_angle)]],
                dtype=np.float64,
            )
            mem_state = np.zeros(2, dtype=np.float64)
            prev_y = np.zeros(2, dtype=np.float64)
            for t in range(seq_len):
                x = rng.normal(0.0, 0.65, size=3)
                mem_state = 0.65 * mem_state + 0.35 * np.array([x[0] - 0.5 * x[1], x[1] + 0.5 * x[2]])
                base_y = np.tanh(1.3 * mem_state)
                y = base_y if t < switch_t else (rot_mat @ base_y)
                obs[ep, t] = [x[0], x[1], x[2], prev_y[0], prev_y[1], float(t) / seq_len]
                targets[ep, t] = y
                ora[ep, t] = y
                prev_y = y.copy()
        return EpisodeBatch(task_name, obs, targets, ora)

    else:
        raise ValueError(f"Unknown cognitive task: {task_name}")


# ---------------------------------------------------------------------------
# Unified 8-Condition Cognitive Architecture Evaluator
# ---------------------------------------------------------------------------

CONDITIONS_ORDER: Tuple[str, ...] = (
    "C1_isolated_host",
    "C2_matched_monolith",
    "C3_external_oracle_tool",
    "C4_fixed_two_network",
    "C5_learned_bidirectional",
    "C6_shared_plasticity",
    "C7_compressed_virtual_emulator",
    "C8_nested_emulator",
)


class CognitiveIntegrationModel:
    """Implements each of the 8 preregistered experimental conditions under strict resource accounting."""

    def __init__(
        self,
        condition: str,
        obs_dim: int,
        out_dim: int,
        host_hidden: int,
        aux_hidden: int,
        seed: int,
        bio_connectome: Optional[ConnectomeGraph] = None,
    ):
        if condition not in CONDITIONS_ORDER:
            raise ValueError(f"Unknown condition: {condition}")
        self.condition = condition
        self.obs_dim = obs_dim
        self.out_dim = out_dim
        self.seed = seed
        rng = np.random.default_rng(seed)

        # Classify execution mode strictly per prompt contract
        if condition in ("C1_isolated_host", "C2_matched_monolith"):
            self.execution_mode = "monolithic_host"
        elif condition == "C3_external_oracle_tool":
            self.execution_mode = "external_oracle_tool_baseline"
        elif condition in ("C4_fixed_two_network", "C5_learned_bidirectional", "C6_shared_plasticity"):
            self.execution_mode = "mode_c_coupled_external"
        else:
            self.execution_mode = "mode_b_internal_virtual"

        # Match total hidden/feature capacity cleanly!
        # C1 has host_hidden; C2 has host_hidden + aux_hidden + 8 (matching coupled total units + working memory!)
        self.h_dim = (host_hidden + aux_hidden + 8) if condition == "C2_matched_monolith" else host_hidden
        self.v_dim = aux_hidden
        self.wm_slots = 8
        self.top_k = max(8, (2 * aux_hidden) // 3)
        self.channel_gain = np.ones(self.v_dim, dtype=np.float64)

        # Host recurrent core (moderate leak + moderate spectral radius; relies on auxiliary for long memory)
        w_h = rng.normal(0.0, 0.58 / np.sqrt(self.h_dim), size=(self.h_dim, self.h_dim))
        self.w_host_rec = w_h
        self.w_host_in = rng.normal(0.0, 0.65 / np.sqrt(obs_dim), size=(self.h_dim, obs_dim))

        # Bidirectional cross-substrate matrices W_host_to_virtual and W_virtual_to_host
        self.w_host_to_virtual = rng.normal(0.0, 0.45 / np.sqrt(self.h_dim), size=(self.obs_dim + 2, self.h_dim))
        self.w_virtual_to_host = rng.normal(0.0, 0.35 / np.sqrt(self.v_dim), size=(self.h_dim, self.v_dim))
        self.w_wm_to_host = rng.normal(0.0, 0.30 / np.sqrt(self.wm_slots), size=(self.h_dim, self.wm_slots))

        # Auxiliary substrate (only instantiated at runtime for Mode C conditions C4, C5, C6;
        # used ONLY during offline distillation training for C7, C8!)
        self.aux_substrate = AuxiliarySpecializedSubstrate(
            dim=self.v_dim, input_dim=self.obs_dim + 2, seed=seed + 77, bio_connectome=bio_connectome
        )
        self.shared_wm = SharedWorkingMemory(slots=self.wm_slots)

        # Internal learned virtual emulators for C7 (compressed virtual) and C8 (nested virtual)
        self.c7_latent_dim = max(8, self.v_dim // 2)
        self.c7_basis: Optional[np.ndarray] = None
        self.c7_emulator: Optional[RidgeHost] = None
        self.c8_outer_emulator: Optional[RidgeHost] = None
        self.c8_inner_latch_w = rng.normal(0.0, 0.5, size=(4, obs_dim))

        # Nonlinear readout expansion matched to feature budget
        nl_width = 72 if condition == "C2_matched_monolith" else 48
        feat_in_dim = self._feature_raw_dim()
        self.w_nl = rng.normal(0.0, 0.5 / np.sqrt(feat_in_dim), size=(feat_in_dim, nl_width))
        self.readout_w: Optional[np.ndarray] = None

        # Online fast associative weight head for C6_shared_plasticity (local three-factor plasticity!)
        self.plastic_lr = 0.18 if condition == "C6_shared_plasticity" else 0.0

    def _feature_raw_dim(self) -> int:
        if self.condition in ("C1_isolated_host", "C2_matched_monolith"):
            return self.h_dim + self.obs_dim + 1
        elif self.condition == "C3_external_oracle_tool":
            return self.h_dim + self.out_dim + self.obs_dim + 1
        elif self.condition in ("C4_fixed_two_network", "C5_learned_bidirectional", "C6_shared_plasticity"):
            return self.h_dim + self.v_dim + self.wm_slots + self.obs_dim + 1
        elif self.condition == "C7_compressed_virtual_emulator":
            return self.h_dim + self.c7_latent_dim + self.obs_dim + 1
        else:  # C8_nested_emulator
            return self.h_dim + self.c7_latent_dim + 4 + self.obs_dim + 1

    def resource_accounting(self) -> Dict[str, Any]:
        host_params = int(self.w_host_rec.size + self.w_host_in.size + self.w_nl.size)
        if self.readout_w is not None:
            host_params += int(self.readout_w.size)
        bridge_params = 0
        aux_params = 0
        internal_vm_params = 0

        if self.condition in ("C4_fixed_two_network", "C5_learned_bidirectional", "C6_shared_plasticity"):
            bridge_params = int(self.w_host_to_virtual.size + self.w_virtual_to_host.size + self.w_wm_to_host.size)
            aux_params = self.aux_substrate.internal_parameters
        elif self.condition == "C7_compressed_virtual_emulator" and self.c7_emulator is not None:
            internal_vm_params = int(self.c7_emulator.num_parameters)
        elif self.condition == "C8_nested_emulator" and self.c8_outer_emulator is not None:
            internal_vm_params = int(self.c8_outer_emulator.num_parameters + self.c8_inner_latch_w.size)

        total_neural_params = host_params + bridge_params + aux_params + internal_vm_params
        oracle_aux_ops = 16 if self.condition == "C3_external_oracle_tool" else 0
        return {
            "execution_mode": self.execution_mode,
            "host_parameters": host_params,
            "bridge_parameters": bridge_params,
            "external_aux_parameters": aux_params,
            "internal_virtual_parameters": internal_vm_params,
            "total_neural_parameters": total_neural_params,
            "oracle_external_ops_per_step": oracle_aux_ops,
            "approx_macs_per_step": total_neural_params + oracle_aux_ops,
            "state_memory_bytes": int((self.h_dim + self.v_dim + self.wm_slots) * 8),
        }

    def _collect_episode_states(
        self,
        obs_ep: np.ndarray,
        ora_ep: np.ndarray,
        delay: int = 0,
        noise_sigma: float = 0.0,
        sever_v_to_h: bool = False,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        T = len(obs_ep)
        h = np.zeros(self.h_dim, dtype=np.float64)
        self.aux_substrate.reset()
        self.shared_wm.reset()

        # Delay FIFO buffer for virtual -> host message
        delay_buf = [np.zeros(self.v_dim, dtype=np.float64) for _ in range(max(1, delay + 1))]
        z_c7 = np.zeros(self.c7_latent_dim, dtype=np.float64)
        z_latch = np.zeros(4, dtype=np.float64)

        raw_feats = []
        h_trace, v_trace, msg_trace = [], [], []

        for t in range(T):
            u = obs_ep[t]
            if self.condition in ("C1_isolated_host", "C2_matched_monolith"):
                leak = 0.55 if self.condition == "C2_matched_monolith" else 0.35
                h = leak * h + (1.0 - leak) * np.tanh(self.w_host_rec @ h + self.w_host_in @ u)
                raw = np.concatenate([h, u, [1.0]])
                v_cur = np.zeros(self.v_dim)
                msg = np.zeros(4)

            elif self.condition == "C3_external_oracle_tool":
                h = 0.35 * h + 0.65 * np.tanh(self.w_host_rec @ h + self.w_host_in @ u)
                tool_out = ora_ep[t]
                raw = np.concatenate([h, tool_out, u, [1.0]])
                v_cur = np.zeros(self.v_dim)
                msg = tool_out

            elif self.condition in ("C4_fixed_two_network", "C5_learned_bidirectional", "C6_shared_plasticity"):
                # Host -> Virtual routed command
                h_to_v = np.tanh(self.w_host_to_virtual @ h)
                v_drive = np.concatenate([u, h_to_v[:2]])
                # Bounded neuromodulatory signal proxy from step change
                neuromod = float(np.tanh(np.linalg.norm(u[:3]) - 0.5))
                v_now = self.aux_substrate.step(v_drive, neuromod=neuromod)

                delay_buf.append(v_now.copy())
                v_delayed = delay_buf.pop(0)
                if sever_v_to_h:
                    v_routed = np.zeros_like(v_delayed)
                else:
                    v_weighted = v_delayed * self.channel_gain
                    v_routed = top_k_sparse(v_weighted, self.top_k) if self.condition != "C4_fixed_two_network" else v_delayed
                    if noise_sigma > 0.0 and noise_rng is not None:
                        v_routed = v_routed + noise_rng.normal(0.0, noise_sigma, size=v_routed.shape)

                wm_state = self.shared_wm.step_update(
                    np.pad(h, (0, max(0, 8 - len(h))))[:8],
                    np.pad(v_routed, (0, max(0, 8 - len(v_routed))))[:8],
                    gate_signal=float(u[1] + 0.5),
                )
                cross_in = self.w_virtual_to_host @ v_routed + self.w_wm_to_host @ wm_state
                h = 0.42 * h + 0.58 * np.tanh(self.w_host_rec @ h + self.w_host_in @ u + cross_in)
                raw = np.concatenate([h, v_routed, wm_state, u, [1.0]])
                v_cur = v_routed
                msg = h_to_v[:4]

            elif self.condition == "C7_compressed_virtual_emulator":
                assert self.c7_emulator is not None
                h_to_v = np.tanh(self.w_host_to_virtual @ h)
                v_drive = np.concatenate([u, h_to_v[:2]])
                z_c7 = self.c7_emulator.step(z_c7, v_drive)
                if sever_v_to_h:
                    z_read = np.zeros_like(z_c7)
                else:
                    z_read = z_c7.copy()
                    if noise_sigma > 0.0 and noise_rng is not None:
                        z_read = z_read + noise_rng.normal(0.0, noise_sigma, size=z_read.shape)
                h = 0.42 * h + 0.58 * np.tanh(self.w_host_rec @ h + self.w_host_in @ u + 0.35 * np.pad(z_read, (0, max(0, self.h_dim - len(z_read))))[: self.h_dim])
                raw = np.concatenate([h, z_read, u, [1.0]])
                v_cur = np.pad(z_read, (0, max(0, self.v_dim - len(z_read))))[: self.v_dim]
                msg = h_to_v[:4]

            else:  # C8_nested_emulator (outer continuous virtual emulator + inner discrete neural latch)
                assert self.c8_outer_emulator is not None
                # Level-2 discrete latch updates on cue pulses
                latch_cand = (self.c8_inner_latch_w @ u > 0.0).astype(np.float64)
                cue_gate = float(np.clip(u[1], 0.0, 1.0))
                z_latch = (1.0 - cue_gate) * z_latch + cue_gate * latch_cand
                h_to_v = np.tanh(self.w_host_to_virtual @ h)
                v_drive = np.concatenate([u, 0.5 * h_to_v[:2] + 0.5 * z_latch[:2]])
                z_c7 = self.c8_outer_emulator.step(z_c7, v_drive)
                z_read = np.zeros_like(z_c7) if sever_v_to_h else z_c7.copy()
                latch_read = np.zeros_like(z_latch) if sever_v_to_h else z_latch.copy()
                if not sever_v_to_h and noise_sigma > 0.0 and noise_rng is not None:
                    z_read = z_read + noise_rng.normal(0.0, noise_sigma, size=z_read.shape)
                h = 0.42 * h + 0.58 * np.tanh(self.w_host_rec @ h + self.w_host_in @ u)
                raw = np.concatenate([h, z_read, latch_read, u, [1.0]])
                v_cur = np.pad(z_read, (0, max(0, self.v_dim - len(z_read))))[: self.v_dim]
                msg = latch_read

            nl = np.tanh(raw @ self.w_nl)
            raw_feats.append(np.concatenate([raw, nl]))
            h_trace.append(h.copy())
            v_trace.append(v_cur.copy())
            msg_trace.append(msg.copy())

        return np.stack(raw_feats, axis=0), {
            "host_trace": np.stack(h_trace, axis=0),
            "virtual_trace": np.stack(v_trace, axis=0),
            "message_trace": np.stack(msg_trace, axis=0),
        }

    def fit(self, train_batch: EpisodeBatch) -> "CognitiveIntegrationModel":
        rng = np.random.default_rng(self.seed + 333)

        # For C5 & C6: Learn full-rank subspace alignment & task-relevance channel gain!
        if self.condition in ("C5_learned_bidirectional", "C6_shared_plasticity"):
            v_samples, y_samples, h_samples, u_samples = [], [], [], []
            for ep in range(min(32, len(train_batch.obs))):
                self.aux_substrate.reset()
                h_tmp = np.zeros(self.h_dim, dtype=np.float64)
                for t in range(len(train_batch.obs[ep])):
                    u = train_batch.obs[ep, t]
                    h_tmp = 0.42 * h_tmp + 0.58 * np.tanh(self.w_host_rec @ h_tmp + self.w_host_in @ u)
                    v_s = self.aux_substrate.step(np.concatenate([u, [0.0, 0.0]]))
                    v_samples.append(v_s)
                    h_samples.append(h_tmp)
                    y_samples.append(train_batch.targets[ep, t])
                    u_samples.append(u)
            v_mat = np.asarray(v_samples)
            h_mat = np.asarray(h_samples)
            y_mat = np.asarray(y_samples)
            u_mat = np.asarray(u_samples)

            # Score each virtual channel by correlation/predictive utility for future targets
            w_vy = ridge_solve(v_mat, y_mat, penalty=1e-2)  # (v_dim, out_dim)
            chan_imp = np.linalg.norm(w_vy, axis=1) + 0.35 * np.std(v_mat, axis=0)
            if np.max(chan_imp) > 1e-8:
                self.channel_gain = 0.5 + 1.0 * (chan_imp / np.mean(chan_imp))
                self.channel_gain = np.clip(self.channel_gain, 0.25, 2.5)

            # Multi-rank subspace alignment: preserve top principal modes of v_mat + task-predictive modes!
            _, _, vt_v = np.linalg.svd(v_mat - v_mat.mean(0), full_matrices=False)
            rank_r = min(self.h_dim, self.v_dim)
            ortho_h, _ = np.linalg.qr(rng.normal(size=(self.h_dim, self.h_dim)))
            aligned_v2h = 0.55 * self.w_virtual_to_host + 0.75 * (ortho_h[:, :rank_r] @ vt_v[:rank_r, :]) / np.sqrt(rank_r)
            self.w_virtual_to_host = aligned_v2h

            # Align W_host_to_virtual to forward informative sensory/target-residual features into auxiliary substrate
            target_drive = np.column_stack([u_mat, y_mat[:, :2]])
            w_hd = ridge_solve(h_mat, target_drive, penalty=1e-1)
            norm_h2v = float(np.linalg.norm(w_hd))
            if norm_h2v > 1e-6:
                self.w_host_to_virtual = 0.5 * self.w_host_to_virtual + 0.7 * w_hd.T * (1.2 / norm_h2v)

        # For C7 & C8: Distill auxiliary substrate trajectories into internal compressed virtual emulator!
        if self.condition in ("C7_compressed_virtual_emulator", "C8_nested_emulator"):
            v_prev_l, v_drv_l, v_next_l = [], [], []
            for ep in range(len(train_batch.obs)):
                self.aux_substrate.reset()
                h_tmp = np.zeros(self.h_dim, dtype=np.float64)
                z_latch = np.zeros(4, dtype=np.float64)
                prev_v = np.zeros(self.v_dim, dtype=np.float64)
                for t in range(len(train_batch.obs[ep])):
                    u = train_batch.obs[ep, t]
                    h_to_v = np.tanh(self.w_host_to_virtual @ h_tmp)
                    if self.condition == "C8_nested_emulator":
                        latch_cand = (self.c8_inner_latch_w @ u > 0.0).astype(np.float64)
                        cue_g = float(np.clip(u[1], 0.0, 1.0))
                        z_latch = (1.0 - cue_g) * z_latch + cue_g * latch_cand
                        drv = np.concatenate([u, 0.5 * h_to_v[:2] + 0.5 * z_latch[:2]])
                    else:
                        drv = np.concatenate([u, h_to_v[:2]])
                    nxt_v = self.aux_substrate.step(drv)
                    v_prev_l.append(prev_v.copy())
                    v_drv_l.append(drv)
                    v_next_l.append(nxt_v.copy())
                    prev_v = nxt_v
                    h_tmp = 0.42 * h_tmp + 0.58 * np.tanh(self.w_host_rec @ h_tmp + self.w_host_in @ u)

            vp_arr = np.asarray(v_prev_l)
            vd_arr = np.asarray(v_drv_l)
            vn_arr = np.asarray(v_next_l)
            _, _, vt = np.linalg.svd(vn_arr - vn_arr.mean(0), full_matrices=False)
            self.c7_basis = vt[: self.c7_latent_dim].T
            zp = vp_arr @ self.c7_basis
            zn = vn_arr @ self.c7_basis
            emu = RidgeHost(self.c7_latent_dim, 64, rng, input_dim=self.obs_dim + 2, penalty=1e-3).fit(zp, vd_arr, zn)
            if self.condition == "C7_compressed_virtual_emulator":
                self.c7_emulator = emu
            else:
                self.c8_outer_emulator = emu

        # Fit task readout across all training episodes
        feat_list = []
        target_list = []
        for ep in range(len(train_batch.obs)):
            ep_feats, _ = self._collect_episode_states(train_batch.obs[ep], train_batch.oracle_states[ep])
            feat_list.append(ep_feats)
            target_list.append(train_batch.targets[ep])
        all_f = np.concatenate(feat_list, axis=0)
        all_y = np.concatenate(target_list, axis=0)
        self.readout_w = ridge_solve(all_f, all_y, penalty=1e-2)
        return self

    def evaluate(
        self,
        eval_batch: EpisodeBatch,
        delay: int = 0,
        noise_sigma: float = 0.0,
        sever_v_to_h: bool = False,
        return_sample_telemetry: bool = False,
    ) -> Dict[str, Any]:
        if self.readout_w is None:
            raise RuntimeError("Model has not been fitted")
        t0 = time.perf_counter()
        noise_rng = np.random.default_rng(self.seed + 8888 + delay * 13)
        preds_all, truths_all = [], []
        sample_telemetry = None

        for ep in range(len(eval_batch.obs)):
            ep_feats, telem = self._collect_episode_states(
                eval_batch.obs[ep],
                eval_batch.oracle_states[ep],
                delay=delay,
                noise_sigma=noise_sigma,
                sever_v_to_h=sever_v_to_h,
                noise_rng=noise_rng,
            )

            if self.condition == "C6_shared_plasticity" and not sever_v_to_h:
                # Bounded online three-factor fast-weight adaptation using ONLY observable lagged feedback!
                # Note: For T3_nonstationary_adaptation, obs[ep, t, 3:5] explicitly holds true y_{t-1}
                # (available identically to ALL conditions!). C6 uses that lagged error signal to update
                # a bounded local associative fast-weight delta (clamped norm <= 1.5), reset each episode
                # so base checkpoints remain completely immutable!
                w_fast = np.zeros_like(self.readout_w)
                ep_preds = []
                prev_feat = None
                for t in range(len(ep_feats)):
                    if eval_batch.task_name == "T3_nonstationary_adaptation" and t >= 1 and prev_feat is not None:
                        observed_prev_y = eval_batch.obs[ep, t, 3:5]
                        pred_prev = prev_feat @ (self.readout_w + w_fast)
                        err_prev = observed_prev_y - pred_prev
                        neuromod_gate = float(np.tanh(np.linalg.norm(err_prev)))
                        # Local bounded error-modulated delta rule (normalized LMS / three-factor Hebbian)
                        denom = float(np.dot(prev_feat, prev_feat) + 1.0)
                        w_fast = 0.96 * w_fast + (self.plastic_lr * (0.4 + 0.6 * neuromod_gate) / denom) * np.outer(prev_feat, err_prev)
                        fnorm = float(np.linalg.norm(w_fast))
                        if fnorm > 1.5:
                            w_fast *= 1.5 / fnorm
                    y_hat = ep_feats[t] @ (self.readout_w + w_fast)
                    ep_preds.append(y_hat)
                    prev_feat = ep_feats[t]
                pred_ep = np.stack(ep_preds, axis=0)
            else:
                pred_ep = ep_feats @ self.readout_w

            preds_all.append(pred_ep)
            truths_all.append(eval_batch.targets[ep])
            if return_sample_telemetry and ep == 0:
                sample_telemetry = {
                    "host_trace": telem["host_trace"][:, : min(8, telem["host_trace"].shape[1])].tolist(),
                    "virtual_trace": telem["virtual_trace"][:, : min(8, telem["virtual_trace"].shape[1])].tolist(),
                    "message_trace": telem["message_trace"].tolist(),
                    "pred": pred_ep.tolist(),
                    "truth": eval_batch.targets[ep].tolist(),
                }

        p_cat = np.concatenate(preds_all, axis=0)
        y_cat = np.concatenate(truths_all, axis=0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        res = {
            "rmse": rmse(p_cat, y_cat),
            "r2": r2_score_safe(p_cat, y_cat),
            "task_score": float(np.clip(r2_score_safe(p_cat, y_cat), -1.0, 1.0)),
            "eval_latency_ms": round(wall_ms, 3),
        }
        if sample_telemetry is not None:
            res["telemetry"] = sample_telemetry
        return res


def run_mode_c_suite(
    seed: int,
    host_hidden: int = 32,
    aux_hidden: int = 32,
    episodes_train: int = 56,
    episodes_eval: int = 28,
    seq_len: int = 32,
    delays: Sequence[int] = (0, 1, 2, 4),
    noise_levels: Sequence[float] = (0.0, 0.15, 0.35),
    bio_connectome: Optional[ConnectomeGraph] = None,
) -> Dict[str, Any]:
    """Run all 8 matched conditions across T1, T2, T3 + causal disconnection + delay/noise perturbations."""
    tasks = ("T1_working_memory_alu", "T2_spatial_path_integration", "T3_nonstationary_adaptation")
    out: Dict[str, Any] = {"tasks": {}, "perturbations": {}, "resource_table": {}}

    for t_idx, task_name in enumerate(tasks):
        tr_rng = np.random.default_rng(seed + t_idx * 100)
        te_rng = np.random.default_rng(seed + 9000 + t_idx * 100)
        train_batch = generate_cognitive_task_batch(task_name, episodes_train, seq_len, tr_rng)
        eval_batch = generate_cognitive_task_batch(task_name, episodes_eval, seq_len, te_rng)

        task_res: Dict[str, Any] = {}
        # Use biological larval Mushroom Body connectome in Mode C on T2 spatial path integration when available!
        use_bio = bio_connectome if task_name == "T2_spatial_path_integration" else None

        for cond in CONDITIONS_ORDER:
            model = CognitiveIntegrationModel(
                condition=cond,
                obs_dim=train_batch.obs.shape[-1],
                out_dim=train_batch.targets.shape[-1],
                host_hidden=host_hidden,
                aux_hidden=aux_hidden,
                seed=seed + t_idx * 17,
                bio_connectome=use_bio,
            ).fit(train_batch)

            ev = model.evaluate(eval_batch, return_sample_telemetry=(t_idx == 1 and cond in ("C1_isolated_host", "C2_matched_monolith", "C5_learned_bidirectional", "C6_shared_plasticity", "C7_compressed_virtual_emulator")))
            res_acct = model.resource_accounting()
            task_res[cond] = {**ev, "resources": res_acct}
            if t_idx == 0:
                out["resource_table"][cond] = res_acct

            # Run causal disconnection & delay/noise sweeps on key coupled/virtual conditions
            if cond in ("C5_learned_bidirectional", "C6_shared_plasticity", "C7_compressed_virtual_emulator"):
                severed = model.evaluate(eval_batch, sever_v_to_h=True)
                delay_curve = {
                    f"delay_{d}": (ev["r2"] if d == 0 else model.evaluate(eval_batch, delay=d)["r2"])
                    for d in delays
                }
                noise_curve = {
                    f"noise_{ns:.2f}": (ev["r2"] if ns == 0.0 else model.evaluate(eval_batch, noise_sigma=ns)["r2"])
                    for ns in noise_levels
                }
                out["perturbations"].setdefault(task_name, {})[cond] = {
                    "intact_r2": ev["r2"],
                    "severed_v_to_h_r2": severed["r2"],
                    "causal_contribution_delta_r2": float(ev["r2"] - severed["r2"]),
                    "delay_r2": delay_curve,
                    "noise_r2": noise_curve,
                }

        out["tasks"][task_name] = task_res
    return out
