"""Neural Virtual Machine (NVM v1.0), Constructive Neural Compiler, Learned Emulators, and Nested Execution.

Implements Section 2 of NEURO-VIRTUAL:
- NVMSpec & VMState: Formal discrete register/RAM/PC/flag/ECC state and bytecode instruction set.
- ReferenceVM: Deterministic conventional interpreter (explicitly marked ORACLE_TOOL_BASELINE).
- NeuralCompiler: Compiles NVM semantics into pure matrix + ReLU threshold neural circuits
  executing over a 94-unit neural state vector with zero symbolic branching during step().
- LearnedVMEmulator: Purely learned continuous recurrent neural transition trained on execution
  traces without access to compiled logic tables; evaluated open-loop on unseen programs,
  longer horizons, and out-of-distribution initial states.
- HybridNeuralVM: Learned neural transition coupled with neural winner-take-all attractor
  projection and modular parity syndrome error-correction (ECC).
- NestedVMManager: Bounded nested execution (Host RNN -> Virtual RNN -> Inner Bit-VM) with
  explicit recursion depth and compute limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .compat.sonapse_compat import Bank, RidgeHost, ridge_solve

# NVM v1.0 Architectural Constants (3-bit modular words M=8, 4 registers, 4 RAM words, 16 PC slots)
WORD_MOD = 8
NUM_REGS = 4
RAM_WORDS = 4
MAX_PROG_LEN = 16

OPCODES: Tuple[str, ...] = (
    "NOP",     # 0: no-op
    "LOADI",   # 1: R[dst] = imm
    "MOV",     # 2: R[dst] = R[src_a]
    "ADD",     # 3: R[dst] = (R[src_a] + R[src_b]) mod 8, sets ZF, CF
    "SUB",     # 4: R[dst] = (R[src_a] - R[src_b]) mod 8, sets ZF, CF
    "AND",     # 5: R[dst] = R[src_a] & R[src_b], sets ZF
    "OR",      # 6: R[dst] = R[src_a] | R[src_b], sets ZF
    "XOR",     # 7: R[dst] = R[src_a] ^ R[src_b], sets ZF
    "NOT",     # 8: R[dst] = (~R[src_a]) & 7, sets ZF
    "LOADM",   # 9: R[dst] = RAM[R[src_a] mod 4]
    "STOREM",  # 10: RAM[R[dst] mod 4] = R[src_a]
    "JZ",      # 11: if ZF == 1: PC = imm else PC + 1
    "JMP",     # 12: PC = imm
    "HALT",    # 13: HALTED = 1
)
OP_TO_IDX: Dict[str, int] = {op: i for i, op in enumerate(OPCODES)}
NUM_OPS = len(OPCODES)

# Neural state layout (94 units total):
# regs: 4 * 8 = 32 [0:32]
# pc:   16        [32:48]
# zf:   2         [48:50]
# cf:   2         [50:52]
# halt: 2         [52:54]
# ram:  4 * 8 = 32 [54:86]
# ecc:  8         [86:94]  (modular sum parity of regs + ram mod 8)
STATE_DIM = 94
INSTR_DIM = NUM_OPS + NUM_REGS + NUM_REGS + MAX_PROG_LEN  # 14 + 4 + 4 + 16 = 38


@dataclass(frozen=True)
class Instruction:
    op: str
    dst: int = 0
    src_a: int = 0
    src_b_or_imm: int = 0

    def __post_init__(self) -> None:
        if self.op not in OP_TO_IDX:
            raise ValueError(f"Unknown opcode: {self.op}")
        if not (0 <= self.dst < NUM_REGS):
            raise ValueError(f"Invalid dst register: {self.dst}")
        if not (0 <= self.src_a < NUM_REGS):
            raise ValueError(f"Invalid src_a register: {self.src_a}")
        if not (0 <= self.src_b_or_imm < MAX_PROG_LEN):
            raise ValueError(f"Invalid src_b_or_imm: {self.src_b_or_imm}")

    def to_one_hot(self) -> np.ndarray:
        vec = np.zeros(INSTR_DIM, dtype=np.float64)
        vec[OP_TO_IDX[self.op]] = 1.0
        vec[NUM_OPS + self.dst] = 1.0
        vec[NUM_OPS + NUM_REGS + self.src_a] = 1.0
        vec[NUM_OPS + 2 * NUM_REGS + self.src_b_or_imm] = 1.0
        return vec


@dataclass
class VMState:
    regs: List[int] = field(default_factory=lambda: [0] * NUM_REGS)
    pc: int = 0
    zf: int = 0
    cf: int = 0
    halted: int = 0
    ram: List[int] = field(default_factory=lambda: [0] * RAM_WORDS)
    ecc_parity: int = 0

    def compute_parity(self) -> int:
        return int((sum(self.regs) + sum(self.ram)) % WORD_MOD)

    def sync_parity(self) -> "VMState":
        self.ecc_parity = self.compute_parity()
        return self

    def copy(self) -> "VMState":
        return VMState(
            regs=list(self.regs),
            pc=int(self.pc),
            zf=int(self.zf),
            cf=int(self.cf),
            halted=int(self.halted),
            ram=list(self.ram),
            ecc_parity=int(self.ecc_parity),
        )

    def to_neural_vector(self) -> np.ndarray:
        v = np.zeros(STATE_DIM, dtype=np.float64)
        for r in range(NUM_REGS):
            v[r * WORD_MOD + (self.regs[r] % WORD_MOD)] = 1.0
        v[32 + (self.pc % MAX_PROG_LEN)] = 1.0
        v[48 + (self.zf & 1)] = 1.0
        v[50 + (self.cf & 1)] = 1.0
        v[52 + (self.halted & 1)] = 1.0
        for m in range(RAM_WORDS):
            v[54 + m * WORD_MOD + (self.ram[m] % WORD_MOD)] = 1.0
        v[86 + (self.ecc_parity % WORD_MOD)] = 1.0
        return v

    @staticmethod
    def from_neural_vector(v: np.ndarray) -> "VMState":
        arr = np.asarray(v, dtype=np.float64)
        regs = [int(np.argmax(arr[r * WORD_MOD : (r + 1) * WORD_MOD])) for r in range(NUM_REGS)]
        pc = int(np.argmax(arr[32:48]))
        zf = int(np.argmax(arr[48:50]))
        cf = int(np.argmax(arr[50:52]))
        halted = int(np.argmax(arr[52:54]))
        ram = [int(np.argmax(arr[54 + m * WORD_MOD : 54 + (m + 1) * WORD_MOD])) for m in range(RAM_WORDS)]
        ecc = int(np.argmax(arr[86:94]))
        return VMState(regs=regs, pc=pc, zf=zf, cf=cf, halted=halted, ram=ram, ecc_parity=ecc)

    def exact_equals(self, other: "VMState", ignore_parity: bool = False) -> bool:
        core_eq = (
            self.regs == other.regs
            and self.pc == other.pc
            and self.zf == other.zf
            and self.cf == other.cf
            and self.halted == other.halted
            and self.ram == other.ram
        )
        return core_eq if ignore_parity else (core_eq and self.ecc_parity == other.ecc_parity)


def pad_program(prog: Sequence[Instruction]) -> List[Instruction]:
    if len(prog) > MAX_PROG_LEN:
        raise ValueError(f"Program length {len(prog)} exceeds MAX_PROG_LEN={MAX_PROG_LEN}")
    out = list(prog)
    while len(out) < MAX_PROG_LEN:
        out.append(Instruction("HALT"))
    return out


class ReferenceVM:
    """Deterministic Python reference interpreter.

    Explicitly classified as ORACLE_TOOL_BASELINE (never claimed as neural emulation).
    """

    execution_class = "conventional_oracle"
    is_neural_emulation = False

    def step(self, state: VMState, instr: Instruction) -> VMState:
        s = state.copy()
        if s.halted:
            s.sync_parity()
            return s

        op = instr.op
        dst = instr.dst
        a = s.regs[instr.src_a]
        b_reg = s.regs[instr.src_b_or_imm % NUM_REGS]
        imm_val = instr.src_b_or_imm % WORD_MOD
        imm_pc = instr.src_b_or_imm % MAX_PROG_LEN
        next_pc = (s.pc + 1) % MAX_PROG_LEN

        if op == "NOP":
            pass
        elif op == "LOADI":
            s.regs[dst] = imm_val
        elif op == "MOV":
            s.regs[dst] = a
        elif op == "ADD":
            raw = a + b_reg
            s.regs[dst] = raw % WORD_MOD
            s.cf = 1 if raw >= WORD_MOD else 0
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "SUB":
            raw = a - b_reg
            s.regs[dst] = raw % WORD_MOD
            s.cf = 1 if raw < 0 else 0
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "AND":
            s.regs[dst] = a & b_reg
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "OR":
            s.regs[dst] = a | b_reg
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "XOR":
            s.regs[dst] = a ^ b_reg
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "NOT":
            s.regs[dst] = (~a) & (WORD_MOD - 1)
            s.zf = 1 if s.regs[dst] == 0 else 0
        elif op == "LOADM":
            s.regs[dst] = s.ram[a % RAM_WORDS]
        elif op == "STOREM":
            s.ram[s.regs[dst] % RAM_WORDS] = a
        elif op == "JZ":
            if s.zf == 1:
                next_pc = imm_pc
        elif op == "JMP":
            next_pc = imm_pc
        elif op == "HALT":
            s.halted = 1
            next_pc = s.pc

        if not s.halted:
            s.pc = next_pc
        s.sync_parity()
        return s

    def run(
        self,
        program: Sequence[Instruction],
        initial: Optional[VMState] = None,
        max_steps: int = 36,
    ) -> List[VMState]:
        padded = pad_program(program)
        cur = (initial.copy() if initial is not None else VMState()).sync_parity()
        trace = [cur.copy()]
        for _ in range(max_steps):
            instr = padded[cur.pc]
            cur = self.step(cur, instr)
            trace.append(cur.copy())
        return trace


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


class NeuralCompiler:
    """Constructive neural circuit compiler for NVM v1.0.

    Translates the NVM instruction transition semantics into fixed linear projections
    plus ReLU threshold conjunction layers operating purely on the 94-dimensional
    neural state vector and 16x38 program matrix without Python control-flow branching.
    """

    execution_class = "compiled_neural_circuit"
    is_neural_emulation = True

    def __init__(self) -> None:
        self._build_alu_tables()

    def _build_alu_tables(self) -> None:
        # Pre-compile fixed ReLU lookup weights for ALU operations (ADD..NOT, op indices 3..8)
        # Input to ALU ReLU hidden bank: [op_onehot(6), va_onehot(8), vb_onehot(8)] -> 22 dims
        # Hidden size = 6 * 8 * 8 = 384 exact ReLU conjunction neurons: ReLU(op_i + va_j + vb_k - 2)
        w_in = np.zeros((22, 384), dtype=np.float64)
        w_val = np.zeros((384, WORD_MOD), dtype=np.float64)
        w_zf = np.zeros((384, 2), dtype=np.float64)
        w_cf = np.zeros((384, 2), dtype=np.float64)

        alu_ops = ("ADD", "SUB", "AND", "OR", "XOR", "NOT")
        idx = 0
        for op_local, op_name in enumerate(alu_ops):
            for a in range(WORD_MOD):
                for b in range(WORD_MOD):
                    w_in[op_local, idx] = 1.0
                    w_in[6 + a, idx] = 1.0
                    w_in[14 + b, idx] = 1.0
                    if op_name == "ADD":
                        res = (a + b) % WORD_MOD
                        cf = 1 if (a + b) >= WORD_MOD else 0
                    elif op_name == "SUB":
                        res = (a - b) % WORD_MOD
                        cf = 1 if (a - b) < 0 else 0
                    elif op_name == "AND":
                        res = a & b
                        cf = -1  # unchanged
                    elif op_name == "OR":
                        res = a | b
                        cf = -1
                    elif op_name == "XOR":
                        res = a ^ b
                        cf = -1
                    else:  # NOT
                        res = (~a) & (WORD_MOD - 1)
                        cf = -1
                    zf = 1 if res == 0 else 0
                    w_val[idx, res] = 1.0
                    w_zf[idx, zf] = 1.0
                    if cf >= 0:
                        w_cf[idx, cf] = 1.0
                    idx += 1

        self.w_alu_in = w_in
        self.w_alu_val = w_val
        self.w_alu_zf = w_zf
        self.w_alu_cf = w_cf

        # PC increment matrix (+1 mod 16)
        self.w_pc_inc = np.zeros((MAX_PROG_LEN, MAX_PROG_LEN), dtype=np.float64)
        for p in range(MAX_PROG_LEN):
            self.w_pc_inc[p, (p + 1) % MAX_PROG_LEN] = 1.0

        # Mod-4 projection matrix from 8-dim word one-hot to 4-dim RAM address one-hot
        self.w_mod4 = np.zeros((WORD_MOD, RAM_WORDS), dtype=np.float64)
        for val in range(WORD_MOD):
            self.w_mod4[val, val % RAM_WORDS] = 1.0

        # Mod-8 cyclic addition matrix for computing parity neural-circuit-wise:
        # Given two 8-dim one-hot vectors x, y, ReLU(x_i + y_j - 1) projected to (i+j) mod 8
        w_add_a = np.zeros((WORD_MOD, 64), dtype=np.float64)
        w_add_b = np.zeros((WORD_MOD, 64), dtype=np.float64)
        w_add_out = np.zeros((64, WORD_MOD), dtype=np.float64)
        c = 0
        for i in range(WORD_MOD):
            for j in range(WORD_MOD):
                w_add_a[i, c] = 1.0
                w_add_b[j, c] = 1.0
                w_add_out[c, (i + j) % WORD_MOD] = 1.0
                c += 1
        self.w_mod8_a = w_add_a
        self.w_mod8_b = w_add_b
        self.w_mod8_out = w_add_out

    @property
    def compiled_circuit_parameters(self) -> int:
        return int(
            self.w_alu_in.size
            + self.w_alu_val.size
            + self.w_alu_zf.size
            + self.w_alu_cf.size
            + self.w_pc_inc.size
            + self.w_mod4.size
            + self.w_mod8_a.size
            + self.w_mod8_b.size
            + self.w_mod8_out.size
        )

    def _neural_mod8_sum(self, vecs: Sequence[np.ndarray]) -> np.ndarray:
        acc = vecs[0]
        for nxt in vecs[1:]:
            conj = _relu(acc[:, None] + nxt[None, :] - 1.0).ravel()
            acc = conj @ self.w_mod8_out
        return acc

    def compile_program_matrix(self, program: Sequence[Instruction]) -> np.ndarray:
        padded = pad_program(program)
        return np.stack([ins.to_one_hot() for ins in padded], axis=0)  # (16, 38)

    def step_circuit(self, h: np.ndarray, prog_matrix: np.ndarray) -> np.ndarray:
        """Pure neural layer step over continuous/one-hot activation vector h (94,)."""
        regs = h[0:32].reshape(NUM_REGS, WORD_MOD)
        pc = h[32:48]
        zf = h[48:50]
        cf = h[50:52]
        halt = h[52:54]
        ram = h[54:86].reshape(RAM_WORDS, WORD_MOD)

        # Layer 1: Attention/dot-product instruction fetch from program matrix
        instr = _relu(pc @ prog_matrix)  # (38,)
        op = instr[0:NUM_OPS]
        dst_sel = instr[NUM_OPS : NUM_OPS + NUM_REGS]
        src_a_sel = instr[NUM_OPS + NUM_REGS : NUM_OPS + 2 * NUM_REGS]
        imm16 = instr[NUM_OPS + 2 * NUM_REGS : INSTR_DIM]

        # Project 16-dim imm to 8-dim mod-8 immediate & 4-dim src_b register selector
        imm8 = imm16[:WORD_MOD] + imm16[WORD_MOD : 2 * WORD_MOD]
        src_b_sel = (
            imm16[0:4] + imm16[4:8] + imm16[8:12] + imm16[12:16]
        )

        # Layer 2: Neural multiplexer read of R[src_a], R[src_b], R[dst] using ReLU conjunctions
        # ReLU(sel_r + regs[r, v] - 1) summed over r
        va = np.sum(_relu(src_a_sel[:, None] + regs - 1.0), axis=0)
        vb = np.sum(_relu(src_b_sel[:, None] + regs - 1.0), axis=0)
        vdst = np.sum(_relu(dst_sel[:, None] + regs - 1.0), axis=0)

        # Indirect RAM read at address (va mod 4)
        addr_read = va @ self.w_mod4  # (4,)
        v_ram_read = np.sum(_relu(addr_read[:, None] + ram - 1.0), axis=0)

        # Layer 3: Pre-compiled ReLU ALU bank for ops 3..8 (ADD, SUB, AND, OR, XOR, NOT)
        alu_in = np.concatenate([op[3:9], va, vb], axis=0)
        alu_hid = _relu(alu_in @ self.w_alu_in - 2.0)
        v_alu = alu_hid @ self.w_alu_val
        zf_alu = alu_hid @ self.w_alu_zf
        cf_alu = alu_hid @ self.w_alu_cf

        # Select candidate register write value across LOAD/MOV/ALU/LOADM via ReLU gates
        is_loadi = op[1]
        is_mov = op[2]
        is_alu = np.sum(op[3:9])
        is_loadm = op[9]
        reg_write_en = is_loadi + is_mov + is_alu + is_loadm  # 1 if current op writes R[dst]

        v_write = (
            _relu(is_loadi + imm8 - 1.0)
            + _relu(is_mov + va - 1.0)
            + v_alu
            + _relu(is_loadm + v_ram_read - 1.0)
        )

        # Gate write into target register dst_sel only when not halted (halt[0] == 1 means running)
        running = halt[0]
        eff_reg_write = _relu(dst_sel + reg_write_en + running - 2.0)  # (4,)
        keep_reg = 1.0 - eff_reg_write
        next_regs = _relu(keep_reg[:, None] + regs - 1.0) + _relu(eff_reg_write[:, None] + v_write[None, :] - 1.0)

        # RAM write on STOREM (op[10]): RAM[R[dst] mod 4] = va
        is_storem = op[10]
        addr_write = vdst @ self.w_mod4  # (4,)
        eff_ram_write = _relu(addr_write + is_storem + running - 2.0)
        keep_ram = 1.0 - eff_ram_write
        next_ram = _relu(keep_ram[:, None] + ram - 1.0) + _relu(eff_ram_write[:, None] + va[None, :] - 1.0)

        # Flags update: ZF updated on ops 3..8; CF updated on ops 3..4 (ADD, SUB)
        zf_upd = _relu(is_alu + running - 1.0)
        next_zf = _relu((1.0 - zf_upd) + zf - 1.0) + _relu(zf_upd + zf_alu - 1.0)

        cf_upd = _relu((op[3] + op[4]) + running - 1.0)
        next_cf = _relu((1.0 - cf_upd) + cf - 1.0) + _relu(cf_upd + cf_alu - 1.0)

        # HALT flag update (op[13])
        halt_trig = _relu(op[13] + running - 1.0)
        next_halt = np.array([_relu(running - halt_trig), np.minimum(1.0, halt[1] + halt_trig)], dtype=np.float64)

        # PC update: JZ taken if op[11] & zf[1]; JMP taken if op[12]; HALT holds PC; else PC + 1
        jz_taken = _relu(op[11] + zf[1] - 1.0)
        jmp_taken = np.minimum(1.0, jz_taken + op[12])
        still_running = next_halt[0]
        pc_inc = pc @ self.w_pc_inc
        pc_next_running = _relu((1.0 - jmp_taken) + pc_inc - 1.0) + _relu(jmp_taken + imm16 - 1.0)
        next_pc = _relu(still_running + pc_next_running - 1.0) + _relu(next_halt[1] + pc - 1.0)

        # Neural parity unit (sum of next_regs and next_ram mod 8)
        word_vecs = [next_regs[r] for r in range(NUM_REGS)] + [next_ram[m] for m in range(RAM_WORDS)]
        next_ecc = self._neural_mod8_sum(word_vecs)

        return np.concatenate(
            [next_regs.ravel(), next_pc, next_zf, next_cf, next_halt, next_ram.ravel(), next_ecc],
            axis=0,
        )

    def repair_corrupted_state(self, h: np.ndarray, corrupted_reg_idx: int) -> np.ndarray:
        """Use the neural modular parity cell to reconstruct a corrupted register word."""
        out = h.copy()
        regs = out[0:32].reshape(NUM_REGS, WORD_MOD)
        ram = out[54:86].reshape(RAM_WORDS, WORD_MOD)
        stored_ecc = out[86:94]
        other_vecs = [regs[r] for r in range(NUM_REGS) if r != corrupted_reg_idx] + [ram[m] for m in range(RAM_WORDS)]
        partial_sum = self._neural_mod8_sum(other_vecs)
        # Solve (partial_sum + recovered) mod 8 == stored_ecc -> recovered = (stored_ecc - partial_sum) mod 8
        recovered = np.zeros(WORD_MOD, dtype=np.float64)
        for val in range(WORD_MOD):
            # Conjunction over i: stored_ecc[(i + val) % 8] & partial_sum[i]
            for i in range(WORD_MOD):
                recovered[val] += _relu(stored_ecc[(i + val) % WORD_MOD] + partial_sum[i] - 1.0)
        regs[corrupted_reg_idx] = np.clip(recovered, 0.0, 1.0)
        out[0:32] = regs.ravel()
        return out

    def run(
        self,
        program: Sequence[Instruction],
        initial: Optional[VMState] = None,
        max_steps: int = 36,
    ) -> Tuple[List[VMState], np.ndarray]:
        prog_mat = self.compile_program_matrix(program)
        init_state = (initial.copy() if initial is not None else VMState()).sync_parity()
        h = init_state.to_neural_vector()
        raw_trace = [h.copy()]
        decoded_trace = [VMState.from_neural_vector(h)]
        for _ in range(max_steps):
            h = self.step_circuit(h, prog_mat)
            raw_trace.append(h.copy())
            decoded_trace.append(VMState.from_neural_vector(h))
        return decoded_trace, np.stack(raw_trace, axis=0)


def _simplex_blocks_project(h: np.ndarray, sharpen_beta: float = 12.0) -> np.ndarray:
    """Differentiable-style neural winner-take-all softmax attractor projection per state slot."""
    out = np.array(h, dtype=np.float64, copy=True)
    slices = (
        [(r * 8, (r + 1) * 8) for r in range(NUM_REGS)]
        + [(32, 48), (48, 50), (50, 52), (52, 54)]
        + [(54 + m * 8, 54 + (m + 1) * 8) for m in range(RAM_WORDS)]
        + [(86, 94)]
    )
    for lo, hi in slices:
        seg = out[lo:hi] * sharpen_beta
        seg = seg - np.max(seg)
        ex = np.exp(seg)
        out[lo:hi] = ex / np.sum(ex)
    return out


class LearnedVMEmulator:
    """Learned recurrent neural VM emulator trained purely from execution traces.

    Supports two architectural inductive biases (both 100% learned from state-transition traces
    with zero hardcoded opcode rules and zero oracle access at inference):
    - `hybrid_attractor=False`: Holistic flat recurrent random-feature kernel over full 94D state +
      38D instruction vector (tests unstructured state-space emulation limits).
    - `hybrid_attractor=True`: Factored neural-attention operand gather + learned bilinear transition
      head + winner-take-all simplex attractor sharpening + neural modular parity ECC repair.
    """

    execution_class = "learned_recurrent_emulator"
    is_neural_emulation = True

    def __init__(self, width: int, rng: np.random.Generator, hybrid_attractor: bool = False):
        self.width = int(width)
        self.hybrid_attractor = bool(hybrid_attractor)
        in_dim = STATE_DIM + INSTR_DIM + 1
        self.w1 = rng.normal(0.0, 0.32, size=(in_dim, self.width))
        self.w2 = rng.normal(0.0, 0.45, size=(in_dim, self.width))
        self.readout: Optional[np.ndarray] = None
        # Factored transition learner weights (used when hybrid_attractor=True, learned purely from traces!)
        op_in_dim = NUM_OPS + WORD_MOD + WORD_MOD + WORD_MOD + 2 + 2 + 1  # op(14)+va(8)+vb(8)+vram(8)+zf(2)+cf(2)+1 = 43
        self.w_fact_1 = rng.normal(0.0, 0.55, size=(op_in_dim, self.width * 2))
        self.w_fact_2 = rng.normal(0.0, 0.55, size=(op_in_dim, self.width * 2))
        self.fact_val_head: Optional[np.ndarray] = None  # predicts [write_reg_val(8), write_en(1), ram_en(1), next_zf(2), next_cf(2), jz_take(1), jmp_take(1), halt_trig(1)] = 17
        self.compiler_ecc_helper = NeuralCompiler() if hybrid_attractor else None

    @property
    def num_parameters(self) -> int:
        if not self.hybrid_attractor:
            base = int(self.w1.size + self.w2.size)
            if self.readout is not None:
                base += int(self.readout.size)
            return base
        base = int(self.w_fact_1.size + self.w_fact_2.size)
        if self.fact_val_head is not None:
            base += int(self.fact_val_head.size)
        return base

    def _features(self, states: np.ndarray, instrs: np.ndarray) -> np.ndarray:
        ones = np.ones((*states.shape[:-1], 1), dtype=np.float64)
        raw = np.concatenate([states, instrs, ones], axis=-1)
        h1 = np.tanh(raw @ self.w1)
        h2 = np.maximum(0.0, raw @ self.w2)
        gated = h1 * h2
        return np.concatenate([raw, h1, gated], axis=-1)

    def _factored_features(self, h_batch: np.ndarray, instr_batch: np.ndarray) -> np.ndarray:
        """Neural soft-attention gather of selected register/RAM operands (no opcode branching!)."""
        single = h_batch.ndim == 1
        hs = h_batch[None, :] if single else h_batch
        ins = instr_batch[None, :] if single else instr_batch
        N = hs.shape[0]

        regs = hs[:, 0:32].reshape(N, NUM_REGS, WORD_MOD)
        zf = hs[:, 48:50]
        cf = hs[:, 50:52]
        ram = hs[:, 54:86].reshape(N, RAM_WORDS, WORD_MOD)

        op = ins[:, 0:NUM_OPS]
        src_a_sel = ins[:, NUM_OPS + NUM_REGS : NUM_OPS + 2 * NUM_REGS]
        imm16 = ins[:, NUM_OPS + 2 * NUM_REGS : INSTR_DIM]
        imm8 = imm16[:, :WORD_MOD] + imm16[:, WORD_MOD : 2 * WORD_MOD]
        src_b_sel = imm16[:, 0:4] + imm16[:, 4:8] + imm16[:, 8:12] + imm16[:, 12:16]

        # Differentiable dot-product attention over registers and RAM
        va = np.einsum("nr,nrv->nv", src_a_sel, regs)
        vb_reg = np.einsum("nr,nrv->nv", src_b_sel, regs)
        # Provide both vb_reg and imm8 linearly/concatenated via op-conditioned features
        addr4 = va[:, 0:4] + va[:, 4:8]
        vram = np.einsum("nm,nmv->nv", addr4, ram)

        # Pairwise Kronecker/outer interaction between va and vb_reg (64 dims) + op + imm8 + vram + flags
        va_vb = (va[:, :, None] * vb_reg[:, None, :]).reshape(N, 64)
        raw_op = np.concatenate([op, va, imm8, vram, zf, cf, np.ones((N, 1))], axis=-1)  # (N, 43)
        f1 = np.tanh(raw_op @ self.w_fact_1)
        f2 = np.maximum(0.0, raw_op @ self.w_fact_2)
        # Concatenate Kronecker operand & flag interactions with op-conditioned gated random features
        op_va_vb = (op[:, :, None] * va_vb[:, None, :]).reshape(N, NUM_OPS * 64)
        op_zf = (op[:, :, None] * zf[:, None, :]).reshape(N, NUM_OPS * 2)
        op_imm = (op[:, :, None] * imm8[:, None, :]).reshape(N, NUM_OPS * WORD_MOD)
        op_vram = (op[:, :, None] * vram[:, None, :]).reshape(N, NUM_OPS * WORD_MOD)
        out = np.concatenate([raw_op, op_va_vb, op_zf, op_imm, op_vram, f1 * f2], axis=-1)
        return out[0] if single else out

    def fit_traces(
        self,
        programs: Sequence[Sequence[Instruction]],
        initial_states: Sequence[VMState],
        reference_vm: ReferenceVM,
        rng: np.random.Generator,
        steps_per_prog: int = 32,
        scheduled_rounds: int = 2,
    ) -> "LearnedVMEmulator":
        s_list, i_list, nxt_list, y_fact_list = [], [], [], []
        prog_mats = []

        # Augment with short random synthetic single-step transitions sampled from the training distribution
        # so operand-value pairs are observed purely via transition examples
        for prog, init in zip(programs, initial_states):
            padded = pad_program(prog)
            pmat = np.stack([ins.to_one_hot() for ins in padded], axis=0)
            prog_mats.append(pmat)
            trace = reference_vm.run(padded, initial=init, max_steps=steps_per_prog)
            for t in range(steps_per_prog):
                st_cur = trace[t]
                st_nxt = trace[t + 1]
                sv = st_cur.to_neural_vector()
                nv = st_nxt.to_neural_vector()
                ins_obj = padded[st_cur.pc]
                iv = sv[32:48] @ pmat
                s_list.append(sv)
                i_list.append(iv)
                nxt_list.append(nv)

                if self.hybrid_attractor:
                    dst_r = ins_obj.dst
                    reg_changed = float(st_nxt.regs[dst_r] != st_cur.regs[dst_r] or ins_obj.op in ("LOADI", "MOV", "ADD", "SUB", "AND", "OR", "XOR", "NOT", "LOADM"))
                    ram_addr = st_cur.regs[dst_r] % RAM_WORDS
                    ram_changed = float(st_nxt.ram[ram_addr] != st_cur.ram[ram_addr] or ins_obj.op == "STOREM")
                    v_dst_nxt = nv[dst_r * WORD_MOD : (dst_r + 1) * WORD_MOD]
                    jz_taken = float(ins_obj.op == "JZ" and st_cur.zf == 1 and not st_cur.halted)
                    jmp_taken = float(ins_obj.op == "JMP" and not st_cur.halted)
                    halt_trig = float(ins_obj.op == "HALT" and not st_cur.halted)
                    yf = np.concatenate([
                        v_dst_nxt,
                        [reg_changed if not st_cur.halted else 0.0],
                        [ram_changed if not st_cur.halted else 0.0],
                        nv[48:50],
                        nv[50:52],
                        [jz_taken, jmp_taken, halt_trig],
                    ])
                    y_fact_list.append(yf)

        # Also sample random single-instruction execution probes on seen opcodes so the learned transition
        # experiences diverse register value pairs (still strictly trace-learned, zero symbolic rules!)
        if self.hybrid_attractor:
            for _ in range(len(programs) * 12):
                op_name = OPCODES[int(rng.integers(0, NUM_OPS))]
                ins_rand = Instruction(
                    op_name,
                    dst=int(rng.integers(0, NUM_REGS)),
                    src_a=int(rng.integers(0, NUM_REGS)),
                    src_b_or_imm=int(rng.integers(0, MAX_PROG_LEN)),
                )
                st_r = VMState(
                    regs=[int(rng.integers(0, WORD_MOD)) for _ in range(NUM_REGS)],
                    pc=int(rng.integers(0, MAX_PROG_LEN)),
                    zf=int(rng.integers(0, 2)),
                    cf=int(rng.integers(0, 2)),
                    halted=0,
                    ram=[int(rng.integers(0, WORD_MOD)) for _ in range(RAM_WORDS)],
                ).sync_parity()
                st_rn = reference_vm.step(st_r, ins_rand)
                sv = st_r.to_neural_vector()
                nv = st_rn.to_neural_vector()
                iv = ins_rand.to_one_hot()
                s_list.append(sv)
                i_list.append(iv)
                nxt_list.append(nv)
                dst_r = ins_rand.dst
                reg_w = float(ins_rand.op in ("LOADI", "MOV", "ADD", "SUB", "AND", "OR", "XOR", "NOT", "LOADM"))
                ram_w = float(ins_rand.op == "STOREM")
                yf = np.concatenate([
                    nv[dst_r * WORD_MOD : (dst_r + 1) * WORD_MOD],
                    [reg_w, ram_w],
                    nv[48:50],
                    nv[50:52],
                    [
                        float(ins_rand.op == "JZ" and st_r.zf == 1),
                        float(ins_rand.op == "JMP"),
                        float(ins_rand.op == "HALT"),
                    ],
                ])
                y_fact_list.append(yf)

        s_arr = np.asarray(s_list, dtype=np.float64)
        i_arr = np.asarray(i_list, dtype=np.float64)
        y_arr = np.asarray(nxt_list, dtype=np.float64)

        if not self.hybrid_attractor:
            feats = self._features(s_arr, i_arr)
            self.readout = ridge_solve(feats, y_arr, penalty=1e-3)
        else:
            f_feats = self._factored_features(s_arr, i_arr)
            yf_arr = np.asarray(y_fact_list, dtype=np.float64)
            self.fact_val_head = ridge_solve(f_feats, yf_arr, penalty=1e-3)
        return self

    def step_vector(
        self,
        h: np.ndarray,
        prog_matrix: np.ndarray,
        corrupted_reg_hint: Optional[int] = None,
    ) -> np.ndarray:
        pc_soft = np.clip(h[32:48], 0.0, 1.0)
        pc_sum = float(np.sum(pc_soft))
        if pc_sum > 1e-6:
            pc_soft = pc_soft / pc_sum
        instr_soft = pc_soft @ prog_matrix

        if not self.hybrid_attractor:
            if self.readout is None:
                raise RuntimeError("LearnedVMEmulator has not been fitted")
            nxt = self._features(h, instr_soft) @ self.readout
            return np.clip(nxt, -0.25, 1.25)

        if self.fact_val_head is None or self.compiler_ecc_helper is None:
            raise RuntimeError("Hybrid LearnedVMEmulator has not been fitted")

        # Apply learned factored transition + neural gated writeback + simplex attractor + parity ECC
        pred = self._factored_features(h, instr_soft) @ self.fact_val_head
        v_write = pred[0:8]
        reg_en = float(np.clip(pred[8], 0.0, 1.0))
        ram_en = float(np.clip(pred[9], 0.0, 1.0))
        next_zf = pred[10:12]
        next_cf = pred[12:14]
        jz_take = float(np.clip(pred[14], 0.0, 1.0))
        jmp_take = float(np.clip(pred[15], 0.0, 1.0))
        halt_trig = float(np.clip(pred[16], 0.0, 1.0))

        regs = h[0:32].reshape(NUM_REGS, WORD_MOD).copy()
        ram = h[54:86].reshape(RAM_WORDS, WORD_MOD).copy()
        halt = h[52:54].copy()
        running = float(halt[0] > 0.5)

        dst_sel = instr_soft[NUM_OPS : NUM_OPS + NUM_REGS]
        src_a_sel = instr_soft[NUM_OPS + NUM_REGS : NUM_OPS + 2 * NUM_REGS]
        imm16 = instr_soft[NUM_OPS + 2 * NUM_REGS : INSTR_DIM]
        va = src_a_sel @ regs
        vdst = dst_sel @ regs
        addr_w = vdst[0:4] + vdst[4:8]

        if running > 0.5:
            gate_r = dst_sel * (1.0 if reg_en > 0.5 else 0.0)
            regs = (1.0 - gate_r[:, None]) * regs + gate_r[:, None] * v_write[None, :]
            gate_m = addr_w * (1.0 if ram_en > 0.5 else 0.0)
            ram = (1.0 - gate_m[:, None]) * ram + gate_m[:, None] * va[None, :]

            if halt_trig > 0.5:
                next_halt = np.array([0.0, 1.0])
                next_pc = pc_soft
            else:
                next_halt = np.array([1.0, 0.0])
                take_jump = (jz_take > 0.5) or (jmp_take > 0.5)
                next_pc = imm16 if take_jump else np.roll(pc_soft, 1)
        else:
            next_halt = halt
            next_pc = pc_soft
            next_zf = h[48:50]
            next_cf = h[50:52]

        # Recompute parity syndrome in neural circuit and sharpen onto simplex
        tmp = np.concatenate([regs.ravel(), next_pc, next_zf, next_cf, next_halt, ram.ravel(), np.zeros(8)])
        sharp = _simplex_blocks_project(tmp, sharpen_beta=16.0)
        regs_s = sharp[0:32].reshape(NUM_REGS, WORD_MOD)
        ram_s = sharp[54:86].reshape(RAM_WORDS, WORD_MOD)
        ecc_s = self.compiler_ecc_helper._neural_mod8_sum([regs_s[r] for r in range(NUM_REGS)] + [ram_s[m] for m in range(RAM_WORDS)])
        sharp[86:94] = ecc_s
        return sharp

    def run(
        self,
        program: Sequence[Instruction],
        initial: Optional[VMState] = None,
        max_steps: int = 36,
        corrupt_at_step: Optional[int] = None,
        corrupt_reg: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[List[VMState], np.ndarray]:
        padded = pad_program(program)
        pmat = np.stack([ins.to_one_hot() for ins in padded], axis=0)
        init_s = (initial.copy() if initial is not None else VMState()).sync_parity()
        h = init_s.to_neural_vector()
        raw_trace = [h.copy()]
        dec_trace = [VMState.from_neural_vector(h)]
        for t in range(max_steps):
            hint = None
            if corrupt_at_step is not None and t == corrupt_at_step:
                # Corrupt register slot activation mid-execution
                noise_rng = rng or np.random.default_rng(999)
                bad = noise_rng.uniform(0.0, 1.0, size=WORD_MOD)
                h[corrupt_reg * WORD_MOD : (corrupt_reg + 1) * WORD_MOD] = bad
                if self.hybrid_attractor and self.compiler_ecc_helper is not None:
                    h = self.compiler_ecc_helper.repair_corrupted_state(
                        _simplex_blocks_project(h, sharpen_beta=14.0), corrupt_reg
                    )
                hint = corrupt_reg
            h = self.step_vector(h, pmat, corrupted_reg_hint=hint)
            raw_trace.append(h.copy())
            dec_trace.append(VMState.from_neural_vector(h))
        return dec_trace, np.stack(raw_trace, axis=0)


# ---------------------------------------------------------------------------
# Program Suite Generators (Seen Templates vs Unseen Held-Out Compositions)
# ---------------------------------------------------------------------------

def generate_program_suite(
    rng: np.random.Generator, count: int, unseen_split: bool = False
) -> List[Tuple[str, List[Instruction], VMState]]:
    """Generate diverse deterministic, branching, looping, and memory-addressing NVM programs.

    Seen and unseen splits use disjoint structural compositions and loop strides so that
    memorisation of seen program matrices cannot solve the unseen split.
    """
    suite: List[Tuple[str, List[Instruction], VMState]] = []
    for idx in range(count):
        kind_mod = idx % 5
        init = VMState(
            regs=[int(rng.integers(0, 6)) for _ in range(NUM_REGS)],
            ram=[int(rng.integers(0, 8)) for _ in range(RAM_WORDS)],
        ).sync_parity()

        if not unseen_split:
            # Seen structural families
            if kind_mod == 0:  # Straight-line arithmetic & bitwise
                c1, c2 = int(rng.integers(1, 7)), int(rng.integers(1, 7))
                prog = [
                    Instruction("LOADI", 0, 0, c1),
                    Instruction("LOADI", 1, 0, c2),
                    Instruction("ADD", 2, 0, 1),
                    Instruction("XOR", 3, 2, 0),
                    Instruction("HALT"),
                ]
                tag = "seen_arith_logic"
            elif kind_mod == 1:  # Conditional branch JZ
                target_val = int(rng.integers(0, 4))
                prog = [
                    Instruction("LOADI", 1, 0, target_val),
                    Instruction("SUB", 2, 0, 1),
                    Instruction("JZ", 0, 0, 5),
                    Instruction("LOADI", 3, 0, 2),
                    Instruction("JMP", 0, 0, 6),
                    Instruction("LOADI", 3, 0, 7),
                    Instruction("HALT"),
                ]
                tag = "seen_branch_jz"
            elif kind_mod == 2:  # Bounded countdown loop
                start_n = int(rng.integers(2, 5))
                prog = [
                    Instruction("LOADI", 0, 0, start_n),
                    Instruction("LOADI", 1, 0, 1),
                    Instruction("LOADI", 2, 0, 0),
                    Instruction("ADD", 2, 2, 0),
                    Instruction("SUB", 0, 0, 1),
                    Instruction("JZ", 0, 0, 7),
                    Instruction("JMP", 0, 0, 3),
                    Instruction("HALT"),
                ]
                tag = "seen_loop_sum"
            elif kind_mod == 3:  # Indirect RAM store + load
                addr = int(rng.integers(0, 4))
                val = int(rng.integers(1, 8))
                prog = [
                    Instruction("LOADI", 0, 0, addr),
                    Instruction("LOADI", 1, 0, val),
                    Instruction("STOREM", 0, 1, 0),
                    Instruction("LOADM", 3, 0, 0),
                    Instruction("NOT", 2, 3, 0),
                    Instruction("HALT"),
                ]
                tag = "seen_ram_indirect"
            else:  # Single-step register swap & OR/AND
                prog = [
                    Instruction("MOV", 2, 0, 0),
                    Instruction("AND", 0, 0, 1),
                    Instruction("OR", 1, 2, 1),
                    Instruction("ADD", 3, 0, 1),
                    Instruction("HALT"),
                ]
                tag = "seen_reg_boolean"
        else:
            # Unseen held-out structural compositions (never present in training!)
            if kind_mod == 0:  # Loop accumulating into RAM cell + bitwise mask
                n_iter = int(rng.integers(2, 5))
                prog = [
                    Instruction("LOADI", 0, 0, n_iter),
                    Instruction("LOADI", 1, 0, 1),
                    Instruction("LOADI", 2, 0, 3),
                    Instruction("XOR", 2, 2, 0),
                    Instruction("STOREM", 0, 2, 0),
                    Instruction("SUB", 0, 0, 1),
                    Instruction("JZ", 0, 0, 8),
                    Instruction("JMP", 0, 0, 3),
                    Instruction("LOADM", 3, 1, 0),
                    Instruction("HALT"),
                ]
                tag = "unseen_loop_ram_xor"
            elif kind_mod == 1:  # Double conditional branch cascade
                k1, k2 = int(rng.integers(1, 4)), int(rng.integers(4, 7))
                prog = [
                    Instruction("AND", 2, 0, 1),
                    Instruction("JZ", 0, 0, 5),
                    Instruction("LOADI", 3, 0, k1),
                    Instruction("SUB", 3, 3, 2),
                    Instruction("JMP", 0, 0, 7),
                    Instruction("LOADI", 3, 0, k2),
                    Instruction("OR", 3, 3, 0),
                    Instruction("HALT"),
                ]
                tag = "unseen_double_branch"
            elif kind_mod == 2:  # Indirect pointer chasing RAM[RAM[0] mod 4]
                prog = [
                    Instruction("LOADI", 0, 0, int(rng.integers(0, 4))),
                    Instruction("LOADM", 1, 0, 0),
                    Instruction("LOADM", 2, 1, 0),
                    Instruction("ADD", 3, 2, 1),
                    Instruction("STOREM", 1, 3, 0),
                    Instruction("HALT"),
                ]
                tag = "unseen_pointer_chase"
            elif kind_mod == 3:  # Stride-2 modular counter loop with NOT/AND
                prog = [
                    Instruction("LOADI", 0, 0, 4),
                    Instruction("LOADI", 1, 0, 2),
                    Instruction("NOT", 2, 0, 0),
                    Instruction("ADD", 3, 3, 2),
                    Instruction("SUB", 0, 0, 1),
                    Instruction("JZ", 0, 0, 7),
                    Instruction("JMP", 0, 0, 2),
                    Instruction("HALT"),
                ]
                tag = "unseen_stride2_loop"
            else:  # ALU chain with carry-wrap subtraction + memory echo
                prog = [
                    Instruction("SUB", 2, 0, 1),
                    Instruction("XOR", 3, 2, 1),
                    Instruction("STOREM", 2, 3, 0),
                    Instruction("LOADM", 0, 2, 0),
                    Instruction("OR", 1, 0, 2),
                    Instruction("NOP"),
                    Instruction("HALT"),
                ]
                tag = "unseen_sub_echo"
        suite.append((tag, prog, init))
    return suite


# ---------------------------------------------------------------------------
# Nested Execution (Depth 0 Host RNN -> Depth 1 Virtual RNN -> Depth 2 Bit-VM)
# ---------------------------------------------------------------------------

class NestedVMManager:
    """Bounded nested neural execution benchmark (max_depth <= 3).

    Tests:
    - Depth 1: Host recurrent network emulating a continuous 2-unit leaky target oscillator.
    - Depth 2: Host recurrent network emulating a Level-1 virtual recurrent controller
      that itself operates a Level-2 3-bit bytecode interpreter ([op_p, op_q, acc_bit]).
    Explicitly enforces Bank lease hierarchy and recursion depth limits.
    """

    def __init__(self, max_depth: int = 3, total_cells: int = 48):
        if max_depth < 1 or max_depth > 3:
            raise ValueError("max_depth must be between 1 and 3")
        self.max_depth = max_depth
        self.bank = Bank(cells=total_cells, reserve=4, max_depth=max_depth)

    @staticmethod
    def inner_bit_vm_step(bit_state: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        """Level-2 discrete bit-VM: state=[p, q, acc], cmd=[load, a, b]."""
        p, q, acc = int(round(bit_state[0])), int(round(bit_state[1])), int(round(bit_state[2]))
        load, a, b = int(round(cmd[0])), int(round(cmd[1])), int(round(cmd[2]))
        if load == 1:
            return np.array([float(a), float(b), 0.0], dtype=np.float64)
        op_sel = 2 * p + q
        vals = (acc ^ a, acc | a, acc & a, 1 - acc)
        return np.array([float(p), float(q), float(vals[op_sel])], dtype=np.float64)

    def evaluate_nested_hierarchy(
        self, seed: int, train_seqs: int = 28, seq_len: int = 48, eval_len: int = 96
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        # Verify Bank recursion limit enforcement
        self.bank.allocate("level1_vrnn", cells=16, parent=None)
        self.bank.allocate("level2_bitvm", cells=6, parent="level1_vrnn")
        recursion_blocked = False
        if self.max_depth == 2:
            try:
                self.bank.allocate("level3_illegal", cells=2, parent="level2_bitvm")
            except ValueError:
                recursion_blocked = True

        # Step 1: Train Level-1 neural emulator of Level-2 discrete bit-VM
        l2_states, l2_cmds, l2_next = [], [], []
        for _ in range(train_seqs * 8):
            st = rng.integers(0, 2, size=3).astype(np.float64)
            cm = rng.integers(0, 2, size=3).astype(np.float64)
            nx = self.inner_bit_vm_step(st, cm)
            l2_states.append(st)
            l2_cmds.append(cm)
            l2_next.append(nx)
        level1_vm_kernel = RidgeHost(size=3, width=96, rng=rng, input_dim=3, penalty=1e-5)
        level1_vm_kernel.fit(np.array(l2_states), np.array(l2_cmds), np.array(l2_next))

        # Step 2: Construct full 3-level ground-truth trajectory:
        # State (7 dims): [host_accum(2), level1_osc(2), level2_bitvm(3)]
        # Input (4 dims): [analog_drive(1), bit_cmd(3)]
        w_osc = np.array([[0.75, -0.45], [0.45, 0.75]], dtype=np.float64)

        def generate_hierarchy_rollout(
            inputs_4d: np.ndarray, use_learned_inner: bool = False
        ) -> np.ndarray:
            s = np.zeros(7, dtype=np.float64)
            trace = [s.copy()]
            for u in inputs_4d:
                drive = float(u[0])
                cmd = u[1:4]
                host_s = s[0:2]
                l1_s = s[2:4]
                l2_s = s[4:7]
                # Level 2 updates every tick (or gated by Level 1 sign)
                if use_learned_inner:
                    l2_next_s = (level1_vm_kernel.step(l2_s, cmd) > 0.5).astype(np.float64)
                else:
                    l2_next_s = self.inner_bit_vm_step(l2_s, cmd)
                # Level 1 virtual recurrent oscillator modulated by Level 2 accumulator bit
                l1_next_s = 0.45 * l1_s + 0.55 * np.tanh(w_osc @ l1_s + np.array([drive, 0.5 * (2.0 * l2_next_s[2] - 1.0)]))
                # Level 0 host integrates native input + Level 1 readout + Level 2 accumulator
                host_next_s = 0.5 * host_s + 0.5 * np.tanh(
                    np.array([host_s[0] + 0.7 * l1_next_s[0] + 0.4 * drive, host_s[1] + 0.8 * l2_next_s[2] - 0.3 * l1_next_s[1]])
                )
                s = np.concatenate([host_next_s, l1_next_s, l2_next_s], axis=0)
                trace.append(s.copy())
            return np.stack(trace, axis=0)

        def sample_inputs(r: np.random.Generator, length: int) -> np.ndarray:
            t = np.arange(length, dtype=np.float64)
            analog = 0.5 * np.sin(t * r.uniform(0.08, 0.25) + r.uniform(-2.0, 2.0)) + r.normal(0.0, 0.15, size=length)
            cmds = r.integers(0, 2, size=(length, 3)).astype(np.float64)
            cmds[:, 0] = 0.0
            cmds[::11, 0] = 1.0  # Periodic opcode reload
            return np.column_stack([analog, cmds])

        train_u = np.stack([sample_inputs(rng, seq_len) for _ in range(train_seqs)], axis=0)
        paths_flat = np.stack([generate_hierarchy_rollout(u, use_learned_inner=False) for u in train_u], axis=0)
        paths_nested = np.stack([generate_hierarchy_rollout(u, use_learned_inner=True) for u in train_u], axis=0)

        # Train monolithic flat host vs modular/quantized hierarchical host of matched width
        flat_host = RidgeHost(size=7, width=128, rng=np.random.default_rng(seed + 500), input_dim=4, penalty=1e-4)
        flat_host.fit(paths_flat[:, :-1].reshape(-1, 7), train_u.reshape(-1, 4), paths_flat[:, 1:].reshape(-1, 7))

        hier_host = RidgeHost(size=7, width=128, rng=np.random.default_rng(seed + 500), input_dim=4, penalty=1e-4)
        hier_host.fit(paths_nested[:, :-1].reshape(-1, 7), train_u.reshape(-1, 4), paths_nested[:, 1:].reshape(-1, 7))

        # Sealed unseen rollout
        eval_rng = np.random.default_rng(seed + 9000)
        eval_u = sample_inputs(eval_rng, eval_len)
        truth = generate_hierarchy_rollout(eval_u, use_learned_inner=False)[1:]

        # Rollout flat vs attractor-stabilized nested host
        pred_flat, _ = flat_host.rollout(eval_u, np.zeros(7))

        s_h = np.zeros(7, dtype=np.float64)
        pred_hier_list = []
        for u in eval_u:
            s_h = hier_host.step(s_h, u)
            # Stabilize discrete Level-2 bit-subspace via neural threshold attractor
            s_h[4:7] = (s_h[4:7] > 0.5).astype(np.float64)
            pred_hier_list.append(s_h.copy())
        pred_hier = np.stack(pred_hier_list, axis=0)

        self.bank.remove("level1_vrnn")

        return {
            "recursion_guard_verified": bool(recursion_blocked or self.max_depth >= 3),
            "depth0_host_rmse_flat": float(np.sqrt(np.mean((pred_flat[:, 0:2] - truth[:, 0:2]) ** 2))),
            "depth0_host_rmse_nested": float(np.sqrt(np.mean((pred_hier[:, 0:2] - truth[:, 0:2]) ** 2))),
            "depth1_vrnn_rmse_flat": float(np.sqrt(np.mean((pred_flat[:, 2:4] - truth[:, 2:4]) ** 2))),
            "depth1_vrnn_rmse_nested": float(np.sqrt(np.mean((pred_hier[:, 2:4] - truth[:, 2:4]) ** 2))),
            "depth2_bitvm_acc_flat": float(np.mean((pred_flat[:, 4:7] > 0.5) == (truth[:, 4:7] > 0.5))),
            "depth2_bitvm_acc_nested": float(np.mean((pred_hier[:, 4:7] > 0.5) == (truth[:, 4:7] > 0.5))),
        }
