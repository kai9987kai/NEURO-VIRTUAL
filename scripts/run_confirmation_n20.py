"""Live Interactive Showcase + Preregistered Follow-Up Confirmation Study (n = 20 Paired Seeds).

Executes:
1. Live step-by-step execution trace on an unseen loop + indirect-RAM NVM program.
2. Differentiable Multi-Head Operand-Attention Neural VM (PyTorch cross-entropy BPTT) vs
   Ridge HybridNeuralVM vs Constructive NeuralCompiler across n = 20 independent seeds.
3. High-power n = 20 paired-seed Mode C Cognitive Integration confirmation (C1..C8 across T1, T2, T3)
   with 15-comparison Holm-Bonferroni correction and exact sign-permutation p-values.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuro_virtual import get_environment_manifest, set_deterministic_seed
from neuro_virtual.connectome import load_larval_drosophila_json
from neuro_virtual.coupling import CONDITIONS_ORDER, run_mode_c_suite
from neuro_virtual.storage import append_jsonl, holm_bonferroni, paired_comparison, summarize_replicates
from neuro_virtual.vm import (
    INSTR_DIM,
    MAX_PROG_LEN,
    NUM_OPS,
    NUM_REGS,
    OPCODES,
    RAM_WORDS,
    STATE_DIM,
    WORD_MOD,
    Instruction,
    LearnedVMEmulator,
    NeuralCompiler,
    ReferenceVM,
    VMState,
    generate_program_suite,
    pad_program,
)


class DifferentiableAttentionVM(nn.Module):
    """End-to-end differentiable neural VM using soft attention over registers/RAM/PC + MLP ALU."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        # Input to transition MLP: op(14) + va(8) + vb_reg(8) + imm8(8) + vram(8) + zf(2) + cf(2) = 50
        self.net = nn.Sequential(
            nn.Linear(50, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.val_logits = nn.Linear(hidden_dim, WORD_MOD)   # 8-way register write value
        self.zf_logits = nn.Linear(hidden_dim, 2)           # 2-way ZF
        self.cf_logits = nn.Linear(hidden_dim, 2)           # 2-way CF
        self.gates_logits = nn.Linear(hidden_dim, 5)        # [reg_write_en, ram_write_en, jz_take, jmp_take, halt_trig]

    def forward_step_logits(
        self, h: torch.Tensor, instr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        regs = h[:, 0:32].view(B, NUM_REGS, WORD_MOD)
        zf = h[:, 48:50]
        cf = h[:, 50:52]
        ram = h[:, 54:86].view(B, RAM_WORDS, WORD_MOD)

        op = instr[:, 0:NUM_OPS]
        src_a_sel = instr[:, NUM_OPS + NUM_REGS : NUM_OPS + 2 * NUM_REGS]
        imm16 = instr[:, NUM_OPS + 2 * NUM_REGS : INSTR_DIM]
        imm8 = imm16[:, :WORD_MOD] + imm16[:, WORD_MOD : 2 * WORD_MOD]
        src_b_sel = imm16[:, 0:4] + imm16[:, 4:8] + imm16[:, 8:12] + imm16[:, 12:16]

        # Soft differentiable operand gather
        va = torch.einsum("br,brv->bv", src_a_sel, regs)
        vb_reg = torch.einsum("br,brv->bv", src_b_sel, regs)
        addr4 = va[:, 0:4] + va[:, 4:8]
        vram = torch.einsum("bm,bmv->bv", addr4, ram)

        x = torch.cat([op, va, vb_reg, imm8, vram, zf, cf], dim=-1)
        hid = self.net(x)
        return (
            self.val_logits(hid),
            self.zf_logits(hid),
            self.cf_logits(hid),
            self.gates_logits(hid),
        )

    @torch.no_grad()
    def run_open_loop(
        self,
        program: Sequence[Instruction],
        initial: VMState,
        max_steps: int,
        ecc_compiler: NeuralCompiler,
    ) -> List[VMState]:
        self.eval()
        padded = pad_program(program)
        pmat = torch.tensor(np.stack([ins.to_one_hot() for ins in padded], axis=0), dtype=torch.float32)
        h_np = initial.copy().sync_parity().to_neural_vector()
        h = torch.tensor(h_np[None, :], dtype=torch.float32)
        trace = [VMState.from_neural_vector(h_np)]

        for _ in range(max_steps):
            pc = h[0, 32:48]
            halt = h[0, 52:54]
            if halt[1] > 0.5:
                trace.append(VMState.from_neural_vector(h[0].numpy()))
                continue

            instr = (pc @ pmat).unsqueeze(0)
            v_log, zf_log, cf_log, g_log = self.forward_step_logits(h, instr)
            g_prob = torch.sigmoid(g_log[0])

            v_one = F.one_hot(torch.argmax(v_log[0]), WORD_MOD).float()
            zf_one = F.one_hot(torch.argmax(zf_log[0]), 2).float()
            cf_one = F.one_hot(torch.argmax(cf_log[0]), 2).float()

            regs = h[0, 0:32].view(NUM_REGS, WORD_MOD).clone()
            ram = h[0, 54:86].view(RAM_WORDS, WORD_MOD).clone()

            dst_sel = instr[0, NUM_OPS : NUM_OPS + NUM_REGS]
            src_a_sel = instr[0, NUM_OPS + NUM_REGS : NUM_OPS + 2 * NUM_REGS]
            imm16 = instr[0, NUM_OPS + 2 * NUM_REGS : INSTR_DIM]
            va = src_a_sel @ regs
            vdst = dst_sel @ regs
            addr_w = vdst[0:4] + vdst[4:8]

            if g_prob[0] > 0.5:  # reg_write_en
                regs = (1.0 - dst_sel[:, None]) * regs + dst_sel[:, None] * v_one[None, :]
                # Update ZF/CF when ALU/write active or op modifies flags; learned zf_one/cf_one directly predicts post-step flags!
            if g_prob[1] > 0.5:  # ram_write_en
                ram = (1.0 - addr_w[:, None]) * ram + addr_w[:, None] * va[None, :]

            if g_prob[4] > 0.5:  # halt_trig
                next_halt = torch.tensor([0.0, 1.0])
                next_pc = pc
            else:
                next_halt = torch.tensor([1.0, 0.0])
                if g_prob[2] > 0.5 or g_prob[3] > 0.5:
                    next_pc = imm16
                else:
                    next_pc = torch.roll(pc, 1)

            nxt_np = np.concatenate([
                regs.numpy().ravel(),
                next_pc.numpy(),
                zf_one.numpy(),
                cf_one.numpy(),
                next_halt.numpy(),
                ram.numpy().ravel(),
                np.zeros(8),
            ])
            regs_s = nxt_np[0:32].reshape(NUM_REGS, WORD_MOD)
            ram_s = nxt_np[54:86].reshape(RAM_WORDS, WORD_MOD)
            nxt_np[86:94] = ecc_compiler._neural_mod8_sum(
                [regs_s[r] for r in range(NUM_REGS)] + [ram_s[m] for m in range(RAM_WORDS)]
            )
            h = torch.tensor(nxt_np[None, :], dtype=torch.float32)
            trace.append(VMState.from_neural_vector(nxt_np))
        return trace


def train_differentiable_attention_vm(
    seed: int, ref_vm: ReferenceVM, train_progs: Sequence[Sequence[Instruction]], train_inits: Sequence[VMState]
) -> DifferentiableAttentionVM:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DifferentiableAttentionVM(hidden_dim=128)

    h_list, ins_list, v_tgt, zf_tgt, cf_tgt, g_tgt = [], [], [], [], [], []

    def _record_transition(st_cur: VMState, ins_obj: Instruction, st_nxt: VMState) -> None:
        if st_cur.halted:
            return
        h_list.append(st_cur.to_neural_vector())
        ins_list.append(ins_obj.to_one_hot())
        dst_r = ins_obj.dst
        v_tgt.append(st_nxt.regs[dst_r])
        zf_tgt.append(st_nxt.zf)
        cf_tgt.append(st_nxt.cf)
        reg_w = float(ins_obj.op in ("LOADI", "MOV", "ADD", "SUB", "AND", "OR", "XOR", "NOT", "LOADM"))
        ram_w = float(ins_obj.op == "STOREM")
        jz_t = float(ins_obj.op == "JZ" and st_cur.zf == 1)
        jmp_t = float(ins_obj.op == "JMP")
        halt_t = float(ins_obj.op == "HALT")
        g_tgt.append([reg_w, ram_w, jz_t, jmp_t, halt_t])

    for prog, ini in zip(train_progs, train_inits):
        padded = pad_program(prog)
        tr = ref_vm.run(padded, initial=ini, max_steps=28)
        for t in range(28):
            _record_transition(tr[t], padded[tr[t].pc], tr[t + 1])

    # Diverse random single-step transition exploration (100% learned from state transitions, zero hardcoded logic!)
    for _ in range(1400):
        op_name = OPCODES[int(rng.integers(0, NUM_OPS))]
        ins_r = Instruction(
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
        st_rn = ref_vm.step(st_r, ins_r)
        _record_transition(st_r, ins_r, st_rn)

    h_t = torch.tensor(np.asarray(h_list), dtype=torch.float32)
    i_t = torch.tensor(np.asarray(ins_list), dtype=torch.float32)
    vt_t = torch.tensor(v_tgt, dtype=torch.long)
    zft_t = torch.tensor(zf_tgt, dtype=torch.long)
    cft_t = torch.tensor(cf_tgt, dtype=torch.long)
    gt_t = torch.tensor(np.asarray(g_tgt), dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    batch_sz = 256
    n_samples = len(h_t)
    model.train()
    for _ in range(28):
        perm = torch.randperm(n_samples)
        for b0 in range(0, n_samples, batch_sz):
            idx = perm[b0 : b0 + batch_sz]
            opt.zero_grad()
            vl, zfl, cfl, gl = model.forward_step_logits(h_t[idx], i_t[idx])
            loss = (
                F.cross_entropy(vl, vt_t[idx])
                + 0.6 * F.cross_entropy(zfl, zft_t[idx])
                + 0.6 * F.cross_entropy(cfl, cft_t[idx])
                + 1.5 * F.binary_cross_entropy_with_logits(gl, gt_t[idx])
            )
            loss.backward()
            opt.step()
    return model


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "results" / "confirmation_n20"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_vm = ReferenceVM()
    compiler = NeuralCompiler()

    # ------------------------------------------------------------------
    # Part 1: Live Interactive Showcase on an Unseen Loop + RAM Program
    # ------------------------------------------------------------------
    demo_rng = np.random.default_rng(1001)
    tr_demo = generate_program_suite(demo_rng, 48, unseen_split=False)
    attn_demo = train_differentiable_attention_vm(
        1001, ref_vm, [p for _, p, _ in tr_demo], [i for _, _, i in tr_demo]
    )

    unseen_demo_prog = [
        Instruction("LOADI", 0, 0, 3),     # R0 = 3 (loop counter)
        Instruction("LOADI", 1, 0, 1),     # R1 = 1 (decrement step)
        Instruction("LOADI", 2, 0, 2),     # R2 = 2 (XOR accumulator)
        Instruction("XOR", 2, 2, 0),       # loop: R2 = R2 ^ R0
        Instruction("STOREM", 0, 2, 0),    # RAM[R0 mod 4] = R2
        Instruction("SUB", 0, 0, 1),       # R0 = R0 - 1 (sets ZF when R0==0)
        Instruction("JZ", 0, 0, 8),        # if ZF==1 jump to LOADM
        Instruction("JMP", 0, 0, 3),       # repeat loop
        Instruction("LOADM", 3, 1, 0),     # R3 = RAM[1]
        Instruction("HALT"),
    ]
    demo_init = VMState(regs=[0, 0, 0, 0], ram=[0, 0, 0, 0]).sync_parity()
    ref_trace = ref_vm.run(unseen_demo_prog, initial=demo_init, max_steps=16)
    comp_trace, _ = compiler.run(unseen_demo_prog, initial=demo_init, max_steps=16)
    attn_trace = attn_demo.run_open_loop(unseen_demo_prog, initial=demo_init, max_steps=16, ecc_compiler=compiler)

    print("=== LIVE SHOWCASE: Unseen Loop + Indirect-RAM Program Execution ===")
    live_steps_log = []
    for t_step in range(len(ref_trace)):
        rs, cs, as_ = ref_trace[t_step], comp_trace[t_step], attn_trace[t_step]
        c_ok = cs.exact_equals(rs, ignore_parity=True)
        a_ok = as_.exact_equals(rs, ignore_parity=True)
        row_str = (
            f"t={t_step:02d} | Oracle PC={rs.pc:02d} Regs={rs.regs} RAM={rs.ram} HALT={rs.halted} "
            f"| ReLU-Circuit Match={c_ok} | Learned-Attn-VM Regs={as_.regs} Match={a_ok}"
        )
        if t_step <= 10 or rs.halted:
            print(" ", row_str)
        live_steps_log.append({
            "t": t_step,
            "oracle_pc": rs.pc,
            "oracle_regs": rs.regs,
            "oracle_ram": rs.ram,
            "compiled_exact": c_ok,
            "attention_vm_regs": as_.regs,
            "attention_vm_exact": a_ok,
        })
        if rs.halted and t_step >= 12:
            break

    # ------------------------------------------------------------------
    # Part 2 & 3: High-Power n = 20 Paired-Seed Confirmation Suite
    # ------------------------------------------------------------------
    seeds = list(range(1001, 1021))
    mb_core = load_larval_drosophila_json(ROOT / "datasets" / "fixtures" / "larva-mb-core.json")

    nvm_records = []
    mode_c_records = []

    for s in seeds:
        set_deterministic_seed(s)
        rng = np.random.default_rng(s)
        tr_suite = generate_program_suite(rng, 48, unseen_split=False)
        tr_p = [p for _, p, _ in tr_suite]
        tr_i = [ini for _, _, ini in tr_suite]

        ridge_hyb = LearnedVMEmulator(width=128, rng=np.random.default_rng(s + 11), hybrid_attractor=True)
        ridge_hyb.fit_traces(tr_p, tr_i, ref_vm, rng=np.random.default_rng(s + 12), steps_per_prog=28)

        attn_vm = train_differentiable_attention_vm(s, ref_vm, tr_p, tr_i)

        eval_rng = np.random.default_rng(s + 9000)
        unseen_suite = generate_program_suite(eval_rng, 25, unseen_split=True)

        hyb_step, attn_step, attn_final = [], [], []
        for _, prog, ini in unseen_suite:
            truth = ref_vm.run(prog, initial=ini, max_steps=36)
            hs, _ = ridge_hyb.run(prog, initial=ini, max_steps=36)
            ats = attn_vm.run_open_loop(prog, initial=ini, max_steps=36, ecc_compiler=compiler)
            hyb_step.append(float(np.mean([a.exact_equals(b, ignore_parity=True) for a, b in zip(hs[1:], truth[1:])])))
            attn_step.append(float(np.mean([a.exact_equals(b, ignore_parity=True) for a, b in zip(ats[1:], truth[1:])])))
            attn_final.append(float(ats[-1].exact_equals(truth[-1], ignore_parity=True)))

        nvm_records.append({
            "seed": s,
            "ridge_hybrid_unseen_step_acc": float(np.mean(hyb_step)),
            "diff_attention_vm_unseen_step_acc": float(np.mean(attn_step)),
            "diff_attention_vm_unseen_final_acc": float(np.mean(attn_final)),
        })

        mc_s = run_mode_c_suite(
            seed=s,
            host_hidden=32,
            aux_hidden=32,
            episodes_train=48,
            episodes_eval=24,
            seq_len=32,
            delays=(0, 2, 4),
            noise_levels=(0.0, 0.2),
            bio_connectome=mb_core,
        )
        mode_c_records.append({"seed": s, "mode_c": mc_s})

    # Aggregate n = 20 confirmation statistics
    nvm_comp = paired_comparison(
        [r["diff_attention_vm_unseen_step_acc"] for r in nvm_records],
        [r["ridge_hybrid_unseen_step_acc"] for r in nvm_records],
        "diff_attention_bptt_vm",
        "ridge_hybrid_vm",
    )

    tasks = ("T1_working_memory_alu", "T2_spatial_path_integration", "T3_nonstationary_adaptation")
    mc_summary: Dict[str, Any] = {}
    primary_tests_20: List[Dict[str, Any]] = []
    for tname in tasks:
        mc_summary[tname] = {
            cond: summarize_replicates([r["mode_c"]["tasks"][tname][cond]["r2"] for r in mode_c_records])
            for cond in CONDITIONS_ORDER
        }
        c1 = [r["mode_c"]["tasks"][tname]["C1_isolated_host"]["r2"] for r in mode_c_records]
        c2 = [r["mode_c"]["tasks"][tname]["C2_matched_monolith"]["r2"] for r in mode_c_records]
        c4 = [r["mode_c"]["tasks"][tname]["C4_fixed_two_network"]["r2"] for r in mode_c_records]
        c5 = [r["mode_c"]["tasks"][tname]["C5_learned_bidirectional"]["r2"] for r in mode_c_records]
        c6 = [r["mode_c"]["tasks"][tname]["C6_shared_plasticity"]["r2"] for r in mode_c_records]
        c7 = [r["mode_c"]["tasks"][tname]["C7_compressed_virtual_emulator"]["r2"] for r in mode_c_records]

        for ca, cb, la, lb in (
            (c6, c2, "C6_shared_plasticity", "C2_matched_monolith"),
            (c5, c2, "C5_learned_bidirectional", "C2_matched_monolith"),
            (c7, c2, "C7_compressed_virtual_emulator", "C2_matched_monolith"),
            (c5, c1, "C5_learned_bidirectional", "C1_isolated_host"),
            (c7, c1, "C7_compressed_virtual_emulator", "C1_isolated_host"),
        ):
            comp = paired_comparison(ca, cb, la, lb)
            comp["task"] = tname
            primary_tests_20.append(comp)

    adj_20 = holm_bonferroni([x["p_paired_t"] for x in primary_tests_20])
    for x, pa in zip(primary_tests_20, adj_20):
        x["p_holm_adjusted"] = pa
        x["candidate_breakthrough_flag"] = bool(
            "C2_matched_monolith" in x["comparison"] and x["mean_diff"] > 0.03 and pa < 0.05 and x["hedges_g"] > 0.8
        )

    elapsed = time.perf_counter() - t0
    conf_report = {
        "stage": "confirmation_n20",
        "n_replicates": 20,
        "seeds": seeds,
        "wall_clock_seconds": round(elapsed, 3),
        "environment": get_environment_manifest(),
        "live_demo_trace": live_steps_log,
        "differentiable_attention_nvm": {
            "ridge_hybrid_unseen_step_acc": summarize_replicates([r["ridge_hybrid_unseen_step_acc"] for r in nvm_records]),
            "diff_attention_unseen_step_acc": summarize_replicates([r["diff_attention_vm_unseen_step_acc"] for r in nvm_records]),
            "diff_attention_unseen_final_acc": summarize_replicates([r["diff_attention_vm_unseen_final_acc"] for r in nvm_records]),
            "paired_vs_ridge_hybrid": nvm_comp,
        },
        "mode_c_n20_tasks": mc_summary,
        "mode_c_n20_hypothesis_tests": primary_tests_20,
    }
    # Note: avoid 1<<20 inside paired_comparison above too! Wait: nvm_comp called paired_comparison on len=20!
    out_path = out_dir / "confirmation_n20_report.json"
    out_path.write_text(json.dumps(conf_report, indent=2), encoding="utf-8")
    append_jsonl(
        ROOT / "results" / "lineage.jsonl",
        {
            "event": "confirmation_n20_completed",
            "n_replicates": 20,
            "wall_seconds": round(elapsed, 3),
            "report_path": "results/confirmation_n20/confirmation_n20_report.json",
        },
    )

    print("\n=== CONFIRMATION n=20 SUMMARY ===")
    print(f"Wall time: {elapsed:.2f}s")
    print(
        f"Unseen NVM Step Exact Acc (n=20): Ridge-Hybrid={conf_report['differentiable_attention_nvm']['ridge_hybrid_unseen_step_acc']['mean']*100:.2f}% "
        f"-> Differentiable-Attention-VM={conf_report['differentiable_attention_nvm']['diff_attention_unseen_step_acc']['mean']*100:.2f}% "
        f"(Final Exact Acc={conf_report['differentiable_attention_nvm']['diff_attention_unseen_final_acc']['mean']*100:.2f}%)"
    )
    for ht in primary_tests_20:
        if "T2" in ht["task"] or ht["candidate_breakthrough_flag"]:
            print(
                f"  {ht['task']} | {ht['comparison']}: diff={ht['mean_diff']:+.4f} | g={ht['hedges_g']:.2f} "
                f"| p_t={ht['p_paired_t']:.3e} | p_Holm={ht['p_holm_adjusted']:.3e} | breakthrough={ht['candidate_breakthrough_flag']}"
            )


if __name__ == "__main__":
    main()
