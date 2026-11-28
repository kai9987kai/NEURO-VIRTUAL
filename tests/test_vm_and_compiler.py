"""Exactness, branching, memory-addressing, ECC repair, and nested recursion tests for Neural VM."""

from __future__ import annotations

import numpy as np

from neuro_virtual.vm import (
    Instruction,
    LearnedVMEmulator,
    NestedVMManager,
    NeuralCompiler,
    ReferenceVM,
    VMState,
    generate_program_suite,
)


def test_compiled_neural_circuit_exact_equivalence_all_opcodes() -> None:
    ref = ReferenceVM()
    compiler = NeuralCompiler()

    # Program exercising LOADI, MOV, ADD, SUB, AND, OR, XOR, NOT, STOREM, LOADM, JZ, JMP, HALT
    prog = [
        Instruction("LOADI", 0, 0, 5),     # 0: R0 = 5
        Instruction("LOADI", 1, 0, 3),     # 1: R1 = 3
        Instruction("ADD", 2, 0, 1),       # 2: R2 = (5+3)%8 = 0, ZF=1, CF=1
        Instruction("JZ", 0, 0, 5),        # 3: jump to 5 because ZF==1
        Instruction("LOADI", 3, 0, 7),     # 4: skipped!
        Instruction("STOREM", 2, 0, 0),    # 5: RAM[R2%4=0] = R0 (5)
        Instruction("LOADM", 3, 2, 0),     # 6: R3 = RAM[0] (5)
        Instruction("XOR", 3, 3, 1),       # 7: R3 = 5 ^ 3 = 6
        Instruction("SUB", 0, 0, 1),       # 8: R0 = 5 - 3 = 2
        Instruction("NOT", 1, 0, 0),       # 9: R1 = ~2 & 7 = 5
        Instruction("HALT"),               # 10: HALT
    ]
    init = VMState(regs=[1, 2, 3, 4], ram=[0, 1, 2, 3]).sync_parity()
    ref_trace = ref.run(prog, initial=init, max_steps=16)
    comp_trace, raw_vecs = compiler.run(prog, initial=init, max_steps=16)

    assert len(ref_trace) == len(comp_trace)
    for step_idx, (rs, cs) in enumerate(zip(ref_trace, comp_trace)):
        assert cs.exact_equals(rs, ignore_parity=False), f"Mismatch at step {step_idx}: {cs} != {rs}"
    assert np.isfinite(raw_vecs).all()


def test_compiled_neural_circuit_100_percent_on_random_seen_and_unseen_programs() -> None:
    rng = np.random.default_rng(2026)
    ref = ReferenceVM()
    compiler = NeuralCompiler()

    for unseen in (False, True):
        suite = generate_program_suite(rng, count=25, unseen_split=unseen)
        for tag, prog, init in suite:
            rt = ref.run(prog, initial=init, max_steps=32)
            ct, _ = compiler.run(prog, initial=init, max_steps=32)
            for rs, cs in zip(rt, ct):
                assert cs.exact_equals(rs, ignore_parity=False), f"Failed on {tag}"


def test_neural_parity_ecc_repairs_corrupted_register() -> None:
    compiler = NeuralCompiler()
    s = VMState(regs=[6, 3, 5, 2], ram=[4, 1, 7, 0]).sync_parity()
    h = s.to_neural_vector()
    # Completely corrupt R[2] (which held 5)
    h[16:24] = np.array([0.9, 0.1, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0])
    repaired_h = compiler.repair_corrupted_state(h, corrupted_reg_idx=2)
    recovered = VMState.from_neural_vector(repaired_h)
    assert recovered.exact_equals(s, ignore_parity=False)


def test_learned_and_hybrid_vm_open_loop_and_nested_vm() -> None:
    rng = np.random.default_rng(123)
    ref = ReferenceVM()
    suite = generate_program_suite(rng, count=30, unseen_split=False)
    progs = [p for _, p, _ in suite]
    inits = [i for _, _, i in suite]

    hyb = LearnedVMEmulator(width=96, rng=rng, hybrid_attractor=True)
    hyb.fit_traces(progs, inits, ref, rng=rng, steps_per_prog=20, scheduled_rounds=1)

    unseen = generate_program_suite(rng, count=10, unseen_split=True)
    _, u_prog, u_init = unseen[0]
    dec, raw = hyb.run(u_prog, initial=u_init, max_steps=20, corrupt_at_step=2, corrupt_reg=0, rng=rng)
    assert len(dec) == 21
    assert np.isfinite(raw).all()

    nested = NestedVMManager(max_depth=2)
    res = nested.evaluate_nested_hierarchy(seed=123, train_seqs=12, seq_len=24, eval_len=32)
    assert res["recursion_guard_verified"] is True
    assert res["depth2_bitvm_acc_nested"] >= 0.85
