# NEURO-VIRTUAL Technical Architecture & Model Cards

**Version:** `0.1.0`  
**License:** MIT  
**Scope:** Software-first research laboratory for cognitive substrate virtualisation, nested neural computation, and coupled connectome integration.

---

## 1. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Inputs["Task Stimuli & Bytecode Programs"]
        U["Sensory / Control Inputs u_t"]
        P["NVM v1.0 Program Matrix (16 x 38)"]
    end

    subgraph ModeA["Mode A: Autonomous Neural Emulation (Learned Dynamics)"]
        TA["Ground-Truth Target (FSM, Logic, Counter, CTRNN, LIF/AdEx)"]
        EA["Learned Host Emulator (Scheduled-Sampling RNN / Open-Loop BPTT GRU)"]
        OA["Oracle Baseline (Conventional Python Step - Non-Neural Control)"]
        U --> TA
        U --> EA
        U --> OA
        TA -. "Training Only (s_0..T); Withheld at Inference!" .-> EA
    end

    subgraph NVM["Neural Virtual Machine & Constructive Compiler"]
        NC["NeuralCompiler (Pure Matrix + ReLU Conjunction Circuit, 94D Simplex)"]
        LV["LearnedVMEmulator (Open-Loop Recurrent Kernel)"]
        HV["HybridNeuralVM (Learned Transition + WTA Attractor + Mod-8 Parity ECC)"]
        NV["NestedVMManager (Depth 0 Host -> Depth 1 VRNN -> Depth 2 Bit-VM)"]
        P --> NC
        P --> LV
        P --> HV
        HV --> NV
    end

    subgraph ModeB["Mode B: Persistent Internal Virtual Substrate"]
        HB["Host Native State Reserve"]
        BK["Hierarchical Lease Bank (allocate / suspend / resume / remove)"]
        DR["Dynamic 1-VM/Tick Task Router"]
        AR["Denoising Attractor State Repair"]
        HB <--> BK
        DR --> BK
        AR --> BK
    end

    subgraph ModeC["Mode C: Concurrent Coupled External Substrates"]
        HC["Host Recurrent Core (H_base)"]
        WHV["W_host_to_virtual (Learned Alignment)"]
        WVH["W_virtual_to_host (Sparse Top-k + Delay FIFO + Noise Gate)"]
        SWM["Shared Working Memory (8 Gated Slots)"]
        SP["Bounded Local Three-Factor Plasticity + Neuromodulator [-1, +1]"]
        EXT["External Neural Substrate (Ring Attractor / Verified Larval Drosophila Connectome)"]
        HC --> WHV --> EXT
        EXT --> WVH --> HC
        HC <--> SWM <--> EXT
        SP --> WVH
    end

    subgraph Governance["Active Antigravity Supervision & Provenance"]
        EV["Uncertainty / Disagreement Event Batch Exporter"]
        AI["Genuine Antigravity Supervisor Review (Accept / Reject / Relabel / Edit / Demonstrate)"]
        EXV["Executable Invariant & Held-Out Validation Gate"]
        CK["Immutable Content-Addressed Checkpoints + Sparse Deltas + Rollback"]
        EV --> AI --> EXV --> CK
    end
```

---

## 2. Separation of Computational Claims Across Modes

| Mode / Class | Runtime Target Execution? | Mechanism | What It Demonstrates | What It Does NOT Demonstrate |
|---|---|---|---|---|
| **Conventional Oracle (`ReferenceVM`, `C3_external_oracle_tool`)** | Yes (Python interpreter / exact formula) | Symbolic CPU instructions | Upper-bound task reference & conventional tool-use baseline | **Zero** neural emulation |
| **Constructive Neural Circuit (`NeuralCompiler`)** | No symbolic branching in `step_circuit` | Pre-compiled linear projections + exact ReLU threshold conjunctions over 94D vector | Exact constructive realisability of bounded register/RAM/branch/ECC execution inside neural activations | Does not show gradient/data-driven *learning* of the ISA |
| **Mode A (`ScheduledRNN`, `BPTTGRUEmulator`, `LearnedVMEmulator`)** | **No** (target withheld after $t=0$) | Learned recurrent matrix transitions | Genuine autonomous neural state emulation & horizon drift limits | Unbounded general-purpose Turing completeness |
| **Mode B (`InternalVirtualSubstrate`, `C7`, `C8`)** | **No** (distilled internal latent lease) | Partitioned/compressed persistent host subspace with pause/resume/repair | Internalized virtual machine persistence, subspace orthogonality, and capacity interference | Consciousness, subjective inner life, or unaided human mental VMs |
| **Mode C (`C4`, `C5`, `C6` Coupled External)** | **Yes** (concurrent neural network / sparse connectome) | Bidirectional $W_{h\to v}, W_{v\to h}$, sparse top-$k$ routing, shared working memory, bounded 3-factor plasticity | Functional cognitive extension via concurrent neural dynamics & causal reliance | Mind uploading or biological wetware grafting |

---

## 3. Model Cards

### 3.1 `NeuralCompiler` & `HybridNeuralVM` (`src/neuro_virtual/vm.py`)
- **Intended Use:** Investigating constructive vs learned neural execution of bounded 4-register, 4-word RAM, 16-instruction programs (`NOP`, `LOADI`, `MOV`, `ADD`, `SUB`, `AND`, `OR`, `XOR`, `NOT`, `LOADM`, `STOREM`, `JZ`, `JMP`, `HALT`) with modular parity error correction (`ECC`).
- **State Vector:** $94$ continuous units partitioned into simplex slots (`32` register units, `16` PC units, `6` status flags, `32` RAM units, `8` parity syndrome units).
- **Known Limitations:** Word width is explicitly bounded ($\pmod 8$), RAM is bounded to $4$ words, program length to $16$ instructions, and nested lease depth to `max_depth <= 3`. Purely learned continuous transitions without simplex attractor sharpening accumulate state drift over multi-iteration loops on unseen programs.

### 3.2 `ScheduledRidgeEmulator` & `BPTTGRUEmulator` (`src/neuro_virtual/emulation.py`)
- **Intended Use:** Open-loop autonomous state and output emulation of discrete automata, counters, continuous leaky RNNs, and spiking LIF/AdEx microcircuits.
- **Training Data:** Short teacher trajectories ($T_{\text{train}} = 48\dots 64$) from training seeds; evaluated strictly open-loop from $s_0$ and $u_{0:T}$ on unseen sealed test seeds (`seed + 9000`), $2\times$ extended horizons, and OOD initial states.
- **Failure Modes:** High-dimensional weakly damped or spiking dynamics exhibit phase/spike-timing divergence over extended horizons; discrete counters require nonlinear gating + threshold stabilization to avoid continuous drift.

### 3.3 `SparseConnectomeSimulator` (`src/neuro_virtual/connectome.py`)
- **Intended Use:** Sparse CSR (`scipy.sparse.csr_matrix`) leaky-rate + adaptation simulation over verified *Drosophila* L1 larval EM connectomes (`larva-mb-core` $N=76$, `larva-mb-recurrent` $N=223$, `larva-full` $N=3,013$) and synthetic scale proxies (`N=10,000` human-inspired hierarchical columns; `N=139,255` adult-fly scale).
- **Explicit Physiological Caveats:** Source EM tables provide synapse counts and topology only. Unitary conductances, gap junctions, ion channel distributions, axonal conduction velocities, and unannotated transmitter polarities are explicitly modelled assumptions, not empirical physiological recordings.

### 3.4 `CognitiveIntegrationModel` (`C1`–`C8`, `src/neuro_virtual/coupling.py`)
- **Intended Use:** Controlled, matched-information comparison of isolated hosts (`C1`), parameter-matched monoliths (`C2`), external Python tools (`C3`), fixed random two-network links (`C4`), learned aligned sparse bidirectional coupling (`C5`), online bounded 3-factor shared plasticity (`C6`), compressed internal virtual emulators (`C7`), and nested virtual emulators (`C8`).
- **Safety & Stability Controls:** Cross-substrate plasticity updates are restricted to a bounded fast-weight readout/bridge overlay (`||W_fast||_F <= 1.5`) reset per episode so base checkpoints in `host` and `virtual` namespaces are never corrupted by runaway cross-network weight drift.
