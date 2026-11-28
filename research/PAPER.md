# Cognitive Substrate Virtualisation and Nested Neural Computation: Separating Learned Internal Emulation from Coupled External Connectome Execution

**Authors:** NEURO-VIRTUAL Research Laboratory (Implemented & Audited with Antigravity AI Research Engineering)  
**Date:** November 2026  
**Protocol Version:** `1.0.0-frozen-pre-primary` ($n = 5$ independent seed replicates on sealed test splits)  
**License:** MIT

---

## Abstract

Can a recurrent neural substrate learn to maintain, execute, pause, repair, and exploit the internal dynamics of a second computational machine or neural circuit, and when does coupling two distinct neural substrates confer a functional advantage over a single parameter-matched monolithic network or an external symbolic tool? Answering these questions requires strictly separating **autonomous learned neural emulation** (Modes A and B, where the target simulator is absent at inference time) from **concurrent coupled neural execution** (Mode C, where an external network or connectome runs alongside the host) and **conventional symbolic oracle invocation** (`ReferenceVM` / Python tools). We present `NEURO-VIRTUAL`, a reproducible CPU-first research laboratory spanning: (1) open-loop neural emulation across discrete automata, binary logic, counters, continuous recurrent networks, and spiking LIF/AdEx circuits; (2) a 14-opcode, 94-unit **Neural Virtual Machine (`NVM v1.0`)** comparing a constructive zero-branching ReLU matrix compiler (`NeuralCompiler`), holistic and attention-factored trace-learned emulators (`LearnedVMEmulator`, `HybridNeuralVM`), modular parity error correction, and 3-level nested virtual execution (`Depth 0 -> 1 -> 2`); (3) a 5-tier virtual connectome hierarchy spanning verified *Drosophila melanogaster* L1 larval electron-microscopy (EM) circuits (`N = 76`, `238`, and whole-brain `3,013` neurons, `111,243` directed edges) and sparse whole-brain scaling benchmarks up to adult *Drosophila* neuron counts (`N = 139,255`, `21.77 MB` CSR memory, `8.44 ms/step`); and (4) an 8-condition matched cognitive integration benchmark (`C1`–`C8`). Across $n = 5$ independent seeds evaluated on sealed held-out splits, constructive ReLU compilation achieves **100.0% step-exact execution** on unseen branching/RAM programs, whereas trace-learned neural emulators require factored operand attention and simplex attractor sharpening to reach `69.8%` slot accuracy (`13.6%` full-12-slot exactness, Hedges' $g = +4.43$ over holistic RNNs, $p = 2.44 \times 10^{-4}$) and still degrade over $2.7\times$ extended loop horizons. On the 3,013-neuron larval *Drosophila* connectome, unsupervised PCA state compression ($k = 16$) retains `68.5%` microstate variance (`R^2 = 0.685`) while failing on low-variance motor outputs (`R^2 = -0.240`), whereas behavioural distillation recovers downstream motor readout (`R^2 = 0.576`) without preserving microstate geometry. Finally, on sensory-blackout spatial path integration (`T2`), both external connectome/attractor coupling (`C5`/`C6`, `8,078` params, `R^2 = 0.597`) and internalized compressed virtual emulation (`C7`, `7,086` params, `R^2 = 0.625`) substantially outperform an isolated host (`C1`, `R^2 = 0.264`, $p_{\text{Holm}} = 0.0023$) and exceed a larger `11,606`-parameter monolithic RNN (`C2`, `R^2 = 0.468`, $\Delta R^2 = +0.128$, $g = +1.82$, raw $p_t = 0.0071$, $p_{\text{Holm}} = 0.0849$), while severing cross-substrate feedback collapses performance to `R^2 = -0.679`, proving causal functional reliance rather than passive weight transfer.

---

## 1. Introduction

Theoretical computer science established three decades ago that recurrent neural networks with unbounded rational precision can simulate universal Turing machines (Siegelmann & Sontag, 1995), while finite-precision recurrent architectures exhibit sharp practical capacity and counter-saturation boundaries under gradient or linear readout learning (Weiss et al., 2018). Concurrently, memory-augmented neural architectures such as Neural Turing Machines and Differentiable Neural Computers coupled neural controllers to differentiable external RAM matrices (Graves et al., 2014, 2016), and whole-brain connectomics has progressed from *Caenorhabditis elegans* (`~300` neurons; Cook et al., 2019; Witvliet et al., 2021) and the *Drosophila* L1 larval brain (`3,013` neurons; Winding et al., 2023) to the adult female *Drosophila* whole-brain wiring diagram (`139,255` neurons; Dorkenwald et al., 2024; Shiu et al., 2024).

Yet two distinct ideas are frequently conflated in discussions of "neural virtual machines" and "grafted cognitive substrates":
1. **Internal Neural Virtualisation (Modes A & B):** A single recurrent host network learns an internal dynamical representation of a target machine or circuit, updating, pausing, resuming, error-correcting, and reading that virtual state purely within its own neural activations without running the target simulator at test time.
2. **Coupled External Substrate Integration (Mode C):** Two distinct simulated networks execute concurrently, exchanging latent vectors across adaptive cross-substrate projections, shared working memory, and bounded plasticity so the auxiliary substrate acts as a live functional extension of the host.

Furthermore, both must be distinguished from a third mechanism—**conventional tool/oracle invocation**—in which a neural network emits a discrete command to a Python interpreter or symbolic calculator. While practically supreme for exact arithmetic, invoking an external Python function provides **zero** evidence of neural emulation.

This paper reports the design, preregistered protocol, positive findings, and explicit scaling failures of `NEURO-VIRTUAL`, built cleanly alongside audited MIT/Apache-2.0 interfaces from the `Sonapse` (`SONAPSE-RECURSION`), `NEUROWEAVE-LAB`, `Supermix-Aether`, and `Graft-brain` repositories (`research/PROVENANCE.md`). We make **no claims** regarding unaided human mental virtualisation, complete neuron-resolution human connectome reconstruction, consciousness, or mind uploading.

---

## 2. Related Work

- **Computational Power & Memory-Augmented RNNs:** Siegelmann & Sontag (1995) proved Turing universality for rational-weight RNNs, whereas Weiss et al. (2018) demonstrated that finite-precision gated RNNs (`GRU`/`LSTM`) differ sharply in bounded counting stability under practical training. Graves et al. (2014, 2016) introduced content- and location-based soft attention over external memory banks (`NTM`/`DNC`), and Ha et al. (2017) introduced `HyperNetworks` that parameterize one network's weights from another's embeddings. Our `NeuralCompiler` and `HybridNeuralVM` isolate the gap between *constructive neural realisability* (exact ReLU conjunction circuits) and *trace-learned recurrent generalisation* on unseen multi-register/RAM programs.
- **Empirical Connectomics & Whole-Brain Models:** Complete or near-complete nanoscale wiring diagrams are currently available only for small invertebrates, notably *C. elegans* (Cook et al., 2019; Witvliet et al., 2021), the *Drosophila melanogaster* L1 larva (`3,016` neurons, `~548k` synapses; Winding et al., 2023; processed bilateral graph in Pedigo et al., 2023), and the adult female *Drosophila* brain (`FlyWire FAFB v783`, `139,255` neurons; Dorkenwald et al., 2024; Schlegel et al., 2024), on which Shiu et al. (2024) demonstrated leaky integrate-and-fire sensorimotor pathway modelling. By contrast, nanoscale human reconstructions cover only petavoxel cortical fragments ($\sim 1\text{ mm}^3$, `~57,000` cells; Shapson-Coe et al., 2024), orders of magnitude below a complete human brain ($\sim 8.6 \times 10^{10}$ neurons).
- **Audited Upstream Ecosystem:** Prior local CPU laboratories explored random-feature recurrent transitions and lease banks (`SONAPSE-RECURSION` @ `67753d7`), browser neuromodulatory packages (`NEUROWEAVE-LAB` @ `65291a0`), scalar conformance kernels (`Supermix-Aether` @ `d0c8411`), and sparse connectome wrappers (`Graft-brain` @ `0c00b3c`; `CORTEX-ECCNR` @ `d7170ad`). `NEURO-VIRTUAL` preserves tested compatibility adapters (`src/neuro_virtual/compat/`) while introducing a constructive 94D ReLU VM compiler, parity error-correction, 3-granularity larval whole-brain emulation analysis, an 8-condition matched integration matrix, and executable-validated AI event supervision.

---

## 3. Preregistered Hypotheses

Prior to primary execution (`research/PROTOCOL.md`, frozen at `1.0.0-frozen-pre-primary`), we preregistered six falsifiable hypotheses:
- **H1 (Mode A & NVM Emulation vs. Drift):** Learned recurrent emulators will achieve $>95\%$ autonomous state accuracy on small FSMs, sequential logic, and modulo-$8$ counters, and lower RMSE than linear baselines on nonlinear CTRNNs, but exhibit horizon drift on unseen loop programs and discontinuous/high-dimensional targets unless stabilized by attractor quantization and error correction.
- **H2 (Mode B Distinctness, Interference & Autonomous Repair):** Partitioned virtual leases enable zero-drift pause/resume and lower cross-subspace leakage than entangled hosts, while packing $M \in \{1..4\}$ concurrent VMs into a shared bottleneck monotonically increases interference RMSE; denoising-attractor training enables autonomous recovery from mid-rollout state shocks.
- **H3 (Connectome Compression vs. Microstate Fidelity):** On verified biological *Drosophila* circuits (`N = 76` to `3,013`), low-dimensional compression/distillation preserves behavioural readouts substantially better than microstate-agnostic baselines, while losing fine-grained per-neuron microstate variance.
- **H4 (Mode C Coupled Integration vs. Matched Monolith & Oracle):** Under matched observation access and accounted parameter/MAC budgets, coupled/virtualized substrates (`C5`–`C8`) will outperform an isolated host (`C1`) and match or beat a larger matched-parameter monolith (`C2`) when tasks require persistent rotational/working-memory attractors or fast online adaptation (`T2`, `T3`), while trailing conventional Python oracle tools (`C3`) on exact symbolic sequences (`T1`).
- **H5 (Causal Reliance vs. Distillation Transfer):** Severing $W_{\text{virtual}\to\text{host}}$ in `Mode C` causes catastrophic performance collapse (proving live causal dependence rather than passive host weight transfer), whereas explicit offline distillation into an internal virtual emulator (`C7`) transfers task utility without runtime external execution.
- **H6 (Validated AI Supervision Persistence):** Direct Antigravity review of compact high-uncertainty transition batches (validated via executable domain and holdout gates) improves post-removal calibration over naive automatic outlier filtering under matched data budgets.

---

## 4. Methods

### 4.1 Three Strictly Separated Experimental Modes
1. **Mode A (`src/neuro_virtual/emulation.py`):** Given target transitions $(s_{t+1}, y_t) = F(s_t, u_t)$, emulators are trained on short trajectories ($T_{\text{train}} = 64$) and evaluated **strictly open-loop**: inference receives $s_0$ once at $t = 0$ and external inputs $u_{0:T-1}$ ($T = 128$ standard, $T = 256$ extended, plus OOD initial states/inputs). We compare a `LinearStateSpace` baseline, a `ScheduledRidgeEmulator` (random Fourier/tanh recurrent features refined via two rounds of DAgger student-context mixing + discrete attractor thresholding where applicable), an end-to-end PyTorch `BPTTGRUEmulator` (`nn.GRU` trained on 32-step open-loop chunks), and an `OracleToolBaseline` (conventional execution control).
2. **Mode B (`run_mode_b_suite`):** A host recurrent network manages a finite `Bank` (`96` cells, `16` native reserve, `max_depth = 3`) supporting hierarchical virtual leases (`allocate`, `suspend`, `enabled`, `remove`), dynamic 1-VM/tick task-gated compute routing across $M = 3$ virtual substrates, capacity-interference assays ($M \in \{1, 2, 3, 4\}$ concurrent 6-unit CTRNNs in partitioned leases vs. a 10D shared SVD bottleneck), and autonomous post-corruption recovery using a 9D orthonormal repetition-encoded denoising attractor (`DenoisingVirtualEmulator`).
3. **Mode C (`src/neuro_virtual/coupling.py`):** A host RNN ($H = 32$) executes concurrently with an external `AuxiliarySpecializedSubstrate` ($V = 32$, combining slow leaky integrators, antisymmetric ring-attractor blocks, and—on `T2`—a live sparse CSR simulation of the 76-neuron biological *Drosophila* larval Mushroom Body `larva-mb-core`). Coupling uses learned multi-rank SVD + task-weighted `W_host_to_virtual` and `W_virtual_to_host` matrices, `top_k` sparse channel routing, configurable transmission delay FIFOs ($\tau \in \{0, 1, 2, 4\}$), additive channel noise ($\sigma \in \{0.0, 0.15, 0.35\}$), an 8-slot gated `SharedWorkingMemory`, and (in `C6`) bounded local three-factor fast-weight adaptation ($\|W_{\text{fast}}\|_F \le 1.5$, reset per episode to guarantee immutable base checkpoints).

### 4.2 Neural Virtual Machine (`NVM v1.0`) and Constructive ReLU Compiler
`NVM v1.0` (`src/neuro_virtual/vm.py`) defines a 14-opcode instruction set (`NOP`, `LOADI`, `MOV`, `ADD`, `SUB`, `AND`, `OR`, `XOR`, `NOT`, `LOADM`, `STOREM`, `JZ`, `JMP`, `HALT`) over four $\pmod 8$ registers (`R0..R3`), a 16-slot `PC`, flags (`ZF`, `CF`, `HALT`), four $\pmod 8$ addressable RAM words, and an 8-unit modular parity checksum (`94` neural units total across `12` one-hot slots; `16 x 38` program matrix).
- **`NeuralCompiler`:** Compiles the entire ISA into fixed linear matrices and exact ReLU conjunction layers $\text{ReLU}(a + b - 1)$ (`14,880` parameters), performing soft-PC instruction fetch, indirect `LOADM`/`STOREM` RAM multiplexing, 384-unit ReLU ALU evaluation, conditional `JZ`/`JMP` PC routing, and modular parity `ECC` syndrome repair with **zero Python control-flow branching** inside `step_circuit()`.
- **`LearnedVMEmulator` vs. `HybridNeuralVM`:** Both learn purely from state-transition traces without access to compiled ALU tables. `LearnedVMEmulator` (`85,142` params) applies a holistic gated random-feature kernel directly to the concatenated `132D` `[state, instr]` vector. `HybridNeuralVM` (`53,207` params) combines neural dot-product operand attention + Kronecker operand-flag features with softmax winner-take-all simplex projection ($\beta = 16$) and neural parity repair.
- **`NestedVMManager`:** Enforces bounded lease recursion (`Depth 0 Host -> Depth 1 Virtual Oscillator -> Depth 2 3-Bit Interpreter`), testing flat vs. nested threshold-stabilized rollouts over $T = 96$ steps.

### 4.3 Five-Tier Connectome Hierarchy & Physiological Scope
1. **Tier 1 (`12` neurons, `47` edges):** Ground-truth signed, delayed E-I/Ring/CPG microcircuit.
2. **Tier 2a (`76` neurons, `773` edges) & Tier 2b (`238` neurons, `4,851` edges):** Verified *Drosophila* L1 larval Mushroom Body core and recurrent subcircuits (`Winding et al., 2023`; `Pedigo et al., 2023`).
3. **Tier 3 (`3,013` neurons, `111,243` edges):** Verified whole *Drosophila* L1 larval brain connectome (`larva-full.json`, `SHA256: 99757188...`), simulated via `scipy.sparse.csr_matrix` (`880.9 KB` vs. `36.3 MB` dense) with explicit sensory/motor routing and adaptation currents.
4. **Tier 4 (`139,255` neurons, `2,785,100` edges):** Checksum-verifying `FlyWireImporter` (`FAFB v783`, Zenodo `10676866`) paired with an **explicitly labelled synthetic neuropil-modular scale proxy** (`21.77 MB` CSR vs. `73.9 GB` dense) due to the `19.13 GB` workstation disk constraint and `812.55 MB` CC-BY-NC Feather size.
5. **Tier 5 (`10,000` units across `180` parcels):** `HumanConnectomeManifestImporter` (enforcing programmatic rejection of fabricated whole-human neuron-resolution claims) + explicitly synthetic hierarchical column/parcel scaling graph (`1.15 MB` CSR).

---

## 5. Controls, Metrics & Statistical Analysis

- **Matched Information & Resource Controls:** Across all 8 `Mode C` conditions (`C1_isolated_host` `3,262` params; `C2_matched_monolith` `11,606` params; `C3_external_oracle_tool` `3,362` params + `16` symbolic ops; `C4`–`C6` `8,078` combined host+bridge+auxiliary params; `C7` `7,086` params; `C8` `7,310` params), every model receives **identical observation tensors**—including identical lagged target observations $y_{t-1}$ in `T3_nonstationary_adaptation`. Notice `C2_matched_monolith` is deliberately provisioned with **43% more neural parameters** (`11,606` vs. `8,078`) than the coupled `C5`/`C6` systems so that any advantage of `C4`–`C8` over `C2` cannot be attributed to raw parameter count.
- **Replicates & Multiplicity Control:** Each random seed $s \in \{101, 202, 303, 404, 505\}$ ($n = 5$) is aggregated to a single seed-level scalar before statistical testing (zero step-level pseudoreplication). Sealed evaluation uses disjoint seed offset `s + 9000`. We report Mean $\pm$ SD, 5,000-resample percentile bootstrap 95% CIs, paired Hedges' $g$ (with small-sample $J$-correction), two-sided paired $t$-test $p$-values, exact $2^5$ sign-permutation $p$-values (noting minimum exact $p = 0.0625$ at $n = 5$), and Holm–Bonferroni step-down adjusted $p_{\text{Holm}}$ across all 15 primary `Mode C` comparisons.

---

## 6. Measured Experimental Results

### 6.1 Mode A: Autonomous Open-Loop Neural Emulation
![Mode A Autonomous Emulation Fidelity](../results/plots/fig1_mode_a_emulation_fidelity.png)

As shown in Figure 1 and `research/RESULTS.md` (Section 2), `ScheduledRidgeEmulator` achieves **exact `0.0000` RMSE (`100.0%` state accuracy)** on `fsm_4state` ($p_t = 7.41 \times 10^{-8}$), `binary_logic_alu` ($p_t = 1.24 \times 10^{-8}$), and `counter_mod8` ($p_t = 9.11 \times 10^{-9}$) across both standard ($T = 128$) and $2\times$ extended ($T = 256$) open-loop horizons, **`97.8%`** exact state accuracy on `counter_mod16` (`RMSE = 0.0331` vs. `0.4687` linear, $g = -5.44$), and **`R^2 = 0.9999`** (`RMSE = 0.0033`) on 8-unit continuous nonlinear CTRNNs (`BPTTGRUEmulator`: `R^2 = 0.9616`).

### 6.2 Neural Virtual Machine, Compiler & Nested Execution
![Neural VM Execution and Nested Depth](../results/plots/fig2_nvm_compiler_and_generalization.png)

Figure 2 establishes a sharp three-tier hierarchy on `NVM v1.0`:
1. **Constructive Neural Realisability (`NeuralCompiler`):** Pure matrix + ReLU threshold execution achieves **`100.00%` step-wise exact 12-slot accuracy** across seen templates, **unseen held-out compositional programs**, $2.7\times$ longer horizons ($T = 96$), OOD initial RAM/register states, and single-register mid-run corruption (via exact neural modular parity `ECC` reconstruction).
2. **Factored Attention + Attractor Learning (`HybridNeuralVM`) vs. Holistic Flat Learning (`LearnedVMEmulator`):** On unseen held-out programs, flat holistic vector emulation collapses to `0.31%` exact 12-slot step accuracy (`36.49%` individual slot accuracy), whereas trace-learned factored operand attention + WTA simplex sharpening (`HybridNeuralVM`) achieves **`69.78%` slot accuracy** (`81.17%` on seen templates) and **`13.59%` full-12-slot step accuracy** ($\Delta = +13.28\%$, Hedges' $g = +4.43$, $p_t = 2.44 \times 10^{-4}$), preserving `70.76%` slot accuracy on OOD initial RAM states.
3. **Nested Execution (`Depth 0 -> 1 -> 2`):** Enforcing neural threshold stabilization on the inner Level-2 virtual bit-machine reduces Depth-0 host RMSE from `1.2175` (flat) to **`0.0943`**, Depth-1 virtual oscillator RMSE from `2.0991` to **`0.1652`**, and raises Depth-2 bit-VM accuracy from `83.33%` to **`96.88%`** over 96 open-loop steps.

### 6.3 Mode B: Persistent Internal Virtual Substrate
![Mode B Multi-VM Interference, Routing and Repair](../results/plots/fig3_mode_b_interference_routing_repair.png)

Figure 3 confirms **H2** across all four internal virtualisation assays:
- **Zero-Drift Pause/Resume & Downstream Task Use:** Suspending a virtual lease for 42 ticks while the native host continues evolving produces **`0.000000` state drift**, resumes with `0.0040 ± 0.0017` RMSE, and enables the host to solve a nonlinear cross-state readout task at **`R^2 = 0.9830`** vs. **`-0.4214`** using host native units alone.
- **Subspace Distinctness & Multi-VM Interference:** Partitioned leases reduce cross-subspace linear leakage from `0.9900` (entangled) to `0.3709` and outperform a 10D shared bottleneck across $M = 2, 3, 4$ concurrent VMs (interference penalty `+0.0841` at $M = 2$, `+0.0667` at $M = 3$).
- **Dynamic Resource Routing & Autonomous Shock Repair:** Under a strict 1-VM/tick compute cap, stimulus-gated routing achieves **`0.0059` RMSE** vs. `0.0985` (round-robin) and `0.1549` (static). Following a mid-rollout $\sigma = 0.5$ latent shock, denoising attractor projection slashes post-shock RMSE from `10.6615` to **`0.6256`** ($g = -3.24$, $p_t = 8.21 \times 10^{-4}$) and nearly triples exact recovery (`10.67% -> 30.00%`).

### 6.4 Virtual Connectome Hierarchy: Microstate Loss vs. Behavioural Distillation
![Connectome Granularity and Sparse Memory Scaling](../results/plots/fig4_connectome_granularity_and_scaling.png)

Evaluating Tiers 1–5 (Figure 4) reveals a critical dissociation on the verified **3,013-neuron whole larval *Drosophila* brain connectome** (`larva-full`, `111,243` EM edges):
- **Variance-Driven Compression vs. Task Distillation:** Unsupervised rank-16 PCA latent emulation captures `68.51%` of whole-brain microstate variance (`R^2 = 0.6851`), yet yields **`R^2 = -0.2401`** on downstream motor behaviour because efferent motor neurons account for `< 1%` of global recurrent variance. Conversely, **Task-Level Behavioural Distillation** (`1,600` parameters) achieves **`R^2 = 0.5755`** on motor readout using an 8D internal filter that carries zero explicit neuronal identity mapping.
- **Whole-Brain Sparse Scaling:** Sparse CSR execution steps `N = 139,255` neurons (`2.785M` edges, `synthetic_flywire_scale_proxy`) in **`8.44 ms/step`** using **`21.77 MB` RAM** (`3,400x` smaller than a `73.9 GB` dense matrix), while event-driven min-heap propagation (`EventConnectome`, `8,192` nodes) saves **`129.48x`** operations over dense node-tick updates.

### 6.5 Mode C: Functional Cognitive Integration, Perturbations & AI Supervision
![Mode C 8-Condition Cognitive Integration](../results/plots/fig5_mode_c_eight_conditions.png)
![Causal Disconnection, Delay Stability and Supervision](../results/plots/fig6_causal_perturbations_and_supervision.png)

Figures 5 and 6 summarize the 8-condition comparison and causal ablations:
1. **When Auxiliary Substrates Beat a Larger Monolith (`T2` Spatial Path Integration):** Under 75%-episode sensory landmark blackout, coupling the host to the slow/rotational + 76-neuron biological Mushroom Body substrate (`C4`: `0.7030`, `C5`/`C6`: `0.5966`) or distilling that substrate into an internal virtual emulator (`C7`: `0.6248`, `7,086` params) dramatically beats `C1_isolated_host` (`0.2642`; $\Delta R^2 = +0.3324$, $g = +4.98$, $p_{\text{Holm}} = 0.0023$ for `C5`; $\Delta R^2 = +0.3606$, $g = +3.56$, $p_{\text{Holm}} = 0.0080$ for `C7`) and outperforms the larger `11,606`-parameter `C2_matched_monolith` (`0.4682`; $\Delta R^2 = +0.1284$, $g = +1.82$, raw $p_t = 0.0071$, $p_{\text{Holm}} = 0.0849$).
2. **When Conventional Oracles Dominate (`T1` Delayed Symbolic ALU):** `C3_external_oracle_tool` achieves `R^2 = 1.0000`, whereas all neural conditions cluster at `R^2 = 0.314–0.385` (`C8_nested_emulator` highest among neural models at `0.3850`; `C7` beats `C1` by `+0.0476`, $p_{\text{Holm}} = 0.0291$).
3. **Online Shared Plasticity (`T3` Nonstationary Rule Switch):** Adding bounded 3-factor fast-weight adaptation (`C6`, `0.6015`) improves over frozen bidirectional coupling (`C5`, `0.5740`, $\Delta = +0.0275$) to match `C2_matched_monolith` (`0.6090`, $p_t = 0.289$).
4. **Causal Reliance vs. Distillation (`H5`):** Severing $W_{\text{virtual}\to\text{host}}$ collapses `T2` $R^2$ by `-1.2754` (`+0.5966 -> -0.6788`), proving live causal reliance rather than weight transfer into the host; increasing cross-substrate delay $\tau = 0 \to 4$ smoothly degrades `C5`/`C6` (`0.597 -> 0.208`), whereas internalized `C7` is immune to external link delay.

### 6.6 Negative Results & Empirical Failure Boundaries
In accordance with our preregistered commitment against survivorship bias, we highlight four explicit negative or null findings:
1. **Discontinuous Spiking Emulation Failure (Mode A):** Neither `ScheduledRidgeEmulator` nor `BPTTGRUEmulator` beat the linear baseline on autonomous 128-step rollouts of 6-neuron refractory LIF/AdEx spiking circuits (`Spike F1 = 0.118`, $p_t = 0.378$), because hard voltage resets (`v >= 1 -> 0`) violate smooth Taylor-like local linearization over long open-loop horizons.
2. **Multi-Step Loop Drift in Trace-Learned VMs:** Even with factored operand attention and WTA simplex sharpening, `HybridNeuralVM`'s exact 12-slot trajectory lock drops from `13.59%` ($T = 36$) to `5.10%` ($T = 96$) and `0.00%` final-step exactness on unseen pointer-chasing/loop programs: a single conditional branch error (`JZ`) shifts `PC` irreversibly for the remainder of the trace.
3. **Learned Sparse Alignment vs. Full-Rank Random Link on `T2` (`C5` vs. `C4`):** On `T2`, frozen full-rank `C4_fixed_two_network` (`0.7030`) exceeded top-$k$ sparsified `C5_learned_bidirectional` (`0.5966`), showing that aggressive top-$k$ channel pruning discards useful distributed ring-attractor phase harmonics when rotational dynamics are evenly spread across population modes.
4. **Conservative 8-Event AI Supervision Power Limit (`H6`):** Reviewing `8 / 384` noisy transitions per seed (`40` total events genuinely reviewed by Antigravity) improved continuous post-removal calibration (`0.11659` vs. `0.11891` auto-filter, $g = -0.79$, $p_t = 0.091$; vs. `0.11779` base, $p_t = 0.496$) without moving thresholded binary rollout accuracy (`91.56%`), establishing that a `2%` supervision budget is insufficient to flip majority-vote attractors when random label noise is uniform (`22%`).

---

## 7. Discussion: Principal Conclusions

Returning to the central scientific mandate of `NEURO-VIRTUAL`:
1. **What computation is genuinely emulated internally?** Small deterministic automata (`FSM`, sequential logic, `Mod-8`/`Mod-16` counters), damped low-dimensional continuous RNNs, and constructive ReLU-compiled bounded virtual machines (`NVM v1.0`) are genuinely and autonomously executed inside recurrent neural state spaces without external simulators. However, purely data-learned emulation hits hard compositional and horizon-drift walls on multi-branch loops and discontinuous spiking dynamics unless equipped with explicit factored addressing and discrete attractor/parity error correction.
2. **What remains external?** Exact unbounded symbolic arithmetic (`C3_external_oracle_tool`) and large sparse connectome microstates (`N = 3,013` to `139,255`) are orders of magnitude cheaper and more faithful to execute externally (`8.44 ms/step` in `21.8 MB` sparse CSR) than to emulate neuron-by-neuron inside a dense host network.
3. **When does functional integration beat conventional tools or a larger monolith?** When a task depends on **continuous dynamical inductive biases**—such as rotational/slow path integration during sensory blackouts (`T2`)—coupling to a structured auxiliary substrate (`C4`–`C6`) or distilling its low-dimensional manifold (`C7`) yields large gains (`+0.13` to `+0.23` $R^2$) over a larger `11.6k`-parameter unstructured monolithic RNN (`C2`), whereas for exact symbolic manipulation (`T1`), conventional tool invocation (`C3`) remains overwhelmingly superior in both accuracy (`1.000` vs. `0.385`) and compute efficiency.

---

## 8. Limitations, Threats to Validity & Speculative HCI Note

Full methodological limitations and our non-invasive HCI analysis are detailed in `research/LIMITATIONS.md`:
- **Connectome Realism:** EM synapse counts (`Winding et al., 2023`; `Dorkenwald et al., 2024`) omit unitary conductances, gap junctions, intrinsic ion channels, axonal delays, and neuromodulatory receptor maps. Tier 4 (`N = 139,255`) and Tier 5 (`N = 10,000`) scale benchmarks use explicitly synthetic sparse graphs, never fabricated biological data.
- **Statistical Power:** At $n = 5$ independent seeds, exact sign-permutation tests have a floor of $p = 0.0625$, and `C6 vs. C2` on `T2` ($p_t = 0.0071$) becomes marginal ($p_{\text{Holm}} = 0.0849$) under 15-test family-wise correction.
- **Speculative Non-Invasive Future HCI Note:** Unlike software `Mode C` substrates exchanging zero-tick latent vectors, non-invasive human peripherals (visual/auditory displays, haptics, EMG/EEG) are physically constrained by $100\dots 500\text{ ms}$ sensorimotor delays and narrow working-memory bandwidth ($\sim 3\dots 4$ chunks). Our delay sweep ($\tau = 0 \to 4$) and alignment findings (`C4`/`C5`) imply that non-invasive assistive co-processors cannot merge with fast millisecond cortical recurrence, and should instead target **low-dimensional, norm-bounded deliberative/working-memory scaffolding** without destabilizing user perceptual-motor priors. No biological interventions, implants, or human experiments are involved or proposed.

---

## 9. Reproducibility, Resource Cost & Recommended Next Experiment

- **Hardware & Cost:** Executed entirely locally on an 8-core Qualcomm Snapdragon X Plus ARM64 CPU (`15.61 GB` RAM, `0` paid API/cloud spend). Total `primary` runtime: `887.35 s` (`513.99 MB` peak RSS, `< 15 MB` disk artifacts).
- **Exact Reproduction Commands:** Documented in `README.md`; append-only SHA256 artifact lineage stored in `results/lineage.jsonl` and `datasets/acquisition_manifest.json`.
- **Recommended Next Research Experiment:** Scale `T2` and `NVM` unseen-loop training from ridge/1-layer GRU kernels to **multi-head differentiable key-value attention + truncated BPTT over $n = 20$ paired seeds** (~`45 minutes` CPU / `~4 minutes` single consumer GPU, `< 1 GB` RAM), and—on a workstation with $\ge 100\text{ GB}$ free storage and explicit `CC-BY-NC-4.0` authorization—run `FlyWireImporter` on the full `812.55 MB` `proofread_connections_783.feather` adult *Drosophila* connectome to compare empirical vs. synthetic neuropil routing on `T2`.

---

## 10. AI Assistance & Active Supervision Disclosure

Code architecture, compatibility verification, statistical pipelines, dashboard generation, and manuscript drafting were engineered by **Antigravity** (Google DeepMind agentic research assistant) under strict execution-contract governance. In `Suite 6` (`SupervisionWorkbench`), Antigravity directly inspected `40` compact uncertain state-transition summaries (`results/supervision/event_batch_seed*.json`) and recorded `40` individual `accept`/`relabel`/`bounded_edit`/`demonstrate` rationales (`genuine_ai_reviewed: true`, logged separately from `auto_rating` in `results/interventions.jsonl`), gated by automated executable invariant and holdout validation checks. No scripted heuristics were mislabelled as AI supervision.

---

## References

1. Cook, S. J., Jarrell, T. A., Brittin, C. A., et al. (2019). Whole-animal connectomes of both *Caenorhabditis elegans* sexes. *Nature*, 571(7763), 63–71. https://doi.org/10.1038/s41586-019-1352-7
2. Dorkenwald, S., Matsliah, A., Sterling, A. R., Schlegel, P., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*, 634(8032), 124–138. https://doi.org/10.1038/s41586-024-07558-y
3. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing Machines. *arXiv preprint* arXiv:1410.5401. https://arxiv.org/abs/1410.5401
4. Graves, A., Wayne, G., Reynolds, M., et al. (2016). Hybrid computing using a neural network with dynamic external memory. *Nature*, 538(7626), 471–476. https://doi.org/10.1038/nature20101
5. Ha, D., Dai, A., & Le, Q. V. (2017). HyperNetworks. *ICLR 2017*, arXiv:1609.09106. https://arxiv.org/abs/1609.09106
6. Pedigo, B. D., Powell, M., Bridgeford, E. W., Winding, M., Priebe, C. E., & Vogelstein, J. T. (2023). Generative network modeling reveals quantitative definitions of bilateral symmetry exhibited by a whole insect brain connectome. *eLife*, 12, e83739. https://doi.org/10.7554/eLife.83739
7. Schlegel, P., Yin, Y., Bates, A. S., et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*, 634(8032), 139–152. https://doi.org/10.1038/s41586-024-07686-5
8. Shapson-Coe, A., Januszewski, M., Berger, D. R., et al. (2024). A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution. *Science*, 384(6696), eadk4858. https://doi.org/10.1126/science.adk4858
9. Shiu, P. K., Sterne, G. R., Spiller, N., et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634(8032), 210–219. https://doi.org/10.1038/s41586-024-07763-9
10. Siegelmann, H. T., & Sontag, E. D. (1995). On the computational power of neural nets. *Journal of Computer and System Sciences*, 50(1), 132–150. https://doi.org/10.1006/jcss.1995.1013
11. Weiss, G., Goldberg, Y., & Yahav, E. (2018). On the practical computational power of finite precision RNNs for language recognition. *ACL 2018*, 740–745, arXiv:1805.04908. https://doi.org/10.18653/v1/P18-2117
12. Winding, M., Pedigo, B. D., Barnes, C. L., et al. (2023). The connectome of an insect brain. *Science*, 379(6636), eadd9330. https://doi.org/10.1126/science.add9330
13. Witvliet, D., Mulcahy, B., Mitchell, J. K., et al. (2021). Connectomes across development reveal principles of brain maturation. *Nature*, 596(7871), 257–261. https://doi.org/10.1038/s41586-021-03778-8


---

## Addendum: High-Power Follow-Up Confirmation ($n = 20$ Paired Seeds)

Following completion of the preregistered $n = 5$ primary study, we executed the recommended $n = 20$ paired-seed confirmation (`seeds = [1001..1020]`, sealed evaluation `+9000`, `405.78 s` CPU runtime; `results/confirmation_n20/confirmation_n20_report.json`):
1. Training an end-to-end PyTorch `DifferentiableAttentionVM` via cross-entropy/BCE gradient descent over soft-attended register/RAM operands raised unseen held-out program step-exactness from `7.46%` to **`20.59%`** and final-state exactness from `0.00%` to **`15.40%`**.
2. Increasing statistical power to $n = 20$ confirmed that on sensory-blackout spatial path integration (`T2`), both external biological/attractor coupling (`C5_learned_bidirectional` and `C6_shared_plasticity`: $\Delta R^2 = +0.1468$, Hedges' $g = +1.79$, $p_{\text{Holm}} = 9.92 \times 10^{-7}$) and internalized compressed virtual emulation (`C7_compressed_virtual_emulator`: $\Delta R^2 = +0.1229$, Hedges' $g = +1.30$, $p_{\text{Holm}} = 6.34 \times 10^{-5}$) surpass the `43%`-larger `C2_matched_monolith` (`11,606` params) well beyond strict 15-test family-wise significance.
