# NEURO-VIRTUAL Limitations, Threats to Validity, and Speculative Non-Invasive HCI Note

**Document Scope:** Honest scientific disclosure of empirical scaling boundaries, physiological omissions, statistical constraints, threats to internal/external/construct validity, and a clearly demarcated speculative design note on non-invasive human–computer interfaces.

---

## 1. Empirical & Computational Limitations

### 1.1 Neural Emulation Scaling Limits (Modes A & B)
1. **Horizon Drift in Unstabilized Continuous Emulators:** While scheduled-sampling recurrent emulators and open-loop BPTT GRUs accurately track small finite-state automata, modulo counters, and damped 6–8 unit recurrent/spiking microcircuits over short-to-moderate horizons ($T = 64\dots 128$), autonomous open-loop error grows over extended horizons ($2\times$–$4\times$ training sequence length) when no discrete attractor sharpening or external phase-resetting signal is present.
2. **Microstate vs. Behavioural Compression Gap ($N \ge 76$):** On verified *Drosophila* connectome graphs (`larva-mb-core` $N=76$, `larva-mb-recurrent`, and `larva-full` $N=3,013$), a compact fixed-width host cannot reconstruct all $N$ individual neuronal trajectories with high $R^2$. Low-rank latent compression ($k = 8\dots 16$) and behavioural distillation preserve low-dimensional downstream motor/decision readouts only by **discarding orthogonal high-frequency microstate variance**. Behavioral equivalence therefore never implies full internal connectome emulation.
3. **Bounded Neural Virtual Machine Scope:** `NVMSpec` v1.0 operates over 3-bit modular registers ($\pmod 8$), 4 addressable RAM words, 16-instruction programs, and nested lease depth $\le 3$. While `NeuralCompiler` proves constructive 100% step-exact realisability using pure linear projections and ReLU threshold conjunctions on unseen programs, purely data-learned continuous transitions (`LearnedVMEmulator`) degrade on unseen multi-iteration loops and pointer-chasing compositions unless coupled with explicit simplex winner-take-all sharpening and modular parity error-correction (`HybridNeuralVM`). We explicitly do **not** claim general-purpose unbounded Turing machine learning from finite trace samples.

### 1.2 Connectome Physiology & Dataset Limitations
1. **Structural Graph $\neq$ Physiological Brain:** Electron-microscopy (EM) connectomes (`Winding et al., 2023`; `Dorkenwald et al., 2024`) measure static chemical synapse counts and arbor morphology in fixed tissue. They lack:
   - Unitary synaptic conductances and receptor kinetics (AMPA/NMDA/nAChR/GABA$_{\text{A}}$/GluCl),
   - Electrical gap junctions (innexins/connexins),
   - Intrinsic membrane ion channel densities across dendritic compartments,
   - Axonal conduction velocities and exact per-arbor transmission delays,
   - Extrasynaptic neuropeptide and monoamine volume-transmission receptor maps,
   - Short-term vesicle depletion/facilitation and homeostatic plasticity states.
2. **Adult *Drosophila* (FlyWire FAFB v783) Hardware/Storage Boundary:** Because this workstation operates with `19.13 GB` free disk space and the official `proofread_connections_783.feather` table is `812.55 MB` under `CC-BY-NC-4.0` terms, the full biological adult fly Feather table was not auto-downloaded. Instead, `FlyWireImporter` is verified against offline fixtures and official MD5/SHA256 specifications, while runtime latency (`ms/step`) and CSR memory (`~21.8 MB`) at $N = 139,255$, $E = 2,785,100$ are measured on an explicitly labelled `synthetic_flywire_scale_proxy`.
3. **Unavailability of a Complete Neuron-Resolution Human Connectome:** No complete nanoscale, synapse-resolved whole human brain connectome ($\sim 8.6 \times 10^{10}$ neurons) exists in contemporary neuroscience. Regional macro-connectomes (e.g., HCP diffusion MRI / fMRI parcellations of ~360 areas) and petavoxel cortical fragments (e.g., H01 $\sim 1\text{ mm}^3$ temporal cortex fragment, `Shapson-Coe et al., 2024`) represent tiny partial views at radically different scales. Our Tier-5 `10,000`-unit hierarchical parcel/column model is **purely synthetic** and `HumanConnectomeManifestImporter` programmatically rejects any manifest claiming whole-brain human neuron-level completeness.

---

## 2. Statistical Power & Threats to Validity

1. **Sample Size & Nonparametric Granularity ($n = 5$ Independent Seeds):** Primary experiments use $n = 5$ independent random seeds (`[101, 202, 303, 404, 505]`), treating each full training + sealed-evaluation run as one independent replicate. With $n = 5$ pairs, the minimum possible two-sided exact sign-flip permutation $p$-value is $2 / 2^5 = 0.0625$. Consequently, statistical inference relies on paired $t$-tests (with Holm–Bonferroni family-wise correction) alongside paired Hedges' $g$ effect sizes and bootstrap 95% confidence intervals. Any subtle effect ($|g| < 0.8$) is underpowered at $n = 5$ and flagged accordingly.
2. **Construct Validity:** Coupled neural gains in `Mode C` (`C5_learned_bidirectional`, `C6_shared_plasticity`) arise from pre-structured slow/rotational dynamics in the auxiliary substrate and bounded local error-driven fast weights—not from emergent biological "understanding," agency, or subjective experience.
3. **External Validity:** Results obtained on 6D–94D synthetic benchmarks and leaky-rate EM connectome simulations on CPU do not automatically transfer to stochastic wetware, noisy electrophysiological recordings, or billion-parameter foundation models without dedicated empirical re-validation.

---

## 3. Clearly Speculative Design Note: Non-Invasive Future Human–Computer Interfaces

> **SPECULATIVE DESIGN NOTE — NON-CLINICAL, NON-BIOLOGICAL, NO IMPLANTS OR INTERVENTIONS**  
> *This section is explicitly speculative conceptual systems engineering, strictly separated from our empirical neural network results. Nothing in NEURO-VIRTUAL demonstrates unaided human mental virtual machines, telepathy, or mind uploading, and no biological, surgical, pharmacological, or stimulation procedures are proposed or endorsed.*

### 3.1 Existing Conventional Input/Output Interfaces (Established Engineering)
Contemporary non-invasive human–computer interfaces (HCIs)—such as high-refresh visual/auditory displays, tactile haptics, eye-tracking, electromyography (EMG) wristbands, and non-invasive electroencephalography (EEG) or functional near-infrared spectroscopy (fNIRS) spellers—operate strictly as **message-passing tool interfaces** analogous to `C3_external_oracle_tool` or discrete command channels:
- Bandwidth is low (typically $< 1\dots 10\text{ bits/s}$ for non-invasive neural decoding; higher for motor/gaze output),
- Latency is macroeconomic ($100\dots 500\text{ ms}$ perceptual-motor loops),
- The external computer executes independent symbolic programs and renders summarized perceptual outputs back to human sensory organs.

### 3.2 Unproven Integrated Cognitive Extension vs. Co-Adaptive Perceptual Scaffolding
Our `Mode C` experiments highlight three mathematical bottlenecks that separate conventional I/O tool use from hypothetical tightly coupled cognitive extension:
1. **Alignment & Bandwidth Bottleneck (`C4` vs `C5`):** Unaligned high-dimensional state exchange (`C4_fixed_two_network`) injects interference rather than capability; useful coupling requires a low-dimensional, task-aligned latent code (`SparseCrossRouter` + `SharedWorkingMemory`). In a purely non-invasive peripheral context, this suggests future assistive co-processors should expose **compact, predictable, low-dimensional sensory-motor state summaries** (e.g., peripheral visual/auditory ambient state cues matched to human working-memory capacity of ~3–4 chunks) rather than high-dimensional raw telemetry.
2. **Delay Sensitivity ($\tau$ Sweep):** In our delay ablations, cross-substrate functional integration degrades as round-trip delay $\tau$ approaches the intrinsic timescale of the task dynamics. Because non-invasive human sensory-motor loops have irreducible $100+\text{ ms}$ physiological latencies, non-invasive co-processors cannot participate in fast millisecond-scale cortical recurrence; they can only couple cleanly to **slower deliberative/working-memory timescales** ($0.5\dots 10\text{ s}$ planning horizons).
3. **Bounded Co-Adaptation (`C6`):** Just as `C6_shared_plasticity` restricts fast updates to a norm-bounded interface layer while keeping host and auxiliary core weights isolated, any safe future non-invasive wearable assistant must bound its interface adaptation rate so the user's learned motor/perceptual priors are not destabilized by nonstationary interface drift ("co-adaptation instability").

In summary, while software neural substrates can host internal virtual subspaces (`Mode B`) or couple via low-latency matrix projections (`Mode C`), translating tight functional integration to humans via non-invasive interfaces remains **unproven** and fundamentally bounded by peripheral sensory-motor latency and working-memory bottlenecks.
