# NEURO-VIRTUAL Research Protocol & Preregistered Experimental Design

**Protocol Version:** `1.0.0-frozen-pre-primary`  
**Timestamp:** `2026-11-27T21:24:00Z`  
**Project:** Cognitive Substrate Virtualisation and Nested Neural Computation (`NEURO-VIRTUAL`)

---

## 1. Hardware Profile, Micro-Benchmark Calibration, and Resource Budgets

### 1.1 Inspected Local Hardware & Runtime Environment
- **CPU:** Qualcomm Snapdragon X Plus (8 physical / 8 logical ARM64 cores @ 3.30 GHz)
- **RAM:** 15.61 GB total physical memory
- **Storage:** 19.13 GB free on `C:` (strictly constrained; no multi-hundred-MB downloads or bloated checkpoints permitted)
- **GPU / Accelerator:** Qualcomm Adreno X1-45 integrated GPU (no CUDA runtime; software-first CPU execution)
- **Software Stack:** Windows ARM64 (`64bit WindowsPE`), Python `3.12.10`, `numpy 2.4.3`, `scipy 1.17.1`, `torch 2.11.0+cpu`, `matplotlib 3.10.8`, `networkx 3.6.1`, `pytest 8.4.2`, `git 2.52.0`.

### 1.2 Measured Calibration Benchmarks (Pre-Experiment Profiling)
1. **PyTorch ARM64 Thread-Pool Contention Finding:** Default 8-thread OpenMP execution of `torch.nn.GRU(16, 128)` (`B=32, T=64`) incurred `1,556.80 ms/batch` due to spinlock contention on small recurrent steps. Pinning `torch.set_num_threads(4)` reduced `GRU(16, 64)` (`B=16, T=32`) forward+backward time to **`90.08 ms/batch`** (a ~17x throughput improvement).
2. **Sparse Biological Connectome Stepping (`scipy.sparse.csr_matrix`):**
   - $N = 3,013$ neurons, $E = 111,243$ directed edges (Larval *Drosophila* whole-brain scale): **`0.432 ms/step`** (`0.111 s` per 256-step rollout).
   - $N = 139,255$ neurons, $E = 2,785,100$ directed edges (Adult *Drosophila* FlyWire whole-brain scale): **`15.23 ms/step`** (`3.90 s` per 256-step rollout; **`21.78 MB` CSR memory footprint**).

### 1.3 Explicit Per-Stage Resource & AI-Supervision Budgets
| Budget Dimension | Smoke Test Budget | Bounded Pilot Budget | Primary Experiment Suite Budget | Hard Stop Ceiling |
|---|---|---|---|---|
| Wall-clock time | $\le 15\text{ s}$ | $\le 90\text{ s}$ | $\le 360\text{ s}$ total across suites | $600\text{ s}$ |
| Peak process RAM | $\le 512\text{ MB}$ | $\le 1,024\text{ MB}$ | $\le 2,048\text{ MB}$ | $4,096\text{ MB}$ |
| Total disk artifacts + checkpoints | $\le 5\text{ MB}$ | $\le 15\text{ MB}$ | $\le 50\text{ MB}$ (incl. 3.2 MB larval dataset) | $200\text{ MB}$ ($\le 1\%$ free disk) |
| Independent seed replicates | $n = 2$ (`[11, 22]`) | $n = 3$ (`[41, 42, 43]`) | $n = 5$ (`[101, 202, 303, 404, 505]`) | Sealed test seeds (`[9001..9005]`) untouched during tuning |
| Direct Antigravity AI supervision | $0$ calls | $1$ compact event batch ($\le 12$ events) | $1$ validated intervention batch ($\le 16$ events), zero paid external API calls | Max $2$ batches; conservative local review only |

---

## 2. Scientific Scope Boundaries & Non-Claims

1. **Strict Separation of Modes:**
   - **Mode A (Neural Emulation)** and **Mode B (Internal Virtual Substrate)** evaluate *learned neural dynamics* operating without invoking the target simulator at test time.
   - **Mode C (Coupled External Substrate)** evaluates *concurrent interaction* between two distinct simulated neural networks.
   - **Conventional Oracle / Python VM (`ReferenceVM` / `C3_external_oracle_tool`)** is strictly reported as an **external tool/oracle baseline**, never as evidence of neural emulation.
2. **Biological Realism & Ethical Boundaries:**
   - Connectome graph topology is strictly distinguished from physiological simulation. Missing physiological parameters (per-synapse conductances, gap junctions, neuromodulator receptor maps, axonal delays, unannotated transmitter signs) are explicitly inventoried.
   - Partial human datasets (e.g., H01 $\sim 1\text{ mm}^3$ fragment; HCP regional parcellations) and synthetic hierarchical graphs are **never** presented as a complete neuron-resolution human connectome.
   - No claims are made regarding unaided human mental virtual machines, mind uploading, consciousness, or subjective personhood of virtual substrates.

---

## 3. Preregistered Hypotheses

- **H1 (Bounded Discrete & Dynamical Neural Emulation vs Horizon Drift — Mode A & NVM):** Learned recurrent neural emulators (scheduled-sampling random-feature recurrent kernels and BPTT GRU emulators) will achieve $>95\%$ autonomous state accuracy on small finite-state machines, binary logic, and modulo-$8$ counters, and significantly lower trajectory RMSE than linear baselines on small nonlinear continuous/spiking circuits, **but** will exhibit measurable horizon drift on unseen multi-branch loop programs and chaotic/high-dimensional targets ($N \ge 76$) unless stabilized by attractor error-correction (`HybridNeuralVM`) or state compression.
- **H2 (Internal Virtual Substrate Distinctness, Interference & Autonomous Repair — Mode B):** A host network with partitioned/routed virtual subspaces can pause, resume, and read an internal virtual substrate while keeping cross-subspace linear leakage low ($R^2_{\text{leak}} < 0.15$), whereas packing $M \in \{1, 2, 3, 4\}$ concurrent virtual machines into an unpartitioned fixed-width latent vector degrades per-VM fidelity monotonically with $M$. Training with denoising attractor projection enables autonomous recovery from mid-rollout virtual state corruption.
- **H3 (Compression Preserves Task Readout While Losing Microstate Fidelity — Connectome Hierarchy):** On verified biological *Drosophila* circuits (`larva-mb-core`, $N=76$; `larva-full`, $N=3,013$), compressed latent prediction ($k \ll N$) and behavioural distillation will preserve downstream readout correlation/accuracy substantially better than full $N$-neuron microstate emulation, which degrades rapidly as $N$ grows under fixed host capacity.
- **H4 (Coupled Functional Integration vs Matched Monolith & Fixed Link — Mode C Primary Comparison):** On complementary working-memory/spatial-integration and nonstationary adaptation tasks under **matched total trainable parameter and MAC budgets**, a host coupled to a specialized auxiliary substrate via learned sparse bidirectional routing and bounded local plasticity (`C5_learned_bidirectional` / `C6_shared_plasticity`) will outperform an isolated host (`C1`), a fixed random two-network link (`C4`), and match or exceed a matched-parameter monolithic RNN (`C2`) specifically when the auxiliary substrate supplies pre-structured attractor/memory dynamics or online fast plasticity (`T2`, `T3`), while lagging `C3_external_oracle_tool` on exact symbolic arithmetic (`T1`).
- **H5 (Causal Dependence vs Internalization Transfer):** Severing $W_{\text{virtual}\to\text{host}}$ or injecting large transmission delays ($\tau \ge 4$) in `C5`/`C6` will cause a statistically significant performance drop (establishing causal reliance on the auxiliary substrate), whereas distilling the coupled trajectory into `C7_compressed_virtual_emulator` retains partial task benefit without runtime auxiliary execution.
- **H6 (Validated AI Supervision Persistence):** Targeted Antigravity review of high-uncertainty/disagreement state transitions (bounded relabel/demonstration validated against executable invariants) improves post-update validation fidelity over unreviewed automatic heuristics, and any genuine weight-level gain persists when the supervisor is removed on the sealed held-out test split.

---

## 4. Data Splits, Controls, and Statistical Analysis Plan

1. **Three-Way Disjoint Splits (Per Seed):**
   - `train`: Used for parameter fitting / BPTT / ridge readout / cross-substrate alignment.
   - `val`: Used during pilot calibration, hyperparameter freeze, and executable validation of AI supervisor edits.
   - `sealed_test`: Deterministic held-out seed offset (`seed + 9000`) containing **unseen instruction programs, unseen input stimulus waveforms, $2\times$–$4\times$ extended horizons, and out-of-distribution initial states**. Never accessed by `fit()`, hyperparameter selection, or AI teacher relabelling.
2. **Independent Replicate Unit:** Each independent random seed $s \in \{101, 202, 303, 404, 505\}$ ($n = 5$ complete training + sealed evaluation runs per condition) is one statistical replicate. Individual time steps or episodes within a seed are aggregated *within* each seed first to prevent pseudoreplication.
3. **Statistical Estimators & Multiple-Comparison Control:**
   - Report mean, standard deviation (SD), median, interquartile range (IQR), nonparametric percentile/BCa bootstrap 95% confidence intervals ($10,000$ resamples over seeds), paired mean differences $\Delta$, paired Hedges' $g$ effect size, and two-sided paired permutation / paired $t$-test $p$-values with Holm–Bonferroni family-wise adjustment across primary comparisons.
   - Explicitly flag any comparison with $n = 5$ where minimum possible exact two-sided sign/permutation $p = 0.0625$ alongside parametric paired-$t$ $p$-values so statistical power limits are transparently disclosed.

---

## 5. Verified Primary Literature References

1. Siegelmann, H. T., & Sontag, E. D. (1995). On the computational power of neural nets. *Journal of Computer and System Sciences*, 50(1), 132–150. https://doi.org/10.1006/jcss.1995.1013
2. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing Machines. *arXiv preprint* arXiv:1410.5401. https://arxiv.org/abs/1410.5401
3. Graves, A., Wayne, G., Reynolds, M., et al. (2016). Hybrid computing using a neural network with dynamic external memory. *Nature*, 538(7626), 471–476. https://doi.org/10.1038/nature20101
4. Ha, D., Dai, A., & Le, Q. V. (2017). HyperNetworks. *International Conference on Learning Representations (ICLR)*, arXiv:1609.09106. https://arxiv.org/abs/1609.09106
5. Weiss, G., Goldberg, Y., & Yahav, E. (2018). On the practical computational power of finite precision RNNs for language recognition. *Proceedings of ACL 2018*, 740–745, arXiv:1805.04908. https://doi.org/10.18653/v1/P18-2117
6. Cook, S. J., Jarrell, T. A., Brittin, C. A., et al. (2019). Whole-animal connectomes of both *Caenorhabditis elegans* sexes. *Nature*, 571(7763), 63–71. https://doi.org/10.1038/s41586-019-1352-7
7. Witvliet, D., Mulcahy, B., Mitchell, J. K., et al. (2021). Connectomes across development reveal principles of brain maturation. *Nature*, 596(7871), 257–261. https://doi.org/10.1038/s41586-021-03778-8
8. Winding, M., Pedigo, B. D., Barnes, C. L., et al. (2023). The connectome of an insect brain. *Science*, 379(6636), eadd9330. https://doi.org/10.1126/science.add9330
9. Pedigo, B. D., Powell, M., Bridgeford, E. W., Winding, M., Priebe, C. E., & Vogelstein, J. T. (2023). Generative network modeling reveals quantitative definitions of bilateral symmetry exhibited by a whole insect brain connectome. *eLife*, 12, e83739. https://doi.org/10.7554/eLife.83739
10. Dorkenwald, S., Matsliah, A., Sterling, A. R., Schlegel, P., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*, 634(8032), 124–138. https://doi.org/10.1038/s41586-024-07558-y
11. Schlegel, P., Yin, Y., Bates, A. S., et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*, 634(8032), 139–152. https://doi.org/10.1038/s41586-024-07686-5
12. Shiu, P. K., Sterne, G. R., Spiller, N., et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634(8032), 210–219. https://doi.org/10.1038/s41586-024-07763-9
13. Shapson-Coe, A., Januszewski, M., Berger, D. R., et al. (2024). A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution. *Science*, 384(6696), eadk4858. https://doi.org/10.1126/science.adk4858
