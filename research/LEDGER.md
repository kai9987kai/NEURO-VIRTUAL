# NEURO-VIRTUAL Research & Execution Ledger

Append-only research log tracking environment inspection, preregistration, dataset verification, pilot calibration, AI supervision interventions, and primary experiment execution.

## Entry 001 — Hardware, Environment & Upstream Audit
- **Timestamp:** `2026-11-27T21:14:00Z`
- **Hardware:** Snapdragon X Plus (8-core ARM64 @ 3.30 GHz), 15.61 GB RAM, 19.13 GB free disk (`C:`), Qualcomm Adreno X1-45 GPU (CPU-first execution).
- **Python Environment:** Python `3.12.10` (`ARM64`), `numpy 2.4.3`, `scipy 1.17.1`, `torch 2.11.0+cpu`, `matplotlib 3.10.8`, `networkx 3.6.1`, `pytest 8.4.2`.
- **Calibration Discovery:** Setting `torch.set_num_threads(4)` reduced ARM64 PyTorch `GRU` forward+backward step latency from `1,556.80 ms` to `90.08 ms` (eliminating OpenMP spinlock contention). `scipy.sparse.csr_matrix` steps 3,013-neuron larval connectome in `0.432 ms/step` and 139,255-neuron adult-fly-scale sparse graph in `15.23 ms/step` (`21.78 MB` CSR memory).
- **Upstream Audit:** Inspected 255 public repos under `https://github.com/kai9987kai`, recording exact SHAs, licenses, test suites, and schemas for 11 core repositories (`SONAPSE-RECURSION`, `Sonapse-LAB`, `SONAPSE-CONNECTOME`, `NEUROWEAVE-LAB`, `Supermix-Aether`, `Supermix-Tether`, `Supermix`, `NEUROGRAFT`, `CORTEX-ECCNR`, `Graft-brain`, `SYNAPSE-ATLAS`) in `research/PROVENANCE.md`.

## Entry 002 — Protocol Freeze (`1.0.0-frozen-pre-primary`)
- **Timestamp:** `2026-11-27T21:24:00Z`
- **Status:** Preregistered hypotheses `H1`–`H6`, 3 distinct experimental modes (`A`, `B`, `C`), 8 matched cognitive-integration conditions (`C1`–`C8`), 5-tier connectome hierarchy, and resource/supervision budgets frozen in `research/PROTOCOL.md` prior to model implementation and pilot execution.

## Entry 003 — Dataset Verification & Smoke Diagnostic (`smoke`)
- **Timestamp:** `2026-11-27T22:04:12Z`
- **Datasets Verified:** `larva-mb-core.json` (`sha256: 588143d7d0fb...`, 76 neurons, 773 edges), `larva-mb-recurrent.json` (`sha256: 3f5b474d4a56...`, 238 neurons, 4,851 edges), `larva-full.json` (`sha256: 99757188cd2a...`, 3,013 neurons, 111,243 edges).
- **Diagnostic Fixes on Smoke (`seeds=[11, 22]`):**
  1. Replaced `tracemalloc` (which added ~15x overhead on inner NumPy loops) with native 64-bit Windows `K32GetProcessMemoryInfo` (`PeakWorkingSetSize`), recording true OS Peak RSS (`434.29 MB` on smoke).
  2. Replaced accidental rank-2 projection bottleneck in `C5`/`C6` cross-substrate alignment with full multi-rank SVD + task-relevance channel gating, and added Kronecker operand-flag features + `per_slot_acc` reporting to `HybridNeuralVM` (primary test seeds `101..505` untouched).

## Entry 004 — Genuine Antigravity Event-Batch Supervision (`seeds=[101..505]`)
- **Timestamp:** `2026-11-27T22:07:37Z`
- **Action:** Exported `5` compact high-uncertainty event batches (`8` events/seed = `40` events total). Every event was directly inspected by Antigravity (`supervisor_id="Antigravity-Direct-Review"`, `genuine_ai_reviewed=true`), issuing individual `accept`, `relabel`, `bounded_edit`, and `demonstrate` decisions with written rationales (`results/supervision/antigravity_decisions_seed*.json`) and logging separate `auto_rating` vs `ai_supervisor_rating` to `results/interventions.jsonl`. All 5 updates passed executable validation and saved immutable checkpoints with sparse deltas.

## Entry 005 — Bounded Pilot Execution (`pilot`, `seeds=[41, 42, 43]`)
- **Timestamp:** `2026-11-27T22:16:17Z`
- **Outcome:** Completed all 3 seeds (`Peak RSS = 489.81 MB <= 1,536 MB`). Wall-clock was `570.73 s` (exceeding initial `210.0 s` estimate due to overlapping 8-step GRU BPTT chunks and 7-fold matrix parity loops). Applied non-semantic vectorization (non-overlapping 32-step open-loop GRU chunks, broadcast ReLU conjunction sum, reuse of `delay=0`/`noise=0` evaluations) prior to launching `primary`.

## Entry 006 — Preregistered Primary Suite Execution (`primary`, `seeds=[101, 202, 303, 404, 505]`)
- **Timestamp:** `2026-11-27T22:32:02Z`
- **Outcome:** Completed all 5 independent replicates on untouched `+9000` sealed test splits (`Peak RSS = 513.99 MB <= 2,048 MB`, total disk `< 15 MB <= 50 MB`, wall-clock `887.35 s` vs `720.0 s` target). Raw CSVs, Holm–Bonferroni hypothesis tables, 6 PNG figures, and interactive HTML observatory generated and verified (`22/22` `pytest` tests passing).

---

## Experiment & Deliverable Status Checklist

| ID | Experiment / Component | Status | Notes |
|---|---|---|---|
| `E1` | Upstream `kai9987kai` repo inspection & compatibility layer (`Sonapse`, `NEUROWEAVE`, `Supermix-Aether`, `Graft-brain`) | **Completed** | Exact SHAs, licenses & tests verified (`PROVENANCE.md`, `test_compat.py`). |
| `E2` | Mode A autonomous open-loop neural emulation (FSM, ALU logic, counters, interpreter, CTRNN, LIF/AdEx spiking) | **Completed** | $n=5$ seeds; 100% exact on FSM/ALU/Mod-8; honest spiking & interpreter limits reported. |
| `E3` | Neural Virtual Machine (`NVM v1.0`), constructive ReLU `NeuralCompiler`, `LearnedVMEmulator`, `HybridNeuralVM` & Depth-2 Nested VM | **Completed** | $n=5$ seeds; 100% exact compiled circuit on unseen programs; hybrid beats flat ($g=4.43$); nested bit-VM `96.88%`. |
| `E4` | Mode B persistent internal virtual substrate (pause/resume, distinctness, $M=1..4$ interference, dynamic routing, shock repair) | **Completed** | $n=5$ seeds; `0.0` pause drift; repair reduces shock RMSE `-10.04` ($p=0.00082$). |
| `E5` | Connectome Tiers 1–3 dynamical & granularity comparison (`12n` microcircuit, `76n` & `238n` MB, `3,013n` whole larval *Drosophila* brain) | **Completed** | Verified biological EM data (`Winding et al., 2023`); demonstrates microstate vs behavioural compression split. |
| `E6` | Connectome Tier 4 Adult *Drosophila* (`FlyWire FAFB v783` $N=139,255$) biological Feather execution | **Blocked (Disk/Auth Policy) -> Mitigated** | Official `812.55 MB` CC-BY-NC Feather file not auto-downloaded onto `19.13 GB` free-disk machine per disproportionate-dataset rule. Checksum-verifying `FlyWireImporter` tested offline; runtime profiled on explicitly labelled `synthetic_flywire_scale_proxy` (`N=139,255`, `21.77 MB` CSR, `8.44 ms/step`). |
| `E7` | Connectome Tier 5 Human partial manifest importer + `N=10,000` synthetic hierarchical column/parcel scaling benchmark | **Completed** | Scientific guard rejects any claim of complete neuron-resolution human connectome. |
| `E8` | Mode C 8-condition matched cognitive integration (`T1`, `T2`, `T3`) + causal severing + delay/noise ablations | **Completed** | $n=5$ seeds; `C4..C8` outperform `C1`/`C2` on `T2` spatial blackout integration; causal drop $\Delta R^2 = +1.28$ on severing. |
| `E9` | Active Antigravity event-batch supervision, executable validation & immutable checkpoint rollback | **Completed** | `40` events genuinely reviewed by Antigravity; `interventions.jsonl` & rollback verified. |
| `E10` | Optional GPL-3.0 *C. elegans* NemaNode (`Witvliet et al., 2021`) import | **Optional / Not-Started** | Excluded by default to keep repository artifacts cleanly MIT/CC-BY-4.0 licensed. |


## Entry 007 — Live Showcase & High-Power Confirmation Run (`confirmation_n20`, `seeds=[1001..1020]`)
- **Timestamp:** `2026-11-28T09:03:25Z`
- **Outcome:** Executed `scripts/run_confirmation_n20.py` (`405.78 s`, $n = 20$ paired seeds). `DifferentiableAttentionVM` raised unseen-program step-exact accuracy to `20.59%` (`15.40%` final-state exactness). On `T2_spatial_path_integration`, `C5` ($p_{\text{Holm}} = 9.92 \times 10^{-7}$), `C6` ($p_{\text{Holm}} = 9.92 \times 10^{-7}$), and internalized `C7` ($p_{\text{Holm}} = 6.34 \times 10^{-5}$) all passed strict 15-comparison Holm–Bonferroni $\alpha = 0.05$ against the larger `11,606`-parameter `C2_matched_monolith`. Rebuilt `dashboard/index.html` with live trace & `n = 20` panel.
