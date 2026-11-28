# NEURO-VIRTUAL: Cognitive Substrate Virtualisation & Nested Neural Computation

**Version:** `0.1.0` | **License:** MIT | **Execution Mode:** CPU-First Reproducible Research Laboratory

`NEURO-VIRTUAL` is a standalone experimental software laboratory investigating two coupled scientific questions:
1. **Learned Neural Emulation & Virtualisation (Modes A & B):** Can a recurrent neural network learn to represent, step, pause, resume, error-correct, and utilize the state transitions of a second computational machine or neural circuit without invoking the target simulator at inference time?
2. **Concurrent Coupled Cognitive Extension (Mode C):** When two distinct simulated neural networks (including verified *Drosophila* electron-microscopy connectome circuits) operate concurrently via adaptive bidirectional projections, sparse routing, shared working memory, and bounded local plasticity, when does functional integration provide a measurable advantage over an isolated host, a parameter-matched monolithic network, or conventional external tool invocation?

---

## Scientific Scope & Non-Claims

- **Strict Separation of Claims:** Results from **Mode A/B** (autonomous learned neural dynamics; target withheld after $t = 0$) are strictly separated from **Mode C** (concurrent external neural substrate execution) and **Oracle/Tool Baselines** (`ReferenceVM`, `C3_external_oracle_tool` — conventional Python execution, never counted as neural emulation).
- **Connectome Realism Boundaries:** Static anatomical synapse counts (`Winding et al., 2023`; `Dorkenwald et al., 2024`) are distinguished from physiological dynamics; missing conductances, gap junctions, ion channels, axonal delays, and unannotated transmitter polarities are explicitly documented.
- **Human Connectome & Ethical Boundaries:** No complete neuron-resolution human connectome currently exists. Partial human manifest importers (`HCP` regional parcellations; `H01` nanoscale cortical fragment) and synthetic hierarchical scaling graphs (`N = 10,000` units) are **never** presented as a complete biological human brain, mind uploading, unaided human mental virtualisation, or subjective personhood.

---

## Repository Structure

```text
.
├── configs/                  # Immutable JSON stage configs (smoke.json, pilot.json, primary.json)
├── checkpoints/              # Immutable content-addressed .pt checkpoints & lineage (gitignored)
├── dashboard/                # Interactive HTML observatory built strictly from measured JSON artifacts
├── datasets/
│   ├── fixtures/             # In-repo offline synthetic fixtures + MIT 76-neuron larva-mb-core.json
│   └── external/             # Acquired larger biological tables (larva-full.json, 3,013 neurons, gitignored)
├── research/
│   ├── PROTOCOL.md           # Preregistered hypotheses (H1-H6), resource budgets & statistical plan
│   ├── PROVENANCE.md         # Upstream kai9987kai commit/license audit & compatibility manifest
│   ├── ARCHITECTURE_AND_MODEL_CARDS.md  # Mermaid system diagram & component model cards
│   ├── LEDGER.md             # Chronological execution, calibration & decision journal
│   ├── RESULTS.md            # Complete empirical tables, paired effect sizes & resource report
│   ├── LIMITATIONS.md        # Scaling limits, threats to validity & speculative non-invasive HCI note
│   └── PAPER.md              # Full research paper (Markdown) with verified primary citations
├── results/                  # Raw per-seed JSONs, exported CSVs, supervision logs & PNG figures
├── scripts/                  # Runnable CLI entrypoints (acquire, run_stage, export_tables, plots, dashboard)
├── src/neuro_virtual/        # Core typed Python package (compat, storage, vm, emulation, connectome, coupling, supervision)
└── tests/                    # Unit, integration, numerical stability, determinism & guard tests (pytest)
```

---

## Quickstart & Reproducible Commands

### 1. Acquire & Verify Biological Connectome Datasets
Downloads and SHA256-verifies the MIT/CC-BY-4.0 *Drosophila* L1 larval Mushroom Body (`N=76`, `N=238`) and whole larval brain (`N=3,013`) connectomes (`< 3.4 MB` total):
```powershell
python scripts/acquire_datasets.py
```

### 2. Run Unit, Exactness, Determinism & Guard Test Suite
```powershell
python -m pytest -v
```

### 3. Run Smoke Test (`n = 2` seeds)
```powershell
python scripts/run_stage.py run --config configs/smoke.json
```

### 4. Run Bounded Pilot (`n = 3` seeds)
```powershell
python scripts/run_stage.py run --config configs/pilot.json
```

### 5. Run Preregistered Primary Experiment Suite (`n = 5` independent seeds) & Resume Support
```powershell
python scripts/run_stage.py run --config configs/primary.json
# Resume safely from completed per-seed artifacts if interrupted:
python scripts/run_stage.py run --config configs/primary.json --resume
```

### 6. Active AI Event-Batch Supervision & Checkpoint Rollback
```powershell
python scripts/run_stage.py supervise export-batch --seed 101 --max-events 8
python scripts/run_stage.py supervise apply-decisions --batch results/supervision/event_batch_seed101.json --decisions results/supervision/antigravity_decisions_seed101.json
python scripts/run_stage.py supervise rollback --checkpoint-id <base_checkpoint_id>
```

### 7. Export Raw/Processed CSVs, Generate Figures & Build Interactive Observatory
```powershell
python scripts/export_tables.py --stage-dir results/primary
python scripts/generate_plots.py --report results/primary/summary_report.json --out-dir results/plots
python scripts/build_dashboard.py --report results/primary/summary_report.json --out dashboard/index.html
```

### 8. High-Power Confirmation Suite (`n = 20` Paired Seeds) & Live Browser Observatory Server
```powershell
python scripts/run_confirmation_n20.py
python scripts/serve_observatory.py
```
