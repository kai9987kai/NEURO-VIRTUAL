# NEURO-VIRTUAL Provenance, Upstream Audit, and Compatibility Manifest

**Inspection Date:** 2026-11-27  
**Repository Scope:** Standalone local laboratory (`neuro-virtual` v0.1.0, MIT License)  
**Upstream Namespace Audited:** `https://github.com/kai9987kai` (255 public repositories enumerated via GitHub REST API; 11 directly relevant neural/substrate/connectome repositories inspected at source level).

---

## 1. Upstream Repository Source, License, Commit, Test, and Artifact Audit

No upstream repositories or existing checkpoints were modified, pushed to, or altered. Every entry below reflects direct inspection of commit trees, `LICENSE` files, test suites, and artifact manifests on `2026-11-27`.

| Repository | Inspected Commit SHA | Commit Timestamp | Declared License | Files / Py Files | Test Files | Artifact Availability & Notes |
|---|---|---|---|---|---|---|
| [`SONAPSE-RECURSION`](https://github.com/kai9987kai/SONAPSE-RECURSION) | `67753d7bd0156a0722649794a1dad93d6142e768` | 2026-11-27T13:13:07Z | MIT (`LICENSE`) | 89 / 37 | 9 (`tests/test_laboratory.py`, `test_scaling.py`, `test_extended.py`, etc.) | JSON reports in `results/`; lightweight NumPy laboratory (`Bank`, `Lease`, `Host`, `Grafts`, `EventConnectome`, `Substrate`, `BindingKernel`). |
| [`Sonapse-LAB`](https://github.com/kai9987kai/Sonapse-LAB) | `363681de1942d3fd86bfe1d6bc4d35144b8a3a83` | 2026-11-24T20:24:58Z | Apache-2.0 (`LICENSE`; GitHub API reports `NOASSERTION` due to multi-vendor licenses) | 1,440 / 946 | 339 | `artifacts/tidal_core.pt`, `docs/neuroweave/compatibility-manifest.json` (45 checkpoint namespaces including `neural_graft`, `neurowave_x2`, `aether_bridge`, `tether_coordinator`, `spiking_engine`). |
| [`SONAPSE-CONNECTOME`](https://github.com/kai9987kai/SONAPSE-CONNECTOME) | `a2be712a4fe0dac8e360069edc7740b4e9e37595` | 2026-11-15T10:48:11Z | MIT (`LICENSE`) | 236 / 149 | 6 (`unit`, `integration`, `mathematical`, `regression`, `data`) | Synthetic structural weights `.npz` + `.provenance.json`; `HCPImporter` (`scripts/import_hcp.py`) requiring user-authorized HCP manifest bundles. |
| [`NEUROWEAVE-LAB`](https://github.com/kai9987kai/NEUROWEAVE-LAB) | `65291a02245bd5c1b411232645d20c12cdd6738b` | 2026-11-12T18:58:56Z | MIT (`LICENSE`) | 17 / 0 (JS/HTML) | 1 (`tests/smoke-test.cjs` + `tests/compatibility-v0.2.json`) | Browser single-file runtime; defines `NEUROWEAVE_MODEL_PACKAGE` v1.2.0 JSON schema (`docs/MODEL_FORMAT.md`) with FNV-1a 32-bit integrity fingerprint, fastMemory `8x8`, neuromodulators, and STDP/delay synapse fields. |
| [`Supermix-Aether`](https://github.com/kai9987kai/Supermix-Aether) | `d0c8411ddcdeced5fc5a60b3738ab36903d5ba7d` | 2026-11-07T20:48:26Z | MIT (`LICENSE`) | 103 / 49 | 17 (`test_conformance.py`, `test_evidence.py`, `test_live_*.py`) | Pilot checkpoints in `reports/pilot-2026-11-07/checkpoints/*.pt`; independent NumPy conformance reference step `aether/kernel/reference.py` (`scalar_step`). |
| [`Supermix-Tether`](https://github.com/kai9987kai/Supermix-Tether) | `5edc921e94265dbb68d1a37bd989e3f45f01dbbd` | 2026-11-02T14:04:18Z | MIT (`LICENSE`) | 309 / 17 | 8 (`test_model.py`, `test_experiment.py`, `test_receipts.py`, etc.) | Frozen protocols (`docs/frozen-protocol.json`) and seed checkpoints (`outputs/confirmation/checkpoints/*.pt`) for intervention-matched distillation. |
| [`Supermix`](https://github.com/kai9987kai/Supermix) | `09fbca973d83a404550fbb85d61ab7b5ad4fc061` | 2026-11-26T19:32:31Z | MIT (`LICENSE`) | 1,140 / 557 | 226 | Large monorepo (~398 MB) for Omni Collective / specialist models (`SCF91_FEATURE_PRESERVATION_MANIFEST.json`). Not cloned due to 19.13 GB disk budget and scope separation. |
| [`NEUROGRAFT`](https://github.com/kai9987kai/NEUROGRAFT) | `8c2444bc037e9c7eecd8c5177605bd0f70ca0edd` | 2026-10-29T10:17:14Z | Mixed (`LICENSE_MATRIX.md`) | 597 / 103 | 54 | `neurograft/dynamics.py` implements immutable `SourceGraph` sparse buffers with separate trainable cross-source routing (`top_k` senders) and explicit `LICENSE_MATRIX.md` data governance. |
| [`CORTEX-ECCNR`](https://github.com/kai9987kai/CORTEX-ECCNR) | `d7170adb2170b572d40168aa2b6a0f7fc0794b8e` | 2026-11-27T13:04:09Z | Apache-2.0 (`LICENSE`) | 53 / 16 | 1 (`tests/test_eccnr.py`) | Defines verified `FLYWIRE_RELEASE` metadata (`Zenodo 10676866`, MD5s for `proofread_connections_783.feather` and `proofread_root_ids_783.npy`, SHA256 for `annotations_v2.1.0.tsv`) and Dale's law neurotransmitter sign map. |
| [`Graft-brain`](https://github.com/kai9987kai/Graft-brain) | `0c00b3c08f8389a4073a28238c4beaf4bca39e3c` | 2026-11-03T05:43:14Z | MIT (`LICENSE`) | 21 / 11 | 1 (`tests/test_tasks.py`) | Clean `Connectome` dataclass (`pre`, `post`, `weight`, `sign`, `cell_type`, `role`, `source_ids`, `provenance`) supporting `proxy:`, `flywire:`, and `csv:` sources. |
| [`SYNAPSE-ATLAS`](https://github.com/kai9987kai/SYNAPSE-ATLAS) | `8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d` | 2026-10-27 | MIT (`LICENSE` + `data/larva-LICENSE.txt`) | Curated connectome snapshot | Validation workflows | Hosts MIT-licensed processed *Drosophila* L1 larval connectome tables (`larva-mb-core.json`: 76 nodes, 773 edges; `larva-mb-recurrent.json`: recurrent MB; `larva-full.json`: 3,013 nodes, 111,243 edges) derived from Winding et al. (2023) / Pedigo et al. (2023), plus GPLv3 NemaNode Witvliet et al. (2021) *C. elegans* tables. |

---

## 2. Imported / Adapted Compatibility Modules (`src/neuro_virtual/compat/`)

Rather than blindly copying unverified code or claiming whole-monorepo imports that were not run, `NEURO-VIRTUAL` implements a clean, tested, license-compatible **Compatibility Layer** (`src/neuro_virtual/compat/`) preserving the exact core interfaces and invariants of the MIT/Apache-2.0 upstream components inspected above, while extending them for nested neural VM execution and bidirectional cognitive substrate virtualisation:

1. **`compat/sonapse_compat.py` (from `SONAPSE-RECURSION` @ `67753d7`, MIT License)**:
   - **Preserved features**:
     - `Bank` and `Lease`: Finite host state array with reserved native prefix (`reserve`), hierarchical `parent` leases, explicit `max_depth` recursion guard, `allocate`, `view`, `enabled`, `suspend(paused=True/False)`, and recursive `remove` with zero-wipe.
     - `EventConnectome`: Discrete event-driven min-heap threshold spike propagation with per-edge integer `delay >= 1`, `refractory` cooldown, and exact `operations` counter vs `dense_node_ticks`.
     - `SonapseSubstrate`: Configurable simulation-unit neural models (`rate`, `lif`, `adex`, `izhikevich`, `compartment`, `two_soma`, `dendritic`, `hybrid`) with ring-buffer synaptic delay history and optional bounded three-factor plasticity.
     - `RidgeHost` & `scheduled_fit`: Fixed-width random-feature `tanh` + skip recurrent transition learner with `[-8.0, 8.0]` activation clipping and teacher/student scheduled context refitting.
   - **Intentional differences & extensions**:
     - Extended `RidgeHost` to accept vector inputs `drive` of arbitrary dimension `d_in >= 1` (preserving scalar `drive` backward compatibility when `drive` is 0D/1D scalar) and separate output readout projections so multi-input FSMs, bytecode interpreters, and multi-channel connectomes work seamlessly alongside original scalar-drive probes.
     - Added explicit state snapshot/restore (`state_dict` / `load_state_dict`) for immutable checkpointing and rollback.

2. **`compat/neuroweave_compat.py` (from `NEUROWEAVE-LAB` @ `65291a0`, MIT License)**:
   - **Preserved features**:
     - `NEUROWEAVE_MODEL_PACKAGE` schema `1.2.0` (with `1.0.0` / `1.1.0` backward-compatible import) validator and exporter.
     - Exact FNV-1a 32-bit integrity hash computation, `fastMemory` (`8x8` associative fast-weight matrix), `hashProjection` (`16x8`), bounded `neuromodulators` (`da`, `serotonin`, `octopamine`, `ach`, `noradrenaline`, `endocannabinoid`), and synapse fields (`pre`, `post`, `weight`, `delay`, `eligibility`, `routing_gain`).
   - **Intentional omissions**:
     - Browser WebAudio / Three.js DOM rendering from `index.html` is intentionally omitted in Python; instead, exported packages can be inspected in our local dashboard and round-trip tested in `tests/test_compat.py`.

3. **`compat/aether_graft_compat.py` (from `Supermix-Aether` @ `d0c8411` & `Graft-brain` @ `0c00b3c` & `CORTEX-ECCNR` @ `d7170ad`, MIT / Apache-2.0)**:
   - **Preserved features**:
     - `aether_scalar_step`: Independent NumPy degree-normalized edge-aggregation scalar reference step (`tanh` drive with `self_gain`, `local_transform`, `input_profile`, `neuron_bias`, and `readout_neurons` mean pooling) for numerical conformance testing against PyTorch tensor steps.
     - `ConnectomeGraph` dataclass compatible with `Graft-brain`'s `Connectome` (`name`, `kind`, `pre`, `post`, `weight`, `sign`, `cell_type`, `role`, `source_ids`, `provenance`, `.summary()`) backed by `scipy.sparse.csr_matrix` so whole-brain graphs are never materialized as dense $N \times N$ matrices.
     - `FLYWIRE_RELEASE_SPEC` and `NT_SIGNS` mapping from `CORTEX-ECCNR` with MD5/SHA256 verification and `SONAPSE-CONNECTOME`-compatible HCP/partial human manifest validation.

---

## 3. Dataset Provenance, Licensing, and Hardware-Aware Acquisition Policy

| Tier | Dataset Identifier | Source & Primary Citation | License | Scale | Storage & Acquisition Status |
|---|---|---|---|---|---|
| Tier 1 | `synthetic_microcircuits_v1` | Deterministic offline generators (`src/neuro_virtual/connectome.py`) | MIT | $N = 4 \dots 16$ neurons | Generated deterministically offline; SHA256 logged. |
| Tier 2a | `larva-mb-core` | Winding et al. (2023) *Science* `10.1126/science.add9330`; Pedigo et al. (2023) *eLife* `10.7554/eLife.83739` via `SYNAPSE-ATLAS` @ `8d82b52` | MIT (`larva-LICENSE.txt`) + CC-BY-4.0 | $N = 76$, $E = 773$, $4,403$ synapses (30.6 KB) | Vendored fixture in `datasets/fixtures/larva-mb-core.json` with `larva-LICENSE.txt` and SHA256 verification. |
| Tier 2b | `larva-mb-recurrent` | Same source as Tier 2a | MIT + CC-BY-4.0 | Recurrent larval Mushroom Body (154.6 KB) | Acquired via `scripts/acquire_datasets.py` into `datasets/external/` (gitignored) with SHA256 check. |
| Tier 3 | `larva-full` | Winding et al. (2023) *Science* / Pedigo et al. (2023) *eLife* (`elife-v5`) | MIT + CC-BY-4.0 | $N = 3,013$ neurons, $E = 111,243$ directed edges (3.20 MB) | Acquired via `scripts/acquire_datasets.py` into `datasets/external/larva-full.json` (gitignored) with SHA256 check; executed externally as sparse CSR graph. |
| Tier 4 | `flywire_fafb_v783` (Importer) + `synthetic_flywire_scale_proxy` | Dorkenwald et al. (2024) *Nature* `10.1038/s41586-024-07558-y`; Schlegel et al. (2024) *Nature* `10.1038/s41586-024-07686-5` (Zenodo `10676866`) | CC-BY-NC-4.0 (FAFB v783); CC-BY-4.0 (annotations) | $N = 139,255$ neurons (812.55 MB Feather + 25.76 MB TSV) | **Not auto-downloaded** onto 19.13 GB free-disk workstation per disproportionate-dataset & CC-BY-NC authorization rule. Full checksum-verifying `FlyWireImporter` implemented and unit-tested on synthetic Feather/CSV fixtures; runtime throughput benchmarked on an explicitly labelled `synthetic_flywire_scale_proxy` ($N = 139,255$, $E = 2,785,100$ sparse CSR, 21.78 MB RAM). |
| Tier 5 | `human_partial_manifest` + `synthetic_human_hierarchical_10k` | HCP-YA regional parcel schema (Glasser et al., 2016 *Nature*) / H01 cortical fragment metadata (Shapson-Coe et al., 2024 *Science* `10.1126/science.adk4858`) | Manifest importer (no restricted HCP data bundled); MIT synthetic proxy | $N = 360$ regional / $N = 10,000$ synthetic hierarchical columns | Extensible importer + explicitly synthetic hierarchical scaling target. Never claimed as a complete neuron-resolution human connectome. |
| Optional | `witvliet_2020_8` (*C. elegans* adult brain) | Witvliet et al. (2021) *Nature* `10.1038/s41586-021-03778-8` (NemaNode) | GPL-3.0 (`NemaNode-LICENSE.txt`) | ~221 brain cells, ~2,202 chemical pairs (887 KB) | Kept strictly optional in `scripts/acquire_datasets.py --include-gpl-optional` (off by default) to preserve pure MIT licensing of repository artifacts. |
