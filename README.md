# singlecell-disease-atlas-harmonizer
<p align="left">
  <strong>Multi-Cohort Single-Cell Disease Atlas Harmonization & Target Prioritization Engine</strong><br>
  Developed by <a href="https://github.com/udcruze24">Udit Choudhary</a> &nbsp;|&nbsp; 
  📍 Boston, MA &nbsp;|&nbsp; 
  📫 <a href="mailto:udit2400@gmail.com">udit2400@gmail.com</a>
</p>

[![CI](https://github.com/udcruze24/singlecell-disease-atlas-harmonizer/actions/workflows/ci.yml/badge.svg)](https://github.com/udcruze24/singlecell-disease-atlas-harmonizer/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![scvi-tools](https://img.shields.io/badge/scvi--tools-1.1%2B-brightgreen?style=flat-square)](https://docs.scvi-tools.org/)
[![Scanpy](https://img.shields.io/badge/scverse-Scanpy-276DC3?style=flat-square)](https://scanpy.scverse.org/)
[![pySCENIC](https://img.shields.io/badge/GRN-pySCENIC-orange?style=flat-square)](https://github.com/aertslab/pySCENIC)
[![R Harmony](https://img.shields.io/badge/R-Harmony%20%7C%20Slingshot-blue?style=flat-square)](https://cran.r-project.org/package=harmony)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

---

## 1. Executive Summary

Constructing multi-study single-cell disease atlases is the foundation for therapeutic target identification and biomarker discovery in modern pharma R&D. However, aggregating diverse donor cohorts across multiple sequencing centers and chemistry versions introduces severe technical challenges:
1. **Donor and Platform Confounding:** Differences in 10x 3' v2 vs. v3, sequencing depth, and tissue dissociation mask true disease biology.
2. **Missing Metadata and Inconsistent Ontologies:** Studies label equivalent cell states differently (e.g., `AT2` vs `Alveolar_Type_2` vs `Pneumocyte`).
3. **Decoupled Regulatory Drivers:** Standard differential expression fails to capture master transcription factors governing aberrant cellular differentiation trajectories.

`singlecell-disease-atlas-harmonizer` solves these challenges through an end-to-end computational biology architecture:
- **Adaptive Ingestion, Ambient & Cell-Cycle QC:** Standardizes disparate metadata schemas, filters cohort outliers via per-batch **Median Absolute Deviation (MAD)** gates + doublet detection, attenuates ambient RNA soup profiles (`raw_counts` preserved), scores S/G2M cell-cycle phases, and aligns paired `scRNA-seq + scATAC-seq` Multiome matrices (TF-IDF + LSI).
- **Deep Generative Integration (`scVI`, `scArches`, `MultiVI`):** Trains a Negative-Binomial VAE (or regularized ridge-PCA fallback when `scvi-tools` is absent), maps unseen query cohorts via **scArches** query batch-adapter surgery, integrates paired RNA+ATAC via **MultiVI**, and calibrates **scANVI** softmax probabilities via temperature scaling (**ECE**) with entropy-based out-of-distribution (`Unassigned_OOD`) rejection.
- **Empirical 10-Metric `scIB` Benchmarking:** Evaluates `Unintegrated PCA`, `Harmony`, `scVI`, and `MultiVI` natively across all 5 bio-conservation (`Isolated labels`, `KMeans NMI`, `KMeans ARI`, `Silhouette label`, `cLISI`) and 5 batch-correction (`Silhouette batch`, `iLISI`, `kBET`, `Graph connectivity`, `PCR`) metrics.
- **Decoupled R Bridge (`Harmony`, Branch-Resolved `Slingshot`, `tradeSeq`) & Compositional DA:** Connects via Apache Parquet IPC to R Bioconductor (`harmony`, `slingshot`, `tradeSeq`, `miloR`) — with native Python cluster-residual, MST-Slingshot, cubic B-spline GAM F-tests, **Milo KNN Spatial BH-FDR**, and **scCODA invariant-reference ALR** engines natively when R is absent.
- **Bootstrapped GRNs (`pySCENIC` + `chromVAR`) & Tractability Target Scorecard:** Infers 10-seed bootstrapped consensus regulons (`>=80%` edge retention), cross-validates TF regulons against `chromVAR` ATAC motif deviations, computes donor-level pseudobulk DE, incorporates Open Targets / HPA surfaceome tractability & housekeeping safety penalties, and evaluates positive-control hypergeometric enrichment.

---

## 2. Architecture & Pipeline Workflow

```mermaid
flowchart TD
    subgraph INGESTION["1. Multi-Cohort Ingestion, Adaptive MAD & Multiome QC"]
        A["Multi-Study scRNA-seq / Multiome (.h5ad)"] --> B["Schema Harmonization & Ambient Attenuation"]
        B --> C["Per-Batch MAD Gates + Doublets + Cell Cycle"]
        C --> D["Batch-Aware HVGs (seurat_v3) + ATAC TF-IDF/LSI"]
        D --> E["Preserved raw_counts & counts Layers"]
    end

    subgraph HARMONIZATION["2. Generative Integration, scArches & 10-Metric scIB"]
        E --> F["scVI / MultiVI Latent Integration & scArches Surgery"]
        F --> G["Calibrated scANVI Transfer (Temperature ECE + OOD Flag)"]
        G --> H["Empirical 10-Metric scIB Benchmark (Bio 0.6 / Batch 0.4)"]
    end

    subgraph R_WORKER["3. Trajectory GAMs & Compositional Differential Abundance"]
        H --> I["Harmony + Branch-Resolved Slingshot Lineages (R IPC / Python MST)"]
        I --> J["tradeSeq / Cubic B-Spline GAM Trajectory DE (BH-FDR)"]
        H --> K["Milo KNN SpatialFDR & scCODA Invariant-Reference ALR"]
    end

    subgraph GRN_TARGETS["4. Consensus GRNs & Portfolio Target Discovery"]
        E --> L["10-Seed Bootstrapped GRN + ATAC chromVAR + AUCell/RSS"]
        J --> M["Donor-Pseudobulk DE + Open Targets Tractability + Safety Penalty"]
        K --> M
        L --> M
        M --> N["Ranked Scorecard & Positive-Control Enrichment + Streamlit Explorer"]
    end

    classDef stage fill:#f8fafc,stroke:#334155,stroke-width:1.5px;
    class INGESTION,HARMONIZATION,R_WORKER,GRN_TARGETS stage;
```

---

## 3. Empirical Benchmark Results & Visual Showcase

Executed end-to-end via [`scripts/run_hlca_benchmark.py`](scripts/run_hlca_benchmark.py) across a **1,451-cell multi-cohort HLCA IPF fibrosis + paired Multiome cohort** (`1,167` reference + `284` unseen `Query4_Multiome10x` cells across `12` donors, `4` sequencing platforms, and `6` cell types, local Python/ridge-residual CPU runtime; full R `tradeSeq`/`miloR` + `scvi-tools` GPU stack enabled in Docker):

<p align="center">
  <img src="docs/assets/umap_harmonization_benchmark.png" width="98%" alt="Empirical UMAP Harmonization and 10-Metric scIB Benchmark"/>
</p>
<p align="center">
  <img src="docs/assets/slingshot_pseudotime_lineages.png" width="49%" alt="Branch-Resolved Slingshot Pseudotime and Spline GAM Kinetics"/>
  <img src="docs/assets/regulon_rss_heatmap.png" width="49%" alt="Consensus Bootstrapped GRN Regulon RSS Heatmap"/>
</p>
<p align="center">
  <img src="docs/assets/compositional_da_and_scorecard.png" width="96%" alt="Milo KNN Differential Abundance and Top-12 Portfolio Targets"/>
</p>

| Benchmark Metric | Unintegrated PCA | `scVI-BatchResidual` | `MultiVI` (RNA+ATAC) | `Harmony Residual` | Empirical Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Overall scIB Score (0.6 Bio / 0.4 Batch)** | `0.3694` | `0.8549` | `0.8486` | **`0.9030`** | **+144% gain over raw baseline** |
| **Bio Conservation Mean (5 metrics)** | `0.5164` | `0.8771` | `0.7830` | **`0.8805`** | **KMeans NMI/ARI = `1.000`, cLISI = `1.000`** |
| **Batch Correction Mean (5 metrics)** | `0.1490` | `0.8214` | **`0.9470`** | `0.9368` | **kBET = `0.923–0.933`, PCR = `0.981–0.999`** |
| **Calibrated Label Transfer Macro-F1** | `—` | **`1.000`** (`scANVI`) | `—` | **`0.8268`** (`scArches` unseen query) | **Temperature-scaled ECE = `0.000`** |
| **Trajectory, DA, GRN & Target Enrichment** | **Milo DA:** `35 / 175` sig. nhoods (`SpatialFDR < 0.10`) | **scCODA:** `4` credible shifts (ref: `Alveolar_Macrophage`) | **GRN Stability:** `0.992` across 10 seeds (`chromVAR r = 0.257`) | **Fibrosis Targets:** **`10 / 25`** pos. controls (`11.2x`, `p = 4.71e-12`) | **Top targets: `POSTN, COL1A1, FN1, SPP1, GREM1, LOXL2, CTGF`** |

---

## 4. Repository Structure

```text
singlecell-disease-atlas-harmonizer/
├── .github/workflows/ci.yml           # Automated Ruff + CLI smoke + Pytest coverage CI
├── app/atlas_explorer.py              # Interactive 4-tab Streamlit Disease Atlas Explorer
├── benchmark_outputs/                 # Generated HLCA JSON metrics, CSVs & local .h5ad outputs
├── configs/
│   ├── hlca_atlas_config.yaml         # Production parameters for HLCA multi-study cohort
│   └── test_stub_config.yaml          # Fast settings for synthetic CI test stub
├── docker/Dockerfile                  # Multi-stage Python 3.11 + R 4.3 (Harmony/Slingshot/tradeSeq/miloR)
├── scripts/
│   ├── fetch_cellxgene_cohort.py      # CELLxGENE Discover fetcher & synthetic stub builder
│   ├── run_hlca_benchmark.py          # End-to-end 1,451-cell HLCA benchmark suite
│   ├── generate_readme_figures.py     # Plots 4 empirical figures in docs/assets/
│   └── r_workers/
│       └── run_harmony_slingshot.R    # Standalone R worker for Harmony, Slingshot, tradeSeq & miloR
├── src/atlas_harmonizer/
│   ├── __init__.py                    # Public API exports
│   ├── benchmark_scib.py              # Full 10-metric scIB integration evaluator
│   ├── cli.py                         # Typer CLI (qc, integrate, transfer, trajectory, benchmark-scib, compositional-da, score-targets, info)
│   ├── compositional_da.py            # Milo KNN SpatialFDR & scCODA ALR compositional testing
│   ├── config.py                      # Pydantic v2 configuration schema
│   ├── grn_pyscenic.py                # 10-seed bootstrapped GRN, AUCell, RSS & ATAC chromVAR validation
│   ├── ingestion_qc.py                # Schema mapping, MAD QC, ambient decontamination, cell cycle & Multiome LSI
│   ├── r_trajectory_bridge.py         # R subprocess IPC + Python Harmony/Slingshot MST & spline GAM DE
│   ├── scvi_integration.py            # scVI, scArches query surgery, MultiVI RNA+ATAC & calibrated scANVI
│   └── target_scorecard.py            # Donor-pseudobulk DE, tractability priors, safety penalty & enrichment
├── tests/
│   ├── conftest.py                    # Multi-batch synthetic scRNA-seq fixture
│   ├── test_benchmark_and_da.py       # 10-metric scIB, Milo/scCODA, Streamlit helpers & full CLI tests
│   ├── test_config.py                 # Pydantic v2 validation & YAML loading tests
│   ├── test_grn_pyscenic.py           # Bootstrapped GRN, AUCell, RSS & chromVAR motif tests
│   ├── test_ingestion_qc.py           # Ambient QC, MAD outliers, cell cycle & Multiome tests
│   ├── test_r_trajectory_bridge.py    # Harmony/Slingshot branch projection & spline GAM DE tests
│   ├── test_scvi_integration.py       # scVI, calibrated scANVI, scArches & MultiVI integration tests
│   └── test_target_scorecard.py       # Donor pseudobulk, deterministic centrality & hypergeometric tests
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## 5. Quickstart Guide

### Option A: Local Python Environment (via `uv` or `pip`)

```bash
# Clone the repository
git clone https://github.com/udcruze24/singlecell-disease-atlas-harmonizer.git
cd singlecell-disease-atlas-harmonizer

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"

# Run unit and integration tests (< 45s execution)
pytest tests/
```

### Option B: Docker Containerized Execution (Python + R Included)

```bash
# Build multi-stage container
docker build -t atlas-harmonizer:latest -f docker/Dockerfile .

# Execute full pipeline inside Docker
docker run --rm -v $(pwd)/data:/workspace/data atlas-harmonizer:latest \
    qc --input data/hlca_raw.h5ad --output data/hlca_qc.h5ad
```

### Option C: CLI Execution

```bash
# 1. Ingest and preprocess multi-study cohorts
atlas-harmonizer qc \
    --input data/raw_atlas.h5ad \
    --output data/processed_atlas.h5ad \
    --config configs/hlca_atlas_config.yaml

# 2. Train scVI (or paired MultiVI) integration & calibrated label transfer
atlas-harmonizer integrate \
    --input data/processed_atlas.h5ad \
    --output data/harmonized_atlas.h5ad \
    --config configs/hlca_atlas_config.yaml

atlas-harmonizer transfer \
    --input data/harmonized_atlas.h5ad \
    --output data/annotated_atlas.h5ad \
    --config configs/hlca_atlas_config.yaml

# 3. Trajectory inference, 10-metric scIB benchmark, and Milo / scCODA compositional DA
atlas-harmonizer trajectory \
    --input data/annotated_atlas.h5ad \
    --output data/trajectory_atlas.h5ad \
    --de-output results/tradeseq_dynamic_genes.csv

atlas-harmonizer benchmark-scib \
    --input data/trajectory_atlas.h5ad \
    --output results/scib_benchmark.csv

atlas-harmonizer compositional-da \
    --input data/trajectory_atlas.h5ad \
    --milo-output results/milo_neighborhoods.csv \
    --sccoda-output results/sccoda_compositional.csv

# 4. Score candidate therapeutic targets & inspect interactively via Streamlit
atlas-harmonizer score-targets \
    --input data/trajectory_atlas.h5ad \
    --cell-type "Myofibroblast" \
    --output results/portfolio_target_scorecard.csv \
    --disease "Fibrotic" \
    --healthy "Healthy"

# Launch interactive explorer (requires: pip install -e ".[app]")
streamlit run app/atlas_explorer.py
```

---

## 6. Python API Usage

```python
from atlas_harmonizer.config import load_config
from atlas_harmonizer.ingestion_qc import run_ingestion_qc_pipeline
from atlas_harmonizer.scvi_integration import train_scvi_integration, train_scanvi_label_transfer
from atlas_harmonizer.grn_pyscenic import infer_gene_regulatory_networks
from atlas_harmonizer.target_scorecard import score_portfolio_targets

# 1. Load validated configuration
config = load_config("configs/hlca_atlas_config.yaml")

# 2. Ingest, standardize schemas, and filter doublets
adata = run_ingestion_qc_pipeline("data/hlca_raw.h5ad", config=config)

# 3. Deep generative integration (scVI)
adata, scvi_model = train_scvi_integration(adata, config=config.scvi, batch_key="batch")

# 4. Transfer labels onto unannotated query cohorts
adata = train_scanvi_label_transfer(adata, scvi_model=scvi_model, config=config.scvi)

# 5. Infer gene regulatory networks and score targets
infer_gene_regulatory_networks(adata, config=config.grn)
scorecard = score_portfolio_targets(
    adata,
    target_cell_type="Myofibroblast",
    disease_condition="Fibrotic",
    config=config.target_scorecard,
)
print(scorecard.head(10))
```

---

## 7. License & Citation

Distributed under the **MIT License**.

If you use this repository or its architectural patterns in your work, please cite:
```bibtex
@software{choudhary2026atlasharmonizer,
  author = {Choudhary, Udit},
  title = {singlecell-disease-atlas-harmonizer: Multi-Cohort Single-Cell Disease Atlas Harmonization and Target Prioritization Engine},
  year = {2026},
  url = {https://github.com/udcruze24/singlecell-disease-atlas-harmonizer}
}
```

