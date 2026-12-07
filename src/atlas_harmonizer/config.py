"""Pydantic v2 configuration schema for singlecell-disease-atlas-harmonizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class SchemaConfig(BaseModel):
    """Metadata column mapping schema across heterogeneous single-cell cohorts."""

    batch_key: str = Field(
        default="dataset_id", description="Batch or study identifier column in obs"
    )
    donor_key: str = Field(default="donor_id", description="Patient/donor identifier column in obs")
    condition_key: str = Field(
        default="disease_state", description="Disease status or condition column"
    )
    label_key: str = Field(default="cell_type", description="Cell-type annotation column in obs")


class QCConfig(BaseModel):
    """Single-cell QC filtering and batch-aware HVG selection parameters."""

    min_genes: int = Field(default=300, ge=10, description="Minimum genes detected per cell")
    max_genes: int = Field(
        default=7500, ge=100, description="Maximum genes detected per cell (doublet filter)"
    )
    min_counts: int = Field(default=800, ge=10, description="Minimum UMI counts per cell")
    max_pct_mt: float = Field(
        default=15.0, ge=0.0, le=100.0, description="Maximum mitochondrial expression %"
    )
    expected_doublet_rate: float = Field(
        default=0.06, ge=0.0, le=0.5, description="Expected doublet fraction"
    )
    n_top_genes: int = Field(
        default=4000, ge=10, description="Number of highly variable genes to select"
    )
    hvg_flavor: Literal["seurat_v3", "seurat", "cell_ranger"] = Field(
        default="seurat_v3", description="HVG dispersion method"
    )
    target_sum: float = Field(
        default=10000.0, gt=0, description="Target scaling factor for normalization"
    )
    mitochondrial_prefix: str = Field(default="MT-", description="Mitochondrial gene prefix")
    use_adaptive_mad: bool = Field(
        default=True,
        description="Apply per-batch Median Absolute Deviation outlier filtering with hard gates",
    )
    mad_threshold: float = Field(
        default=5.0, gt=0.0, description="MAD multiplier for library size and gene count outliers"
    )
    mt_mad_threshold: float = Field(
        default=3.0, gt=0.0, description="MAD multiplier for mitochondrial % outliers"
    )
    ambient_correction: bool = Field(
        default=False,
        description="Apply ambient RNA background decontamination (DecontX/SoupX-style subtraction)",
    )
    ambient_contamination_prior: float = Field(
        default=0.05, ge=0.0, le=0.5, description="Prior ambient RNA contamination fraction"
    )
    score_cell_cycle: bool = Field(
        default=True, description="Compute S and G2M cell-cycle phase scores when markers exist"
    )
    regress_cell_cycle: bool = Field(
        default=False, description="Regress S_score and G2M_score prior to dimensionality reduction"
    )
    atac_peak_min_cells: int = Field(
        default=5, ge=1, description="Minimum cells sharing an ATAC peak in Multiome inputs"
    )


class SCVIConfig(BaseModel):
    """scVI, scANVI, scArches, and MultiVI deep generative hyperparameter configuration."""

    n_latent: int = Field(default=30, ge=5, description="Latent space dimensionality")
    n_layers: int = Field(default=2, ge=1, description="Number of hidden layers in encoder/decoder")
    n_hidden: int = Field(default=128, ge=16, description="Number of nodes per hidden layer")
    gene_likelihood: Literal["nb", "zinb", "poisson"] = Field(
        default="nb", description="Gene likelihood distribution (Negative Binomial)"
    )
    dropout_rate: float = Field(
        default=0.10, ge=0.0, le=0.5, description="Dropout rate for neural networks"
    )
    max_epochs: int = Field(default=200, ge=1, description="Maximum epochs for scVI training")
    scanvi_max_epochs: int = Field(
        default=50, ge=1, description="Maximum epochs for scANVI fine-tuning"
    )
    batch_size: int = Field(default=256, ge=16, description="Training mini-batch size")
    learning_rate: float = Field(default=0.001, gt=0, description="Adam optimizer learning rate")
    unlabeled_category: str = Field(
        default="Unknown", description="Label for unannotated query cells"
    )
    use_early_stopping: bool = Field(
        default=True, description="Enable validation early stopping during scVI/scANVI training"
    )
    early_stopping_patience: int = Field(
        default=15, ge=1, description="Early stopping patience in epochs"
    )
    calibrate_probabilities: bool = Field(
        default=True, description="Apply post-hoc temperature scaling to scANVI softmax outputs"
    )
    ood_confidence_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Minimum calibrated probability before flagging a query cell as OOD",
    )
    scarches_surgery_epochs: int = Field(
        default=30,
        ge=1,
        description="Training epochs for scArches frozen-encoder query batch surgery",
    )
    multivi_atac_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Relative weight of chromatin accessibility in MultiVI joint embedding",
    )


class RWorkerConfig(BaseModel):
    """Background R subprocess worker configuration for Harmony, Slingshot, and tradeSeq."""

    theta: float = Field(default=2.0, ge=0.0, description="Harmony diversity penalty parameter")
    sigma: float = Field(default=0.10, gt=0, description="Harmony ridge regularization parameter")
    max_iter: int = Field(default=20, ge=1, description="Maximum iterations for Harmony clustering")
    root_cluster: str = Field(
        default="AT2_Progenitor", description="Root lineage cluster for Slingshot pseudotime"
    )
    r_script_path: str = Field(
        default="scripts/r_workers/run_harmony_slingshot.R",
        description="Path to standalone R worker script",
    )
    use_tradeseq: bool = Field(
        default=True,
        description="Fit negative-binomial / spline GAM models (tradeSeq) along Slingshot lineages",
    )
    n_spline_knots: int = Field(
        default=5, ge=3, le=12, description="Number of cubic B-spline knots for trajectory GAM"
    )
    run_milo: bool = Field(
        default=False, description="Run miloR KNN differential abundance inside R worker when installed"
    )
    tradeseq_fdr_threshold: float = Field(
        default=0.05, gt=0.0, le=1.0, description="BH-FDR cutoff for dynamic trajectory genes"
    )


class CompositionalDAConfig(BaseModel):
    """Milo KNN neighborhood and scCODA CLR compositional differential abundance settings."""

    n_neighbors: int = Field(
        default=30, ge=5, description="KNN neighborhood size k for Milo graph construction"
    )
    prop_neighborhood_seeds: float = Field(
        default=0.15,
        gt=0.0,
        le=1.0,
        description="Fraction of atlas cells sampled as neighborhood index centers",
    )
    spatial_fdr_alpha: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="Graph-weighted Spatial BH-FDR significance threshold",
    )
    reference_cell_type: str | None = Field(
        default=None,
        description="Invariant reference population for CLR/scCODA testing (auto-selected if None)",
    )


class BenchmarkConfig(BaseModel):
    """scIB 10-metric atlas integration benchmark configuration."""

    n_neighbors: int = Field(
        default=15, ge=3, description="KNN neighborhood size for LISI, kBET, and connectivity"
    )
    kbet_alpha: float = Field(
        default=0.05, gt=0.0, le=0.5, description="Chi-square alpha threshold for kBET acceptance"
    )
    weight_bio: float = Field(
        default=0.60, ge=0.0, le=1.0, description="Bio conservation weight in overall scIB score"
    )
    weight_batch: float = Field(
        default=0.40, ge=0.0, le=1.0, description="Batch correction weight in overall scIB score"
    )


class GRNConfig(BaseModel):
    """pySCENIC consensus bootstrapped GRN and chromVAR motif parameters."""

    nes_threshold: float = Field(
        default=3.0, ge=1.0, description="Normalized Enrichment Score motif cutoff"
    )
    auc_threshold: float = Field(
        default=0.05, ge=0.0, le=1.0, description="AUCell bimodal threshold cutoff"
    )
    min_genes_per_regulon: int = Field(
        default=10, ge=2, description="Minimum target genes to retain regulon"
    )
    n_bootstrap_runs: int = Field(
        default=10, ge=1, description="Number of subsampling seeds for consensus GRN inference"
    )
    bootstrap_subsample_frac: float = Field(
        default=0.80, gt=0.1, le=1.0, description="Fraction of cells sampled per bootstrap run"
    )
    consensus_min_freq: float = Field(
        default=0.80, gt=0.0, le=1.0, description="Minimum edge frequency across bootstrap runs"
    )
    use_chromvar_validation: bool = Field(
        default=True,
        description="Cross-validate RNA regulons against ATAC chromVAR-style motif deviations",
    )


class TargetScorecardConfig(BaseModel):
    """Composite portfolio target scoring and tractability weights."""

    w_specificity: float = Field(
        default=0.35, ge=0.0, le=1.0, description="Weight for cell-type specificity Z-score"
    )
    w_disease_fc: float = Field(
        default=0.30, ge=0.0, le=1.0, description="Weight for pseudobulk disease log2FC Z-score"
    )
    w_trajectory: float = Field(
        default=0.20, ge=0.0, le=1.0, description="Weight for trajectory association Z-score"
    )
    w_regulon: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Weight for regulon centrality Z-score"
    )
    w_tractability: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Weight for Open Targets tractability and HPA surfaceome evidence",
    )
    safety_penalty_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Penalty weight for broad housekeeping expression / off-target liability",
    )
    top_n_candidates: int = Field(
        default=25, ge=1, description="Number of top prioritized targets to output"
    )
    use_pseudobulk_de: bool = Field(
        default=True,
        description="Aggregate to donor-by-condition pseudobulks prior to disease log2FC scoring",
    )
    min_donors_per_condition: int = Field(
        default=2, ge=1, description="Minimum donors per condition for pseudobulk statistical tests"
    )
    positive_controls: list[str] = Field(
        default_factory=lambda: [
            "ACTA2",
            "COL1A1",
            "COL3A1",
            "CTGF",
            "POSTN",
            "FN1",
            "LOXL2",
            "MMP7",
            "SPP1",
            "GREM1",
        ],
        description="Benchmark positive-control markers for hypergeometric enrichment testing",
    )


class PipelineConfig(BaseModel):
    """Master configuration for singlecell-disease-atlas-harmonizer."""

    project_name: str = Field(default="hlca_fibrosis_atlas", description="Run identifier")
    seed: int = Field(default=42, description="Random seed")
    schema_map: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    qc: QCConfig = Field(default_factory=QCConfig)
    scvi: SCVIConfig = Field(default_factory=SCVIConfig)
    r_worker: RWorkerConfig = Field(default_factory=RWorkerConfig)
    compositional_da: CompositionalDAConfig = Field(default_factory=CompositionalDAConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    grn: GRNConfig = Field(default_factory=GRNConfig)
    target_scorecard: TargetScorecardConfig = Field(default_factory=TargetScorecardConfig)

    @field_validator("project_name")
    @classmethod
    def validate_project_name(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("project_name cannot be empty")
        return clean


def load_config(config_path: str | Path | None = None, **overrides: Any) -> PipelineConfig:
    """Load configuration from YAML file or return defaults with overrides."""
    data: dict[str, Any] = {}
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"Configuration file not found at: {p.resolve()}")
        with open(p, encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if loaded:
                data = loaded

    data.update(overrides)
    return PipelineConfig(**data)
