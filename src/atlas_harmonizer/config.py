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


class SCVIConfig(BaseModel):
    """scVI and scANVI deep generative model hyperparameter configuration."""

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


class RWorkerConfig(BaseModel):
    """Background R subprocess worker configuration for Harmony and Slingshot."""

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


class GRNConfig(BaseModel):
    """pySCENIC gene regulatory network parameters."""

    nes_threshold: float = Field(
        default=3.0, ge=1.0, description="Normalized Enrichment Score motif cutoff"
    )
    auc_threshold: float = Field(
        default=0.05, ge=0.0, le=1.0, description="AUCell bimodal threshold cutoff"
    )
    min_genes_per_regulon: int = Field(
        default=10, ge=2, description="Minimum target genes to retain regulon"
    )


class TargetScorecardConfig(BaseModel):
    """Composite portfolio target scoring weights."""

    w_specificity: float = Field(
        default=0.35, ge=0.0, le=1.0, description="Weight for cell-type specificity Z-score"
    )
    w_disease_fc: float = Field(
        default=0.30, ge=0.0, le=1.0, description="Weight for disease log2FC Z-score"
    )
    w_trajectory: float = Field(
        default=0.20, ge=0.0, le=1.0, description="Weight for pseudotime correlation Z-score"
    )
    w_regulon: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Weight for regulon centrality Z-score"
    )
    top_n_candidates: int = Field(
        default=25, ge=1, description="Number of top prioritized targets to output"
    )


class PipelineConfig(BaseModel):
    """Master configuration for singlecell-disease-atlas-harmonizer."""

    project_name: str = Field(default="hlca_fibrosis_atlas", description="Run identifier")
    seed: int = Field(default=42, description="Random seed")
    schema_map: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    qc: QCConfig = Field(default_factory=QCConfig)
    scvi: SCVIConfig = Field(default_factory=SCVIConfig)
    r_worker: RWorkerConfig = Field(default_factory=RWorkerConfig)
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
