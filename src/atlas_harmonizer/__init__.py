"""Single-Cell Disease Atlas Harmonizer and Target Prioritization Engine."""

from atlas_harmonizer.config import (
    GRNConfig,
    PipelineConfig,
    QCConfig,
    RWorkerConfig,
    SchemaConfig,
    SCVIConfig,
    TargetScorecardConfig,
    load_config,
)
from atlas_harmonizer.grn_pyscenic import (
    compute_aucell_scores,
    compute_regulon_specificity_score,
    infer_gene_regulatory_networks,
)
from atlas_harmonizer.ingestion_qc import (
    run_ingestion_qc_pipeline,
    standardize_metadata_schema,
)
from atlas_harmonizer.r_trajectory_bridge import run_r_harmony_slingshot
from atlas_harmonizer.scvi_integration import (
    train_scanvi_label_transfer,
    train_scvi_integration,
)
from atlas_harmonizer.target_scorecard import score_portfolio_targets

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PipelineConfig",
    "QCConfig",
    "SchemaConfig",
    "SCVIConfig",
    "RWorkerConfig",
    "GRNConfig",
    "TargetScorecardConfig",
    "load_config",
    "standardize_metadata_schema",
    "run_ingestion_qc_pipeline",
    "train_scvi_integration",
    "train_scanvi_label_transfer",
    "run_r_harmony_slingshot",
    "infer_gene_regulatory_networks",
    "compute_aucell_scores",
    "compute_regulon_specificity_score",
    "score_portfolio_targets",
]
