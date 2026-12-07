"""Single-Cell Disease Atlas Harmonizer and Target Prioritization Engine."""

from atlas_harmonizer.benchmark_scib import benchmark_atlas_embeddings, ensure_unintegrated_pca
from atlas_harmonizer.compositional_da import (
    run_milo_differential_abundance,
    run_sccoda_compositional_test,
)
from atlas_harmonizer.config import (
    BenchmarkConfig,
    CompositionalDAConfig,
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
    compute_chromvar_motif_scores,
    compute_regulon_specificity_score,
    infer_gene_regulatory_networks,
)
from atlas_harmonizer.ingestion_qc import (
    compute_adaptive_mad_bounds,
    harmonize_multiome_modalities,
    run_ambient_decontamination,
    run_ingestion_qc_pipeline,
    score_cell_cycle_phases,
    standardize_metadata_schema,
)
from atlas_harmonizer.r_trajectory_bridge import run_r_harmony_slingshot, run_trajectory_gam_de
from atlas_harmonizer.scvi_integration import (
    run_scarches_query_mapping,
    train_multivi_integration,
    train_scanvi_label_transfer,
    train_scvi_integration,
)
from atlas_harmonizer.target_scorecard import (
    evaluate_positive_control_enrichment,
    score_portfolio_targets,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BenchmarkConfig",
    "CompositionalDAConfig",
    "PipelineConfig",
    "QCConfig",
    "SchemaConfig",
    "SCVIConfig",
    "RWorkerConfig",
    "GRNConfig",
    "TargetScorecardConfig",
    "load_config",
    "standardize_metadata_schema",
    "compute_adaptive_mad_bounds",
    "run_ambient_decontamination",
    "score_cell_cycle_phases",
    "harmonize_multiome_modalities",
    "run_ingestion_qc_pipeline",
    "train_scvi_integration",
    "train_scanvi_label_transfer",
    "run_scarches_query_mapping",
    "train_multivi_integration",
    "benchmark_atlas_embeddings",
    "ensure_unintegrated_pca",
    "run_r_harmony_slingshot",
    "run_trajectory_gam_de",
    "run_milo_differential_abundance",
    "run_sccoda_compositional_test",
    "infer_gene_regulatory_networks",
    "compute_aucell_scores",
    "compute_chromvar_motif_scores",
    "compute_regulon_specificity_score",
    "score_portfolio_targets",
    "evaluate_positive_control_enrichment",
]
