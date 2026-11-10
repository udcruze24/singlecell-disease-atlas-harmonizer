"""Unit tests for ingestion, metadata schema harmonization, and QC."""

import anndata as ad
import scipy.sparse as sp

from atlas_harmonizer.config import PipelineConfig, QCConfig, SchemaConfig
from atlas_harmonizer.ingestion_qc import (
    calculate_qc_metrics,
    run_doublet_detection,
    run_ingestion_qc_pipeline,
    select_batch_aware_hvgs,
    standardize_metadata_schema,
)


def test_standardize_metadata_schema(multi_batch_adata: ad.AnnData):
    """Verify mapping of heterogeneous study columns to standardized schema."""
    adata = multi_batch_adata.copy()
    schema = SchemaConfig(
        batch_key="dataset_id",
        donor_key="donor_id",
        condition_key="disease_state",
        label_key="cell_type",
    )
    standardized = standardize_metadata_schema(adata, schema=schema)

    assert "batch" in standardized.obs
    assert "donor" in standardized.obs
    assert "condition" in standardized.obs
    assert "cell_type" in standardized.obs


def test_calculate_qc_metrics(multi_batch_adata: ad.AnnData):
    """Verify MT and library size calculation."""
    adata = multi_batch_adata.copy()
    adata = calculate_qc_metrics(adata, mitochondrial_prefix="MT-")

    assert "pct_counts_mt" in adata.obs
    assert "n_counts" in adata.obs
    assert "n_genes" in adata.obs
    assert (adata.obs["pct_counts_mt"] >= 0).all()


def test_run_doublet_detection(multi_batch_adata: ad.AnnData):
    """Verify doublet scoring populates expected columns."""
    adata = multi_batch_adata.copy()
    adata = calculate_qc_metrics(adata)
    adata = run_doublet_detection(adata, batch_key="batch", expected_doublet_rate=0.05)

    assert "doublet_score" in adata.obs
    assert "predicted_doublet" in adata.obs
    assert bool(adata.obs["predicted_doublet"].iloc[0]) in (True, False)


def test_select_batch_aware_hvgs(multi_batch_adata: ad.AnnData):
    """Verify raw count preservation and batch-aware HVG selection."""
    adata = multi_batch_adata.copy()
    config = QCConfig(n_top_genes=40, target_sum=5000.0, hvg_flavor="seurat_v3")

    processed = select_batch_aware_hvgs(adata, batch_key="batch", config=config)

    assert "counts" in processed.layers
    assert sp.issparse(processed.layers["counts"])
    assert "highly_variable" in processed.var
    assert processed.var["highly_variable"].sum() > 0


def test_run_ingestion_qc_pipeline(multi_batch_adata: ad.AnnData):
    """End-to-end integration test of the ingestion and QC pipeline."""
    adata = multi_batch_adata.copy()
    config = PipelineConfig()
    config.qc.min_genes = 20
    config.qc.min_counts = 50
    config.qc.max_pct_mt = 30.0

    result = run_ingestion_qc_pipeline(adata, config=config)
    assert result.n_obs > 0
    assert "ingestion_qc_summary" in result.uns
    assert "counts" in result.layers
