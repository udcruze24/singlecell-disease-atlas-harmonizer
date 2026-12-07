"""Unit tests for ingestion, metadata schema harmonization, and QC."""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from atlas_harmonizer.config import PipelineConfig, QCConfig, SchemaConfig
from atlas_harmonizer.ingestion_qc import (
    calculate_qc_metrics,
    compute_adaptive_mad_bounds,
    harmonize_multiome_modalities,
    run_ambient_decontamination,
    run_doublet_detection,
    run_ingestion_qc_pipeline,
    score_cell_cycle_phases,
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
    assert "phase" in result.obs


def test_ambient_decontamination_preserves_raw_counts(multi_batch_adata: ad.AnnData):
    """Verify ambient soup subtraction preserves untouched counts in layers['raw_counts']."""
    adata = run_ambient_decontamination(multi_batch_adata.copy(), contamination_prior=0.08)
    assert "raw_counts" in adata.layers
    assert "ambient_contamination_score" in adata.obs
    assert adata.layers["counts"].sum() <= adata.layers["raw_counts"].sum()


def test_adaptive_mad_and_cell_cycle_and_multiome(multi_batch_adata: ad.AnnData):
    """Verify per-batch MAD outlier flags, S/G2M scoring, and Multiome ATAC LSI extraction."""
    adata = calculate_qc_metrics(multi_batch_adata.copy())
    mad_flags = compute_adaptive_mad_bounds(adata, batch_key="batch", mad_threshold=4.0)
    assert len(mad_flags) == adata.n_obs
    assert mad_flags.dtype == bool

    adata = score_cell_cycle_phases(adata)
    assert {"S_score", "G2M_score", "phase"}.issubset(adata.obs.columns)

    rng = np.random.default_rng(7)
    atac_peaks = sp.csr_matrix(rng.binomial(1, 0.25, size=(adata.n_obs, 40)).astype(np.float32))
    atac_ad = ad.AnnData(
        X=atac_peaks,
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=[f"peak_{i}" for i in range(40)]),
    )
    multi = harmonize_multiome_modalities(adata, atac_adata=atac_ad, min_cells=3)
    assert "X_atac_lsi" in multi.obsm
    assert "X_atac_peaks" in multi.obsm
    assert multi.uns["multiome_summary"]["n_paired_cells"] == adata.n_obs
