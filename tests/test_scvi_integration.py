"""Unit tests for scVI deep generative integration and scANVI label transfer."""

import anndata as ad
import numpy as np

from atlas_harmonizer.config import SCVIConfig
from atlas_harmonizer.scvi_integration import (
    run_scarches_query_mapping,
    train_multivi_integration,
    train_scanvi_label_transfer,
    train_scvi_integration,
)


def test_train_scvi_integration(multi_batch_adata: ad.AnnData):
    """Verify generation of batch-corrected latent representation."""
    adata = multi_batch_adata.copy()
    config = SCVIConfig(n_latent=10, max_epochs=2)

    integrated_adata, _ = train_scvi_integration(adata, config=config, batch_key="batch")

    assert "X_scvi" in integrated_adata.obsm
    assert integrated_adata.obsm["X_scvi"].shape == (adata.n_obs, 10)
    assert "X_umap" in integrated_adata.obsm


def test_train_scanvi_label_transfer(multi_batch_adata: ad.AnnData):
    """Verify label prediction on unannotated query cells."""
    adata = multi_batch_adata.copy()
    config = SCVIConfig(n_latent=8, max_epochs=2, scanvi_max_epochs=2)

    integrated_adata, model = train_scvi_integration(adata, config=config, batch_key="batch")
    annotated_adata = train_scanvi_label_transfer(integrated_adata, scvi_model=model, config=config)

    assert "predicted_cell_type" in annotated_adata.obs
    assert "calibrated_cell_type" in annotated_adata.obs
    assert "prediction_confidence" in annotated_adata.obs
    assert "prediction_entropy" in annotated_adata.obs
    assert "is_ood_cell" in annotated_adata.obs
    assert "scanvi_calibration" in annotated_adata.uns
    # Unknown cells must have received valid predicted labels
    unknown_mask = adata.obs["cell_type"] == "Unknown"
    if unknown_mask.sum() > 0:
        predicted_types = annotated_adata.obs.loc[unknown_mask, "predicted_cell_type"]
        assert (predicted_types != "Unknown").all()


def test_scarches_and_multivi_integration(multi_batch_adata: ad.AnnData):
    """Verify scArches reference-query surgery mapping and paired MultiVI integration."""
    adata = multi_batch_adata.copy()
    config = SCVIConfig(n_latent=8, max_epochs=2, ood_confidence_threshold=0.60)

    ref = adata[:200].copy()
    qry = adata[200:].copy()
    qry.obs["cell_type"] = "Unknown"
    qry.obs["batch"] = "unseen_query_cohort"

    mapped = run_scarches_query_mapping(ref, qry, config=config)
    assert mapped.n_obs == adata.n_obs
    assert "atlas_split" in mapped.obs
    assert set(mapped.obs["atlas_split"].unique()) == {"reference", "query"}
    assert "scarches_metadata" in mapped.uns

    rng = np.random.default_rng(11)
    adata.obsm["X_atac_peaks"] = rng.binomial(2, 0.2, size=(adata.n_obs, 32)).astype(np.float32)
    mv_ad, _ = train_multivi_integration(adata, config=config)
    assert "X_multivi" in mv_ad.obsm
    assert mv_ad.obsm["X_multivi"].shape == (adata.n_obs, 8)
    assert "X_umap_multivi" in mv_ad.obsm
