"""Unit tests for scVI deep generative integration and scANVI label transfer."""

import anndata as ad

from atlas_harmonizer.config import SCVIConfig
from atlas_harmonizer.scvi_integration import train_scanvi_label_transfer, train_scvi_integration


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
    assert "prediction_confidence" in annotated_adata.obs
    # Unknown cells must have received valid predicted labels
    unknown_mask = adata.obs["cell_type"] == "Unknown"
    if unknown_mask.sum() > 0:
        predicted_types = annotated_adata.obs.loc[unknown_mask, "predicted_cell_type"]
        assert (predicted_types != "Unknown").all()
