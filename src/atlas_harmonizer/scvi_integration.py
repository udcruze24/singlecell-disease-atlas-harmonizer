"""Deep generative atlas integration (scVI) and semi-supervised label transfer (scANVI)."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from atlas_harmonizer.config import SCVIConfig

logger = logging.getLogger(__name__)


def train_scvi_integration(
    adata: ad.AnnData,
    config: SCVIConfig | None = None,
    batch_key: str = "batch",
    donor_key: str | None = "donor",
) -> tuple[ad.AnnData, object | None]:
    """Train scVI Variational Autoencoder to generate batch-corrected latent space.

    Args:
        adata: AnnData with raw integer counts in layers["counts"].
        config: SCVIConfig hyperparameters.
        batch_key: Obs column identifying sequencing batches.
        donor_key: Obs column identifying patient donors.

    Returns:
        Tuple of (AnnData with adata.obsm["X_scvi"], trained scVI model or None).
    """
    if config is None:
        config = SCVIConfig()

    logger.info("Initializing scVI latent integration (n_latent=%d)...", config.n_latent)

    try:
        import scvi

        # Set up scVI AnnData
        cat_covs = [donor_key] if donor_key and donor_key in adata.obs else None
        cont_covs = ["pct_counts_mt"] if "pct_counts_mt" in adata.obs else None

        scvi.model.SCVI.setup_anndata(
            adata,
            layer="counts",
            batch_key=batch_key,
            categorical_covariate_keys=cat_covs,
            continuous_covariate_keys=cont_covs,
        )

        model = scvi.model.SCVI(
            adata,
            n_hidden=config.n_hidden,
            n_latent=config.n_latent,
            n_layers=config.n_layers,
            dropout_rate=config.dropout_rate,
            gene_likelihood=config.gene_likelihood,
        )

        logger.info("Training scVI model for max_epochs=%d...", config.max_epochs)
        model.train(
            max_epochs=config.max_epochs,
            batch_size=config.batch_size,
            plan_kwargs={"lr": config.learning_rate},
            early_stopping=True,
        )

        latent = model.get_latent_representation()
        adata.obsm["X_scvi"] = latent

        # Compute UMAP on scVI latent representation
        sc.pp.neighbors(adata, use_rep="X_scvi")
        sc.tl.umap(adata)

        return adata, model
    except (ImportError, Exception) as exc:
        logger.warning(
            "scvi-tools VAE training not executed (%s). Applying statistical batch regression fallback.",
            exc,
        )
        # Compute PCA on HVGs
        hvg_mask = (
            adata.var["highly_variable"].values if "highly_variable" in adata.var else slice(None)
        )
        x_hvg = adata[:, hvg_mask].X
        if hasattr(x_hvg, "toarray"):
            x_hvg = x_hvg.toarray()

        n_comps = min(config.n_latent, x_hvg.shape[0] - 1, x_hvg.shape[1])
        pca = PCA(n_components=n_comps, random_state=42)
        pcs = pca.fit_transform(x_hvg)

        # Regress out batch effects from latent PCs
        if batch_key in adata.obs and adata.obs[batch_key].nunique() > 1:
            batch_dummies = pd.get_dummies(adata.obs[batch_key], drop_first=True).values
            ridge = Ridge(alpha=1.0)
            ridge.fit(batch_dummies, pcs)
            residuals = pcs - ridge.predict(batch_dummies)
            adata.obsm["X_scvi"] = residuals.astype(np.float32)
        else:
            adata.obsm["X_scvi"] = pcs.astype(np.float32)

        sc.pp.neighbors(adata, use_rep="X_scvi", n_neighbors=15)
        sc.tl.umap(adata)
        return adata, None


def train_scanvi_label_transfer(
    adata: ad.AnnData,
    scvi_model: object | None = None,
    config: SCVIConfig | None = None,
    label_key: str = "cell_type",
) -> ad.AnnData:
    """Fine-tune scANVI to transfer cell-type annotations onto unannotated query cohorts.

    Args:
        adata: AnnData with reference annotations and unannotated cells ("Unknown").
        scvi_model: Pretrained scVI model.
        config: SCVIConfig parameters.
        label_key: Column in adata.obs containing ground truth or query cell labels.

    Returns:
        AnnData with predicted_cell_type and prediction_confidence added to obs.
    """
    if config is None:
        config = SCVIConfig()

    logger.info("Initializing scANVI semi-supervised label transfer...")

    if scvi_model is not None:
        try:
            import scvi

            scanvi_model = scvi.model.SCANVI.from_scvi_model(
                scvi_model,
                adata=adata,
                labels_key=label_key,
                unlabeled_category=config.unlabeled_category,
            )
            scanvi_model.train(
                max_epochs=config.scanvi_max_epochs,
                plan_kwargs={"lr": config.learning_rate},
            )

            preds = scanvi_model.predict()
            probs = scanvi_model.predict(soft=True)
            max_probs = probs.max(axis=1)

            adata.obs["predicted_cell_type"] = preds
            adata.obs["prediction_confidence"] = max_probs
            adata.obsm["X_scanvi"] = scanvi_model.get_latent_representation()
            return adata
        except Exception as exc:
            logger.warning(
                "scANVI training encountered %s. Using KNN label propagation fallback.", exc
            )

    # Fast KNN Label Propagation fallback
    from sklearn.neighbors import KNeighborsClassifier

    labeled_mask = adata.obs[label_key] != config.unlabeled_category
    if labeled_mask.sum() > 0 and (~labeled_mask).sum() > 0:
        knn = KNeighborsClassifier(n_neighbors=5, weights="distance")
        knn.fit(adata.obsm["X_scvi"][labeled_mask], adata.obs[label_key][labeled_mask])

        query_latent = adata.obsm["X_scvi"][~labeled_mask]
        preds = knn.predict(query_latent)
        probs = knn.predict_proba(query_latent).max(axis=1)

        adata.obs["predicted_cell_type"] = adata.obs[label_key].astype(str)
        adata.obs.loc[~labeled_mask, "predicted_cell_type"] = preds
        adata.obs["prediction_confidence"] = 1.0
        adata.obs.loc[~labeled_mask, "prediction_confidence"] = probs
    else:
        adata.obs["predicted_cell_type"] = adata.obs[label_key].astype(str)
        adata.obs["prediction_confidence"] = 1.0

    return adata
