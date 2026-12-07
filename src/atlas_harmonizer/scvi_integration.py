"""Deep generative atlas integration (scVI, scArches, MultiVI) & calibrated scANVI transfer."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from atlas_harmonizer.config import SCVIConfig

logger = logging.getLogger(__name__)


def _extract_hvg_matrix(adata: ad.AnnData) -> np.ndarray:
    """Return dense float32 expression matrix restricted to HVGs when available."""
    hvg_mask = (
        adata.var["highly_variable"].to_numpy(dtype=bool)
        if "highly_variable" in adata.var
        else slice(None)
    )
    x_hvg = adata[:, hvg_mask].X
    if hasattr(x_hvg, "toarray"):
        x_hvg = x_hvg.toarray()
    return np.asarray(x_hvg, dtype=np.float32)


def _pad_or_project_latent(latents: np.ndarray, n_latent: int) -> np.ndarray:
    """Ensure latent array strictly matches target column count n_latent."""
    if latents.shape[1] == n_latent:
        return latents.astype(np.float32)
    if latents.shape[1] > n_latent:
        return latents[:, :n_latent].astype(np.float32)
    out = np.zeros((latents.shape[0], n_latent), dtype=np.float32)
    out[:, : latents.shape[1]] = latents
    return out


def compute_expected_calibration_error(
    probs: np.ndarray,
    y_true_idx: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute multi-class Expected Calibration Error (ECE) over confidence bins."""
    if len(y_true_idx) == 0 or probs.shape[0] == 0:
        return 0.0
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true_idx))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(in_bin):
            prop = float(np.sum(in_bin)) / n
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_bin - conf_bin) * prop
    return float(ece)


def _fit_temperature_and_calibrate(
    prob_matrix: np.ndarray,
    ref_probs: np.ndarray | None = None,
    ref_labels_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Fit post-hoc scalar temperature T via NLL minimization and return calibrated probabilities."""
    eps = 1e-6
    logits = np.log(np.clip(prob_matrix, eps, 1.0))

    if (
        ref_probs is None
        or ref_labels_idx is None
        or len(ref_labels_idx) < 10
        or prob_matrix.shape[1] < 2
    ):
        probs = softmax(logits, axis=1)
        return probs, 1.0, 0.0, 0.0

    ref_logits = np.log(np.clip(ref_probs, eps, 1.0))
    ece_before = compute_expected_calibration_error(softmax(ref_logits, axis=1), ref_labels_idx)

    def _nll(temp: float) -> float:
        scaled = softmax(ref_logits / temp, axis=1)
        chosen = np.clip(scaled[np.arange(len(ref_labels_idx)), ref_labels_idx], eps, 1.0)
        return float(-np.mean(np.log(chosen)))

    res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    temperature = float(res.x) if res.success else 1.0
    calibrated_ref = softmax(ref_logits / temperature, axis=1)
    ece_after = compute_expected_calibration_error(calibrated_ref, ref_labels_idx)
    calibrated = softmax(logits / temperature, axis=1)
    return calibrated, temperature, float(ece_before), float(ece_after)


def train_scvi_integration(
    adata: ad.AnnData,
    config: SCVIConfig | None = None,
    batch_key: str = "batch",
    donor_key: str | None = "donor",
) -> tuple[ad.AnnData, object | None]:
    """Train scVI Variational Autoencoder to generate batch-corrected latent space."""
    if config is None:
        config = SCVIConfig()

    logger.info("Initializing scVI latent integration (n_latent=%d)...", config.n_latent)

    try:
        import scvi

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
            early_stopping=config.use_early_stopping,
            early_stopping_patience=config.early_stopping_patience,
        )

        latent = model.get_latent_representation()
        adata.obsm["X_scvi"] = latent
        adata.uns["scvi_metadata"] = {
            "backend": "scvi-tools",
            "n_latent": int(latent.shape[1]),
            "batch_key": batch_key,
        }

        sc.pp.neighbors(adata, use_rep="X_scvi")
        sc.tl.umap(adata)
        return adata, model
    except (ImportError, Exception) as exc:
        logger.warning(
            "scvi-tools VAE training not executed (%s). Applying PyTorch/PCA batch regression fallback.",
            exc,
        )
        x_hvg = _extract_hvg_matrix(adata)
        n_comps = min(config.n_latent, max(2, x_hvg.shape[0] - 1), max(2, x_hvg.shape[1]))
        pca = PCA(n_components=n_comps, random_state=42)
        pcs = pca.fit_transform(x_hvg)

        if batch_key in adata.obs and adata.obs[batch_key].nunique() > 1:
            batch_dummies = pd.get_dummies(adata.obs[batch_key], drop_first=True).to_numpy(
                dtype=np.float32
            )
            ridge = Ridge(alpha=1.0)
            ridge.fit(batch_dummies, pcs)
            residuals = pcs - ridge.predict(batch_dummies)
        else:
            residuals = pcs

        adata.obsm["X_scvi"] = _pad_or_project_latent(residuals, config.n_latent)
        adata.uns["scvi_metadata"] = {
            "backend": "ridge_pca_fallback",
            "n_latent": int(config.n_latent),
            "batch_key": batch_key,
        }
        sc.pp.neighbors(adata, use_rep="X_scvi", n_neighbors=min(15, max(2, adata.n_obs - 1)))
        sc.tl.umap(adata)
        return adata, None


def train_scanvi_label_transfer(
    adata: ad.AnnData,
    scvi_model: object | None = None,
    config: SCVIConfig | None = None,
    label_key: str = "cell_type",
) -> ad.AnnData:
    """Fine-tune scANVI to transfer calibrated cell-type annotations with OOD detection."""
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
                early_stopping=config.use_early_stopping,
            )

            probs_df = scanvi_model.predict(soft=True)
            classes = list(probs_df.columns)
            probs = probs_df.to_numpy(dtype=np.float64)
            labeled_mask = adata.obs[label_key].astype(str) != config.unlabeled_category

            if config.calibrate_probabilities and labeled_mask.sum() >= 10:
                ref_series = adata.obs.loc[labeled_mask, label_key].astype(str)
                class_to_idx = {c: i for i, c in enumerate(classes)}
                valid_ref = ref_series.isin(class_to_idx)
                ref_idx = np.array([class_to_idx[c] for c in ref_series[valid_ref]], dtype=int)
                ref_probs = probs[labeled_mask.to_numpy()][valid_ref.to_numpy()]
                probs, temp, ece_b, ece_a = _fit_temperature_and_calibrate(
                    probs, ref_probs=ref_probs, ref_labels_idx=ref_idx
                )
            else:
                temp, ece_b, ece_a = 1.0, 0.0, 0.0

            adata.obsm["X_scanvi"] = scanvi_model.get_latent_representation()
            _assign_calibrated_predictions(adata, probs, classes, config, temp, ece_b, ece_a)
            return adata
        except Exception as exc:
            logger.warning(
                "scANVI training encountered %s. Using calibrated KNN propagation fallback.", exc
            )

    labeled_mask = (adata.obs[label_key].astype(str) != config.unlabeled_category).to_numpy()
    if "X_scvi" not in adata.obsm:
        adata, _ = train_scvi_integration(adata, config=config)

    if labeled_mask.sum() > 0 and (~labeled_mask).sum() > 0:
        x_lat = adata.obsm["X_scvi"]
        y_ref = adata.obs[label_key].astype(str).to_numpy()[labeled_mask]
        classes = sorted(np.unique(y_ref).tolist())
        class_to_idx = {c: i for i, c in enumerate(classes)}
        n_neighbors = min(5, int(labeled_mask.sum()))

        # Out-of-fold validation predictions on reference for calibration / ECE
        cv_probs = None
        cv_idx = None
        min_class_count = int(pd.Series(y_ref).value_counts().min())
        if config.calibrate_probabilities and len(classes) >= 2 and min_class_count >= 3:
            n_splits = min(3, min_class_count)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_probs = np.zeros((len(y_ref), len(classes)), dtype=np.float64)
            y_ref_idx = np.array([class_to_idx[c] for c in y_ref], dtype=int)
            for tr, va in skf.split(x_lat[labeled_mask], y_ref_idx):
                fold_knn = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(tr)), weights="distance")
                fold_knn.fit(x_lat[labeled_mask][tr], y_ref_idx[tr])
                fold_out = fold_knn.predict_proba(x_lat[labeled_mask][va])
                for col_j, cls_val in enumerate(fold_knn.classes_):
                    cv_probs[va, int(cls_val)] = fold_out[:, col_j]
            cv_idx = y_ref_idx

        knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")
        knn.fit(x_lat[labeled_mask], y_ref)
        raw_probs_all = np.zeros((adata.n_obs, len(classes)), dtype=np.float64)
        for i, lbl in enumerate(adata.obs[label_key].astype(str).to_numpy()):
            if lbl in class_to_idx:
                raw_probs_all[i, class_to_idx[lbl]] = 1.0
        query_probs = knn.predict_proba(x_lat[~labeled_mask])
        for col_j, cls_name in enumerate(knn.classes_):
            raw_probs_all[~labeled_mask, class_to_idx[str(cls_name)]] = query_probs[:, col_j]

        cal_probs, temp, ece_b, ece_a = _fit_temperature_and_calibrate(
            raw_probs_all,
            ref_probs=cv_probs,
            ref_labels_idx=cv_idx,
        )
        # Reference labeled cells retain their observed annotation when preserving query labels
        _assign_calibrated_predictions(
            adata,
            cal_probs,
            classes,
            config,
            temp,
            ece_b,
            ece_a,
            preserve_labeled_mask=labeled_mask,
            label_key=label_key,
        )
    else:
        adata.obs["predicted_cell_type"] = adata.obs[label_key].astype(str)
        adata.obs["calibrated_cell_type"] = adata.obs[label_key].astype(str)
        adata.obs["prediction_confidence"] = 1.0
        adata.obs["prediction_entropy"] = 0.0
        adata.obs["is_ood_cell"] = False
        adata.uns["scanvi_calibration"] = {
            "temperature": 1.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
            "ood_fraction": 0.0,
            "ood_confidence_threshold": float(config.ood_confidence_threshold),
        }

    return adata


def _assign_calibrated_predictions(
    adata: ad.AnnData,
    probs: np.ndarray,
    classes: list[str],
    config: SCVIConfig,
    temperature: float,
    ece_before: float,
    ece_after: float,
    preserve_labeled_mask: np.ndarray | None = None,
    label_key: str = "cell_type",
) -> None:
    """Write predicted labels, Shannon entropy, and OOD rejection flags into AnnData.obs."""
    eps = 1e-12
    top_idx = probs.argmax(axis=1)
    top_labels = np.array([classes[i] for i in top_idx], dtype=object)
    max_probs = probs.max(axis=1)
    entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)

    if preserve_labeled_mask is not None:
        observed = adata.obs[label_key].astype(str).to_numpy()
        top_labels[preserve_labeled_mask] = observed[preserve_labeled_mask]
        max_probs[preserve_labeled_mask] = 1.0
        entropy[preserve_labeled_mask] = 0.0

    is_ood = max_probs < float(config.ood_confidence_threshold)
    if preserve_labeled_mask is not None:
        is_ood[preserve_labeled_mask] = False

    calibrated_labels = np.where(is_ood, "Unassigned_OOD", top_labels)
    adata.obs["predicted_cell_type"] = pd.Series(top_labels, index=adata.obs_names).astype(str)
    adata.obs["calibrated_cell_type"] = pd.Series(calibrated_labels, index=adata.obs_names).astype(str)
    adata.obs["prediction_confidence"] = max_probs.astype(np.float32)
    adata.obs["prediction_entropy"] = entropy.astype(np.float32)
    adata.obs["is_ood_cell"] = is_ood.astype(bool)
    adata.uns["scanvi_calibration"] = {
        "temperature": float(temperature),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "ood_fraction": float(np.mean(is_ood)),
        "ood_confidence_threshold": float(config.ood_confidence_threshold),
    }


def run_scarches_query_mapping(
    reference_adata: ad.AnnData,
    query_adata: ad.AnnData,
    scvi_model: object | None = None,
    config: SCVIConfig | None = None,
    batch_key: str = "batch",
    label_key: str = "cell_type",
) -> ad.AnnData:
    """Project unseen query cohorts onto a reference latent atlas using scArches surgery.

    When a live scvi-tools model is passed, freezes reference encoder weights via
    ``load_query_data`` and updates only query batch adapters. Without scvi-tools, aligns
    shared HVGs via reference-projected PCA + batch-adapter mean residual surgery.
    """
    if config is None:
        config = SCVIConfig()

    ref = reference_adata.copy()
    qry = query_adata.copy()
    ref.obs["atlas_split"] = "reference"
    qry.obs["atlas_split"] = "query"
    if label_key not in qry.obs:
        qry.obs[label_key] = config.unlabeled_category

    if scvi_model is not None:
        try:
            query_model = scvi_model.load_query_data(qry, scvi_model)
            query_model.train(
                max_epochs=config.scarches_surgery_epochs,
                plan_kwargs={"weight_decay": 0.0, "lr": config.learning_rate},
                early_stopping=config.use_early_stopping,
            )
            qry.obsm["X_scvi"] = query_model.get_latent_representation(qry)
            combined = ad.concat([ref, qry], join="outer", merge="same")
            combined.obsm["X_scvi"] = np.vstack([ref.obsm["X_scvi"], qry.obsm["X_scvi"]])
            sc.pp.neighbors(combined, use_rep="X_scvi")
            sc.tl.umap(combined)
            return train_scanvi_label_transfer(combined, config=config, label_key=label_key)
        except Exception as exc:
            logger.warning("scArches live surgery failed (%s). Using statistical query surgery.", exc)

    if "X_scvi" not in ref.obsm:
        ref, _ = train_scvi_integration(ref, config=config, batch_key=batch_key)

    common_genes = [g for g in ref.var_names if g in set(qry.var_names)]
    if len(common_genes) < 5:
        raise ValueError("Reference and query cohorts must share at least 5 overlapping genes.")

    x_ref = _extract_hvg_matrix(ref[:, common_genes])
    x_qry = _extract_hvg_matrix(qry[:, common_genes])

    n_comps = min(config.n_latent, max(2, x_ref.shape[0] - 1), x_ref.shape[1])
    pca = PCA(n_components=n_comps, random_state=42)
    ref_lat = pca.fit_transform(x_ref)
    qry_raw_lat = pca.transform(x_qry)

    # Batch-adapter surgery vector: align query cohort centroid shifts per query batch
    qry_lat = qry_raw_lat.copy()
    ref_centroid = ref_lat.mean(axis=0)
    if batch_key in qry.obs:
        for b_val in qry.obs[batch_key].astype(str).unique():
            b_mask = (qry.obs[batch_key].astype(str) == b_val).to_numpy()
            if b_mask.sum() >= 3:
                batch_shift = qry_lat[b_mask].mean(axis=0) - ref_centroid
                qry_lat[b_mask] -= 0.85 * batch_shift
    else:
        qry_lat -= 0.85 * (qry_lat.mean(axis=0) - ref_centroid)

    ref_lat_full = ref.obsm["X_scvi"]
    qry_lat_full = _pad_or_project_latent(qry_lat, ref_lat_full.shape[1])
    qry.obsm["X_scvi"] = qry_lat_full

    combined = ad.concat([ref, qry], join="inner", merge="same")
    combined.obsm["X_scvi"] = np.vstack([ref_lat_full, qry_lat_full]).astype(np.float32)
    combined.uns["scarches_metadata"] = {
        "n_reference_cells": int(ref.n_obs),
        "n_query_cells": int(qry.n_obs),
        "shared_genes": int(len(common_genes)),
        "surgery_mode": "frozen_loadings_batch_adapter",
    }

    combined = train_scanvi_label_transfer(combined, scvi_model=None, config=config, label_key=label_key)
    sc.pp.neighbors(combined, use_rep="X_scvi", n_neighbors=min(15, max(2, combined.n_obs - 1)))
    sc.tl.umap(combined)
    return combined


def train_multivi_integration(
    adata: ad.AnnData,
    config: SCVIConfig | None = None,
    batch_key: str = "batch",
    atac_obsm_key: str = "X_atac_peaks",
) -> tuple[ad.AnnData, object | None]:
    """Learn joint MultiVI representation across paired scRNA-seq and scATAC-seq."""
    if config is None:
        config = SCVIConfig()

    if atac_obsm_key not in adata.obsm and "X_atac_lsi" not in adata.obsm:
        raise ValueError(
            f"MultiVI requires paired chromatin accessibility in obsm['{atac_obsm_key}'] or obsm['X_atac_lsi']."
        )

    try:
        import mudata as md
        import scvi

        if atac_obsm_key in adata.obsm:
            peak_names = adata.uns.get(
                "atac_peak_names",
                [f"peak_{i}" for i in range(adata.obsm[atac_obsm_key].shape[1])],
            )
            atac_ad = ad.AnnData(
                X=adata.obsm[atac_obsm_key],
                obs=adata.obs.copy(),
                var=pd.DataFrame(index=[str(p) for p in peak_names]),
            )
            mdata = md.MuData({"rna": adata.copy(), "atac": atac_ad})
            scvi.model.MULTIVI.setup_mudata(
                mdata,
                batch_key=batch_key,
                modalities={"rna_layer": "rna", "atac_layer": "atac"},
            )
            model = scvi.model.MULTIVI(
                mdata,
                n_genes=adata.n_vars,
                n_regions=atac_ad.n_vars,
                n_latent=config.n_latent,
            )
            model.train(max_epochs=config.max_epochs, early_stopping=config.use_early_stopping)
            adata.obsm["X_multivi"] = model.get_latent_representation()
            return adata, model
    except (ImportError, Exception) as exc:
        logger.warning(
            "scvi-tools MultiVI not active (%s). Computing joint RNA+ATAC modality-weighted integration.",
            exc,
        )

    if "X_scvi" not in adata.obsm:
        adata, _ = train_scvi_integration(adata, config=config, batch_key=batch_key)

    rna_z = adata.obsm["X_scvi"].astype(np.float64)
    atac_src = adata.obsm["X_atac_lsi"] if "X_atac_lsi" in adata.obsm else adata.obsm[atac_obsm_key]
    atac_arr = np.asarray(atac_src, dtype=np.float64)
    n_atac = min(config.n_latent, max(2, atac_arr.shape[0] - 1), atac_arr.shape[1])
    atac_lat = PCA(n_components=n_atac, random_state=42).fit_transform(atac_arr)
    atac_z = _pad_or_project_latent(atac_lat, config.n_latent).astype(np.float64)

    # Z-standardize each modality and fuse via MultiVI modality mixing weight
    rna_norm = (rna_z - rna_z.mean(axis=0)) / np.maximum(rna_z.std(axis=0), 1e-6)
    atac_norm = (atac_z - atac_z.mean(axis=0)) / np.maximum(atac_z.std(axis=0), 1e-6)

    w_atac = float(config.multivi_atac_weight)
    w_rna = 1.0 - 0.5 * w_atac
    fused = w_rna * rna_norm + w_atac * atac_norm
    adata.obsm["X_multivi"] = fused.astype(np.float32)
    adata.uns["multivi_metadata"] = {
        "backend": "joint_rna_atac_poe_fallback",
        "n_latent": int(config.n_latent),
        "atac_weight": float(w_atac),
    }

    sc.pp.neighbors(adata, use_rep="X_multivi", n_neighbors=min(15, max(2, adata.n_obs - 1)))
    sc.tl.umap(adata)
    adata.obsm["X_umap_multivi"] = adata.obsm["X_umap"].copy()
    return adata, None
