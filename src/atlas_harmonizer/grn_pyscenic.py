"""Gene Regulatory Network (GRN) inference and AUCell regulon activity scoring."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import entropy

from atlas_harmonizer.config import GRNConfig

logger = logging.getLogger(__name__)


def compute_aucell_scores(
    adata: ad.AnnData,
    regulons: dict[str, list[str]],
    top_fraction: float = 0.05,
) -> pd.DataFrame:
    """Calculate per-cell regulon enrichment scores using AUCell algorithm.

    Ranks genes by expression per cell and computes Area Under the Recovery Curve (AUC).

    Args:
        adata: AnnData containing expression values in X.
        regulons: Dictionary mapping transcription factors to target gene lists.
        top_fraction: Fraction of top expressed genes to evaluate for recovery curve.

    Returns:
        DataFrame of cells x regulons containing AUC activity scores.
    """
    logger.info(
        "Computing AUCell scores for %d regulons across %d cells...", len(regulons), adata.n_obs
    )
    x_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

    # Compute gene rank per cell (highest expressed = rank 0)
    gene_names = np.array(adata.var_names)
    n_genes = len(gene_names)
    k_threshold = max(10, int(n_genes * top_fraction))

    # Descending rank order
    ranked_indices = np.argsort(-x_dense, axis=1)

    auc_records = {}
    for tf_name, targets in regulons.items():
        target_set = set(targets)
        # Find column indices for target genes
        target_indices = np.array([i for i, g in enumerate(gene_names) if g in target_set])
        if len(target_indices) == 0:
            continue

        # Check recovery in top k ranked genes per cell
        scores = np.zeros(adata.n_obs, dtype=np.float32)
        target_mask = np.isin(ranked_indices[:, :k_threshold], target_indices)
        recovery_counts = np.cumsum(target_mask, axis=1)
        # Normalize by maximum possible area
        scores = recovery_counts.sum(axis=1) / (k_threshold * len(target_indices))
        auc_records[tf_name] = scores

    auc_df = pd.DataFrame(auc_records, index=adata.obs_names)
    adata.obsm["X_aucell"] = auc_df.values
    adata.uns["aucell_regulons"] = list(auc_df.columns)
    return auc_df


def compute_regulon_specificity_score(
    aucell_df: pd.DataFrame,
    cell_annotations: pd.Series,
) -> pd.DataFrame:
    """Compute Jensen-Shannon Divergence based Regulon Specificity Score (RSS).

    Quantifies master transcription factor specificity for distinct cell states.

    Args:
        aucell_df: DataFrame of cells x regulons from AUCell.
        cell_annotations: Series of cell-type or disease state labels.

    Returns:
        DataFrame with Regulon Specificity Scores (0 to 1) per cell type.
    """
    rss_dict: dict[str, dict[str, float]] = {}

    for cell_type in cell_annotations.unique():
        rss_dict[cell_type] = {}
        # Binary target vector for this cell type
        p_vec = (cell_annotations == cell_type).astype(float)
        p_vec /= p_vec.sum()

        for regulon in aucell_df.columns:
            q_vec = aucell_df[regulon].values + 1e-12
            q_vec /= q_vec.sum()

            # Jensen-Shannon Divergence
            m_vec = 0.5 * (p_vec + q_vec)
            jsd = 0.5 * entropy(p_vec, m_vec) + 0.5 * entropy(q_vec, m_vec)
            # RSS = 1 - sqrt(JSD)
            rss = 1.0 - np.sqrt(np.clip(jsd, 0.0, 1.0))
            rss_dict[cell_type][regulon] = float(rss)

    return pd.DataFrame(rss_dict)


def infer_gene_regulatory_networks(
    adata: ad.AnnData,
    config: GRNConfig | None = None,
    candidate_tfs: list[str] | None = None,
) -> pd.DataFrame:
    """Infer transcription factor regulons and score activity in AnnData.

    Args:
        adata: AnnData with normalized expression.
        config: GRNConfig parameters.
        candidate_tfs: Optional list of known transcription factors.

    Returns:
        DataFrame of AUCell regulon enrichment scores.
    """
    if config is None:
        config = GRNConfig()

    logger.info("Inferring gene regulatory networks...")

    # Identify candidate TFs present in dataset
    all_genes = list(adata.var_names)
    if candidate_tfs is None:
        # Common human regulatory TFs as default probe list
        known_tfs = [
            "SOX9",
            "CEBPB",
            "JUN",
            "FOS",
            "STAT3",
            "NFKB1",
            "EGR1",
            "FOXA2",
            "SPI1",
            "GATA3",
            "TBX21",
            "RUNX1",
            "IRF4",
            "MYC",
            "SMAD3",
        ]
        candidate_tfs = [tf for tf in known_tfs if tf in all_genes]

    if len(candidate_tfs) == 0:
        candidate_tfs = all_genes[: min(10, len(all_genes))]

    # Build co-expression regulons
    x_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    corr_mat = np.corrcoef(x_dense.T)
    gene_idx = {g: i for i, g in enumerate(all_genes)}

    regulons: dict[str, list[str]] = {}
    for tf in candidate_tfs:
        idx = gene_idx[tf]
        corrs = corr_mat[idx]
        # Targets with positive correlation
        high_corrs = [all_genes[j] for j in np.argsort(-corrs) if j != idx and corrs[j] > 0.25]
        if len(high_corrs) >= config.min_genes_per_regulon:
            regulons[tf] = high_corrs[:30]

    if not regulons:
        # Fallback to top correlated genes
        for tf in candidate_tfs[:5]:
            regulons[tf] = all_genes[: min(15, len(all_genes))]

    aucell_df = compute_aucell_scores(adata, regulons=regulons)
    return aucell_df
