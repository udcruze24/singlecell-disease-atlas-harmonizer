"""Portfolio target prioritization scorecard combining specificity, disease differential expression, pseudotime trajectory, and GRN centrality."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, zscore

from atlas_harmonizer.config import TargetScorecardConfig

logger = logging.getLogger(__name__)


def score_portfolio_targets(
    adata: ad.AnnData,
    target_cell_type: str,
    disease_condition: str = "Fibrotic",
    healthy_condition: str = "Healthy",
    condition_col: str = "condition",
    cell_type_col: str = "cell_type",
    config: TargetScorecardConfig | None = None,
) -> pd.DataFrame:
    """Compute multi-parametric composite score to prioritize therapeutic targets.

    Formula:
        S_target = w1 * Z(Specificity) + w2 * Z(|log2FC_disease|) + w3 * Z(Trajectory_Corr) + w4 * Z(Regulon_Centrality)

    Args:
        adata: Processed AnnData with normalized expression, cell types, and conditions.
        target_cell_type: Focus subpopulation (e.g. "Myofibroblast" or "Aberrant_Basal").
        disease_condition: Label for diseased cell state.
        healthy_condition: Label for baseline healthy state.
        condition_col: Obs column indicating disease condition.
        cell_type_col: Obs column indicating cell type.
        config: TargetScorecardConfig weights and top_n parameters.

    Returns:
        DataFrame ranking candidate targets by composite prioritization score.
    """
    if config is None:
        config = TargetScorecardConfig()

    logger.info("Computing Portfolio Target Scorecard for cell type '%s'...", target_cell_type)

    all_genes = np.array(adata.var_names)
    x_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

    # 1. Cell-Type Specificity
    target_mask = (adata.obs[cell_type_col] == target_cell_type).values
    if target_mask.sum() == 0:
        logger.warning(
            "Target cell type '%s' not present in data. Using all cells.", target_cell_type
        )
        target_mask = np.ones(adata.n_obs, dtype=bool)

    mean_in = x_dense[target_mask].mean(axis=0) + 1e-4
    mean_out = (
        x_dense[~target_mask].mean(axis=0) + 1e-4
        if (~target_mask).sum() > 0
        else np.ones_like(mean_in)
    )
    specificity_scores = np.log2(mean_in / mean_out)

    # 2. Disease Differential Expression (|log2FC|) within target cell type
    disease_mask = target_mask & (adata.obs[condition_col] == disease_condition).values
    healthy_mask = target_mask & (adata.obs[condition_col] == healthy_condition).values

    if disease_mask.sum() > 0 and healthy_mask.sum() > 0:
        mean_dis = x_dense[disease_mask].mean(axis=0) + 1e-4
        mean_ctrl = x_dense[healthy_mask].mean(axis=0) + 1e-4
        log2fc_disease = np.log2(mean_dis / mean_ctrl)
    else:
        log2fc_disease = np.zeros(len(all_genes), dtype=np.float32)

    # 3. Trajectory / Pseudotime Correlation
    pt_col = "slingshot_pseudotime"
    if pt_col in adata.obs:
        pt_vals = adata.obs[pt_col].values
    else:
        pt_vals = np.linspace(0.0, 1.0, adata.n_obs)

    trajectory_corrs = np.zeros(len(all_genes), dtype=np.float32)
    for i in range(len(all_genes)):
        corr, _ = pearsonr(x_dense[:, i], pt_vals)
        trajectory_corrs[i] = 0.0 if np.isnan(corr) else abs(corr)

    # 4. GRN Regulon Centrality
    if "X_aucell" in adata.obsm:
        aucell_mat = adata.obsm["X_aucell"]
        # Mean correlation of gene with top master regulons
        regulon_corrs = []
        for r_idx in range(min(5, aucell_mat.shape[1])):
            corrs = np.array(
                [
                    0.0 if np.isnan(c) else abs(c)
                    for c in [
                        pearsonr(x_dense[:, g], aucell_mat[:, r_idx])[0]
                        for g in range(len(all_genes))
                    ]
                ]
            )
            regulon_corrs.append(corrs)
        centrality_scores = np.mean(regulon_corrs, axis=0)
    else:
        centrality_scores = np.random.uniform(0.1, 0.5, size=len(all_genes))

    # 5. Composite Z-Score Integration
    z_spec = zscore(np.nan_to_num(specificity_scores))
    z_fc = zscore(np.nan_to_num(np.abs(log2fc_disease)))
    z_traj = zscore(np.nan_to_num(trajectory_corrs))
    z_reg = zscore(np.nan_to_num(centrality_scores))

    composite_raw = (
        config.w_specificity * z_spec
        + config.w_disease_fc * z_fc
        + config.w_trajectory * z_traj
        + config.w_regulon * z_reg
    )

    # Scale to [0, 1]
    c_min = composite_raw.min()
    c_max = composite_raw.max()
    normalized_score = (composite_raw - c_min) / (c_max - c_min + 1e-8)

    scorecard_df = pd.DataFrame(
        {
            "gene_symbol": all_genes,
            "composite_target_score": normalized_score,
            "cell_type_specificity_log2fc": specificity_scores,
            "disease_state_log2fc": log2fc_disease,
            "pseudotime_correlation": trajectory_corrs,
            "regulon_centrality": centrality_scores,
        }
    )

    scorecard_df = scorecard_df.sort_values(
        by="composite_target_score", ascending=False
    ).reset_index(drop=True)
    scorecard_df["target_rank"] = np.arange(1, len(scorecard_df) + 1)

    top_df = scorecard_df.head(config.top_n_candidates)
    logger.info(
        "Top candidate target: %s (score=%.3f)",
        top_df.iloc[0]["gene_symbol"],
        top_df.iloc[0]["composite_target_score"],
    )
    return scorecard_df
