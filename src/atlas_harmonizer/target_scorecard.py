"""Portfolio target prioritization scorecard with donor-level pseudobulk DE, tradeSeq trajectory integration, regulon centrality, and Open Targets / HPA tractability."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import hypergeom, pearsonr, ttest_ind
from statsmodels.stats.multitest import multipletests

from atlas_harmonizer.config import TargetScorecardConfig

logger = logging.getLogger(__name__)

# Curated Open Targets / HPA drug tractability & surfaceome priors for pulmonary & fibrotic diseases
TARGET_TRACTABILITY_PRIORS: dict[str, tuple[float, str]] = {
    "ACTA2": (0.70, "Intracellular_Cytoskeletal"),
    "COL1A1": (0.65, "Secreted_ECM"),
    "COL3A1": (0.65, "Secreted_ECM"),
    "CTGF": (0.95, "Secreted_Clinical_Ab"),
    "POSTN": (0.88, "Secreted_Surface_ECM"),
    "FN1": (0.72, "Secreted_ECM"),
    "LOXL2": (0.95, "Secreted_Enzyme_SM_Ab"),
    "MMP7": (0.85, "Secreted_Protease_SM"),
    "SPP1": (0.82, "Secreted_Cytokine_Ab"),
    "GREM1": (0.85, "Secreted_BMP_Antagonist_Ab"),
    "TGFB1": (0.92, "Secreted_GrowthFactor_Ab"),
    "ITGAV": (0.95, "Membrane_Receptor_Ab_SM"),
    "ITGB6": (0.98, "Membrane_Receptor_Clinical"),
    "FAP": (0.90, "Membrane_Serine_Protease"),
    "PDGFRA": (0.95, "Membrane_RTK_SM_Ab"),
    "PDGFRB": (0.95, "Membrane_RTK_SM_Ab"),
    "DDR1": (0.90, "Membrane_RTK_SM"),
    "NOX4": (0.85, "Enzyme_Redox_SM"),
    "IL11": (0.92, "Secreted_Cytokine_Ab"),
    "SMO": (0.95, "Membrane_GPCR_Approved_SM"),
    "ROCK1": (0.92, "Kinase_Approved_SM"),
    "ROCK2": (0.92, "Kinase_Approved_SM"),
    "SMAD3": (0.60, "Transcriptional_TF"),
    "SOX9": (0.55, "Transcriptional_TF"),
    "KRT17": (0.65, "Basaloid_Structural_Biomarker"),
    "KRT5": (0.60, "Basal_Structural_Biomarker"),
}

BROAD_HOUSEKEEPING_LIABILITIES: set[str] = {
    "ACTB",
    "GAPDH",
    "B2M",
    "MALAT1",
    "EEF1A1",
    "UBC",
    "TUBA1B",
    "HSP90AA1",
}


def _safe_zscore(values: np.ndarray) -> np.ndarray:
    """Compute column z-scores safely returning zeros when variance vanishes."""
    arr = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _compute_pseudobulk_de(
    x_dense: np.ndarray,
    obs: pd.DataFrame,
    target_mask: np.ndarray,
    donor_col: str,
    condition_col: str,
    disease_condition: str,
    healthy_condition: str,
    min_donors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Compute donor-aggregated pseudobulk log2FC, t-test p-value, and BH-FDR."""
    n_genes = x_dense.shape[1]
    dis_cell_mask = target_mask & (obs[condition_col].astype(str) == disease_condition).to_numpy()
    ctrl_cell_mask = target_mask & (obs[condition_col].astype(str) == healthy_condition).to_numpy()

    if dis_cell_mask.sum() == 0 or ctrl_cell_mask.sum() == 0:
        return (
            np.zeros(n_genes, dtype=np.float64),
            np.ones(n_genes, dtype=np.float64),
            np.ones(n_genes, dtype=np.float64),
            "unavailable",
        )

    if donor_col in obs.columns:
        sub_mask = dis_cell_mask | ctrl_cell_mask
        sub_obs = obs.loc[sub_mask, [donor_col, condition_col]].copy()
        sub_obs["sample_rep"] = (
            sub_obs[donor_col].astype(str) + "::" + sub_obs[condition_col].astype(str)
        )
        sub_x = x_dense[sub_mask]
        reps_dis = sub_obs.loc[
            sub_obs[condition_col].astype(str) == disease_condition, "sample_rep"
        ].unique()
        reps_ctrl = sub_obs.loc[
            sub_obs[condition_col].astype(str) == healthy_condition, "sample_rep"
        ].unique()

        if len(reps_dis) >= min_donors and len(reps_ctrl) >= min_donors:
            dis_means = np.vstack(
                [sub_x[(sub_obs["sample_rep"] == r).to_numpy()].mean(axis=0) for r in reps_dis]
            )
            ctrl_means = np.vstack(
                [sub_x[(sub_obs["sample_rep"] == r).to_numpy()].mean(axis=0) for r in reps_ctrl]
            )
            mu_dis = dis_means.mean(axis=0) + 1e-4
            mu_ctrl = ctrl_means.mean(axis=0) + 1e-4
            log2fc = np.log2(mu_dis / mu_ctrl)

            _, pvals = ttest_ind(dis_means, ctrl_means, axis=0, equal_var=False)
            pvals = np.nan_to_num(pvals, nan=1.0)
            _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")
            return log2fc, pvals, fdrs, "donor_pseudobulk"

    mu_dis = x_dense[dis_cell_mask].mean(axis=0) + 1e-4
    mu_ctrl = x_dense[ctrl_cell_mask].mean(axis=0) + 1e-4
    log2fc = np.log2(mu_dis / mu_ctrl)
    _, pvals = ttest_ind(x_dense[dis_cell_mask], x_dense[ctrl_cell_mask], axis=0, equal_var=False)
    pvals = np.nan_to_num(pvals, nan=1.0)
    _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")
    return log2fc, pvals, fdrs, "cell_level_fallback"


def score_target_tractability(
    gene_names: list[str],
    x_dense: np.ndarray,
    target_mask: np.ndarray,
    custom_tractability: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Assign Open Targets tractability prior, modality class, and ubiquitous safety liability."""
    n_genes = len(gene_names)
    tractability = np.full(n_genes, 0.35, dtype=np.float64)
    modality: list[str] = ["Unannotated"] * n_genes
    safety_penalty = np.zeros(n_genes, dtype=np.float64)

    custom_map: dict[str, tuple[float, str]] = {}
    if custom_tractability is not None and "gene_symbol" in custom_tractability.columns:
        for _, row in custom_tractability.iterrows():
            custom_map[str(row["gene_symbol"]).upper()] = (
                float(row.get("tractability_score", 0.5)),
                str(row.get("tractability_modality", "External_Prior")),
            )

    off_target_x = x_dense[~target_mask] if (~target_mask).sum() > 0 else x_dense
    off_target_detect_frac = (off_target_x > 0.1).mean(axis=0)

    for i, gene in enumerate(gene_names):
        g_up = gene.upper()
        if g_up in custom_map:
            tractability[i], modality[i] = custom_map[g_up]
        elif g_up in TARGET_TRACTABILITY_PRIORS:
            tractability[i], modality[i] = TARGET_TRACTABILITY_PRIORS[g_up]

        if g_up in BROAD_HOUSEKEEPING_LIABILITIES or g_up.startswith(("RPL", "RPS", "MT-")):
            safety_penalty[i] = 1.0
        else:
            # Penalize targets broadly expressed across >=75% of off-target healthy populations
            safety_penalty[i] = float(np.clip((off_target_detect_frac[i] - 0.50) / 0.50, 0.0, 1.0))

    return tractability, modality, safety_penalty


def evaluate_positive_control_enrichment(
    scorecard_df: pd.DataFrame,
    positive_controls: list[str],
    top_n: int = 25,
) -> dict[str, float | int]:
    """Run exact Fisher/hypergeometric enrichment test of known disease targets in Top-N."""
    universe = [str(g).upper() for g in scorecard_df["gene_symbol"]]
    pos_set = {str(g).upper() for g in positive_controls} & set(universe)
    n_total = len(universe)
    n_pos_total = len(pos_set)
    eff_top = min(top_n, n_total)
    top_set = set(universe[:eff_top])
    k_hits = len(pos_set & top_set)

    if n_total == 0 or n_pos_total == 0 or eff_top == 0:
        return {
            "n_universe": n_total,
            "n_positive_controls_present": n_pos_total,
            "top_n": eff_top,
            "hits_in_top_n": k_hits,
            "precision_at_n": 0.0,
            "recall_at_n": 0.0,
            "enrichment_fold": 0.0,
            "hypergeom_pvalue": 1.0,
        }

    pval = float(hypergeom.sf(max(0, k_hits - 1), n_total, n_pos_total, eff_top))
    expected = (eff_top * n_pos_total) / float(n_total)
    return {
        "n_universe": n_total,
        "n_positive_controls_present": n_pos_total,
        "top_n": eff_top,
        "hits_in_top_n": k_hits,
        "precision_at_n": round(float(k_hits) / float(eff_top), 4),
        "recall_at_n": round(float(k_hits) / float(n_pos_total), 4),
        "enrichment_fold": round(float(k_hits) / max(expected, 1e-8), 3),
        "hypergeom_pvalue": pval,
    }


def score_portfolio_targets(
    adata: ad.AnnData,
    target_cell_type: str,
    disease_condition: str = "Fibrotic",
    healthy_condition: str = "Healthy",
    condition_col: str = "condition",
    cell_type_col: str = "cell_type",
    donor_col: str = "donor",
    config: TargetScorecardConfig | None = None,
    custom_tractability: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute multi-parametric composite score to prioritize therapeutic targets."""
    if config is None:
        config = TargetScorecardConfig()

    logger.info("Computing Portfolio Target Scorecard for cell type '%s'...", target_cell_type)

    all_genes = [str(g) for g in adata.var_names]
    x_dense = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    x_dense = np.asarray(x_dense, dtype=np.float64)

    # 1. Cell-Type Specificity (log2 fold-change in target cluster vs. background)
    target_mask = (adata.obs[cell_type_col].astype(str) == target_cell_type).to_numpy()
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

    # 2. Donor-Level Pseudobulk Disease Differential Expression
    if config.use_pseudobulk_de:
        log2fc_disease, disease_pval, disease_fdr, de_mode = _compute_pseudobulk_de(
            x_dense=x_dense,
            obs=adata.obs,
            target_mask=target_mask,
            donor_col=donor_col,
            condition_col=condition_col,
            disease_condition=disease_condition,
            healthy_condition=healthy_condition,
            min_donors=config.min_donors_per_condition,
        )
    else:
        log2fc_disease, disease_pval, disease_fdr, de_mode = _compute_pseudobulk_de(
            x_dense=x_dense,
            obs=adata.obs,
            target_mask=target_mask,
            donor_col="__disabled__",
            condition_col=condition_col,
            disease_condition=disease_condition,
            healthy_condition=healthy_condition,
            min_donors=999999,
        )

    # 3. Trajectory / tradeSeq GAM & Pseudotime Association
    pt_col = "slingshot_pseudotime"
    trajectory_corrs = np.zeros(len(all_genes), dtype=np.float64)
    if pt_col in adata.obs:
        pt_vals = adata.obs[pt_col].to_numpy(dtype=np.float64)
        valid_pt = ~np.isnan(pt_vals)
        if valid_pt.sum() >= 5 and np.std(pt_vals[valid_pt]) > 1e-8:
            for i in range(len(all_genes)):
                corr, _ = pearsonr(x_dense[valid_pt, i], pt_vals[valid_pt])
                trajectory_corrs[i] = 0.0 if np.isnan(corr) else abs(float(corr))

    if "tradeseq_wald_stat" in adata.var:
        wald_norm = np.log1p(np.maximum(adata.var["tradeseq_wald_stat"].to_numpy(dtype=np.float64), 0.0))
        wald_scaled = wald_norm / max(float(wald_norm.max()), 1.0)
        trajectory_signal = 0.5 * trajectory_corrs + 0.5 * wald_scaled
    else:
        trajectory_signal = trajectory_corrs

    # 4. Deterministic GRN Regulon / Co-Expression Hub Centrality
    if "X_aucell" in adata.obsm and adata.obsm["X_aucell"].shape[1] > 0:
        aucell_mat = np.asarray(adata.obsm["X_aucell"], dtype=np.float64)
        regulon_corrs = []
        for r_idx in range(min(5, aucell_mat.shape[1])):
            vec_r = aucell_mat[:, r_idx]
            corrs = np.array(
                [
                    0.0
                    if np.std(x_dense[:, g]) < 1e-8 or np.std(vec_r) < 1e-8
                    else abs(float(pearsonr(x_dense[:, g], vec_r)[0]))
                    for g in range(len(all_genes))
                ],
                dtype=np.float64,
            )
            regulon_corrs.append(np.nan_to_num(corrs, nan=0.0))
        centrality_scores = np.mean(regulon_corrs, axis=0)
    else:
        # Deterministic variance-scaled co-expression degree centrality (no random sampling)
        x_c = x_dense - x_dense.mean(axis=0, keepdims=True)
        norms = np.maximum(np.linalg.norm(x_c, axis=0, keepdims=True), 1e-8)
        corr_full = np.abs((x_c / norms).T @ (x_c / norms))
        np.fill_diagonal(corr_full, 0.0)
        centrality_scores = corr_full.mean(axis=1)

    # 5. Open Targets / HPA Tractability & Broad Off-Target Safety Penalty
    tractability_scores, modalities, safety_penalties = score_target_tractability(
        all_genes,
        x_dense=x_dense,
        target_mask=target_mask,
        custom_tractability=custom_tractability,
    )

    # 6. Composite Weighted Z-Score Integration with Safety Regularization
    z_spec = _safe_zscore(specificity_scores)
    z_fc = _safe_zscore(np.abs(log2fc_disease))
    z_traj = _safe_zscore(trajectory_signal)
    z_reg = _safe_zscore(centrality_scores)
    z_tract = _safe_zscore(tractability_scores)
    z_safety = _safe_zscore(safety_penalties)

    composite_raw = (
        config.w_specificity * z_spec
        + config.w_disease_fc * z_fc
        + config.w_trajectory * z_traj
        + config.w_regulon * z_reg
        + config.w_tractability * z_tract
        - config.safety_penalty_weight * z_safety
    )

    c_min = float(composite_raw.min())
    c_max = float(composite_raw.max())
    normalized_score = (composite_raw - c_min) / (c_max - c_min + 1e-8)

    scorecard_df = pd.DataFrame(
        {
            "gene_symbol": all_genes,
            "composite_target_score": normalized_score,
            "cell_type_specificity_log2fc": specificity_scores,
            "disease_state_log2fc": log2fc_disease,
            "disease_state_fdr": disease_fdr,
            "disease_state_pvalue": disease_pval,
            "pseudotime_correlation": trajectory_corrs,
            "regulon_centrality": centrality_scores,
            "tractability_score": tractability_scores,
            "tractability_modality": modalities,
            "safety_penalty": np.round(safety_penalties, 4),
            "de_mode": de_mode,
        }
    )

    scorecard_df = (
        scorecard_df.sort_values(by="composite_target_score", ascending=False)
        .reset_index(drop=True)
    )
    scorecard_df["target_rank"] = np.arange(1, len(scorecard_df) + 1)

    enrichment = evaluate_positive_control_enrichment(
        scorecard_df,
        positive_controls=config.positive_controls,
        top_n=config.top_n_candidates,
    )
    adata.uns["target_enrichment_summary"] = enrichment

    top_df = scorecard_df.head(config.top_n_candidates)
    logger.info(
        "Top candidate target: %s (score=%.3f, mode=%s, hits@%d=%d, p=%.2e)",
        top_df.iloc[0]["gene_symbol"],
        top_df.iloc[0]["composite_target_score"],
        de_mode,
        enrichment["top_n"],
        enrichment["hits_in_top_n"],
        enrichment["hypergeom_pvalue"],
    )
    return scorecard_df
