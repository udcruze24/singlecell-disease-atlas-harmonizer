"""Unit tests for the portfolio target prioritization scorecard."""

import anndata as ad

from atlas_harmonizer.config import TargetScorecardConfig
from atlas_harmonizer.grn_pyscenic import infer_gene_regulatory_networks
from atlas_harmonizer.target_scorecard import (
    evaluate_positive_control_enrichment,
    score_portfolio_targets,
)


def test_score_portfolio_targets(multi_batch_adata: ad.AnnData):
    """Verify target ranking uses pseudobulk DE, tractability, safety penalty, and enrichment."""
    adata = multi_batch_adata.copy()
    infer_gene_regulatory_networks(adata)

    config = TargetScorecardConfig(top_n_candidates=10, use_pseudobulk_de=True)
    scorecard = score_portfolio_targets(
        adata,
        target_cell_type="Myofibroblast",
        disease_condition="Fibrotic",
        healthy_condition="Healthy",
        config=config,
    )

    assert "gene_symbol" in scorecard.columns
    assert "composite_target_score" in scorecard.columns
    assert "target_rank" in scorecard.columns
    assert "disease_state_fdr" in scorecard.columns
    assert "tractability_score" in scorecard.columns
    assert "safety_penalty" in scorecard.columns
    assert len(scorecard) == adata.n_vars
    assert set(scorecard["de_mode"].unique()).issubset({"donor_pseudobulk", "cell_level_fallback"})

    # Scores must be bounded [0, 1] and strictly descending
    assert (scorecard["composite_target_score"] >= 0.0).all()
    assert (scorecard["composite_target_score"] <= 1.0).all()
    assert scorecard["composite_target_score"].is_monotonic_decreasing

    # Known target ACTA2 or COL1A1 should be in the top 10
    top_genes = list(scorecard["gene_symbol"].head(10))
    assert any(g in top_genes for g in ["ACTA2", "COL1A1"])

    enrich = evaluate_positive_control_enrichment(scorecard, ["ACTA2", "COL1A1"], top_n=10)
    assert enrich["hits_in_top_n"] >= 1
    assert 0.0 <= enrich["hypergeom_pvalue"] <= 1.0

    # Deterministic repeatability without X_aucell (no random centrality)
    adata_no_auc = multi_batch_adata.copy()
    sc1 = score_portfolio_targets(adata_no_auc, target_cell_type="Myofibroblast", config=config)
    sc2 = score_portfolio_targets(adata_no_auc, target_cell_type="Myofibroblast", config=config)
    assert sc1["regulon_centrality"].equals(sc2["regulon_centrality"])
