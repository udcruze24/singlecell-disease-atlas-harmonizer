"""Unit tests for background R subprocess bridge for Harmony and Slingshot."""

import anndata as ad

from atlas_harmonizer.config import RWorkerConfig
from atlas_harmonizer.r_trajectory_bridge import (
    is_rscript_available,
    run_r_harmony_slingshot,
    run_trajectory_gam_de,
)


def test_is_rscript_available():
    """Verify system check returns a boolean."""
    res = is_rscript_available()
    assert isinstance(res, bool)


def test_r_bridge_mock_mode_and_gam_de(multi_batch_adata: ad.AnnData):
    """Verify branch-resolved Harmony/Slingshot fallback and cubic B-spline GAM trajectory DE."""
    adata = multi_batch_adata.copy()
    config = RWorkerConfig(root_cluster="AT2_Progenitor", n_spline_knots=4)

    result = run_r_harmony_slingshot(
        adata,
        config=config,
        batch_key="batch",
        donor_key="donor",
        label_key="cell_type",
        mock_if_missing_r=True,
    )

    assert "X_harmony" in result.obsm
    assert "X_slingshot_pseudotime" in result.obsm
    assert "X_slingshot_weights" in result.obsm
    assert "slingshot_pseudotime" in result.obs
    assert "slingshot_lineage" in result.obs
    assert len(result.obs["slingshot_pseudotime"]) == result.n_obs
    assert (result.obs["slingshot_pseudotime"] >= 0.0).all()

    de_df = run_trajectory_gam_de(result, lineage_index=0, config=config)
    assert len(de_df) == result.n_vars
    assert {"gene_symbol", "waldStat", "pvalue", "fdr", "meanLogFC"}.issubset(de_df.columns)
    assert "tradeseq_wald_stat" in result.var
    assert (de_df["fdr"] >= 0.0).all() and (de_df["fdr"] <= 1.0).all()
