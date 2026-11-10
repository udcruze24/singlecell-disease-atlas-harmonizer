"""Unit tests for background R subprocess bridge for Harmony and Slingshot."""

import anndata as ad

from atlas_harmonizer.config import RWorkerConfig
from atlas_harmonizer.r_trajectory_bridge import is_rscript_available, run_r_harmony_slingshot


def test_is_rscript_available():
    """Verify system check returns a boolean."""
    res = is_rscript_available()
    assert isinstance(res, bool)


def test_r_bridge_mock_mode(multi_batch_adata: ad.AnnData):
    """Verify offline mock execution imports Harmony embeddings and Slingshot pseudotime."""
    adata = multi_batch_adata.copy()
    config = RWorkerConfig(root_cluster="AT2_Progenitor")

    result = run_r_harmony_slingshot(
        adata,
        config=config,
        batch_key="batch",
        donor_key="donor",
        label_key="cell_type",
        mock_if_missing_r=True,
    )

    assert "X_harmony" in result.obsm
    assert "slingshot_pseudotime" in result.obs
    assert len(result.obs["slingshot_pseudotime"]) == result.n_obs
    assert (result.obs["slingshot_pseudotime"] >= 0.0).all()
