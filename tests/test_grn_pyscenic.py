"""Unit tests for gene regulatory network inference and regulon scoring."""

import anndata as ad
import numpy as np
import pandas as pd

from atlas_harmonizer.config import GRNConfig
from atlas_harmonizer.grn_pyscenic import (
    compute_aucell_scores,
    compute_chromvar_motif_scores,
    compute_regulon_specificity_score,
    infer_gene_regulatory_networks,
)


def test_compute_aucell_scores(multi_batch_adata: ad.AnnData):
    """Verify AUCell calculates area-under-the-curve scores per cell."""
    adata = multi_batch_adata.copy()
    regulons = {
        "SOX9(+)": ["SFTPC", "ACTA2", "COL1A1"],
        "STAT3(+)": ["CD68", "PECAM1"],
    }

    auc_df = compute_aucell_scores(adata, regulons=regulons)

    assert isinstance(auc_df, pd.DataFrame)
    assert auc_df.shape == (adata.n_obs, 2)
    assert "X_aucell" in adata.obsm
    assert (auc_df.values >= 0.0).all()


def test_compute_regulon_specificity_score():
    """Verify Jensen-Shannon divergence based RSS scores."""
    aucell_data = {
        "SOX9(+)": [0.8, 0.7, 0.1, 0.05],
        "CD68(+)": [0.05, 0.1, 0.85, 0.9],
    }
    auc_df = pd.DataFrame(aucell_data, index=[f"C_{i}" for i in range(4)])
    labels = pd.Series(["Epithelial", "Epithelial", "Macrophage", "Macrophage"], index=auc_df.index)

    rss_df = compute_regulon_specificity_score(auc_df, cell_annotations=labels)

    assert "Epithelial" in rss_df.columns
    assert "Macrophage" in rss_df.columns
    # SOX9 should be more specific for Epithelial than Macrophage
    assert rss_df.loc["SOX9(+)", "Epithelial"] > rss_df.loc["SOX9(+)", "Macrophage"]


def test_infer_gene_regulatory_networks(multi_batch_adata: ad.AnnData):
    """Verify consensus bootstrapped GRN inference and ATAC chromVAR validation."""
    adata = multi_batch_adata.copy()
    rng = np.random.default_rng(19)
    adata.obsm["X_atac_peaks"] = rng.binomial(2, 0.25, size=(adata.n_obs, 30)).astype(np.float32)
    adata.uns["atac_peak_names"] = (
        [f"SOX9_peak_{i}" for i in range(10)]
        + [f"JUN_peak_{i}" for i in range(10)]
        + [f"distal_peak_{i}" for i in range(10)]
    )
    config = GRNConfig(min_genes_per_regulon=2, n_bootstrap_runs=4, consensus_min_freq=0.5)

    auc_df = infer_gene_regulatory_networks(adata, config=config, candidate_tfs=["SOX9", "JUN"])
    assert "X_aucell" in adata.obsm
    assert "X_chromvar" in adata.obsm
    assert "grn_bootstrap_summary" in adata.uns
    assert adata.uns["grn_bootstrap_summary"]["chromvar_validated"] is True
    assert auc_df.shape[0] == adata.n_obs

    chrom_df = compute_chromvar_motif_scores(adata, tf_names=["SOX9", "JUN"])
    assert chrom_df.shape == (adata.n_obs, 2)
