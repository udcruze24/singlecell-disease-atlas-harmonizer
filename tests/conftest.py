"""Pytest fixtures for singlecell-disease-atlas-harmonizer."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


@pytest.fixture(scope="session")
def multi_batch_adata() -> ad.AnnData:
    """Create reproducible multi-batch, multi-condition single-cell AnnData fixture."""
    np.random.seed(42)
    n_cells = 300
    n_genes = 200

    barcodes = [f"CELL_{i:04d}" for i in range(n_cells)]
    batches = ["study_A", "study_B", "study_C"]
    donors = ["donor_1", "donor_2", "donor_3"]
    conditions = ["Healthy", "Fibrotic"]
    cell_types = ["AT2_Progenitor", "Myofibroblast", "Macrophage", "Endothelial"]

    assigned_batches = np.random.choice(batches, size=n_cells)
    assigned_donors = np.random.choice(donors, size=n_cells)
    assigned_conditions = np.random.choice(conditions, size=n_cells)
    assigned_types = np.random.choice(cell_types, size=n_cells)

    # 10% unannotated query cells
    display_types = assigned_types.copy()
    display_types[0:30] = "Unknown"

    markers = ["SFTPC", "ACTA2", "COL1A1", "CD68", "PECAM1", "SOX9", "SMAD3", "JUN"]
    mt_genes = [f"MT-ND{i}" for i in range(1, 6)]
    other_genes = [f"GENE_{i:04d}" for i in range(n_genes - len(markers) - len(mt_genes))]
    all_genes = markers + mt_genes + other_genes

    depths = np.random.gamma(5.0, 200.0, size=n_cells)
    baselines = np.random.uniform(0.1, 1.0, size=n_genes)
    mu_mat = np.outer(depths, baselines) / np.sum(baselines)

    # Overexpress markers for target identification
    gene_map = {g: i for i, g in enumerate(all_genes)}
    for i, ct in enumerate(assigned_types):
        if ct == "Myofibroblast":
            mu_mat[i, gene_map["ACTA2"]] *= 20.0
            mu_mat[i, gene_map["COL1A1"]] *= 15.0

    counts = np.random.negative_binomial(np.clip(mu_mat * 0.5, 0.1, 1e4), 0.5).astype(np.int32)

    obs_df = pd.DataFrame(
        {
            "dataset_id": assigned_batches,
            "donor_id": assigned_donors,
            "disease_state": assigned_conditions,
            "cell_type": display_types,
            "batch": assigned_batches,
            "donor": assigned_donors,
            "condition": assigned_conditions,
        },
        index=barcodes,
    )
    var_df = pd.DataFrame(index=all_genes)

    adata = ad.AnnData(X=sp.csr_matrix(counts), obs=obs_df, var=var_df)
    adata.layers["counts"] = sp.csr_matrix(counts.copy())
    return adata


@pytest.fixture
def temp_atlas_config(tmp_path: Path) -> Path:
    """Generate a valid YAML configuration file."""
    yaml_text = """
project_name: "test_run_atlas"
seed: 99
schema:
  batch_key: "batch"
  donor_key: "donor"
  condition_key: "condition"
  label_key: "cell_type"
qc:
  min_genes: 20
  max_genes: 500
  min_counts: 50
  max_pct_mt: 30.0
  expected_doublet_rate: 0.05
  n_top_genes: 50
  hvg_flavor: "seurat_v3"
scvi:
  n_latent: 8
  n_layers: 1
  n_hidden: 32
  max_epochs: 3
  scanvi_max_epochs: 3
  batch_size: 32
r_worker:
  theta: 2.0
  max_iter: 5
  root_cluster: "AT2_Progenitor"
grn:
  nes_threshold: 2.0
target_scorecard:
  top_n_candidates: 5
"""
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml_text.strip())
    return cfg_path
