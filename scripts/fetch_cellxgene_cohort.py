#!/usr/bin/env python3
"""Dataset fetcher and synthetic multi-cohort single-cell atlas fixture generator."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fetch_cellxgene")


def generate_multi_batch_atlas_fixture(
    output_path: Path, n_cells: int = 600, n_genes: int = 500
) -> Path:
    """Generate a synthetic multi-batch, multi-condition single-cell atlas.

    Creates an AnnData with:
    - 3 distinct sequencing batches (dataset_id: study_A, study_B, study_C)
    - 4 patient donors (donor_id: donor_1, donor_2, donor_3, donor_4)
    - 2 disease conditions (disease_state: Fibrotic, Healthy)
    - 5 cell types (AT2_Progenitor, Myofibroblast, Macrophage, CD8_T_Cell, Endothelial)
    - Batch effects intentionally added to raw counts
    - True differentially expressed marker genes for target prioritization
    """
    try:
        import anndata as ad
        import pandas as pd
    except ImportError:
        logger.error("anndata and pandas are required. Install with pip install anndata pandas.")
        sys.exit(1)

    np.random.seed(42)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    barcodes = [f"CELL_{i:05d}" for i in range(n_cells)]
    batches = ["study_A", "study_B", "study_C"]
    donors = ["donor_1", "donor_2", "donor_3", "donor_4"]
    conditions = ["Healthy", "Fibrotic"]
    cell_types = ["AT2_Progenitor", "Myofibroblast", "Macrophage", "CD8_T_Cell", "Endothelial"]

    assigned_batches = np.random.choice(batches, size=n_cells, p=[0.4, 0.35, 0.25])
    assigned_donors = np.random.choice(donors, size=n_cells)
    assigned_conditions = np.random.choice(conditions, size=n_cells, p=[0.45, 0.55])
    assigned_types = np.random.choice(cell_types, size=n_cells, p=[0.25, 0.25, 0.20, 0.15, 0.15])

    # Unannotated query cells (10% marked "Unknown" for scANVI testing)
    query_mask = np.random.rand(n_cells) < 0.10
    display_types = assigned_types.copy()
    display_types[query_mask] = "Unknown"

    # Gene list (with known fibrosis markers)
    marker_genes = [
        "SFTPC",
        "SFTPA1",
        "LAMP3",
        "ABCA3",  # AT2 markers
        "ACTA2",
        "COL1A1",
        "COL3A1",
        "CTGF",
        "POSTN",
        "FN1",  # Myofibroblast / Fibrosis targets
        "CD68",
        "MARCO",
        "ITGAM",
        "MRC1",  # Macrophage
        "CD3D",
        "CD8A",
        "GZMB",
        "IFNG",  # CD8 T-Cell
        "PECAM1",
        "VWF",
        "CDH5",  # Endothelial
    ]
    mt_genes = [f"MT-ND{i}" for i in range(1, 6)] + [f"MT-CO{i}" for i in range(1, 4)]
    filler_genes = [f"GENE_{i:04d}" for i in range(n_genes - len(marker_genes) - len(mt_genes))]
    all_genes = marker_genes + mt_genes + filler_genes

    # Negative binomial count matrix
    cell_depths = np.random.gamma(shape=6.0, scale=300.0, size=n_cells)
    gene_baselines = np.random.uniform(0.1, 1.5, size=n_genes)
    mu_mat = np.outer(cell_depths, gene_baselines) / np.sum(gene_baselines)

    # Inject cell-type specific marker overexpression
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    for c_idx, ct in enumerate(assigned_types):
        if ct == "AT2_Progenitor":
            for g in ["SFTPC", "SFTPA1", "LAMP3"]:
                mu_mat[c_idx, gene_to_idx[g]] *= 15.0
        elif ct == "Myofibroblast":
            for g in ["ACTA2", "COL1A1", "COL3A1", "CTGF", "POSTN"]:
                mult = 25.0 if assigned_conditions[c_idx] == "Fibrotic" else 6.0
                mu_mat[c_idx, gene_to_idx[g]] *= mult
        elif ct == "Macrophage":
            for g in ["CD68", "MARCO"]:
                mu_mat[c_idx, gene_to_idx[g]] *= 12.0

    # Inject technical batch effects
    for b in batches:
        b_mask = assigned_batches == b
        batch_shift = np.random.uniform(0.7, 1.4, size=n_genes)
        mu_mat[b_mask, :] *= batch_shift

    counts = np.random.negative_binomial(np.clip(mu_mat * 0.4, 0.1, 1e4), 0.4).astype(np.int32)

    obs_df = pd.DataFrame(
        {
            "dataset_id": assigned_batches,
            "donor_id": assigned_donors,
            "disease_state": assigned_conditions,
            "cell_type": display_types,
            "true_cell_type": assigned_types,
            "batch": assigned_batches,
            "donor": assigned_donors,
            "condition": assigned_conditions,
        },
        index=barcodes,
    )

    var_df = pd.DataFrame(index=all_genes)
    var_df["gene_ids"] = [f"ENSG0000{i:07d}" for i in range(n_genes)]

    adata = ad.AnnData(X=sp.csr_matrix(counts), obs=obs_df, var=var_df)
    adata.layers["counts"] = sp.csr_matrix(counts.copy())

    adata.write_h5ad(output_path)
    logger.info(
        "Successfully generated multi-batch atlas fixture at %s (%d cells x %d genes)",
        output_path,
        n_cells,
        n_genes,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch or generate single-cell disease atlas cohorts."
    )
    parser.add_argument(
        "--dataset",
        choices=["mini_stub", "hlca_subset"],
        default="mini_stub",
        help="Target dataset (default: mini_stub for testing)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("tests/data"),
        help="Output directory",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "mini_stub":
        generate_multi_batch_atlas_fixture(args.outdir / "atlas_stub.h5ad")


if __name__ == "__main__":
    main()
