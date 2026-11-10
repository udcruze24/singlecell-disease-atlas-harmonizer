"""Multi-cohort single-cell data ingestion, metadata standardization, and QC engine."""

from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import scanpy as sc
import scipy.sparse as sp

from atlas_harmonizer.config import PipelineConfig, QCConfig, SchemaConfig

logger = logging.getLogger(__name__)


def standardize_metadata_schema(
    adata: ad.AnnData,
    schema: SchemaConfig,
) -> ad.AnnData:
    """Validate and harmonize metadata column names across heterogeneous cohorts.

    Enforces standardized access to:
    - batch_key: study / cohort batch
    - donor_key: patient / donor identity
    - condition_key: disease / healthy status
    - label_key: cell-type annotation

    Args:
        adata: Raw single-cell AnnData.
        schema: SchemaConfig mapping column names.

    Returns:
        AnnData with validated and standardized obs columns.
    """
    adata.var_names_make_unique()

    required_keys = [
        ("batch", schema.batch_key),
        ("donor", schema.donor_key),
        ("condition", schema.condition_key),
        ("cell_type", schema.label_key),
    ]

    for standard_name, configured_col in required_keys:
        if configured_col in adata.obs:
            adata.obs[standard_name] = adata.obs[configured_col].astype(str)
        elif standard_name not in adata.obs:
            logger.warning(
                "Configured column '%s' not found in obs. Populating default '%s'.",
                configured_col,
                standard_name,
            )
            adata.obs[standard_name] = "Unknown"

    return adata


def calculate_qc_metrics(
    adata: ad.AnnData,
    mitochondrial_prefix: str = "MT-",
) -> ad.AnnData:
    """Compute per-cell UMI counts, gene detection counts, and mitochondrial fraction."""
    adata.var["mt"] = adata.var_names.str.upper().str.startswith(mitochondrial_prefix.upper())

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )

    if "total_counts" in adata.obs:
        adata.obs["n_counts"] = adata.obs["total_counts"]
    if "n_genes_by_counts" in adata.obs:
        adata.obs["n_genes"] = adata.obs["n_genes_by_counts"]

    return adata


def run_doublet_detection(
    adata: ad.AnnData,
    batch_key: str = "batch",
    expected_doublet_rate: float = 0.06,
) -> ad.AnnData:
    """Run per-batch doublet simulation and scoring.

    Uses scrublet if available; otherwise computes an analytical gene/count doublet proxy.

    Args:
        adata: Input AnnData.
        batch_key: Column denoting independent 10x sequencing batches.
        expected_doublet_rate: Expected fraction of doublet droplets.

    Returns:
        AnnData with doublet_score and predicted_doublet stored in obs.
    """
    adata.obs["doublet_score"] = 0.0
    adata.obs["predicted_doublet"] = False

    try:
        import scrublet as scr

        logger.info("Running Scrublet doublet detection per batch (%s)...", batch_key)
        for batch_val in adata.obs[batch_key].unique():
            batch_mask = adata.obs[batch_key] == batch_val
            sub_x = adata[batch_mask].X
            if sub_x.shape[0] < 50:
                continue

            scrub = scr.Scrublet(sub_x, expected_doublet_rate=expected_doublet_rate)
            doublet_scores, predicted_doublets = scrub.scrub_doublets(
                min_counts=2, min_cells=3, min_gene_variability_pctl=85, n_prin_comps=20
            )
            adata.obs.loc[batch_mask, "doublet_score"] = doublet_scores
            adata.obs.loc[batch_mask, "predicted_doublet"] = (
                predicted_doublets if predicted_doublets is not None else doublet_scores > 0.25
            )
    except (ImportError, Exception) as exc:
        logger.info(
            "Scrublet not active (%s). Using depth-based heuristic doublet detector.",
            exc,
        )
        # Identify extreme outliers in both UMI count and detected genes
        counts = adata.obs["n_counts"]
        genes = adata.obs["n_genes"]
        q_count = counts.quantile(1.0 - expected_doublet_rate)
        q_gene = genes.quantile(1.0 - expected_doublet_rate)

        is_doublet = (counts > q_count) & (genes > q_gene)
        scores = (counts / counts.max() + genes / genes.max()) / 2.0
        adata.obs["doublet_score"] = scores.values
        adata.obs["predicted_doublet"] = is_doublet.values

    logger.info(
        "Doublet detection identified %d doublets (%.1f%%)",
        adata.obs["predicted_doublet"].sum(),
        100.0 * adata.obs["predicted_doublet"].mean(),
    )
    return adata


def filter_cells_and_genes(
    adata: ad.AnnData,
    config: QCConfig,
) -> ad.AnnData:
    """Filter low-quality cells, doublets, damaged cells, and rare genes."""
    initial_cells = adata.n_obs
    initial_genes = adata.n_vars

    valid_cells = (
        (adata.obs["n_genes"] >= config.min_genes)
        & (adata.obs["n_genes"] <= config.max_genes)
        & (adata.obs["n_counts"] >= config.min_counts)
        & (adata.obs["pct_counts_mt"] <= config.max_pct_mt)
        & (~adata.obs["predicted_doublet"])
    )

    adata = adata[valid_cells, :].copy()
    if adata.n_obs == 0:
        raise ValueError(
            f"All cells were filtered out! Check QC parameters: min_genes={config.min_genes}, "
            f"min_counts={config.min_counts}, max_pct_mt={config.max_pct_mt}%"
        )

    # Filter rare genes
    sc.pp.filter_genes(adata, min_cells=3)

    logger.info(
        "Filtered cells: %d -> %d; genes: %d -> %d",
        initial_cells,
        adata.n_obs,
        initial_genes,
        adata.n_vars,
    )
    return adata


def select_batch_aware_hvgs(
    adata: ad.AnnData,
    batch_key: str,
    config: QCConfig,
) -> ad.AnnData:
    """Preserve raw count layer, select batch-aware HVGs, and log1p normalize library."""
    # 1. Preserve integer count layer
    if "counts" not in adata.layers:
        if sp.issparse(adata.X):
            adata.layers["counts"] = adata.X.copy()
        else:
            adata.layers["counts"] = sp.csr_matrix(adata.X.copy())

    # 2. Select batch-aware HVGs
    effective_n_top = min(config.n_top_genes, max(10, adata.n_vars - 1))
    hvg_success = False

    if config.hvg_flavor == "seurat_v3":
        try:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=effective_n_top,
                flavor="seurat_v3",
                layer="counts",
                batch_key=batch_key
                if batch_key in adata.obs and adata.obs[batch_key].nunique() > 1
                else None,
                subset=False,
            )
            hvg_success = True
        except Exception as exc:
            logger.warning("seurat_v3 HVG selection encountered %s. Falling back to 'seurat'.", exc)

    # 3. Log-normalize library size for visualization and Harmony
    sc.pp.normalize_total(adata, target_sum=config.target_sum)
    sc.pp.log1p(adata)

    if not hvg_success:
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=effective_n_top,
            flavor="seurat",
            batch_key=batch_key
            if batch_key in adata.obs and adata.obs[batch_key].nunique() > 1
            else None,
            subset=False,
        )

    logger.info("Selected %d highly variable genes", adata.var["highly_variable"].sum())
    return adata


def run_ingestion_qc_pipeline(
    data_source: str | Path | ad.AnnData,
    config: PipelineConfig | None = None,
) -> ad.AnnData:
    """Execute end-to-end multi-cohort ingestion, schema standardization, and QC."""
    if config is None:
        config = PipelineConfig()

    logger.info("Starting atlas ingestion and QC pipeline...")
    if isinstance(data_source, ad.AnnData):
        adata = data_source.copy()
    else:
        p = Path(data_source)
        adata = sc.read_h5ad(p)

    adata = standardize_metadata_schema(adata, schema=config.schema_map)
    adata = calculate_qc_metrics(adata, mitochondrial_prefix=config.qc.mitochondrial_prefix)
    adata = run_doublet_detection(
        adata,
        batch_key="batch",
        expected_doublet_rate=config.qc.expected_doublet_rate,
    )
    adata = filter_cells_and_genes(adata, config=config.qc)
    adata = select_batch_aware_hvgs(adata, batch_key="batch", config=config.qc)

    adata.uns["ingestion_qc_summary"] = {
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_hvgs": int(adata.var["highly_variable"].sum()),
        "n_batches": int(adata.obs["batch"].nunique()),
        "n_donors": int(adata.obs["donor"].nunique()),
    }
    return adata
