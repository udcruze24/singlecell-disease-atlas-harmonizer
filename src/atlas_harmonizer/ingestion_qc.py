"""Multi-cohort single-cell data ingestion, metadata standardization, and QC engine."""

from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from atlas_harmonizer.config import PipelineConfig, QCConfig, SchemaConfig

logger = logging.getLogger(__name__)

CANONICAL_S_GENES: tuple[str, ...] = (
    "MCM5",
    "PCNA",
    "TYMS",
    "FEN1",
    "MCM2",
    "MCM4",
    "RRM1",
    "UNG",
    "GINS2",
    "MCM6",
    "CDCA7",
    "DTL",
    "PRIM1",
    "UHRF1",
    "HELLS",
    "RFC2",
    "RPA2",
    "NASP",
    "RAD51AP1",
    "GMNN",
    "WDR76",
    "SLBP",
    "CCNE2",
    "UBR7",
    "POLD3",
    "MSH2",
    "ATAD2",
    "RAD51",
    "RRM2",
    "CDC45",
    "CDC6",
    "EXO1",
    "TIPIN",
    "DSCC1",
    "BLM",
    "CASP8AP2",
    "USP1",
    "CLSPN",
    "POLA1",
    "CHAF1B",
    "BRIP1",
    "E2F8",
)

CANONICAL_G2M_GENES: tuple[str, ...] = (
    "HMGB2",
    "CDK1",
    "NUSAP1",
    "UBE2C",
    "BIRC5",
    "TPX2",
    "TOP2A",
    "NDC80",
    "CKS2",
    "NUF2",
    "CKS1B",
    "MKI67",
    "TMPO",
    "CENPF",
    "TACC3",
    "SMC4",
    "CCNB2",
    "CKAP2L",
    "CKAP2",
    "AURKB",
    "BUB1",
    "KIF11",
    "ANP32E",
    "TUBB4B",
    "GTSE1",
    "KIF20B",
    "HJURP",
    "CDCA3",
    "CDC20",
    "TTK",
    "CDC25C",
    "KIF2C",
    "RANGAP1",
    "NCAPD2",
    "DLGAP5",
    "CDCA2",
    "CDCA8",
    "ECT2",
    "KIF23",
    "HMMR",
    "AURKA",
    "PSRC1",
    "ANLN",
    "LBR",
    "CKAP5",
    "CENPE",
    "CTCF",
    "NEK2",
    "G2E3",
    "GAS2L3",
    "CBX5",
    "CENPA",
)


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


def run_ambient_decontamination(
    adata: ad.AnnData,
    batch_key: str = "batch",
    contamination_prior: float = 0.05,
    low_umi_quantile: float = 0.10,
) -> ad.AnnData:
    """Attenuate ambient background RNA contamination per batch (DecontX/SoupX style).

    Estimates a batch-specific ambient soup expression profile from low-UMI droplets,
    reduces counts proportional to estimated contamination, and preserves untouched
    counts in ``adata.layers['raw_counts']``.
    """
    if "counts" in adata.layers:
        raw_mat = adata.layers["counts"].copy()
    else:
        raw_mat = adata.X.copy()

    if "raw_counts" not in adata.layers:
        adata.layers["raw_counts"] = (
            raw_mat.copy() if sp.issparse(raw_mat) else sp.csr_matrix(raw_mat.copy())
        )

    dense_x = raw_mat.toarray().astype(np.float64) if sp.issparse(raw_mat) else raw_mat.astype(np.float64).copy()
    lib_sizes = dense_x.sum(axis=1)
    batches = (
        adata.obs[batch_key].astype(str).to_numpy()
        if batch_key in adata.obs
        else np.array(["batch_0"] * adata.n_obs)
    )

    contamination_scores = np.full(adata.n_obs, float(contamination_prior), dtype=np.float32)

    for batch_val in np.unique(batches):
        mask = batches == batch_val
        b_x = dense_x[mask]
        b_lib = lib_sizes[mask]
        if b_x.shape[0] < 5:
            continue

        cutoff = np.quantile(b_lib, low_umi_quantile)
        low_mask = b_lib <= max(cutoff, b_lib.min())
        ambient_sum = b_x[low_mask].sum(axis=0)
        total_amb = ambient_sum.sum()
        if total_amb <= 0:
            continue

        soup_profile = ambient_sum / total_amb
        median_lib = max(float(np.median(b_lib)), 1.0)
        # Higher relative contamination burden for shallower droplets bounded in [0, 0.35]
        alpha = np.clip(contamination_prior * (median_lib / np.maximum(b_lib, 1.0)), 0.0, 0.35)
        contamination_scores[mask] = alpha.astype(np.float32)

        soup_counts = (alpha * b_lib)[:, None] * soup_profile[None, :]
        cleaned = np.rint(np.maximum(b_x - soup_counts, 0.0))
        # Never zero out an entire viable droplet if contamination estimate is aggressive
        empty_fix = (cleaned.sum(axis=1) == 0) & (b_lib > 0)
        cleaned[empty_fix] = np.rint(np.maximum(b_x[empty_fix] * (1.0 - contamination_prior), 1.0))
        dense_x[mask] = cleaned

    decontaminated = sp.csr_matrix(np.rint(dense_x).astype(np.int32))
    adata.layers["counts"] = decontaminated
    adata.X = decontaminated.copy()
    adata.obs["ambient_contamination_score"] = contamination_scores
    adata.uns["ambient_qc_summary"] = {
        "mean_estimated_contamination": float(contamination_scores.mean()),
        "contamination_prior": float(contamination_prior),
        "raw_counts_preserved": True,
    }
    return adata


def compute_adaptive_mad_bounds(
    adata: ad.AnnData,
    batch_key: str = "batch",
    mad_threshold: float = 5.0,
    mt_mad_threshold: float = 3.0,
) -> pd.Series:
    """Identify per-batch univariate QC outliers via Median Absolute Deviation (MAD)."""
    batches = (
        adata.obs[batch_key].astype(str).to_numpy()
        if batch_key in adata.obs
        else np.array(["batch_0"] * adata.n_obs)
    )
    log_counts = np.log1p(adata.obs["n_counts"].to_numpy(dtype=np.float64))
    log_genes = np.log1p(adata.obs["n_genes"].to_numpy(dtype=np.float64))
    pct_mt = adata.obs["pct_counts_mt"].to_numpy(dtype=np.float64)

    outlier_mask = np.zeros(adata.n_obs, dtype=bool)

    def _mad_outlier(values: np.ndarray, n_mads: float, one_sided_high: bool = False) -> np.ndarray:
        med = float(np.median(values))
        mad = float(1.4826 * np.median(np.abs(values - med)))
        if mad < 1e-6:
            mad = max(float(np.std(values)), 0.05)
        upper = med + n_mads * mad
        if one_sided_high:
            return values > upper
        lower = med - n_mads * mad
        return (values < lower) | (values > upper)

    for batch_val in np.unique(batches):
        mask = batches == batch_val
        if mask.sum() < 15:
            continue
        b_outlier = (
            _mad_outlier(log_counts[mask], mad_threshold, one_sided_high=False)
            | _mad_outlier(log_genes[mask], mad_threshold, one_sided_high=False)
            | _mad_outlier(pct_mt[mask], mt_mad_threshold, one_sided_high=True)
        )
        outlier_mask[mask] = b_outlier

    return pd.Series(outlier_mask, index=adata.obs_names, name="mad_outlier")


def score_cell_cycle_phases(
    adata: ad.AnnData,
    s_genes: list[str] | tuple[str, ...] | None = None,
    g2m_genes: list[str] | tuple[str, ...] | None = None,
    regress: bool = False,
) -> ad.AnnData:
    """Compute S and G2M phase scores cleanly even on partial gene panels."""
    upper_map = {str(g).upper(): str(g) for g in adata.var_names}
    s_candidates = s_genes if s_genes is not None else CANONICAL_S_GENES
    g2m_candidates = g2m_genes if g2m_genes is not None else CANONICAL_G2M_GENES

    matched_s = [upper_map[g.upper()] for g in s_candidates if g.upper() in upper_map]
    matched_g2m = [upper_map[g.upper()] for g in g2m_candidates if g.upper() in upper_map]

    if len(matched_s) >= 2 and len(matched_g2m) >= 2 and adata.n_vars >= 25:
        try:
            sc.tl.score_genes_cell_cycle(adata, s_genes=matched_s, g2m_genes=matched_g2m)
        except Exception as exc:
            logger.info("scanpy cell cycle scoring fallback (%s); computing centered mean.", exc)
            _fallback_cell_cycle(adata, matched_s, matched_g2m)
    else:
        _fallback_cell_cycle(adata, matched_s, matched_g2m)

    if regress and adata.n_obs >= 10:
        try:
            sc.pp.regress_out(adata, ["S_score", "G2M_score"])
        except Exception as exc:
            logger.warning("Cell-cycle regression skipped (%s).", exc)
    return adata


def _fallback_cell_cycle(adata: ad.AnnData, s_genes: list[str], g2m_genes: list[str]) -> None:
    """Centered expression score fallback when too few canonical genes are present."""
    x_mat = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    x_mat = np.asarray(x_mat, dtype=np.float64)
    gene_means = x_mat.mean(axis=1)

    if s_genes:
        idx_s = [adata.var_names.get_loc(g) for g in s_genes]
        s_score = x_mat[:, idx_s].mean(axis=1) - gene_means
    else:
        s_score = np.zeros(adata.n_obs, dtype=np.float64)

    if g2m_genes:
        idx_g2m = [adata.var_names.get_loc(g) for g in g2m_genes]
        g2m_score = x_mat[:, idx_g2m].mean(axis=1) - gene_means
    else:
        g2m_score = np.zeros(adata.n_obs, dtype=np.float64)

    phases = np.where(
        (s_score <= 0.0) & (g2m_score <= 0.0),
        "G1",
        np.where(s_score > g2m_score, "S", "G2M"),
    )
    adata.obs["S_score"] = np.round(s_score.astype(np.float32), 5)
    adata.obs["G2M_score"] = np.round(g2m_score.astype(np.float32), 5)
    adata.obs["phase"] = pd.Categorical(phases, categories=["G1", "S", "G2M"])


def harmonize_multiome_modalities(
    rna_adata: ad.AnnData,
    atac_adata: ad.AnnData | None = None,
    min_cells: int = 5,
    n_lsi_components: int = 20,
) -> ad.AnnData:
    """Align paired scRNA-seq + scATAC-seq Multiome features via TF-IDF and LSI.

    Stores filtered peak counts in ``obsm['X_atac_peaks']``, TF-IDF LSI coordinates in
    ``obsm['X_atac_lsi']``, and peak identifiers in ``uns['atac_peak_names']``.
    """
    if atac_adata is None:
        if "X_atac_peaks" not in rna_adata.obsm:
            raise ValueError("Provide either atac_adata or rna_adata.obsm['X_atac_peaks'].")
        peak_mat = np.asarray(rna_adata.obsm["X_atac_peaks"], dtype=np.float64)
        peak_names = list(
            rna_adata.uns.get("atac_peak_names", [f"peak_{i}" for i in range(peak_mat.shape[1])])
        )
        aligned_rna = rna_adata.copy()
    else:
        common = rna_adata.obs_names.intersection(atac_adata.obs_names)
        if len(common) == 0:
            raise ValueError("No overlapping cell barcodes between RNA and ATAC modalities.")
        aligned_rna = rna_adata[common, :].copy()
        aligned_atac = atac_adata[common, :]
        raw_peaks = (
            aligned_atac.X.toarray()
            if sp.issparse(aligned_atac.X)
            else np.asarray(aligned_atac.X)
        )
        peak_mat = np.asarray(raw_peaks, dtype=np.float64)
        peak_names = [str(p) for p in aligned_atac.var_names]

    detected_cells = (peak_mat > 0).sum(axis=0)
    keep_mask = detected_cells >= min_cells
    if keep_mask.sum() == 0:
        keep_mask = detected_cells > 0
    peak_mat = peak_mat[:, keep_mask]
    kept_names = [name for name, keep in zip(peak_names, keep_mask, strict=True) if keep]

    # Signac-style TF-IDF: log(1 + (X / cell_sum) * (N / peak_sum) * 1e4)
    cell_sums = np.maximum(peak_mat.sum(axis=1, keepdims=True), 1.0)
    peak_sums = np.maximum(peak_mat.sum(axis=0, keepdims=True), 1.0)
    tf = peak_mat / cell_sums
    idf = peak_mat.shape[0] / peak_sums
    tfidf = np.log1p(tf * idf * 1e4)

    n_comps = min(n_lsi_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    n_comps = max(2, n_comps) if min(tfidf.shape) > 2 else min(tfidf.shape)
    svd = TruncatedSVD(n_components=n_comps, random_state=42)
    lsi = svd.fit_transform(tfidf).astype(np.float32)

    aligned_rna.obsm["X_atac_peaks"] = peak_mat.astype(np.float32)
    aligned_rna.obsm["X_atac_lsi"] = lsi
    aligned_rna.uns["atac_peak_names"] = kept_names
    aligned_rna.uns["multiome_summary"] = {
        "n_paired_cells": int(aligned_rna.n_obs),
        "n_retained_peaks": int(len(kept_names)),
        "n_lsi_components": int(lsi.shape[1]),
    }
    return aligned_rna


def filter_cells_and_genes(
    adata: ad.AnnData,
    config: QCConfig,
    batch_key: str = "batch",
) -> ad.AnnData:
    """Filter low-quality cells via hard thresholds, adaptive per-batch MAD, and doublets."""
    initial_cells = adata.n_obs
    initial_genes = adata.n_vars

    if config.use_adaptive_mad:
        mad_outliers = compute_adaptive_mad_bounds(
            adata,
            batch_key=batch_key,
            mad_threshold=config.mad_threshold,
            mt_mad_threshold=config.mt_mad_threshold,
        )
        adata.obs["mad_outlier"] = mad_outliers
    else:
        adata.obs["mad_outlier"] = False

    valid_cells = (
        (adata.obs["n_genes"] >= config.min_genes)
        & (adata.obs["n_genes"] <= config.max_genes)
        & (adata.obs["n_counts"] >= config.min_counts)
        & (adata.obs["pct_counts_mt"] <= config.max_pct_mt)
        & (~adata.obs["mad_outlier"].to_numpy(dtype=bool))
        & (~adata.obs["predicted_doublet"].to_numpy(dtype=bool))
    )

    adata = adata[valid_cells, :].copy()
    if adata.n_obs == 0:
        raise ValueError(
            f"All cells were filtered out! Check QC parameters: min_genes={config.min_genes}, "
            f"min_counts={config.min_counts}, max_pct_mt={config.max_pct_mt}%"
        )

    # Filter rare genes while protecting tiny toy test matrices
    min_gene_cells = min(3, max(1, adata.n_obs // 5))
    sc.pp.filter_genes(adata, min_cells=min_gene_cells)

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
    atac_adata: ad.AnnData | None = None,
) -> ad.AnnData:
    """Execute end-to-end multi-cohort ingestion, MAD QC, decontamination, and HVG selection."""
    if config is None:
        config = PipelineConfig()

    logger.info("Starting atlas ingestion and QC pipeline...")
    if isinstance(data_source, ad.AnnData):
        adata = data_source.copy()
    else:
        p = Path(data_source)
        adata = sc.read_h5ad(p)

    initial_cells = int(adata.n_obs)

    adata = standardize_metadata_schema(adata, schema=config.schema_map)
    adata = calculate_qc_metrics(adata, mitochondrial_prefix=config.qc.mitochondrial_prefix)
    adata = run_doublet_detection(
        adata,
        batch_key="batch",
        expected_doublet_rate=config.qc.expected_doublet_rate,
    )
    n_doublets_flagged = int(adata.obs["predicted_doublet"].sum())

    adata = filter_cells_and_genes(adata, config=config.qc, batch_key="batch")
    n_mad_flagged = int(adata.obs.get("mad_outlier", pd.Series(False)).sum())

    if config.qc.ambient_correction:
        adata = run_ambient_decontamination(
            adata,
            batch_key="batch",
            contamination_prior=config.qc.ambient_contamination_prior,
        )

    adata = select_batch_aware_hvgs(adata, batch_key="batch", config=config.qc)

    if config.qc.score_cell_cycle:
        adata = score_cell_cycle_phases(adata, regress=config.qc.regress_cell_cycle)

    if atac_adata is not None or "X_atac_peaks" in adata.obsm:
        adata = harmonize_multiome_modalities(
            adata,
            atac_adata=atac_adata,
            min_cells=config.qc.atac_peak_min_cells,
        )

    adata.uns["ingestion_qc_summary"] = {
        "initial_cells": initial_cells,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_hvgs": int(adata.var["highly_variable"].sum()),
        "n_batches": int(adata.obs["batch"].nunique()),
        "n_donors": int(adata.obs["donor"].nunique()),
        "n_doublets_flagged": n_doublets_flagged,
        "n_mad_outliers_retained": n_mad_flagged,
        "ambient_correction_applied": bool(config.qc.ambient_correction),
        "has_multiome_atac": bool("X_atac_lsi" in adata.obsm),
    }
    return adata
