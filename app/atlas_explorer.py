"""Interactive Streamlit Disease Atlas Explorer for harmonized single-cell cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_benchmark_payload(json_path: str | Path) -> dict[str, Any]:
    """Load precomputed benchmark JSON metrics if available."""
    p = Path(json_path)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def prepare_atlas_explorer_summary(adata: Any) -> dict[str, Any]:
    """Extract lightweight summary metrics and DataFrames from AnnData without UI dependency."""
    umap_coords = np.asarray(adata.obsm["X_umap"]) if "X_umap" in adata.obsm else None
    obs_df = adata.obs.copy()
    if umap_coords is not None and umap_coords.shape[1] >= 2:
        obs_df["UMAP_1"] = umap_coords[:, 0]
        obs_df["UMAP_2"] = umap_coords[:, 1]

    calibration = dict(adata.uns.get("scanvi_calibration", {}))
    qc_summary = dict(adata.uns.get("ingestion_qc_summary", {}))
    scib_summary = dict(adata.uns.get("scib_benchmark_summary", {}))
    da_summary = dict(adata.uns.get("milo_da_summary", {}))
    sccoda_summary = dict(adata.uns.get("sccoda_da_summary", {}))
    enrichment = dict(adata.uns.get("target_enrichment_summary", {}))

    return {
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "obs_df": obs_df,
        "qc_summary": qc_summary,
        "calibration": calibration,
        "scib_summary": scib_summary,
        "milo_summary": da_summary,
        "sccoda_summary": sccoda_summary,
        "enrichment_summary": enrichment,
    }


def filter_scorecard_table(
    scorecard_df: pd.DataFrame,
    min_score: float = 0.0,
    max_fdr: float = 1.0,
    modality_filter: list[str] | None = None,
    top_n: int = 25,
) -> pd.DataFrame:
    """Filter ranked therapeutic target scorecard interactively by score, FDR, and modality."""
    df = scorecard_df.copy()
    if "composite_target_score" in df.columns:
        df = df[df["composite_target_score"] >= min_score]
    if "disease_state_fdr" in df.columns:
        df = df[df["disease_state_fdr"] <= max_fdr]
    if modality_filter and "tractability_modality" in df.columns:
        df = df[df["tractability_modality"].isin(modality_filter)]
    return df.head(top_n).reset_index(drop=True)


def render_app() -> None:
    """Render interactive multi-tab Atlas Explorer inside Streamlit."""
    import plotly.express as px
    import scanpy as sc
    import streamlit as st

    st.set_page_config(page_title="Single-Cell Disease Atlas Explorer", layout="wide")
    st.title("Single-Cell Disease Atlas Harmonizer & Target Discovery Explorer")

    with st.sidebar:
        st.header("Atlas Artifacts")
        default_h5ad = Path("benchmark_outputs/harmonized_hlca_atlas.h5ad")
        default_scorecard = Path("benchmark_outputs/portfolio_target_scorecard.csv")
        default_scib = Path("benchmark_outputs/scib_benchmark.csv")
        default_milo = Path("benchmark_outputs/milo_neighborhoods.csv")

        h5ad_input = Path(st.text_input("Harmonized Atlas (.h5ad)", str(default_h5ad)))
        score_input = Path(st.text_input("Target Scorecard (.csv)", str(default_scorecard)))
        scib_input = Path(st.text_input("scIB Metrics (.csv)", str(default_scib)))
        milo_input = Path(st.text_input("Milo Neighborhoods (.csv)", str(default_milo)))

    if not h5ad_input.is_file():
        st.info(
            "Run `python scripts/run_hlca_benchmark.py` or `atlas-harmonizer integrate` first to populate atlas artifacts."
        )
        return

    adata = sc.read_h5ad(h5ad_input)
    summary = prepare_atlas_explorer_summary(adata)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Harmonized Cells", f"{summary['n_cells']:,}")
    col2.metric("Genes / HVGs", f"{summary['n_genes']:,}")
    col3.metric(
        "Best scIB Score",
        f"{max(summary['scib_summary'].values()):.3f}" if summary["scib_summary"] else "N/A",
    )
    col4.metric(
        "OOD Cells Flagged",
        f"{100.0 * summary['calibration'].get('ood_fraction', 0.0):.1f}%",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["UMAP & Label Transfer", "scIB 10-Metric Benchmark", "Compositional DA", "Target Scorecard"]
    )

    with tab1:
        obs_df = summary["obs_df"]
        if "UMAP_1" in obs_df.columns:
            color_choices = [
                c
                for c in [
                    "calibrated_cell_type",
                    "predicted_cell_type",
                    "batch",
                    "condition",
                    "slingshot_pseudotime",
                ]
                if c in obs_df.columns
            ]
            color_by = st.selectbox("Color UMAP by", color_choices, index=0)
            fig = px.scatter(
                obs_df,
                x="UMAP_1",
                y="UMAP_2",
                color=color_by,
                hover_data=[c for c in ["batch", "donor", "condition", "prediction_confidence"] if c in obs_df.columns],
                opacity=0.8,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if scib_input.is_file():
            scib_df = pd.read_csv(scib_input)
            st.dataframe(scib_df, use_container_width=True)
            fig_scib = px.bar(
                scib_df,
                x="method",
                y=["bio_conservation_score", "batch_correction_score", "overall_score"],
                barmode="group",
                title="10-Metric scIB Performance Comparison",
            )
            st.plotly_chart(fig_scib, use_container_width=True)

    with tab3:
        if milo_input.is_file():
            milo_df = pd.read_csv(milo_input)
            fig_milo = px.scatter(
                milo_df,
                x="logFC",
                y="spatial_fdr",
                color="nhood_cell_type",
                size="nhood_size",
                log_y=False,
                title="Milo Neighborhood Differential Abundance (Fibrotic vs. Healthy)",
            )
            st.plotly_chart(fig_milo, use_container_width=True)
            st.dataframe(milo_df.head(25), use_container_width=True)

    with tab4:
        if score_input.is_file():
            sc_df = pd.read_csv(score_input)
            min_s = st.slider("Min Composite Score", 0.0, 1.0, 0.50, 0.05)
            max_fdr = st.slider("Max Pseudobulk FDR", 0.01, 1.0, 0.25, 0.05)
            filtered = filter_scorecard_table(sc_df, min_score=min_s, max_fdr=max_fdr, top_n=25)
            st.dataframe(filtered, use_container_width=True)


if __name__ == "__main__":
    render_app()
