"""Integration tests for 10-metric scIB benchmark, Milo/scCODA DA, Streamlit helpers, and CLI."""

from pathlib import Path

import anndata as ad
import pandas as pd
from typer.testing import CliRunner

from atlas_harmonizer.benchmark_scib import benchmark_atlas_embeddings
from atlas_harmonizer.cli import app
from atlas_harmonizer.compositional_da import (
    run_milo_differential_abundance,
    run_sccoda_compositional_test,
)
from atlas_harmonizer.config import BenchmarkConfig, CompositionalDAConfig, SCVIConfig
from atlas_harmonizer.scvi_integration import train_scvi_integration


def test_scib_10_metric_benchmark(multi_batch_adata: ad.AnnData):
    """Verify 10-metric scIB evaluator ranks embeddings consistently."""
    adata = multi_batch_adata.copy()
    adata, _ = train_scvi_integration(
        adata, config=SCVIConfig(n_latent=8, max_epochs=2), batch_key="batch"
    )
    bench = benchmark_atlas_embeddings(
        adata,
        batch_key="batch",
        label_key="cell_type",
        config=BenchmarkConfig(n_neighbors=10),
    )

    expected_cols = {
        "embedding_key",
        "method",
        "isolated_labels",
        "kmeans_nmi",
        "kmeans_ari",
        "silhouette_label",
        "clisi",
        "silhouette_batch",
        "ilisi",
        "kbet",
        "graph_connectivity",
        "pcr_comparison",
        "bio_conservation_score",
        "batch_correction_score",
        "overall_score",
    }
    assert expected_cols.issubset(bench.columns)
    assert len(bench) >= 2
    assert (bench["overall_score"] >= 0.0).all() and (bench["overall_score"] <= 1.0).all()
    assert "scib_benchmark_summary" in adata.uns


def test_milo_and_sccoda_differential_abundance(multi_batch_adata: ad.AnnData):
    """Verify Milo KNN neighborhood SpatialFDR and scCODA ALR invariant-reference test."""
    adata = multi_batch_adata.copy()
    adata, _ = train_scvi_integration(
        adata, config=SCVIConfig(n_latent=8, max_epochs=2), batch_key="batch"
    )

    cfg = CompositionalDAConfig(n_neighbors=15, prop_neighborhood_seeds=0.20, spatial_fdr_alpha=0.10)
    milo_df = run_milo_differential_abundance(
        adata,
        embedding_key="X_scvi",
        donor_key="donor",
        condition_key="condition",
        cell_type_key="cell_type",
        config=cfg,
    )
    assert {"neighborhood_id", "logFC", "pvalue", "spatial_fdr", "is_significant"}.issubset(
        milo_df.columns
    )
    assert "milo_logFC" in adata.obs
    assert "milo_da_summary" in adata.uns

    sccoda_df = run_sccoda_compositional_test(
        adata,
        donor_key="donor",
        condition_key="condition",
        cell_type_key="cell_type",
        config=cfg,
    )
    assert {"cell_type", "reference_cell_type", "alr_effect", "adj_pvalue", "is_credible"}.issubset(
        sccoda_df.columns
    )
    assert int(sccoda_df["is_reference"].sum()) == 1
    assert "sccoda_da_summary" in adata.uns


def test_app_explorer_helpers(multi_batch_adata: ad.AnnData):
    """Verify Streamlit explorer data helpers operate cleanly without Streamlit server."""
    from app.atlas_explorer import filter_scorecard_table, prepare_atlas_explorer_summary

    summary = prepare_atlas_explorer_summary(multi_batch_adata)
    assert summary["n_cells"] == multi_batch_adata.n_obs

    df = pd.DataFrame(
        {
            "gene_symbol": ["ACTA2", "COL1A1", "ACTB"],
            "composite_target_score": [0.95, 0.80, 0.20],
            "disease_state_fdr": [0.01, 0.04, 0.80],
            "tractability_modality": ["Intracellular_Cytoskeletal", "Secreted_ECM", "Unannotated"],
        }
    )
    filtered = filter_scorecard_table(df, min_score=0.5, max_fdr=0.1, top_n=5)
    assert list(filtered["gene_symbol"]) == ["ACTA2", "COL1A1"]


def test_cli_end_to_end_subcommands(multi_batch_adata: ad.AnnData, temp_atlas_config: Path, tmp_path: Path):
    """Exercise expanded CLI workflow subcommands via Typer CliRunner."""
    runner = CliRunner()
    raw_h5ad = tmp_path / "raw.h5ad"
    qc_h5ad = tmp_path / "qc.h5ad"
    int_h5ad = tmp_path / "int.h5ad"
    tr_h5ad = tmp_path / "tr.h5ad"
    traj_h5ad = tmp_path / "traj.h5ad"
    scib_csv = tmp_path / "scib.csv"
    milo_csv = tmp_path / "milo.csv"
    sccoda_csv = tmp_path / "sccoda.csv"
    de_csv = tmp_path / "tradeseq.csv"
    score_csv = tmp_path / "scorecard.csv"

    multi_batch_adata.write_h5ad(raw_h5ad)

    assert runner.invoke(app, ["info"]).exit_code == 0
    assert (
        runner.invoke(
            app, ["qc", "-i", str(raw_h5ad), "-o", str(qc_h5ad), "-c", str(temp_atlas_config)]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["integrate", "-i", str(qc_h5ad), "-o", str(int_h5ad), "-c", str(temp_atlas_config)]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["transfer", "-i", str(int_h5ad), "-o", str(tr_h5ad), "-c", str(temp_atlas_config)]
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "trajectory",
                "-i",
                str(tr_h5ad),
                "-o",
                str(traj_h5ad),
                "--de-output",
                str(de_csv),
                "-c",
                str(temp_atlas_config),
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["benchmark-scib", "-i", str(traj_h5ad), "-o", str(scib_csv), "-c", str(temp_atlas_config)],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "compositional-da",
                "-i",
                str(traj_h5ad),
                "--milo-output",
                str(milo_csv),
                "--sccoda-output",
                str(sccoda_csv),
                "-c",
                str(temp_atlas_config),
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "score-targets",
                "-i",
                str(traj_h5ad),
                "-t",
                "Myofibroblast",
                "-o",
                str(score_csv),
                "-c",
                str(temp_atlas_config),
            ],
        ).exit_code
        == 0
    )

    assert scib_csv.is_file() and milo_csv.is_file() and sccoda_csv.is_file() and score_csv.is_file()
