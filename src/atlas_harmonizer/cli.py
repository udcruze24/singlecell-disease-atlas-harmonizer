"""Command-line interface for singlecell-disease-atlas-harmonizer."""

from pathlib import Path

import typer
from rich.console import Console

from atlas_harmonizer import __version__
from atlas_harmonizer.benchmark_scib import benchmark_atlas_embeddings
from atlas_harmonizer.compositional_da import (
    run_milo_differential_abundance,
    run_sccoda_compositional_test,
)
from atlas_harmonizer.config import load_config
from atlas_harmonizer.grn_pyscenic import infer_gene_regulatory_networks
from atlas_harmonizer.ingestion_qc import run_ingestion_qc_pipeline
from atlas_harmonizer.r_trajectory_bridge import run_r_harmony_slingshot, run_trajectory_gam_de
from atlas_harmonizer.scvi_integration import (
    run_scarches_query_mapping,
    train_multivi_integration,
    train_scanvi_label_transfer,
    train_scvi_integration,
)
from atlas_harmonizer.target_scorecard import score_portfolio_targets

app = typer.Typer(
    name="atlas-harmonizer",
    help="Multi-cohort single-cell atlas harmonization, deep generative integration, and target prioritization.",
    add_completion=False,
)
console = Console()


@app.callback()
def main_callback(
    version: bool | None = typer.Option(None, "--version", "-v", help="Show software version."),
) -> None:
    """Handle global CLI flags."""
    if version:
        console.print(f"[bold green]atlas-harmonizer[/bold green] version: {__version__}")
        raise typer.Exit()


@app.command("qc")
def run_qc(
    input_path: Path = typer.Option(..., "--input", "-i", help="Path to raw RNA AnnData (.h5ad)."),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write preprocessed AnnData (.h5ad)."
    ),
    atac_path: Path | None = typer.Option(
        None, "--atac", help="Optional paired scATAC-seq peak AnnData (.h5ad)."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Run schema standardization, MAD filtering, ambient QC, and HVG selection."""
    import scanpy as sc

    cfg = load_config(config_path)
    atac_adata = sc.read_h5ad(atac_path) if atac_path is not None else None
    console.print(f"[bold cyan]Running ingestion and QC on {input_path}...[/bold cyan]")
    adata = run_ingestion_qc_pipeline(input_path, config=cfg, atac_adata=atac_adata)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Preprocessed atlas written to {output_path}[/bold green]")


@app.command("integrate")
def run_integration(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to preprocessed AnnData (.h5ad)."
    ),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write harmonized AnnData (.h5ad)."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
    multivi: bool = typer.Option(
        False, "--multivi", help="Train MultiVI paired RNA+ATAC joint integration when ATAC exists."
    ),
) -> None:
    """Run scVI (and optional MultiVI) deep generative latent space integration."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Training scVI latent integration...[/bold cyan]")
    adata, _ = train_scvi_integration(adata, config=cfg.scvi, batch_key="batch")
    if multivi and ("X_atac_peaks" in adata.obsm or "X_atac_lsi" in adata.obsm):
        console.print("[bold cyan]Training paired RNA+ATAC MultiVI integration...[/bold cyan]")
        adata, _ = train_multivi_integration(adata, config=cfg.scvi, batch_key="batch")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Integrated atlas written to {output_path}[/bold green]")


@app.command("transfer")
def run_label_transfer(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to reference or combined AnnData (.h5ad)."
    ),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write annotated AnnData (.h5ad)."
    ),
    query_path: Path | None = typer.Option(
        None, "--query", "-q", help="Optional unseen query AnnData (.h5ad) for scArches surgery."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Transfer calibrated cell-type annotations via scANVI or scArches query surgery."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    if query_path is not None:
        query_ad = sc.read_h5ad(query_path)
        console.print("[bold cyan]Executing scArches query surgery mapping...[/bold cyan]")
        annotated = run_scarches_query_mapping(adata, query_ad, config=cfg.scvi)
    else:
        console.print("[bold cyan]Executing calibrated scANVI label transfer...[/bold cyan]")
        annotated = train_scanvi_label_transfer(adata, config=cfg.scvi)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.write_h5ad(output_path)
    console.print(f"[bold green]✓ Annotated atlas written to {output_path}[/bold green]")


@app.command("benchmark-scib")
def run_scib_benchmark(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to integrated AnnData (.h5ad) with embeddings."
    ),
    output_csv: Path = typer.Option(
        ..., "--output", "-o", help="Path to write 10-metric scIB comparison CSV."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Evaluate Unintegrated PCA, Harmony, scVI, scANVI, and MultiVI via 10 scIB metrics."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Computing 10-metric scIB atlas benchmark...[/bold cyan]")
    bench_df = benchmark_atlas_embeddings(adata, config=cfg.benchmark)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    bench_df.to_csv(output_csv, index=False)
    console.print(f"[bold green]✓ scIB benchmark metrics written to {output_csv}[/bold green]")


@app.command("trajectory")
def run_trajectory(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to integrated AnnData (.h5ad)."
    ),
    output_h5ad: Path = typer.Option(
        ..., "--output", "-o", help="Path to write trajectory-annotated AnnData (.h5ad)."
    ),
    output_de_csv: Path | None = typer.Option(
        None, "--de-output", help="Optional CSV path for tradeSeq/spline GAM trajectory DE genes."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
    allow_python_fallback: bool = typer.Option(
        True,
        "--python-fallback/--require-r",
        help="Use Python Harmony/Slingshot engine when Rscript is unavailable.",
    ),
) -> None:
    """Run Harmony + Slingshot lineage inference and tradeSeq/spline GAM trajectory DE."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Inferring Harmony + branch-resolved Slingshot lineages...[/bold cyan]")
    adata = run_r_harmony_slingshot(
        adata,
        config=cfg.r_worker,
        mock_if_missing_r=allow_python_fallback,
    )
    if cfg.r_worker.use_tradeseq:
        de_df = run_trajectory_gam_de(adata, config=cfg.r_worker)
        if output_de_csv is not None:
            output_de_csv.parent.mkdir(parents=True, exist_ok=True)
            de_df.to_csv(output_de_csv, index=False)

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad)
    console.print(f"[bold green]✓ Trajectory atlas written to {output_h5ad}[/bold green]")


@app.command("compositional-da")
def run_compositional_da(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to harmonized AnnData (.h5ad)."
    ),
    milo_csv: Path = typer.Option(
        ..., "--milo-output", help="CSV path for Milo KNN differential abundance table."
    ),
    sccoda_csv: Path = typer.Option(
        ..., "--sccoda-output", help="CSV path for scCODA ALR compositional shift table."
    ),
    disease_state: str = typer.Option("Fibrotic", "--disease", "-d", help="Disease condition."),
    healthy_state: str = typer.Option("Healthy", "--healthy", "-h", help="Healthy condition."),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Run Milo KNN neighborhood DA and scCODA CLR compositional abundance testing."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Computing Milo & scCODA compositional shifts...[/bold cyan]")
    milo_df = run_milo_differential_abundance(
        adata,
        disease_condition=disease_state,
        healthy_condition=healthy_state,
        config=cfg.compositional_da,
    )
    sccoda_df = run_sccoda_compositional_test(
        adata,
        disease_condition=disease_state,
        healthy_condition=healthy_state,
        config=cfg.compositional_da,
    )

    milo_csv.parent.mkdir(parents=True, exist_ok=True)
    sccoda_csv.parent.mkdir(parents=True, exist_ok=True)
    milo_df.to_csv(milo_csv, index=False)
    sccoda_df.to_csv(sccoda_csv, index=False)
    console.print(f"[bold green]✓ DA tables written to {milo_csv} & {sccoda_csv}[/bold green]")


@app.command("score-targets")
def run_target_scoring(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to harmonized AnnData (.h5ad)."
    ),
    target_cell_type: str = typer.Option(
        ..., "--cell-type", "-t", help="Target cell type of interest."
    ),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write target scorecard CSV."
    ),
    disease_state: str = typer.Option("Fibrotic", "--disease", "-d", help="Disease state label."),
    healthy_state: str = typer.Option("Healthy", "--healthy", "-h", help="Baseline healthy label."),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Infer bootstrapped GRNs and compute multi-parametric target discovery scorecard."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Inferring consensus bootstrapped regulons...[/bold cyan]")
    infer_gene_regulatory_networks(adata, config=cfg.grn)

    console.print(f"[bold cyan]Scoring portfolio targets for {target_cell_type}...[/bold cyan]")
    scorecard = score_portfolio_targets(
        adata,
        target_cell_type=target_cell_type,
        disease_condition=disease_state,
        healthy_condition=healthy_state,
        config=cfg.target_scorecard,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(output_path, index=False)
    console.print(f"[bold green]✓ Top targets written to {output_path}[/bold green]")


@app.command("info")
def show_info() -> None:
    """Display system environment and package metadata."""
    import importlib.metadata

    import torch

    from atlas_harmonizer.r_trajectory_bridge import is_rscript_available

    console.print("[bold yellow]singlecell-disease-atlas-harmonizer System Info[/bold yellow]")
    console.print(f"Version: {__version__}")
    console.print(f"Scanpy: {importlib.metadata.version('scanpy')}")
    console.print(f"AnnData: {importlib.metadata.version('anndata')}")
    console.print(f"PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    console.print(
        f"Rscript on PATH: {'✓ YES' if is_rscript_available() else '✗ NO (run inside Docker for R/Bioconductor)'}"
    )


if __name__ == "__main__":
    app()
