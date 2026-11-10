"""Command-line interface for singlecell-disease-atlas-harmonizer."""

from pathlib import Path

import typer
from rich.console import Console

from atlas_harmonizer import __version__
from atlas_harmonizer.config import load_config
from atlas_harmonizer.grn_pyscenic import infer_gene_regulatory_networks
from atlas_harmonizer.ingestion_qc import run_ingestion_qc_pipeline
from atlas_harmonizer.scvi_integration import train_scvi_integration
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
    if version:
        console.print(f"[bold green]atlas-harmonizer[/bold green] version: {__version__}")
        raise typer.Exit()


@app.command("qc")
def run_qc(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to raw input AnnData (.h5ad)."
    ),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write preprocessed AnnData (.h5ad)."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML config file."
    ),
) -> None:
    """Run schema standardization, doublet filtering, and batch-aware HVG selection."""
    console.print("[bold blue]Loading pipeline configuration...[/bold blue]")
    cfg = load_config(config_path)

    console.print(f"[bold cyan]Running ingestion and QC on {input_path}...[/bold cyan]")
    adata = run_ingestion_qc_pipeline(input_path, config=cfg)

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
) -> None:
    """Run scVI deep generative latent space integration and UMAP construction."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Training deep generative scVI integration...[/bold cyan]")
    adata, _ = train_scvi_integration(adata, config=cfg.scvi, batch_key="batch")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Integrated atlas written to {output_path}[/bold green]")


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
    """Compute multi-parametric target discovery scorecard."""
    import scanpy as sc

    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_path)

    console.print("[bold cyan]Inferring regulon activity...[/bold cyan]")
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
        f"Rscript on PATH: {'✓ YES' if is_rscript_available() else '✗ NO (run inside Docker for Harmony/Slingshot)'}"
    )


if __name__ == "__main__":
    app()
