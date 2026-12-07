#!/usr/bin/env python3
"""Generate empirical benchmark figures in docs/assets/ from HLCA harmonization outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns

sns.set_theme(style="white", palette="muted")


def generate_figures(
    benchmark_dir: str | Path = "benchmark_outputs",
    assets_dir: str | Path = "docs/assets",
) -> None:
    """Plot empirical UMAP, 10-metric scIB, trajectory, RSS, and DA/scorecard figures."""
    b_dir = Path(benchmark_dir)
    a_dir = Path(assets_dir)
    a_dir.mkdir(parents=True, exist_ok=True)

    h5ad_file = b_dir / "harmonized_hlca_atlas.h5ad"
    if not h5ad_file.is_file():
        from run_hlca_benchmark import main as run_benchmark

        run_benchmark(b_dir)

    adata = sc.read_h5ad(h5ad_file)
    scib_df = pd.read_csv(b_dir / "scib_benchmark.csv")
    milo_df = pd.read_csv(b_dir / "milo_neighborhoods.csv")
    rss_df = pd.read_csv(b_dir / "regulon_rss_matrix.csv", index_col=0)
    scorecard_df = pd.read_csv(b_dir / "portfolio_target_scorecard.csv")

    # ------------------------------------------------------------------
    # Figure 1: Empirical UMAP Before/After + 10-Metric scIB Benchmark
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)

    umap_raw = np.asarray(adata.obsm["X_umap_raw"])
    umap_scvi = np.asarray(adata.obsm["X_umap"])

    batch_palette = ["#4DBBD5", "#E64B35", "#00A087", "#3C5488"]
    for idx, b_name in enumerate(sorted(adata.obs["batch"].unique())):
        mask = (adata.obs["batch"] == b_name).to_numpy()
        axes[0].scatter(
            umap_raw[mask, 0],
            umap_raw[mask, 1],
            c=batch_palette[idx % len(batch_palette)],
            label=b_name,
            s=12,
            alpha=0.75,
        )
    axes[0].set_title("A. Unintegrated PCA UMAP\n(Batch Confounding)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(loc="best", fontsize=7.5, frameon=True)
    sns.despine(ax=axes[0])

    ct_palette = ["#3C5488", "#E64B35", "#00A087", "#F39B7F", "#8491B4", "#4DBBD5"]
    for idx, ct_name in enumerate(sorted(adata.obs["true_cell_type"].unique())):
        mask = (adata.obs["true_cell_type"] == ct_name).to_numpy()
        axes[1].scatter(
            umap_scvi[mask, 0],
            umap_scvi[mask, 1],
            c=ct_palette[idx % len(ct_palette)],
            label=ct_name,
            s=12,
            alpha=0.75,
        )
    axes[1].set_title("B. Harmonized Manifold UMAP\n(Biological Structure)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].legend(loc="best", fontsize=7, frameon=True)
    sns.despine(ax=axes[1])

    scib_plot = scib_df.sort_values("overall_score", ascending=True)
    y_pos = np.arange(len(scib_plot))
    bar_h = 0.26
    axes[2].barh(y_pos - bar_h, scib_plot["batch_correction_score"], height=bar_h, label="Batch Correction", color="#4DBBD5")
    axes[2].barh(y_pos, scib_plot["bio_conservation_score"], height=bar_h, label="Bio Conservation", color="#00A087")
    axes[2].barh(y_pos + bar_h, scib_plot["overall_score"], height=bar_h, label="Overall scIB (0.6/0.4)", color="#E64B35")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(scib_plot["method"], fontsize=8)
    axes[2].set_xlim(0.0, 1.05)
    axes[2].set_title("C. Empirical 10-Metric scIB\nIntegration Comparison", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Normalized scIB Score [0, 1]")
    axes[2].legend(loc="lower right", fontsize=7.5, frameon=True)
    sns.despine(ax=axes[2])

    plt.tight_layout()
    fig.savefig(a_dir / "umap_harmonization_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {a_dir / 'umap_harmonization_benchmark.png'}")

    # ------------------------------------------------------------------
    # Figure 2: Slingshot Pseudotime Trajectory & Spline GAM Dynamics
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    pt = adata.obs["slingshot_pseudotime"].to_numpy()
    sc1 = ax1.scatter(umap_scvi[:, 0], umap_scvi[:, 1], c=pt, cmap="viridis", s=14, alpha=0.85)
    cbar = plt.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Slingshot Pseudotime", fontsize=8.5, fontweight="bold")
    ax1.set_title("A. Branch-Resolved Slingshot Pseudotime\non Harmonized Manifold", fontsize=10, fontweight="bold")
    ax1.set_xlabel("UMAP 1")
    ax1.set_ylabel("UMAP 2")
    sns.despine(ax=ax1)

    focal_genes = [g for g in ["SFTPC", "KRT17", "ACTA2", "COL1A1"] if g in adata.var_names]
    emt_mask = adata.obs["true_cell_type"].isin(
        ["AT2_Progenitor", "Transitional_AT2", "Myofibroblast"]
    ).to_numpy()
    pt_branch = pt[emt_mask]
    pt_order = np.argsort(pt_branch)
    pt_sorted = pt_branch[pt_order]
    bins = np.linspace(float(pt_sorted.min()), float(pt_sorted.max()), 9)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    for g in focal_genes:
        g_expr = adata[emt_mask, g].X
        vec = g_expr.toarray().ravel() if hasattr(g_expr, "toarray") else np.asarray(g_expr).ravel()
        vec_sorted = vec[pt_order]
        means = [
            float(np.mean(vec_sorted[(pt_sorted >= bins[b]) & (pt_sorted <= bins[b + 1])]))
            if np.any((pt_sorted >= bins[b]) & (pt_sorted <= bins[b + 1]))
            else np.nan
            for b in range(len(bin_centers))
        ]
        s_m = pd.Series(means).interpolate().to_numpy()
        arr_z = (s_m - s_m.mean()) / max(s_m.std(), 1e-6)
        ax2.plot(bin_centers, arr_z, marker="o", linewidth=2.2, label=g)
    ax2.set_title("B. Spline GAM Lineage Gene Kinetics\n(Progenitor -> Fibrotic State)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Normalized Pseudotime (0 -> 1)")
    ax2.set_ylabel("Standardized Expression (Z)")
    ax2.legend(frameon=True, fontsize=8)
    sns.despine(ax=ax2)

    plt.tight_layout()
    fig.savefig(a_dir / "slingshot_pseudotime_lineages.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {a_dir / 'slingshot_pseudotime_lineages.png'}")

    # ------------------------------------------------------------------
    # Figure 3: Consensus Bootstrapped Regulon RSS Heatmap
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)
    sns.heatmap(
        rss_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        cbar_kws={"label": "Regulon Specificity Score (RSS)"},
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(
        "Consensus Bootstrapped GRN Regulon Specificity Across Cell States",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    plt.xticks(fontsize=8, rotation=25, ha="right")
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(a_dir / "regulon_rss_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {a_dir / 'regulon_rss_heatmap.png'}")

    # ------------------------------------------------------------------
    # Figure 4: Milo Neighborhood DA & Top Prioritized Portfolio Targets
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)
    y_neglog = -np.log10(np.clip(milo_df["spatial_fdr"].to_numpy(), 1e-6, 1.0))
    sig_mask = milo_df["is_significant"].to_numpy(dtype=bool)
    ax1.scatter(milo_df.loc[~sig_mask, "logFC"], y_neglog[~sig_mask], c="#8491B4", s=18, alpha=0.6, label="NS")
    ax1.scatter(milo_df.loc[sig_mask, "logFC"], y_neglog[sig_mask], c="#E64B35", s=24, alpha=0.85, label="SpatialFDR < 0.10")
    ax1.axvline(0.0, linestyle="--", color="gray", linewidth=1.0)
    ax1.set_title("A. Milo KNN Differential Abundance\n(Fibrotic vs. Healthy Donors)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Neighborhood log2 Fold-Change")
    ax1.set_ylabel("-log10(Spatial BH-FDR)")
    ax1.legend(frameon=True, fontsize=8)
    sns.despine(ax=ax1)

    top_sc = scorecard_df.head(12).iloc[::-1]
    pos_ctrl_set = {"ACTA2", "COL1A1", "COL3A1", "CTGF", "POSTN", "FN1", "LOXL2", "MMP7", "SPP1", "GREM1"}
    colors = ["#E64B35" if g in pos_ctrl_set else "#3C5488" for g in top_sc["gene_symbol"]]
    ax2.barh(top_sc["gene_symbol"], top_sc["composite_target_score"], color=colors)
    ax2.set_xlim(0.0, 1.05)
    ax2.set_title("B. Top-12 Prioritized Targets (Red = Positive Control)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Composite Target Score [0, 1]")
    sns.despine(ax=ax2)

    plt.tight_layout()
    fig.savefig(a_dir / "compositional_da_and_scorecard.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {a_dir / 'compositional_da_and_scorecard.png'}")


if __name__ == "__main__":
    generate_figures()

