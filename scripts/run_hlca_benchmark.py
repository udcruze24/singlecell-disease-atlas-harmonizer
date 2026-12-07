#!/usr/bin/env python3
"""Run empirical multi-cohort HLCA fibrosis & multiome harmonization benchmark.

Builds a controlled, multi-batch single-cell RNA + paired ATAC cohort (1,200 reference
+ 300 unseen query cells across 12 donors, 4 platforms/studies, and 6 lung cell types
with realistic batch confounding, compositional IPF myofibroblast expansion, and
branching epithelial-to-mesenchymal transition trajectories), executes the entire
`atlas_harmonizer` pipeline end-to-end, and exports JSON/CSV metrics and `.h5ad` state
to `benchmark_outputs/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.metrics import f1_score

from atlas_harmonizer.benchmark_scib import benchmark_atlas_embeddings, ensure_unintegrated_pca
from atlas_harmonizer.compositional_da import (
    run_milo_differential_abundance,
    run_sccoda_compositional_test,
)
from atlas_harmonizer.config import PipelineConfig, load_config
from atlas_harmonizer.grn_pyscenic import (
    compute_regulon_specificity_score,
    infer_gene_regulatory_networks,
)
from atlas_harmonizer.ingestion_qc import run_ingestion_qc_pipeline
from atlas_harmonizer.r_trajectory_bridge import run_r_harmony_slingshot, run_trajectory_gam_de
from atlas_harmonizer.scvi_integration import (
    run_scarches_query_mapping,
    train_multivi_integration,
    train_scanvi_label_transfer,
    train_scvi_integration,
)
from atlas_harmonizer.target_scorecard import (
    evaluate_positive_control_enrichment,
    score_portfolio_targets,
)


def simulate_hlca_multicohort_atlas(seed: int = 42) -> tuple[ad.AnnData, ad.AnnData, ad.AnnData]:
    """Generate structured multi-cohort HLCA IPF fibrosis + paired ATAC benchmark cohorts."""
    rng = np.random.default_rng(seed)
    n_genes = 280
    n_peaks = 120

    pos_controls = [
        "ACTA2",
        "COL1A1",
        "COL3A1",
        "CTGF",
        "POSTN",
        "FN1",
        "LOXL2",
        "MMP7",
        "SPP1",
        "GREM1",
    ]
    tf_genes = ["SOX9", "SMAD3", "CEBPB", "JUN", "SPI1", "FOXA2", "STAT3", "FOS"]
    cell_markers = [
        "SFTPC",
        "AGER",
        "KRT17",
        "CD68",
        "MARCO",
        "PECAM1",
        "CD8A",
        "PRF1",
        "PDGFRA",
        "FAP",
        "ITGB6",
    ]
    cc_genes = ["MCM5", "PCNA", "TYMS", "CDK1", "MKI67", "TOP2A"]
    hk_genes = ["ACTB", "GAPDH", "B2M", "EEF1A1"]
    mt_genes = [f"MT-ND{i}" for i in range(1, 6)]

    fixed = pos_controls + tf_genes + cell_markers + cc_genes + hk_genes + mt_genes
    bg_genes = [f"GENE_{i:04d}" for i in range(n_genes - len(fixed))]
    all_genes = fixed + bg_genes
    g_idx = {g: i for i, g in enumerate(all_genes)}

    cell_types = [
        "AT2_Progenitor",
        "Transitional_AT2",
        "Myofibroblast",
        "Alveolar_Macrophage",
        "Endothelial",
        "CD8_T_Cell",
    ]
    # Progession pseudotime coordinate along epithelial/mesenchymal axis
    lineage_stage = {
        "AT2_Progenitor": 0.08,
        "Transitional_AT2": 0.48,
        "Myofibroblast": 0.94,
        "Alveolar_Macrophage": 0.35,
        "Endothelial": 0.25,
        "CD8_T_Cell": 0.55,
    }

    donors_ref = [f"HLCA_D{i:02d}" for i in range(1, 10)]  # 5 Healthy, 4 Fibrotic (ref)
    donor_cond = {d: ("Healthy" if i < 5 else "Fibrotic") for i, d in enumerate(donors_ref)}
    donor_batch = {
        d: ["Study1_10xV2", "Study2_10xV3", "Study3_ParseWT"][i % 3]
        for i, d in enumerate(donors_ref)
    }

    def _build_split(
        split_donors: list[str],
        d_cond_map: dict[str, str],
        d_batch_map: dict[str, str],
        cells_per_donor: int,
        mask_query_labels: bool = False,
        prefix: str = "REF",
    ) -> tuple[ad.AnnData, np.ndarray]:
        obs_rows: list[dict[str, str]] = []
        counts_list: list[np.ndarray] = []
        peaks_list: list[np.ndarray] = []
        true_types: list[str] = []

        # Batch offsets to create pronounced realistic study shift in PCA
        batch_names = sorted(set(d_batch_map.values()))
        batch_effect_vecs = {
            b: rng.normal(0.0, 0.85, size=n_genes) for b in batch_names
        }

        cell_counter = 0
        for d in split_donors:
            cond = d_cond_map[d]
            batch = d_batch_map[d]
            if cond == "Fibrotic":
                probs = [0.16, 0.20, 0.34, 0.14, 0.08, 0.08]
            else:
                probs = [0.34, 0.08, 0.08, 0.18, 0.18, 0.14]

            drawn_types = rng.choice(cell_types, size=cells_per_donor, p=probs)
            b_shift = np.exp(np.clip(batch_effect_vecs[batch], -1.5, 1.5))

            for ct in drawn_types:
                pt_lat = float(np.clip(lineage_stage[ct] + rng.normal(0.0, 0.08), 0.0, 1.0))
                depth = float(rng.gamma(8.0, 320.0))
                rate = rng.uniform(0.25, 0.75, size=n_genes) * b_shift

                # Program cell-type and disease modules
                if ct == "AT2_Progenitor":
                    for g in ["SFTPC", "AGER", "FOXA2"]:
                        rate[g_idx[g]] *= 14.0
                elif ct == "Transitional_AT2":
                    for g in ["KRT17", "SOX9", "ITGB6", "MMP7", "MCM5"]:
                        rate[g_idx[g]] *= 12.0
                elif ct == "Myofibroblast":
                    boost = 22.0 if cond == "Fibrotic" else 8.0
                    for g in pos_controls + ["PDGFRA", "FAP", "SMAD3", "JUN", "FOS"]:
                        rate[g_idx[g]] *= boost * (0.6 + 0.8 * pt_lat)
                elif ct == "Alveolar_Macrophage":
                    for g in ["CD68", "MARCO", "CEBPB", "SPI1", "SPP1"]:
                        rate[g_idx[g]] *= 15.0 if (g != "SPP1" or cond == "Fibrotic") else 6.0
                elif ct == "Endothelial":
                    for g in ["PECAM1", "STAT3"]:
                        rate[g_idx[g]] *= 16.0
                elif ct == "CD8_T_Cell":
                    for g in ["CD8A", "PRF1", "MKI67"]:
                        rate[g_idx[g]] *= 16.0

                for g in hk_genes:
                    rate[g_idx[g]] *= 4.5
                for g in mt_genes:
                    rate[g_idx[g]] *= 0.15

                mu = depth * (rate / rate.sum())
                c_vec = rng.poisson(np.clip(mu, 0.01, 5e3)).astype(np.int32)

                # Paired ATAC accessibility peaks linked to active TF motifs
                atac_prob = np.full(n_peaks, 0.08, dtype=np.float64)
                if ct in ("Myofibroblast", "Transitional_AT2"):
                    atac_prob[:20] = 0.55  # SMAD3 / SOX9 accessible peaks
                    atac_prob[20:35] = 0.45  # JUN / FOS accessible peaks
                elif ct == "Alveolar_Macrophage":
                    atac_prob[35:55] = 0.58  # SPI1 / CEBPB accessible peaks
                elif ct == "AT2_Progenitor":
                    atac_prob[55:70] = 0.55  # FOXA2 accessible peaks
                peak_vec = rng.binomial(2, np.clip(atac_prob, 0.02, 0.90)).astype(np.float32)

                cell_counter += 1
                disp_ct = "Unknown" if (mask_query_labels and cell_counter % 3 != 0) else ct

                obs_rows.append(
                    {
                        "dataset_id": batch,
                        "donor_id": d,
                        "disease_state": cond,
                        "cell_type": disp_ct,
                        "true_cell_type": ct,
                    }
                )
                counts_list.append(c_vec)
                peaks_list.append(peak_vec)
                true_types.append(ct)

        x_counts = sp.csr_matrix(np.vstack(counts_list))
        obs_df = pd.DataFrame(
            obs_rows,
            index=[f"{prefix}_{i:05d}" for i in range(len(obs_rows))],
        )
        ad_split = ad.AnnData(
            X=x_counts,
            obs=obs_df,
            var=pd.DataFrame(index=all_genes),
        )
        ad_split.layers["counts"] = x_counts.copy()
        peak_arr = np.vstack(peaks_list)
        return ad_split, peak_arr

    ref_ad, ref_peaks = _build_split(
        donors_ref, donor_cond, donor_batch, cells_per_donor=135, mask_query_labels=False, prefix="REF"
    )
    # Mark ~15% of reference cells as Unknown to benchmark scANVI semi-supervised label transfer
    ref_unknown = np.zeros(ref_ad.n_obs, dtype=bool)
    ref_unknown[rng.choice(ref_ad.n_obs, size=int(0.15 * ref_ad.n_obs), replace=False)] = True
    ref_ad.obs.loc[ref_unknown, "cell_type"] = "Unknown"

    qry_donors = ["HLCA_Q01", "HLCA_Q02", "HLCA_Q03"]
    qry_cond = {"HLCA_Q01": "Healthy", "HLCA_Q02": "Fibrotic", "HLCA_Q03": "Fibrotic"}
    qry_batch = {d: "Query4_Multiome10x" for d in qry_donors}
    qry_ad, qry_peaks = _build_split(
        qry_donors, qry_cond, qry_batch, cells_per_donor=100, mask_query_labels=True, prefix="QRY"
    )

    peak_names = (
        [f"chr1_SMAD3_peak_{i}" for i in range(10)]
        + [f"chr2_SOX9_peak_{i}" for i in range(10)]
        + [f"chr3_JUN_peak_{i}" for i in range(15)]
        + [f"chr4_SPI1_peak_{i}" for i in range(20)]
        + [f"chr5_FOXA2_peak_{i}" for i in range(15)]
        + [f"chr6_distal_peak_{i}" for i in range(n_peaks - 70)]
    )
    atac_ad = ad.AnnData(
        X=sp.csr_matrix(ref_peaks),
        obs=ref_ad.obs.copy(),
        var=pd.DataFrame(index=peak_names),
    )
    ref_ad.obsm["X_atac_peaks"] = ref_peaks
    ref_ad.uns["atac_peak_names"] = peak_names
    qry_ad.obsm["X_atac_peaks"] = qry_peaks
    qry_ad.uns["atac_peak_names"] = peak_names
    return ref_ad, qry_ad, atac_ad


def main(output_dir: str | Path = "benchmark_outputs") -> dict[str, object]:
    """Execute full HLCA benchmark suite and persist JSON, CSV, and harmonized `.h5ad`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg: PipelineConfig = load_config("configs/hlca_atlas_config.yaml")
    cfg.qc.n_top_genes = 200
    cfg.qc.min_genes = 40
    cfg.qc.max_genes = 2000
    cfg.qc.min_counts = 100
    cfg.qc.max_pct_mt = 25.0
    cfg.scvi.n_latent = 16
    cfg.scvi.max_epochs = 5
    cfg.scvi.scanvi_max_epochs = 5
    cfg.benchmark.n_neighbors = 15
    cfg.r_worker.root_cluster = "AT2_Progenitor"
    cfg.grn.min_genes_per_regulon = 5
    cfg.target_scorecard.top_n_candidates = 25

    ref_raw, qry_raw, _ = simulate_hlca_multicohort_atlas(seed=42)

    # 1. Ingestion, Adaptive MAD QC, Ambient Decontamination, Cell-Cycle & Multiome
    ref_qc = run_ingestion_qc_pipeline(ref_raw, config=cfg)
    qry_qc = run_ingestion_qc_pipeline(qry_raw, config=cfg)

    # 2. Compute Unintegrated PCA (for raw UMAP + scIB baseline) + scVI + MultiVI + scANVI
    ensure_unintegrated_pca(ref_qc, n_comps=16)
    sc.pp.neighbors(ref_qc, use_rep="X_pca", n_neighbors=15, key_added="raw_neighbors")
    sc.tl.umap(ref_qc, neighbors_key="raw_neighbors")
    ref_qc.obsm["X_umap_raw"] = ref_qc.obsm["X_umap"].copy()

    ref_qc, _ = train_scvi_integration(ref_qc, config=cfg.scvi, batch_key="batch")
    ref_qc = train_scanvi_label_transfer(ref_qc, config=cfg.scvi, label_key="cell_type")
    ref_qc, _ = train_multivi_integration(ref_qc, config=cfg.scvi, batch_key="batch")

    # 3. Harmony + Branch-Resolved Slingshot & Cubic B-Spline GAM Trajectory DE
    ref_qc = run_r_harmony_slingshot(
        ref_qc,
        config=cfg.r_worker,
        batch_key="batch",
        donor_key="donor",
        label_key="predicted_cell_type",
        mock_if_missing_r=True,
    )
    tradeseq_df = run_trajectory_gam_de(ref_qc, lineage_index=0, config=cfg.r_worker)

    # 4. 10-Metric scIB Benchmark across PCA, Harmony, scVI, MultiVI (scored against true_cell_type)
    scib_df = benchmark_atlas_embeddings(
        ref_qc,
        batch_key="batch",
        label_key="true_cell_type",
        embedding_keys=["X_pca", "X_harmony", "X_scvi", "X_multivi"],
        config=cfg.benchmark,
    )

    # 5. Evaluate scANVI label transfer accuracy & scArches unseen query mapping
    unk_mask = (ref_qc.obs["cell_type"] == "Unknown").to_numpy()
    scanvi_macro_f1 = float(
        f1_score(
            ref_qc.obs.loc[unk_mask, "true_cell_type"],
            ref_qc.obs.loc[unk_mask, "predicted_cell_type"],
            average="macro",
        )
    )
    scarches_combined = run_scarches_query_mapping(ref_qc, qry_qc, config=cfg.scvi)
    qry_unk = (scarches_combined.obs["atlas_split"] == "query") & (
        scarches_combined.obs["cell_type"] == "Unknown"
    )
    scarches_macro_f1 = float(
        f1_score(
            scarches_combined.obs.loc[qry_unk, "true_cell_type"],
            scarches_combined.obs.loc[qry_unk, "predicted_cell_type"],
            average="macro",
        )
    )

    # 6. Milo & scCODA Compositional Differential Abundance
    milo_df = run_milo_differential_abundance(
        ref_qc,
        embedding_key="X_scvi",
        donor_key="donor",
        condition_key="condition",
        cell_type_key="predicted_cell_type",
        disease_condition="Fibrotic",
        healthy_condition="Healthy",
        config=cfg.compositional_da,
    )
    sccoda_df = run_sccoda_compositional_test(
        ref_qc,
        donor_key="donor",
        condition_key="condition",
        cell_type_key="predicted_cell_type",
        disease_condition="Fibrotic",
        healthy_condition="Healthy",
        config=cfg.compositional_da,
    )

    # 7. Consensus Bootstrapped GRN + chromVAR ATAC Validation + RSS Matrix
    aucell_df = infer_gene_regulatory_networks(ref_qc, config=cfg.grn)
    rss_df = compute_regulon_specificity_score(
        aucell_df, cell_annotations=ref_qc.obs["true_cell_type"]
    )

    # 8. Donor-Pseudobulk Portfolio Target Scorecard & Hypergeometric Positive-Control Enrichment
    scorecard_df = score_portfolio_targets(
        ref_qc,
        target_cell_type="Myofibroblast",
        disease_condition="Fibrotic",
        healthy_condition="Healthy",
        condition_col="condition",
        cell_type_col="true_cell_type",
        donor_col="donor",
        config=cfg.target_scorecard,
    )
    enrichment = evaluate_positive_control_enrichment(
        scorecard_df,
        positive_controls=cfg.target_scorecard.positive_controls,
        top_n=25,
    )

    # Persist artifacts
    scib_df.to_csv(out_path / "scib_benchmark.csv", index=False)
    milo_df.to_csv(out_path / "milo_neighborhoods.csv", index=False)
    sccoda_df.to_csv(out_path / "sccoda_compositional.csv", index=False)
    tradeseq_df.to_csv(out_path / "tradeseq_dynamic_genes.csv", index=False)
    scorecard_df.to_csv(out_path / "portfolio_target_scorecard.csv", index=False)
    rss_df.to_csv(out_path / "regulon_rss_matrix.csv")
    ref_qc.write_h5ad(out_path / "harmonized_hlca_atlas.h5ad")

    metrics_payload = {
        "n_reference_cells": int(ref_qc.n_obs),
        "n_query_cells": int(qry_qc.n_obs),
        "n_genes": int(ref_qc.n_vars),
        "scib_methods": scib_df.to_dict(orient="records"),
        "scanvi_macro_f1": round(scanvi_macro_f1, 4),
        "scarches_query_macro_f1": round(scarches_macro_f1, 4),
        "scanvi_calibration": dict(ref_qc.uns["scanvi_calibration"]),
        "grn_summary": dict(ref_qc.uns["grn_bootstrap_summary"]),
        "milo_summary": dict(ref_qc.uns["milo_da_summary"]),
        "sccoda_summary": dict(ref_qc.uns["sccoda_da_summary"]),
        "tradeseq_summary": dict(ref_qc.uns["tradeseq_summary"]),
        "target_enrichment_top25": enrichment,
        "top_10_targets": scorecard_df["gene_symbol"].head(10).tolist(),
    }
    (out_path / "hlca_benchmark_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics_payload, indent=2))
    return metrics_payload


if __name__ == "__main__":
    main()
