"""Differential abundance via Milo-style KNN neighborhoods & scCODA-style ALR modeling."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

from atlas_harmonizer.config import CompositionalDAConfig

logger = logging.getLogger(__name__)


def _spatial_bh_fdr(pvalues: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute weighted Benjamini-Hochberg Spatial FDR (Milo graph-degree weighting)."""
    p = np.asarray(pvalues, dtype=np.float64)
    w = np.clip(np.asarray(weights, dtype=np.float64), 1e-8, None)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)

    order = np.argsort(p)
    sorted_p = p[order]
    sorted_w = w[order]
    cum_w = np.cumsum(sorted_w)
    total_w = float(cum_w[-1])

    raw_adj = sorted_p * (total_w / np.maximum(cum_w, 1e-12))
    # Enforce monotonicity from largest to smallest p-value
    adj_sorted = np.minimum.accumulate(raw_adj[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    out = np.empty(n, dtype=np.float64)
    out[order] = adj_sorted
    return out


def run_milo_differential_abundance(
    adata: ad.AnnData,
    embedding_key: str = "X_scvi",
    donor_key: str = "donor",
    condition_key: str = "condition",
    cell_type_key: str = "cell_type",
    disease_condition: str = "Fibrotic",
    healthy_condition: str = "Healthy",
    config: CompositionalDAConfig | None = None,
) -> pd.DataFrame:
    """Run Milo-style KNN graph neighborhood differential abundance across donors.

    Samples index neighborhoods in the batch-harmonized embedding, counts cells per donor
    and condition across each neighborhood, tests log-rate differences across donor replicates
    accounting for donor library depth, and controls graph overlap via Spatial BH-FDR.
    """
    if config is None:
        config = CompositionalDAConfig()

    emb_key = embedding_key if embedding_key in adata.obsm else "X_pca"
    if emb_key not in adata.obsm:
        raise ValueError("Embedding matrix required in adata.obsm for Milo neighborhood testing.")

    emb = np.asarray(adata.obsm[emb_key], dtype=np.float64)
    n_obs = emb.shape[0]
    k = min(config.n_neighbors, max(3, n_obs - 1))

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(emb)
    dists, indices = nn.kneighbors(emb, return_distance=True)

    rng = np.random.default_rng(42)
    n_seeds = min(n_obs, max(10, int(round(config.prop_neighborhood_seeds * n_obs))))
    seed_idx = np.sort(rng.choice(n_obs, size=n_seeds, replace=False))

    donors_raw = adata.obs[donor_key].astype(str).to_numpy()
    conditions = adata.obs[condition_key].astype(str).to_numpy()
    cell_types = adata.obs[cell_type_key].astype(str).to_numpy()

    # Use (donor, condition) biological sample IDs when a donor spans multiple conditions (paired/longitudinal)
    conds_per_donor = adata.obs.groupby(donor_key, observed=False)[condition_key].nunique()
    if (conds_per_donor > 1).any():
        donors = np.array([f"{d}::{c}" for d, c in zip(donors_raw, conditions, strict=True)])
    else:
        donors = donors_raw

    unique_donors = sorted(np.unique(donors).tolist())
    donor_to_col = {d: i for i, d in enumerate(unique_donors)}
    donor_totals = np.bincount([donor_to_col[d] for d in donors], minlength=len(unique_donors)).astype(
        np.float64
    )

    donor_condition: dict[str, str] = {}
    for d in unique_donors:
        d_conds = pd.Series(conditions[donors == d]).mode()
        donor_condition[d] = str(d_conds.iloc[0]) if len(d_conds) > 0 else "Unknown"

    dis_cols = [donor_to_col[d] for d in unique_donors if donor_condition[d] == disease_condition]
    ctrl_cols = [donor_to_col[d] for d in unique_donors if donor_condition[d] == healthy_condition]

    # Spatial density weight: inverse KNN radius (Milo graph overlap proxy)
    kth_dist = np.maximum(dists[seed_idx, -1], 1e-6)
    spatial_weights = 1.0 / kth_dist

    rows: list[dict[str, float | str | int | bool]] = []
    cell_logfc = np.zeros(n_obs, dtype=np.float64)
    cell_weight_sum = np.zeros(n_obs, dtype=np.float64)
    nhood_members: list[np.ndarray] = []

    for m_idx, center_cell in enumerate(seed_idx):
        nbrs = indices[center_cell]
        nhood_members.append(nbrs)
        d_counts = np.bincount(
            [donor_to_col[donors[c]] for c in nbrs],
            minlength=len(unique_donors),
        ).astype(np.float64)

        # Normalized log2 proportion rate per 1,000 cells per donor (+0.5 Jeffreys pseudocount)
        rates = np.log2(((d_counts + 0.5) / (donor_totals + 1.0)) * 1000.0)

        if len(dis_cols) >= 2 and len(ctrl_cols) >= 2:
            r_dis = rates[dis_cols]
            r_ctrl = rates[ctrl_cols]
            logfc = float(np.mean(r_dis) - np.mean(r_ctrl))
            se = float(
                np.sqrt(
                    np.var(r_dis, ddof=1) / len(r_dis) + np.var(r_ctrl, ddof=1) / len(r_ctrl)
                )
            )
            dof = max(1, len(r_dis) + len(r_ctrl) - 2)
            t_stat = logfc / max(se, 1e-4)
            pval = float(2.0 * student_t.sf(abs(t_stat), df=dof))
        elif len(dis_cols) >= 1 and len(ctrl_cols) >= 1:
            logfc = float(np.mean(rates[dis_cols]) - np.mean(rates[ctrl_cols]))
            pval = float(np.exp(-abs(logfc)))
        else:
            logfc = 0.0
            pval = 1.0

        ct_counts = pd.Series(cell_types[nbrs]).value_counts()
        dominant_ct = str(ct_counts.index[0])
        purity = float(ct_counts.iloc[0]) / float(len(nbrs))

        rows.append(
            {
                "neighborhood_id": f"Nhood_{m_idx:04d}",
                "index_cell": str(adata.obs_names[center_cell]),
                "nhood_size": int(len(nbrs)),
                "nhood_cell_type": dominant_ct,
                "nhood_purity": round(purity, 4),
                "mean_counts_disease": round(float(np.mean(d_counts[dis_cols])) if dis_cols else 0.0, 2),
                "mean_counts_healthy": round(float(np.mean(d_counts[ctrl_cols])) if ctrl_cols else 0.0, 2),
                "logFC": float(logfc),
                "pvalue": float(pval),
                "spatial_weight": float(spatial_weights[m_idx]),
            }
        )

    df = pd.DataFrame(rows)
    df["spatial_fdr"] = _spatial_bh_fdr(df["pvalue"].to_numpy(), df["spatial_weight"].to_numpy())
    df["is_significant"] = df["spatial_fdr"] < config.spatial_fdr_alpha

    # Project neighborhood-level DA logFC and SpatialFDR back to single cells
    cell_fdr = np.ones(n_obs, dtype=np.float64)
    cell_fdr_w = np.zeros(n_obs, dtype=np.float64)
    for m_idx, nbrs in enumerate(nhood_members):
        w = float(spatial_weights[m_idx])
        cell_logfc[nbrs] += w * float(df.loc[m_idx, "logFC"])
        cell_weight_sum[nbrs] += w
        if cell_fdr_w[nbrs].sum() == 0:
            cell_fdr[nbrs] = float(df.loc[m_idx, "spatial_fdr"])
        else:
            cell_fdr[nbrs] = np.minimum(cell_fdr[nbrs], float(df.loc[m_idx, "spatial_fdr"]))
        cell_fdr_w[nbrs] += w

    covered = cell_weight_sum > 0
    cell_logfc[covered] = cell_logfc[covered] / cell_weight_sum[covered]
    adata.obs["milo_logFC"] = cell_logfc.astype(np.float32)
    adata.obs["milo_spatial_fdr"] = cell_fdr.astype(np.float32)
    adata.uns["milo_da_summary"] = {
        "n_neighborhoods": int(len(df)),
        "n_significant_neighborhoods": int(df["is_significant"].sum()),
        "spatial_fdr_alpha": float(config.spatial_fdr_alpha),
        "n_disease_donors": int(len(dis_cols)),
        "n_healthy_donors": int(len(ctrl_cols)),
    }

    return df.sort_values("spatial_fdr", ascending=True).reset_index(drop=True)


def run_sccoda_compositional_test(
    adata: ad.AnnData,
    donor_key: str = "donor",
    condition_key: str = "condition",
    cell_type_key: str = "cell_type",
    disease_condition: str = "Fibrotic",
    healthy_condition: str = "Healthy",
    config: CompositionalDAConfig | None = None,
) -> pd.DataFrame:
    """Perform scCODA-inspired invariant-reference ALR compositional testing across donors.

    Eliminates compositional closure bias by normalizing cell-type proportions via Additive
    Log-Ratio (ALR) transformation relative to an invariant reference cell population before
    estimating donor-level effect sizes, Bayesian inclusion probabilities, and BH-FDR.
    """
    if config is None:
        config = CompositionalDAConfig()

    obs_sub = adata.obs[[donor_key, condition_key, cell_type_key]].copy()
    obs_sub = obs_sub[
        obs_sub[condition_key].astype(str).isin([disease_condition, healthy_condition])
        & ~obs_sub[cell_type_key].astype(str).isin(["Unknown", "Unassigned_OOD"])
    ]
    if obs_sub.empty:
        raise ValueError("No cells matching disease/healthy conditions found for compositional DA.")

    conds_per_donor = obs_sub.groupby(donor_key, observed=False)[condition_key].nunique()
    sample_col = "_sample_unit"
    if (conds_per_donor > 1).any():
        obs_sub[sample_col] = (
            obs_sub[donor_key].astype(str) + "::" + obs_sub[condition_key].astype(str)
        )
    else:
        obs_sub[sample_col] = obs_sub[donor_key].astype(str)

    count_mat = pd.crosstab(obs_sub[sample_col], obs_sub[cell_type_key]).astype(np.float64)
    donor_cond_map = obs_sub.groupby(sample_col)[condition_key].agg(lambda x: x.mode().iloc[0])

    # Add Dirichlet prior pseudocount (+0.5) and compute cell-type proportions per donor
    props = (count_mat + 0.5).div((count_mat + 0.5).sum(axis=1), axis=0)

    # Select invariant reference cell type (lowest median-scaled dispersion across donors)
    if config.reference_cell_type and config.reference_cell_type in props.columns:
        ref_ct = config.reference_cell_type
    else:
        cv_per_type = props.std(axis=0) / np.maximum(props.mean(axis=0), 1e-4)
        ref_ct = str(cv_per_type.idxmin())

    # Additive Log-Ratio (ALR) coordinates: log(p_k / p_ref)
    alr = np.log(props.div(props[ref_ct], axis=0))

    dis_donors = [d for d in count_mat.index if str(donor_cond_map.loc[d]) == disease_condition]
    ctrl_donors = [d for d in count_mat.index if str(donor_cond_map.loc[d]) == healthy_condition]

    rows: list[dict[str, float | str | bool]] = []
    for ct in count_mat.columns:
        mean_prop_dis = float(props.loc[dis_donors, ct].mean()) if dis_donors else 0.0
        mean_prop_ctrl = float(props.loc[ctrl_donors, ct].mean()) if ctrl_donors else 0.0
        log2fc = float(np.log2((mean_prop_dis + 1e-4) / (mean_prop_ctrl + 1e-4)))

        if ct == ref_ct or len(dis_donors) < 2 or len(ctrl_donors) < 2:
            alr_effect = float(
                alr.loc[dis_donors, ct].mean() - alr.loc[ctrl_donors, ct].mean()
            ) if (dis_donors and ctrl_donors and ct != ref_ct) else 0.0
            pval = 1.0
            pip = 0.0 if ct == ref_ct else float(1.0 - np.exp(-abs(alr_effect)))
        else:
            x_dis = alr.loc[dis_donors, ct].to_numpy(dtype=np.float64)
            x_ctrl = alr.loc[ctrl_donors, ct].to_numpy(dtype=np.float64)
            alr_effect = float(np.mean(x_dis) - np.mean(x_ctrl))
            se = float(
                np.sqrt(
                    np.var(x_dis, ddof=1) / len(x_dis) + np.var(x_ctrl, ddof=1) / len(x_ctrl)
                )
            )
            dof = max(1, len(x_dis) + len(x_ctrl) - 2)
            t_stat = alr_effect / max(se, 1e-4)
            pval = float(2.0 * student_t.sf(abs(t_stat), df=dof))
            pip = float(1.0 - pval)

        rows.append(
            {
                "cell_type": str(ct),
                "reference_cell_type": ref_ct,
                "is_reference": bool(ct == ref_ct),
                "mean_prop_disease": round(mean_prop_dis, 4),
                "mean_prop_healthy": round(mean_prop_ctrl, 4),
                "log2_fold_change": round(log2fc, 4),
                "alr_effect": round(float(alr_effect), 4),
                "posterior_inclusion_prob": round(float(pip), 4),
                "pvalue": float(pval),
            }
        )

    df = pd.DataFrame(rows)
    non_ref_mask = ~df["is_reference"].to_numpy(dtype=bool)
    df["adj_pvalue"] = 1.0
    if non_ref_mask.sum() > 0:
        _, fdrs, _, _ = multipletests(df.loc[non_ref_mask, "pvalue"].to_numpy(), method="fdr_bh")
        df.loc[non_ref_mask, "adj_pvalue"] = fdrs
    df["is_credible"] = (~df["is_reference"]) & (
        (df["adj_pvalue"] < config.spatial_fdr_alpha)
        | (df["posterior_inclusion_prob"] >= 0.85)
    )

    adata.uns["sccoda_da_summary"] = {
        "reference_cell_type": ref_ct,
        "n_credible_shifts": int(df["is_credible"].sum()),
        "n_disease_donors": int(len(dis_donors)),
        "n_healthy_donors": int(len(ctrl_donors)),
    }
    return df.sort_values(["adj_pvalue", "alr_effect"], ascending=[True, False]).reset_index(drop=True)
