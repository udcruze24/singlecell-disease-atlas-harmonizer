"""Decoupled Python-to-R subprocess bridge for Harmony, Slingshot lineages, and tradeSeq GAM DE."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from patsy import bs
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import f as f_dist
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests

from atlas_harmonizer.config import RWorkerConfig

logger = logging.getLogger(__name__)


def is_rscript_available() -> bool:
    """Check if Rscript binary is executable on PATH."""
    return shutil.which("Rscript") is not None


def _python_harmony_residual(
    pca_mat: np.ndarray,
    batch_series: pd.Series,
    n_clusters: int = 8,
    theta: float = 2.0,
) -> np.ndarray:
    """Two-stage global + cluster-stratified ridge batch correction (Harmony-style Python)."""
    if batch_series.nunique() <= 1 or pca_mat.shape[0] < 10:
        return pca_mat.astype(np.float32)

    dummies = pd.get_dummies(batch_series.astype(str), drop_first=False).to_numpy(dtype=np.float64)
    alpha = max(0.5, float(theta))

    # Stage 1: Global batch centroid alignment so KMeans captures cross-batch biology
    global_center = pca_mat.mean(axis=0, keepdims=True)
    g_ridge = Ridge(alpha=alpha, fit_intercept=False)
    g_ridge.fit(dummies, pca_mat - global_center)
    corrected = (pca_mat.astype(np.float64) - g_ridge.predict(dummies)).copy()

    # Stage 2: Cluster-stratified residual correction (Harmony local MOE refinement)
    k = min(n_clusters, max(2, pca_mat.shape[0] // 20))
    for _ in range(2):
        cluster_ids = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(corrected)
        for cid in range(k):
            mask = cluster_ids == cid
            if mask.sum() < 6 or batch_series.iloc[mask].nunique() < 2:
                continue
            b_sub = dummies[mask]
            y_sub = corrected[mask]
            cluster_center = y_sub.mean(axis=0, keepdims=True)
            ridge = Ridge(alpha=alpha, fit_intercept=False)
            ridge.fit(b_sub, y_sub - cluster_center)
            corrected[mask] = y_sub - ridge.predict(b_sub)

    return corrected.astype(np.float32)


def _python_slingshot_lineages(
    embedding: np.ndarray,
    clusters: np.ndarray,
    root_cluster: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build MST over cluster centroids from root and project branch-resolved pseudotimes."""
    unique_clusters = sorted(
        [c for c in np.unique(clusters).tolist() if c not in ("Unknown", "Unassigned_OOD")]
    )
    if not unique_clusters:
        unique_clusters = sorted(np.unique(clusters).tolist())

    if len(unique_clusters) < 2:
        pt = np.linspace(0.0, 1.0, len(embedding), dtype=np.float32)[:, None]
        w = np.ones_like(pt, dtype=np.float32)
        return pt, w, pt[:, 0], ["Lineage1"]

    c_to_idx = {c: i for i, c in enumerate(unique_clusters)}
    centroids = np.vstack([embedding[clusters == c].mean(axis=0) for c in unique_clusters])
    dist_mat = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    mst = minimum_spanning_tree(dist_mat).toarray()
    adj_sym = np.maximum(mst, mst.T)

    start_name = root_cluster if root_cluster in c_to_idx else unique_clusters[0]
    root_idx = c_to_idx[start_name]

    # Build directed tree via BFS from root to discover every root->leaf lineage branch
    parent: dict[int, int | None] = {root_idx: None}
    children: dict[int, list[int]] = {i: [] for i in range(len(unique_clusters))}
    queue = [root_idx]
    while queue:
        curr = queue.pop(0)
        for nxt in np.where(adj_sym[curr] > 0)[0]:
            nxt_i = int(nxt)
            if nxt_i not in parent:
                parent[nxt_i] = curr
                children[curr].append(nxt_i)
                queue.append(nxt_i)

    leaves = [node for node, ch in children.items() if len(ch) == 0 and node != root_idx]
    if not leaves:
        leaves = [max(range(len(unique_clusters)), key=lambda i: dist_mat[root_idx, i])]

    paths: list[list[int]] = []
    for leaf in leaves:
        path = []
        curr: int | None = leaf
        while curr is not None:
            path.append(curr)
            curr = parent.get(curr)
        paths.append(list(reversed(path)))

    n_obs = embedding.shape[0]
    n_lin = len(paths)
    pt_mat = np.full((n_obs, n_lin), np.nan, dtype=np.float32)
    w_mat = np.zeros((n_obs, n_lin), dtype=np.float32)
    lin_names = [f"Lineage{j + 1}" for j in range(n_lin)]

    for j, path in enumerate(paths):
        path_clusters = {unique_clusters[idx] for idx in path}
        path_coords = centroids[path]
        seg_vecs = np.diff(path_coords, axis=0)
        seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=1), 1e-8)
        cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = max(float(cum_len[-1]), 1e-8)

        # Orthogonal projection onto piecewise-linear lineage backbone
        best_dist = np.full(n_obs, np.inf, dtype=np.float64)
        best_arc = np.zeros(n_obs, dtype=np.float64)
        for s_idx in range(len(seg_vecs)):
            a = path_coords[s_idx]
            v = seg_vecs[s_idx]
            v_norm2 = float(np.dot(v, v))
            if v_norm2 <= 1e-12:
                continue
            t_proj = np.clip(np.dot(embedding - a, v) / v_norm2, 0.0, 1.0)
            proj_pt = a[None, :] + t_proj[:, None] * v[None, :]
            d = np.linalg.norm(embedding - proj_pt, axis=1)
            arc = cum_len[s_idx] + t_proj * seg_lens[s_idx]
            improve = d < best_dist
            best_dist[improve] = d[improve]
            best_arc[improve] = arc[improve]

        scale = max(float(np.median(best_dist)), 1e-4)
        weights = np.exp(-0.5 * (best_dist / scale) ** 2)
        in_branch = np.array([c in path_clusters for c in clusters], dtype=bool)
        weights[~in_branch] *= 0.25
        weights[in_branch] = np.maximum(weights[in_branch], 0.25)

        pt_vals = np.clip(best_arc / total_len, 0.0, 1.0)
        pt_vals[~in_branch & (weights < 0.05)] = np.nan
        pt_mat[:, j] = pt_vals.astype(np.float32)
        w_mat[:, j] = weights.astype(np.float32)

    # Weight-normalized consensus pseudotime + dominant branch
    valid_w = np.where(np.isnan(pt_mat), 0.0, w_mat)
    pt_safe = np.where(np.isnan(pt_mat), 0.0, pt_mat)
    w_tot = valid_w.sum(axis=1)
    consensus_pt = np.where(w_tot > 1e-8, (pt_safe * valid_w).sum(axis=1) / np.maximum(w_tot, 1e-8), 0.0)
    return pt_mat, w_mat, consensus_pt.astype(np.float32), lin_names


def run_r_harmony_slingshot(
    adata: ad.AnnData,
    config: RWorkerConfig | None = None,
    batch_key: str = "batch",
    donor_key: str | None = "donor",
    label_key: str = "cell_type",
    condition_key: str | None = "condition",
    mock_if_missing_r: bool = False,
) -> ad.AnnData:
    """Execute Harmony + Slingshot (and optional tradeSeq/miloR) via R subprocess or Python fallback.

    Stores:
    - ``obsm['X_harmony']``
    - ``obs['slingshot_pseudotime']`` and ``obs['slingshot_lineage']``
    - ``obsm['X_slingshot_pseudotime']`` (N x n_lineages) & ``obsm['X_slingshot_weights']``
    - ``uns['slingshot_lineages']`` (list of lineage column names)
    """
    if config is None:
        config = RWorkerConfig()

    if "X_pca" not in adata.obsm:
        n_pca_feats = (
            int(adata.var["highly_variable"].sum())
            if "highly_variable" in adata.var
            else int(adata.n_vars)
        )
        eff_pca_comps = min(50, max(2, min(int(adata.n_obs), max(3, n_pca_feats)) - 1))
        logger.info("Computing PCA embeddings (%d components)...", eff_pca_comps)
        sc.tl.pca(adata, n_comps=eff_pca_comps)

    if not is_rscript_available():
        if not mock_if_missing_r:
            raise OSError(
                "Rscript executable not found. Install R with 'harmony' and 'slingshot' or run via Docker."
            )

        logger.info(
            "Rscript absent on PATH. Running Python Harmony-residual and MST-Slingshot lineage engine."
        )
        batch_series = (
            adata.obs[batch_key]
            if batch_key in adata.obs
            else pd.Series(["batch_0"] * adata.n_obs, index=adata.obs_names)
        )
        harmony_emb = _python_harmony_residual(
            np.asarray(adata.obsm["X_pca"], dtype=np.float32),
            batch_series=batch_series,
            theta=config.theta,
        )
        adata.obsm["X_harmony"] = harmony_emb

        clusters = (
            adata.obs[label_key].astype(str).to_numpy()
            if label_key in adata.obs
            else np.array(["Cluster_0"] * adata.n_obs)
        )
        pt_mat, w_mat, consensus_pt, lin_names = _python_slingshot_lineages(
            harmony_emb,
            clusters=clusters,
            root_cluster=config.root_cluster,
        )
        adata.obsm["X_slingshot_pseudotime"] = pt_mat
        adata.obsm["X_slingshot_weights"] = w_mat
        adata.obs["slingshot_pseudotime"] = consensus_pt
        dom_idx = np.argmax(w_mat, axis=1)
        adata.obs["slingshot_lineage"] = pd.Series(
            [lin_names[i] for i in dom_idx], index=adata.obs_names
        ).astype(str)
        adata.uns["slingshot_lineages"] = lin_names
        adata.uns["trajectory_backend"] = {
            "engine": "python_harmony_mst_slingshot",
            "n_lineages": int(len(lin_names)),
            "root_cluster": config.root_cluster,
        }
        return adata

    r_script = Path(config.r_script_path)
    if not r_script.is_file():
        raise FileNotFoundError(f"R worker script not found at {r_script.resolve()}")

    with tempfile.TemporaryDirectory(prefix="harmony_ipc_") as tmpdir:
        tmp = Path(tmpdir)
        logger.info("Staging IPC data for Harmony/Slingshot in %s", tmp)

        pca_df = pd.DataFrame(
            adata.obsm["X_pca"],
            index=adata.obs_names,
            columns=[f"PC_{i + 1}" for i in range(adata.obsm["X_pca"].shape[1])],
        )
        pca_df.to_parquet(tmp / "pca_matrix.parquet")

        meta_cols = [
            c for c in [batch_key, donor_key, label_key, condition_key] if c and c in adata.obs
        ]
        adata.obs[meta_cols].to_parquet(tmp / "metadata.parquet")

        if config.use_tradeseq and "counts" in adata.layers:
            raw_c = adata.layers["counts"]
            dense_c = raw_c.toarray() if sp.issparse(raw_c) else np.asarray(raw_c)
            counts_df = pd.DataFrame(
                dense_c,
                index=adata.obs_names,
                columns=[str(g) for g in adata.var_names],
            )
            counts_df.to_parquet(tmp / "counts_matrix.parquet")

        params = {
            "batch_key": batch_key,
            "donor_key": donor_key if donor_key and donor_key in adata.obs else None,
            "label_key": label_key,
            "condition_key": condition_key if condition_key and condition_key in adata.obs else None,
            "theta": float(config.theta),
            "sigma": float(config.sigma),
            "max_iter": int(config.max_iter),
            "root_cluster": config.root_cluster,
            "use_tradeseq": bool(config.use_tradeseq),
            "n_spline_knots": int(config.n_spline_knots),
            "run_milo": bool(config.run_milo),
        }
        (tmp / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

        cmd = ["Rscript", "--vanilla", str(r_script.resolve()), "--workdir", str(tmp)]
        logger.info("Executing R command: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if proc.returncode != 0:
            logger.error("R subprocess failed:\nSTDOUT:\n%s\nSTDERR:\n%s", proc.stdout, proc.stderr)
            raise RuntimeError(f"R worker failed (exit {proc.returncode}):\n{proc.stderr}")

        harmony_file = tmp / "harmony_embeddings.parquet"
        if harmony_file.is_file():
            harmony_df = pd.read_parquet(harmony_file)
            adata.obsm["X_harmony"] = harmony_df.to_numpy(dtype=np.float32)

        pt_file = tmp / "slingshot_pseudotime.parquet"
        weights_file = tmp / "slingshot_weights.parquet"
        if pt_file.is_file():
            pt_df = pd.read_parquet(pt_file)
            adata.obs["slingshot_pseudotime"] = pt_df["pseudotime"].to_numpy(dtype=np.float32)
            lin_cols = [c for c in pt_df.columns if c not in ("cell_barcode", "pseudotime")]
            if lin_cols:
                adata.obsm["X_slingshot_pseudotime"] = pt_df[lin_cols].to_numpy(dtype=np.float32)
                adata.uns["slingshot_lineages"] = lin_cols

        if weights_file.is_file():
            w_df = pd.read_parquet(weights_file)
            w_cols = [c for c in w_df.columns if c != "cell_barcode"]
            w_mat = w_df[w_cols].to_numpy(dtype=np.float32)
            adata.obsm["X_slingshot_weights"] = w_mat
            dom_idx = np.argmax(w_mat, axis=1)
            adata.obs["slingshot_lineage"] = pd.Series(
                [w_cols[i] for i in dom_idx], index=adata.obs_names
            ).astype(str)

        ts_file = tmp / "tradeseq_association.parquet"
        if ts_file.is_file():
            ts_df = pd.read_parquet(ts_file)
            _attach_trajectory_de_to_var(adata, ts_df)

        adata.uns["trajectory_backend"] = {
            "engine": "r_harmony_slingshot",
            "n_lineages": int(len(adata.uns.get("slingshot_lineages", ["Lineage1"]))),
            "root_cluster": config.root_cluster,
        }

    return adata


def _attach_trajectory_de_to_var(adata: ad.AnnData, de_df: pd.DataFrame) -> None:
    """Persist per-gene Wald statistics, FDR, and pseudotime logFC into AnnData.var."""
    if de_df.empty or "gene_symbol" not in de_df.columns:
        return
    indexed = de_df.set_index("gene_symbol")
    wald_col = "waldStat" if "waldStat" in indexed.columns else indexed.columns[0]
    fdr_col = "fdr" if "fdr" in indexed.columns else ("pvalue" if "pvalue" in indexed.columns else None)
    fc_col = "meanLogFC" if "meanLogFC" in indexed.columns else None

    adata.var["tradeseq_wald_stat"] = (
        indexed[wald_col].reindex(adata.var_names).fillna(0.0).to_numpy(dtype=np.float32)
    )
    if fdr_col:
        adata.var["tradeseq_fdr"] = (
            indexed[fdr_col].reindex(adata.var_names).fillna(1.0).to_numpy(dtype=np.float32)
        )
    if fc_col:
        adata.var["tradeseq_mean_logfc"] = (
            indexed[fc_col].reindex(adata.var_names).fillna(0.0).to_numpy(dtype=np.float32)
        )


def run_trajectory_gam_de(
    adata: ad.AnnData,
    lineage_index: int = 0,
    config: RWorkerConfig | None = None,
) -> pd.DataFrame:
    """Identify dynamic lineage-associated genes using cubic B-spline GAMs (tradeSeq equivalent).

    Models normalized expression against a weighted cubic B-spline basis of branch-specific
    pseudotime for every gene, performing an F-test against the intercept-only null model
    with Benjamini-Hochberg FDR correction.
    """
    if config is None:
        config = RWorkerConfig()

    if "X_slingshot_pseudotime" in adata.obsm and "X_slingshot_weights" in adata.obsm:
        pt_mat = np.asarray(adata.obsm["X_slingshot_pseudotime"], dtype=np.float64)
        w_mat = np.asarray(adata.obsm["X_slingshot_weights"], dtype=np.float64)
        idx = min(lineage_index, pt_mat.shape[1] - 1)
        pt_vec = pt_mat[:, idx]
        weights = w_mat[:, idx]
        valid = (~np.isnan(pt_vec)) & (weights > 0.05)
    elif "slingshot_pseudotime" in adata.obs:
        pt_vec = adata.obs["slingshot_pseudotime"].to_numpy(dtype=np.float64)
        weights = np.ones_like(pt_vec)
        valid = ~np.isnan(pt_vec)
    else:
        raise ValueError("Run run_r_harmony_slingshot before run_trajectory_gam_de.")

    if valid.sum() < 12:
        valid = np.ones(adata.n_obs, dtype=bool)
        pt_vec = np.nan_to_num(pt_vec, nan=0.0)
        weights = np.ones_like(pt_vec)

    t_valid = pt_vec[valid]
    w_valid = np.sqrt(np.clip(weights[valid], 1e-4, 1.0))

    # Build weighted natural/B-spline basis matrix with intercept
    eff_df = min(max(3, config.n_spline_knots), max(3, len(np.unique(np.round(t_valid, 3))) - 1))
    if np.ptp(t_valid) < 1e-6:
        t_valid = np.linspace(0.0, 1.0, len(t_valid))

    spline_basis = np.asarray(bs(t_valid, df=eff_df, degree=3, include_intercept=False), dtype=np.float64)
    design = np.column_stack([np.ones(len(t_valid), dtype=np.float64), spline_basis])

    # Weighted least-squares projection H = W X (X^T W X + eps I)^-1 X^T W
    x_w = design * w_valid[:, None]
    xtx = x_w.T @ x_w + 1e-6 * np.eye(design.shape[1])
    xtx_inv_xt = np.linalg.solve(xtx, x_w.T)

    x_expr = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    y_mat = np.asarray(x_expr[valid], dtype=np.float64)
    y_w = y_mat * w_valid[:, None]

    # Solve vectorized regression across all G genes simultaneously
    coef = xtx_inv_xt @ y_w  # (p, G)
    y_hat_w = x_w @ coef
    rss_full = np.sum((y_w - y_hat_w) ** 2, axis=0)

    # Intercept-only weighted null model
    w_norm2 = float(np.sum(w_valid**2))
    mu0 = np.sum(y_w * w_valid[:, None], axis=0) / max(w_norm2, 1e-12)
    rss_null = np.sum((y_w - w_valid[:, None] * mu0[None, :]) ** 2, axis=0)

    df_model = design.shape[1] - 1
    df_resid = max(1, len(t_valid) - design.shape[1])
    num = np.maximum(rss_null - rss_full, 0.0) / float(max(df_model, 1))
    den = np.maximum(rss_full / float(df_resid), 1e-8)
    f_stats = num / den
    wald_stats = f_stats * float(df_model)
    pvals = f_dist.sf(f_stats, df_model, df_resid)
    pvals = np.nan_to_num(pvals, nan=1.0)
    _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")

    # Signed log fold change between late (top quartile) and early (bottom quartile) pseudotime
    q25, q75 = np.quantile(t_valid, [0.25, 0.75])
    early_mask = t_valid <= q25
    late_mask = t_valid >= q75
    mean_early = y_mat[early_mask].mean(axis=0) if early_mask.any() else y_mat.mean(axis=0)
    mean_late = y_mat[late_mask].mean(axis=0) if late_mask.any() else y_mat.mean(axis=0)
    mean_logfc = np.log2((np.maximum(mean_late, 0.0) + 0.1) / (np.maximum(mean_early, 0.0) + 0.1))

    df = pd.DataFrame(
        {
            "gene_symbol": [str(g) for g in adata.var_names],
            "waldStat": np.round(wald_stats, 4),
            "df": int(df_model),
            "pvalue": pvals,
            "fdr": fdrs,
            "meanLogFC": np.round(mean_logfc, 4),
            "is_significant": fdrs < config.tradeseq_fdr_threshold,
        }
    ).sort_values(["fdr", "waldStat"], ascending=[True, False]).reset_index(drop=True)

    _attach_trajectory_de_to_var(adata, df)
    adata.uns["tradeseq_summary"] = {
        "lineage_index": int(lineage_index),
        "n_dynamic_genes": int(df["is_significant"].sum()),
        "fdr_threshold": float(config.tradeseq_fdr_threshold),
    }
    return df
