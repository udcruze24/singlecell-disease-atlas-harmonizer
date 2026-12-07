"""Full 10-metric scIB integration benchmarking suite (Bio Conservation vs. Batch Correction)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from atlas_harmonizer.config import BenchmarkConfig

logger = logging.getLogger(__name__)

BIO_METRIC_COLS = (
    "isolated_labels",
    "kmeans_nmi",
    "kmeans_ari",
    "silhouette_label",
    "clisi",
)
BATCH_METRIC_COLS = (
    "silhouette_batch",
    "ilisi",
    "kbet",
    "graph_connectivity",
    "pcr_comparison",
)


def ensure_unintegrated_pca(adata: ad.AnnData, n_comps: int = 30) -> np.ndarray:
    """Compute and store ``adata.obsm['X_pca']`` on HVGs if not already present."""
    if "X_pca" in adata.obsm:
        return np.asarray(adata.obsm["X_pca"], dtype=np.float32)

    hvg_mask = (
        adata.var["highly_variable"].to_numpy(dtype=bool)
        if "highly_variable" in adata.var
        else slice(None)
    )
    x_sub = adata[:, hvg_mask].X
    if hasattr(x_sub, "toarray"):
        x_sub = x_sub.toarray()
    x_arr = np.asarray(x_sub, dtype=np.float32)
    eff_comps = min(n_comps, max(2, x_arr.shape[0] - 1), max(2, x_arr.shape[1]))
    pcs = PCA(n_components=eff_comps, random_state=42).fit_transform(x_arr).astype(np.float32)
    adata.obsm["X_pca"] = pcs
    return pcs


def _batch_variance_explained(embedding: np.ndarray, batch_labels: np.ndarray) -> float:
    """Compute fraction of total embedding variance explained by batch covariates (PCR)."""
    if len(np.unique(batch_labels)) <= 1:
        return 0.0
    dummies = pd.get_dummies(batch_labels, drop_first=False).to_numpy(dtype=np.float64)
    total_var = float(np.var(embedding, axis=0).sum())
    if total_var <= 1e-12:
        return 0.0
    model = Ridge(alpha=1e-4, fit_intercept=False)
    model.fit(dummies, embedding)
    pred = model.predict(dummies)
    explained = float(np.var(pred, axis=0).sum())
    return float(np.clip(explained / total_var, 0.0, 1.0))


def _compute_lisi_scores(nn_indices: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean Local Inverse Simpson's Index (1 / sum p_c^2) across KNN neighborhoods."""
    unique_labels, encoded = np.unique(labels, return_inverse=True)
    n_classes = len(unique_labels)
    if n_classes <= 1:
        return 1.0

    k = nn_indices.shape[1]
    lisi_vals = np.empty(nn_indices.shape[0], dtype=np.float64)
    for i in range(nn_indices.shape[0]):
        nbr_labels = encoded[nn_indices[i]]
        counts = np.bincount(nbr_labels, minlength=n_classes)
        probs = counts / float(k)
        simpson = float(np.sum(probs * probs))
        lisi_vals[i] = 1.0 / max(simpson, 1e-12)
    return float(np.mean(lisi_vals))


def _compute_kbet_acceptance(
    nn_indices: np.ndarray,
    batches: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Compute kBET Pearson chi-square batch acceptance rate across KNN neighborhoods."""
    unique_batches, encoded = np.unique(batches, return_inverse=True)
    n_batches = len(unique_batches)
    if n_batches <= 1:
        return 1.0

    k = nn_indices.shape[1]
    global_counts = np.bincount(encoded, minlength=n_batches).astype(np.float64)
    expected = (global_counts / float(len(encoded))) * float(k)
    valid_bins = expected > 0.0
    dof = max(1, int(valid_bins.sum()) - 1)

    accepted = 0
    for i in range(nn_indices.shape[0]):
        obs_counts = np.bincount(encoded[nn_indices[i]], minlength=n_batches).astype(np.float64)
        chi_stat = float(np.sum(((obs_counts[valid_bins] - expected[valid_bins]) ** 2) / expected[valid_bins]))
        p_val = float(chi2.sf(chi_stat, df=dof))
        if p_val >= alpha:
            accepted += 1
    return float(accepted / max(1, nn_indices.shape[0]))


def _compute_graph_connectivity(nn_indices: np.ndarray, labels: np.ndarray) -> float:
    """Measure average fraction of largest connected component per cell-type subgraph."""
    unique_labels = np.unique(labels)
    scores: list[float] = []
    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]
        if len(idx) <= 1:
            scores.append(1.0)
            continue
        idx_set = set(idx.tolist())
        graph = nx.Graph()
        graph.add_nodes_from(idx.tolist())
        for u in idx:
            for v in nn_indices[u]:
                if int(v) in idx_set and int(v) != int(u):
                    graph.add_edge(int(u), int(v))
        largest = max((len(c) for c in nx.connected_components(graph)), default=1)
        scores.append(float(largest) / float(len(idx)))
    return float(np.mean(scores)) if scores else 1.0


def _compute_isolated_labels_asw(
    embedding: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
) -> float:
    """Evaluate silhouette width for cell types restricted to the fewest batches."""
    batch_counts_per_label: dict[str, int] = {}
    for lbl in np.unique(labels):
        mask = labels == lbl
        batch_counts_per_label[str(lbl)] = len(np.unique(batches[mask]))

    if len(batch_counts_per_label) < 2:
        return 0.5
    min_batches = min(batch_counts_per_label.values())
    isolated = {k for k, v in batch_counts_per_label.items() if v == min_batches}
    if len(isolated) == len(batch_counts_per_label):
        # Fall back to global silhouette scaling when all labels span identical batch count
        if len(np.unique(labels)) < 2 or len(labels) <= len(np.unique(labels)):
            return 0.5
        return float((silhouette_score(embedding, labels) + 1.0) / 2.0)

    is_iso = np.array([str(lbl) in isolated for lbl in labels], dtype=bool)
    if is_iso.sum() < 2:
        return 0.5

    asw_scores: list[float] = []
    full_sil = (silhouette_score(embedding, labels) + 1.0) / 2.0
    iso_binary = np.where(is_iso, labels, "__background__")
    if len(np.unique(iso_binary)) >= 2:
        for iso_lbl in isolated:
            lbl_mask = labels == iso_lbl
            if lbl_mask.sum() >= 2:
                # Scaled one-vs-rest silhouette proxy
                binary = np.where(lbl_mask, iso_lbl, "other")
                if len(np.unique(binary)) == 2:
                    asw_scores.append(float((silhouette_score(embedding, binary) + 1.0) / 2.0))
    return float(np.mean(asw_scores)) if asw_scores else float(full_sil)


def _compute_silhouette_batch(
    embedding: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
) -> float:
    """Compute scaled 1 - |ASW_batch| averaged across cell types containing >=2 batches."""
    per_label: list[float] = []
    for lbl in np.unique(labels):
        mask = labels == lbl
        b_sub = batches[mask]
        u_batches, b_counts = np.unique(b_sub, return_counts=True)
        if len(u_batches) >= 2 and mask.sum() > len(u_batches) and np.all(b_counts >= 1):
            sil = silhouette_score(embedding[mask], b_sub)
            per_label.append(1.0 - abs(float(sil)))
    return float(np.mean(per_label)) if per_label else 0.5


def evaluate_single_embedding(
    embedding: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
    raw_batch_pcr: float,
    config: BenchmarkConfig,
) -> dict[str, float]:
    """Compute all 10 scIB bio conservation and batch correction metrics for one embedding."""
    emb = np.asarray(embedding, dtype=np.float64)
    n_obs = emb.shape[0]
    k = min(config.n_neighbors, max(2, n_obs - 1))

    nn_model = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn_model.fit(emb)
    nn_indices = nn_model.kneighbors(emb, return_distance=False)[:, 1 : k + 1]

    unique_labels = np.unique(labels)
    n_labels = len(unique_labels)
    n_batches = len(np.unique(batches))

    if n_labels >= 2 and n_obs > n_labels:
        kmeans = KMeans(n_clusters=n_labels, n_init=10, random_state=42)
        clusters = kmeans.fit_predict(emb)
        nmi = float(normalized_mutual_info_score(labels, clusters))
        ari = float(np.clip(adjusted_rand_score(labels, clusters), 0.0, 1.0))
        sil_label = float((silhouette_score(emb, labels) + 1.0) / 2.0)
        mean_clisi = _compute_lisi_scores(nn_indices, labels)
        clisi = float(np.clip((float(n_labels) - mean_clisi) / float(n_labels - 1), 0.0, 1.0))
        iso_lbl = _compute_isolated_labels_asw(emb, labels, batches)
    else:
        nmi = ari = sil_label = clisi = iso_lbl = 0.5

    if n_batches >= 2:
        sil_batch = _compute_silhouette_batch(emb, labels, batches)
        mean_ilisi = _compute_lisi_scores(nn_indices, batches)
        ilisi = float(np.clip((mean_ilisi - 1.0) / float(n_batches - 1), 0.0, 1.0))
        kbet = _compute_kbet_acceptance(nn_indices, batches, alpha=config.kbet_alpha)
        emb_pcr = _batch_variance_explained(emb, batches)
        if raw_batch_pcr > 1e-8:
            pcr_comp = float(np.clip(1.0 - (emb_pcr / raw_batch_pcr), 0.0, 1.0))
        else:
            pcr_comp = 1.0 - emb_pcr
    else:
        sil_batch = ilisi = kbet = pcr_comp = 1.0

    graph_conn = _compute_graph_connectivity(nn_indices, labels)

    metrics = {
        "isolated_labels": iso_lbl,
        "kmeans_nmi": nmi,
        "kmeans_ari": ari,
        "silhouette_label": sil_label,
        "clisi": clisi,
        "silhouette_batch": sil_batch,
        "ilisi": ilisi,
        "kbet": kbet,
        "graph_connectivity": graph_conn,
        "pcr_comparison": pcr_comp,
    }
    bio_score = float(np.mean([metrics[c] for c in BIO_METRIC_COLS]))
    batch_score = float(np.mean([metrics[c] for c in BATCH_METRIC_COLS]))
    w_sum = max(config.weight_bio + config.weight_batch, 1e-8)
    overall = (config.weight_bio * bio_score + config.weight_batch * batch_score) / w_sum

    metrics["bio_conservation_score"] = bio_score
    metrics["batch_correction_score"] = batch_score
    metrics["overall_score"] = float(overall)
    return metrics


def benchmark_atlas_embeddings(
    adata: ad.AnnData,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    embedding_keys: Sequence[str] | None = None,
    config: BenchmarkConfig | None = None,
    unlabeled_category: str = "Unknown",
) -> pd.DataFrame:
    """Benchmark multiple latent representations in ``adata.obsm`` via 10 scIB metrics.

    Returns a tidy DataFrame indexed cleanly with one row per representation and stores
    scalar summary metrics in ``adata.uns['scib_benchmark_summary']``.
    """
    if config is None:
        config = BenchmarkConfig()

    ensure_unintegrated_pca(adata)

    default_order = ["X_pca", "X_harmony", "X_scvi", "X_scanvi", "X_multivi"]
    candidates = (
        list(embedding_keys)
        if embedding_keys is not None
        else [k for k in default_order if k in adata.obsm]
    )
    if not candidates:
        raise ValueError("No valid embedding matrices found in adata.obsm to benchmark.")

    labels_series = adata.obs[label_key].astype(str)
    valid_mask = (labels_series != unlabeled_category) & (labels_series != "Unassigned_OOD")
    if valid_mask.sum() < 10:
        valid_mask = pd.Series(True, index=adata.obs_names)

    mask_arr = valid_mask.to_numpy(dtype=bool)
    labels = labels_series.to_numpy()[mask_arr]
    batches = adata.obs[batch_key].astype(str).to_numpy()[mask_arr]

    raw_pca = np.asarray(adata.obsm["X_pca"], dtype=np.float64)[mask_arr]
    raw_batch_pcr = _batch_variance_explained(raw_pca, batches)

    rows: list[dict[str, float | str]] = []
    traj_eng = str(adata.uns.get("trajectory_backend", {}).get("engine", ""))
    scvi_eng = str(adata.uns.get("scvi_metadata", {}).get("backend", ""))
    mv_eng = str(adata.uns.get("multivi_metadata", {}).get("backend", ""))
    pretty_names = {
        "X_pca": "Unintegrated PCA",
        "X_harmony": "Harmony (R)" if traj_eng == "r_harmony_slingshot" else "Harmony Residual",
        "X_scvi": "scVI (VAE)" if scvi_eng == "scvi-tools" else "scVI-BatchResidual",
        "X_scanvi": "scANVI (Semi-Supervised)",
        "X_multivi": "MultiVI (VAE)" if mv_eng == "scvi-tools" else "MultiVI (RNA+ATAC)",
    }

    for emb_key in candidates:
        if emb_key not in adata.obsm:
            continue
        emb_mat = np.asarray(adata.obsm[emb_key], dtype=np.float64)[mask_arr]
        res = evaluate_single_embedding(
            emb_mat,
            labels=labels,
            batches=batches,
            raw_batch_pcr=raw_batch_pcr,
            config=config,
        )
        rows.append(
            {
                "embedding_key": emb_key,
                "method": pretty_names.get(emb_key, emb_key),
                **{k: round(float(v), 4) for k, v in res.items()},
            }
        )

    df = pd.DataFrame(rows).sort_values("overall_score", ascending=False).reset_index(drop=True)
    adata.uns["scib_benchmark_summary"] = {
        str(row["embedding_key"]): float(row["overall_score"]) for _, row in df.iterrows()
    }
    return df
