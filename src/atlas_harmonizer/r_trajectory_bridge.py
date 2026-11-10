"""Decoupled Python-to-R subprocess bridge for Harmony integration and Slingshot trajectories."""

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

from atlas_harmonizer.config import RWorkerConfig

logger = logging.getLogger(__name__)


def is_rscript_available() -> bool:
    """Check if Rscript binary is executable on PATH."""
    return shutil.which("Rscript") is not None


def run_r_harmony_slingshot(
    adata: ad.AnnData,
    config: RWorkerConfig | None = None,
    batch_key: str = "batch",
    donor_key: str | None = "donor",
    label_key: str = "cell_type",
    mock_if_missing_r: bool = False,
) -> ad.AnnData:
    """Execute Harmony integration and Slingshot pseudotime inference via background R subprocess.

    Args:
        adata: AnnData with PCA embeddings (adata.obsm["X_pca"]) and metadata.
        config: RWorkerConfig parameters.
        batch_key: Batch column in obs.
        donor_key: Optional donor column in obs.
        label_key: Cell-type cluster column in obs.
        mock_if_missing_r: Returns synthetic harmony and pseudotime vectors if R is unavailable.

    Returns:
        AnnData with adata.obsm["X_harmony"] and adata.obs["slingshot_pseudotime"].
    """
    if config is None:
        config = RWorkerConfig()

    if "X_pca" not in adata.obsm:
        logger.info("Computing PCA embeddings (50 components)...")
        sc.tl.pca(adata, n_comps=min(50, adata.n_vars - 1))

    if not is_rscript_available():
        if mock_if_missing_r:
            logger.warning(
                "Rscript not found on PATH. Generating mock Harmony & Slingshot representations."
            )
            # Mock harmony embeddings
            pca_mat = adata.obsm["X_pca"]
            np.random.seed(42)
            noise = np.random.normal(0, 0.05, size=pca_mat.shape).astype(np.float32)
            adata.obsm["X_harmony"] = pca_mat + noise

            # Mock pseudotime
            adata.obs["slingshot_pseudotime"] = np.linspace(0.0, 1.0, adata.n_obs)
            return adata
        raise OSError(
            "Rscript executable not found. Install R with 'harmony' and 'slingshot' or run via Docker."
        )

    r_script = Path(config.r_script_path)
    if not r_script.is_file():
        raise FileNotFoundError(f"R worker script not found at {r_script.resolve()}")

    with tempfile.TemporaryDirectory(prefix="harmony_ipc_") as tmpdir:
        tmp = Path(tmpdir)
        logger.info("Staging IPC data for Harmony/Slingshot in %s", tmp)

        # 1. Export PCA matrix
        pca_df = pd.DataFrame(
            adata.obsm["X_pca"],
            index=adata.obs_names,
            columns=[f"PC_{i + 1}" for i in range(adata.obsm["X_pca"].shape[1])],
        )
        pca_df.to_parquet(tmp / "pca_matrix.parquet")

        # 2. Export metadata
        meta_cols = [c for c in [batch_key, donor_key, label_key] if c and c in adata.obs]
        adata.obs[meta_cols].to_parquet(tmp / "metadata.parquet")

        # 3. Export parameters manifest
        params = {
            "batch_key": batch_key,
            "donor_key": donor_key if donor_key in adata.obs else None,
            "label_key": label_key,
            "theta": float(config.theta),
            "sigma": float(config.sigma),
            "max_iter": int(config.max_iter),
            "root_cluster": config.root_cluster,
        }
        (tmp / "params.json").write_text(json.dumps(params, indent=2))

        # 4. Invoke R subprocess
        cmd = ["Rscript", "--vanilla", str(r_script.resolve()), "--workdir", str(tmp)]
        logger.info("Executing R command: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if proc.returncode != 0:
            logger.error("R subprocess failed:\nSTDOUT:\n%s\nSTDERR:\n%s", proc.stdout, proc.stderr)
            raise RuntimeError(f"R worker failed (exit {proc.returncode}):\n{proc.stderr}")

        # 5. Read back Harmony embeddings
        harmony_file = tmp / "harmony_embeddings.parquet"
        if harmony_file.is_file():
            harmony_df = pd.read_parquet(harmony_file)
            adata.obsm["X_harmony"] = harmony_df.values
            logger.info("Imported Harmony embeddings (%s)", adata.obsm["X_harmony"].shape)

        # 6. Read back Slingshot pseudotime
        pt_file = tmp / "slingshot_pseudotime.parquet"
        if pt_file.is_file():
            pt_df = pd.read_parquet(pt_file)
            adata.obs["slingshot_pseudotime"] = pt_df["pseudotime"].values
            logger.info("Imported Slingshot pseudotime")

    return adata
