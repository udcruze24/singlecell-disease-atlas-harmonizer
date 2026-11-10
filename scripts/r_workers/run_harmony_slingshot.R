#!/usr/bin/env Rscript
# Standalone Background R Subprocess Worker for Harmony Integration and Slingshot Trajectories
# Communicates with Python via Apache Parquet files.

suppressPackageStartupMessages({
  library(optparse)
  library(jsonlite)
  library(arrow)
})

option_list <- list(
  make_option(c("-w", "--workdir"), type = "character", default = NULL,
              help = "Path to temporary IPC directory containing Parquet inputs",
              metavar = "character")
)

opt_parser <- OptionParser(option_list = option_list)
opt <- parse_args(opt_parser)

if (is.null(opt$workdir)) {
  stop("Error: --workdir must be specified.", call. = FALSE)
}

workdir <- normalizePath(opt$workdir, mustWork = TRUE)
message(sprintf("[R-Worker] Initializing Harmony & Slingshot worker in: %s", workdir))

param_file <- file.path(workdir, "params.json")
if (!file.exists(param_file)) {
  stop(sprintf("Parameters file not found at %s", param_file), call. = FALSE)
}
params <- jsonlite::fromJSON(param_file)

pca_file  <- file.path(workdir, "pca_matrix.parquet")
meta_file <- file.path(workdir, "metadata.parquet")

if (!file.exists(pca_file) || !file.exists(meta_file)) {
  stop("Missing required input files (pca_matrix.parquet, metadata.parquet).", call. = FALSE)
}

pca_df  <- arrow::read_parquet(pca_file)
meta_df <- arrow::read_parquet(meta_file)

pca_mat <- as.matrix(pca_df)
rownames(pca_mat) <- rownames(meta_df)

# 1. Harmony Batch Integration
message(sprintf("[R-Worker] Running Harmony on %d cells across batch key '%s'...",
                nrow(pca_mat), params$batch_key))

if (!requireNamespace("harmony", quietly = TRUE)) {
  stop("R package 'harmony' is not installed.", call. = FALSE)
}

vars_use <- c(params$batch_key)
if (!is.null(params$donor_key) && params$donor_key %in% colnames(meta_df)) {
  vars_use <- c(vars_use, params$donor_key)
}

harmony_res <- harmony::RunHarmony(
  data_mat = pca_mat,
  meta_data = meta_df,
  vars_use = vars_use,
  theta = as.numeric(params$theta),
  sigma = as.numeric(params$sigma),
  max_iter = as.integer(params$max_iter),
  verbose = FALSE
)

harmony_out_file <- file.path(workdir, "harmony_embeddings.parquet")
arrow::write_parquet(as.data.frame(harmony_res), harmony_out_file)
message(sprintf("[R-Worker] Saved Harmony embeddings (%d x %d) to %s",
                nrow(harmony_res), ncol(harmony_res), harmony_out_file))

# 2. Slingshot Pseudotime Trajectory
if (!requireNamespace("slingshot", quietly = TRUE) || !requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  warning("Bioconductor package 'slingshot' or 'SingleCellExperiment' not installed. Skipping trajectory.")
} else {
  message(sprintf("[R-Worker] Inferring Slingshot pseudotime curves (root_cluster='%s')...",
                  params$root_cluster))
  
  cluster_labels <- as.character(meta_df[[params$label_key]])
  start_clus <- params$root_cluster
  if (!(start_clus %in% cluster_labels)) {
    start_clus <- unique(cluster_labels)[1]
    message(sprintf("[R-Worker] Root cluster not found in data. Falling back to '%s'.", start_clus))
  }

  sce <- SingleCellExperiment::SingleCellExperiment(
    assays = list(counts = t(pca_mat)),
    reducedDims = list(HARMONY = harmony_res)
  )

  sce <- slingshot::slingshot(
    sce,
    clusterLabels = cluster_labels,
    reducedDim = "HARMONY",
    start.clus = start_clus,
    shrink = TRUE,
    reweight = TRUE
  )

  pseudotime_mat <- slingshot::slingPseudotime(sce)
  # Take the mean pseudotime across lineages
  if (ncol(pseudotime_mat) > 1) {
    mean_pt <- rowMeans(pseudotime_mat, na.rm = TRUE)
  } else {
    mean_pt <- pseudotime_mat[, 1]
  }
  mean_pt[is.na(mean_pt)] <- 0.0

  pt_df <- data.frame(
    cell_barcode = rownames(meta_df),
    pseudotime = as.numeric(mean_pt),
    row.names = rownames(meta_df)
  )

  pt_out_file <- file.path(workdir, "slingshot_pseudotime.parquet")
  arrow::write_parquet(pt_df, pt_out_file)
  message(sprintf("[R-Worker] Saved Slingshot pseudotime to %s", pt_out_file))
}

message("[R-Worker] Harmony & Slingshot worker completed successfully.")

