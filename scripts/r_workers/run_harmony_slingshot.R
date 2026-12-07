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
  weights_mat <- slingshot::slingCurveWeights(sce)

  # Weighted mean pseudotime across active lineage branches (avoiding naive equal-weight collapse)
  pt_zero_na <- pseudotime_mat
  pt_zero_na[is.na(pt_zero_na)] <- 0.0
  w_sum <- rowSums(weights_mat, na.rm = TRUE)
  weighted_pt <- ifelse(w_sum > 1e-8, rowSums(pt_zero_na * weights_mat, na.rm = TRUE) / w_sum, 0.0)

  pt_df <- data.frame(
    cell_barcode = rownames(meta_df),
    pseudotime = as.numeric(weighted_pt),
    row.names = rownames(meta_df)
  )
  for (j in seq_len(ncol(pseudotime_mat))) {
    col_name <- colnames(pseudotime_mat)[j]
    if (is.null(col_name) || col_name == "") {
      col_name <- paste0("Lineage", j)
    }
    pt_df[[col_name]] <- as.numeric(pseudotime_mat[, j])
  }

  weights_df <- as.data.frame(weights_mat)
  colnames(weights_df) <- colnames(pt_df)[seq(3, ncol(pt_df))]
  weights_df$cell_barcode <- rownames(meta_df)

  pt_out_file <- file.path(workdir, "slingshot_pseudotime.parquet")
  weights_out_file <- file.path(workdir, "slingshot_weights.parquet")
  arrow::write_parquet(pt_df, pt_out_file)
  arrow::write_parquet(weights_df, weights_out_file)
  message(sprintf("[R-Worker] Saved branch-resolved Slingshot pseudotime (%d lineages) to %s",
                  ncol(pseudotime_mat), pt_out_file))

  # 3. Optional tradeSeq negative-binomial GAM trajectory differential expression
  counts_file <- file.path(workdir, "counts_matrix.parquet")
  if (isTRUE(params$use_tradeseq) &&
      requireNamespace("tradeSeq", quietly = TRUE) &&
      file.exists(counts_file)) {
    message("[R-Worker] Fitting tradeSeq NB-GAM along Slingshot lineages...")
    counts_df <- arrow::read_parquet(counts_file)
    counts_mat <- t(as.matrix(counts_df))
    nknots <- ifelse(is.null(params$n_spline_knots), 5L, as.integer(params$n_spline_knots))

    ts_sce <- tradeSeq::fitGAM(
      counts = counts_mat,
      pseudotime = pt_zero_na,
      cellWeights = weights_mat,
      nknots = nknots,
      verbose = FALSE
    )
    assoc_res <- tradeSeq::associationTest(ts_sce, global = TRUE)
    assoc_res$gene_symbol <- rownames(assoc_res)
    arrow::write_parquet(as.data.frame(assoc_res), file.path(workdir, "tradeseq_association.parquet"))

    if (ncol(pseudotime_mat) >= 2) {
      pat_res <- tradeSeq::patternTest(ts_sce)
      pat_res$gene_symbol <- rownames(pat_res)
      arrow::write_parquet(as.data.frame(pat_res), file.path(workdir, "tradeseq_pattern.parquet"))
    }
    message("[R-Worker] Saved tradeSeq associationTest results.")
  }

  # 4. Optional miloR neighborhood differential abundance
  if (isTRUE(params$run_milo) &&
      requireNamespace("miloR", quietly = TRUE) &&
      !is.null(params$donor_key) &&
      !is.null(params$condition_key)) {
    message("[R-Worker] Executing miloR KNN differential abundance...")
    tryCatch({
      milo_obj <- miloR::Milo(sce)
      milo_obj <- miloR::buildGraph(milo_obj, k = 30, d = ncol(harmony_res), reduced.dim = "HARMONY")
      milo_obj <- miloR::makeNhoods(milo_obj, prop = 0.15, k = 30, d = ncol(harmony_res), refined = TRUE)
      SingleCellExperiment::colData(milo_obj) <- S4Vectors::DataFrame(meta_df)
      milo_obj <- miloR::countCells(milo_obj, meta.data = meta_df, samples = params$donor_key)
      design_df <- unique(meta_df[, c(params$donor_key, params$condition_key), drop = FALSE])
      rownames(design_df) <- as.character(design_df[[params$donor_key]])
      formula_str <- stats::as.formula(paste0("~ ", params$condition_key))
      da_res <- miloR::testNhoods(milo_obj, design = formula_str, design.df = design_df)
      arrow::write_parquet(as.data.frame(da_res), file.path(workdir, "milor_da.parquet"))
      message("[R-Worker] Saved miloR neighborhood DA table.")
    }, error = function(e) {
      warning(sprintf("[R-Worker] miloR execution skipped: %s", e$message))
    })
  }
}

message("[R-Worker] Harmony, Slingshot, and tradeSeq worker completed successfully.")

