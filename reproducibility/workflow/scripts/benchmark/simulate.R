# One simulated data set (rule bench_sim_simulate): the 2024 generator (reproducibility/workflow/scripts/
# splatter_hierarchical.R of scDEF 0.8.0) as revised for the paper, unchanged apart from its interface: parameters, inputs and
# outputs come from the rule, the splatter estimate from its own rule, and the optional UMAP drawings (off in the paper's runs) are left out. The additions for the paper are
# marked "ADDED": the DE factors and groups saved, set.seed before the batch-specific draw.
log <- file(snakemake@log[[1]], open = "wt")
sink(log)
sink(log, type = "message")

suppressMessages(library(splatter))
suppressMessages(library(ggplot2))
suppressMessages(library(cowplot))
suppressMessages(library(SingleCellExperiment))
suppressMessages(library(Seurat))
suppressMessages(library(dplyr))


n_groups <- 8
n_cells_per_batch <- as.integer(snakemake@params[["n_cells"]])
n_batches <- as.integer(snakemake@params[["n_batches"]])
n_cells <- rep(n_cells_per_batch, n_batches)
n_total_cells <- as.integer(n_cells_per_batch) * as.integer(n_batches)
frac_shared <- as.numeric(snakemake@params[["frac_shared"]])
de_fscale <- as.numeric(snakemake@params[["de_fscale"]])
de_prob <- as.numeric(snakemake@params[["de_prob"]])
batch_facscale <- as.numeric(snakemake@params[["batch_facscale"]])
coverage <- as.numeric(snakemake@params[["coverage"]])
seed <- as.numeric(snakemake@params[["seed"]])


params <- readRDS(snakemake@input[["params_rds"]])

print(params)

# Generate 4000 cells with 1000 genes separated in 2 groups
params <- setParam(params, "nGenes", 1000)
params <- setParam(params, "batchCells", n_cells)
params <- setParam(params, "de.prob", de_prob)
params <- setParam(params, "de.facScale", de_fscale)
params <- setParam(params, "seed", seed)
if (coverage > 0)
  params <- setParam(params, "lib.loc", log(coverage * 1000/1750))
params <- setParam(params, "group.prob", rep(1/2, 2))
sim1 <- splatSimulate(params, method="groups", verbose=FALSE)
# sort cells by groups
# sim1 <- sim1[,order(colData(sim)$Group)]
# rename cells
colData(sim1)$Cell <- paste0("Cell", seq(n_total_cells))
colnames(sim1) <- colData(sim1)$Cell
# name group column according to hierarchy level
colData(sim1)$GroupA <- colData(sim1)$Group
colData(sim1) <- subset(colData(sim1), select = -c(Group, ExpLibSize))
print("First splatter done!")

# Add 500 genes separated in 4 groups
params <- setParam(params, "nGenes", 500)
params <- setParam(params, "batchCells", n_cells)
params <- setParam(params, "de.prob", de_prob)
params <- setParam(params, "de.facScale", de_fscale)
params <- setParam(params, "seed", seed)
if (coverage > 0)
  params <- setParam(params, "lib.loc", log(coverage * 500/1750))
params <- setParam(params, "group.prob", rep(1/4, 4))
sim2 <- splatSimulate(params, method="groups", verbose=FALSE)
# # sort cells by groups
# sim2 <- sim2[,order(colData(sim2)$Group)]
# rename cells
colData(sim2)$Cell <- paste0("Cell", seq(n_total_cells))
colnames(sim2) <- colData(sim2)$Cell
# name group column according to hierarchy level
colData(sim2)$GroupB <- colData(sim2)$Group
colData(sim2) <- subset(colData(sim2), select = -c(Group, ExpLibSize))
print("Second splatter done!")

# Add 250 genes separated in 8 groups
params <- setParam(params, "nGenes", 250)
params <- setParam(params, "batchCells", n_cells)
params <- setParam(params, "de.prob", de_prob)
params <- setParam(params, "de.facScale", de_fscale)
params <- setParam(params, "seed", seed)
params <- setParam(params, "group.prob", rep(1/8, 8))
if (coverage > 0)
  params <- setParam(params, "lib.loc", log(coverage * 250/1750))
params <- setParam(params, "batch.facScale", batch_facscale)
sim3 <- splatSimulate(params, method="groups", verbose=FALSE)
sim3_nobatch <- splatSimulate(params, method="groups", verbose=FALSE, batch.rmEffect = TRUE,)
# sort cells by groups
# sim3 <- sim3[,order(colData(sim3)$Group)]
# sim3_nobatch <- sim3_nobatch[,order(colData(sim3_nobatch)$Group)]
# rename cells
colData(sim3)$Cell <- paste0("Cell", seq(n_total_cells))
colData(sim3_nobatch)$Cell <- paste0("Cell", seq(n_total_cells))
colnames(sim3) <- colData(sim3)$Cell
colnames(sim3_nobatch) <- colData(sim3_nobatch)$Cell
# name group column according to hierarchy level
colData(sim3)$GroupC <- colData(sim3)$Group
colData(sim3_nobatch)$GroupC <- colData(sim3_nobatch)$Group
colData(sim3) <- subset(colData(sim3), select = -c(Group,ExpLibSize))
colData(sim3_nobatch) <- subset(colData(sim3_nobatch), select = -c(Group,ExpLibSize))
print("Third splatter done!")

# ---- ADDED: splatter's ground truth, saved before the rbind (which unions the DEFacGroup<k>
# columns of the three blocks into one table). One row per gene and group of its block: the final gene name
# (Gene1-1000 block A, Gene1001-1500 block B, Gene1501-1750 block C, as the rename below), the level whose
# labels the group uses (GroupA/GroupB/GroupC), the group label as in that column, and splatter's DE factor
# (> 1 up-regulated in the group, < 1 down, 1 not DE). Block C comes from `sim3` (the factors of
# `sim3_nobatch` are checked to be the same).
defac_rows <- function(s, level, offset) {
  rd <- as.data.frame(rowData(s))
  cols <- grep("^DEFacGroup", colnames(rd), value = TRUE)
  do.call(rbind, lapply(cols, function(cl) data.frame(
    gene = paste0("Gene", offset + seq_len(nrow(rd))), level = level,
    group = sub("^DEFac", "", cl), de_factor = rd[[cl]], gene_mean = rd$GeneMean)))
}
.d3 <- as.data.frame(rowData(sim3))[grep("^DEFacGroup", colnames(rowData(sim3)))]
.d3n <- as.data.frame(rowData(sim3_nobatch))[grep("^DEFacGroup", colnames(rowData(sim3_nobatch)))]
if (!isTRUE(all.equal(.d3, .d3n))) stop("DE factors of sim3 and sim3_nobatch differ")
defacs <- rbind(defac_rows(sim1, "GroupA", 0), defac_rows(sim2, "GroupB", nrow(sim1)),
                defac_rows(sim3, "GroupC", nrow(sim1) + nrow(sim2)))
write.csv(defacs, snakemake@output[["defacs"]], row.names = FALSE)
# ------------------------------------------------------------------------------------------------------------

# Append all genes
sim_nobatch <- rbind(sim1,sim2,sim3_nobatch)
sim <- rbind(sim1,sim2,sim3)
rownames(sim) <- paste0("Gene", seq(1750))
rownames(sim_nobatch) <- paste0("Gene", seq(1750))
# Make groups
colData(sim)$Group <- paste0(colData(sim)$GroupA,colData(sim)$GroupB,colData(sim)$GroupC)
colData(sim_nobatch)$Group <- paste0(colData(sim_nobatch)$GroupA,colData(sim_nobatch)$GroupB,colData(sim_nobatch)$GroupC)
# Drop cells with inconsistent groups
possibleGroups <- c(rep("Group1Group1Group1", n_total_cells/8),
                    rep("Group1Group1Group2", n_total_cells/8),
                    rep("Group1Group2Group3", n_total_cells/8),
                    rep("Group1Group2Group4", n_total_cells/8),
                    rep("Group2Group3Group5", n_total_cells/8),
                    rep("Group2Group3Group6", n_total_cells/8),
                    rep("Group2Group4Group7", n_total_cells/8),
                    rep("Group2Group4Group8", n_total_cells/8)
                    )
# sim <- sim[,colData(sim)$Group == possibleGroups]
# sim_nobatch <- sim_nobatch[,colData(sim_nobatch)$Group == possibleGroups]
# Sort groups
sim <- sim[,order(colData(sim)$Group)]
sim_nobatch <- sim_nobatch[,order(colData(sim_nobatch)$Group)]

print("Sim done!")

if (n_batches > 1) {
  set.seed(seed)   # ADDED: after splatSimulate (withr::with_seed) the global RNG is unseeded; makes the draw below reproducible
  # Drop some cell groups from some batches
  group_list <- as.character(as.list(unique(sim$Group)))
  n_shared <- round(frac_shared*n_groups)
  if (n_shared > 0)
    shared <- group_list[1:n_shared]
  specific <- group_list[(n_shared+1):n_groups]
  if (n_shared < n_groups) {
    # Now sample non-shared groups on each batch
    sub_sim <- sim[,sim$Batch == ""]
    sub_sim_nobatch <- sim_nobatch[,sim_nobatch$Batch == ""]
    batches <- unique(sim$Batch)
    tokeep_per_batch <- setNames(rep(list(list()), length(batches)), batches)
    while(length(specific) > 0) {
      for (b in batches) {
        if (length(specific) > 0) {
          # Select specific groups to keep
          batch_groups <- sample(specific, 1, replace=FALSE)
          specific <- specific[!specific %in% batch_groups]
          tokeep_per_batch[[b]] <- append(tokeep_per_batch[[b]], batch_groups)
        }
      }
    }
    for (b in batches) {
      # Get batch
      if (n_shared > 0) {
        tokeep <- c(shared, unlist(tokeep_per_batch[[b]]))
      } else {
        tokeep <- tokeep_per_batch[[b]]
      }
      batch_sce <- sim[,sim$Batch == b]
      batch_sce <- batch_sce[,batch_sce$Group %in% tokeep]

      batch_sce_nobatch <- sim_nobatch[,sim_nobatch$Batch == b]
      batch_sce_nobatch <- batch_sce_nobatch[,batch_sce_nobatch$Group %in% tokeep]

      # Append to new SCE
      sub_sim <- cbind(sub_sim, batch_sce)
      sub_sim_nobatch <- cbind(sub_sim_nobatch, batch_sce_nobatch)
    }
  } else {
    sub_sim <- sim
    sub_sim_nobatch <- sim_nobatch
  }
  # ---- ADDED: the generator's shared groups (`shared`, kept in every batch) and batch-specific
  # groups (`tokeep_per_batch`, one batch each), with the GroupC label of each group.
  if (TRUE) {
    gmap <- unique(data.frame(Group = sim$Group, GroupC = sim$GroupC))
    sh <- if (n_shared > 0) shared else character(0)
    grows <- data.frame(Group = sh, kind = rep("shared", length(sh)),
                        batches = rep(paste(sort(unique(sim$Batch)), collapse = ";"), length(sh)))
    if (n_shared < n_groups) {
      for (b in names(tokeep_per_batch)) for (g in unlist(tokeep_per_batch[[b]]))
        grows <- rbind(grows, data.frame(Group = g, kind = "specific", batches = b))
    }
    grows$GroupC <- gmap$GroupC[match(grows$Group, gmap$Group)]
    write.csv(grows, snakemake@output[["groups"]], row.names = FALSE)
  }
  # ------------------------------------------------------------------------------------------------------------
  # Make Seurat object
  # sub_sim <- logNormCounts(sub_sim)
  # sub_sim_nobatch <- logNormCounts(sub_sim_nobatch)
  sub_sim.seurat <- as.Seurat(sub_sim, counts = "counts", data=NULL)
  sub_sim.seurat <- NormalizeData(sub_sim.seurat, verbose = FALSE)
  sub_sim_nobatch.seurat <- as.Seurat(sub_sim_nobatch, counts = "counts", data=NULL)
  sub_sim_nobatch.seurat <- NormalizeData(sub_sim_nobatch.seurat, verbose = FALSE)

  # Save group signatures from non-batch data
  Idents(object = sub_sim_nobatch.seurat) <- "GroupC"
  sub_sim_nobatch.seurat.markers <- FindAllMarkers(sub_sim_nobatch.seurat, only.pos = TRUE, min.pct = 0.25, logfc.threshold = 0.25)
  markers <- sub_sim_nobatch.seurat.markers %>%
      group_by(cluster) %>%
      slice_max(n = 10, order_by = avg_log2FC) %>%
      filter(p_val_adj < 0.05)
  write.csv(markers,snakemake@output[["markers"]])

  # Save the data
  counts = data.frame(counts(sub_sim))
  meta = data.frame(colData(sub_sim))
  write.csv(counts,snakemake@output[["counts"]])
  write.csv(meta,snakemake@output[["meta"]])

  print("Batch subsets done!")
} else {
  sub_sim <- sim
  if (TRUE) {   # ADDED: one batch, every group in it
    gmap <- unique(data.frame(Group = sim$Group, GroupC = sim$GroupC))
    write.csv(data.frame(Group = gmap$Group, kind = "one batch", batches = paste(unique(sim$Batch), collapse = ";"),
                         GroupC = gmap$GroupC), snakemake@output[["groups"]], row.names = FALSE)
  }

  # Make Seurat object
  # sub_sim <- logNormCounts(sub_sim)
  sub_sim.seurat <- as.Seurat(sub_sim, counts = "counts", data=NULL)
  sub_sim.seurat <- NormalizeData(sub_sim.seurat, verbose = FALSE)

  # Save group signatures from non-batch data
  Idents(object = sub_sim.seurat) <- "GroupC"
  sub_sim.seurat.markers <- FindAllMarkers(sub_sim.seurat, only.pos = TRUE, min.pct = 0.25, logfc.threshold = 0.25)
  markers <- sub_sim.seurat.markers %>%
      group_by(cluster) %>%
      slice_max(n = 10, order_by = avg_log2FC) %>%
      filter(p_val_adj < 0.05)
  write.csv(markers,snakemake@output[["markers"]])

  # Save the data
  counts = data.frame(counts(sub_sim))
  meta = data.frame(colData(sub_sim))
  write.csv(counts,snakemake@output[["counts"]])
  write.csv(meta,snakemake@output[["meta"]])
}
