# One simulated data set of the true-depth grid (rule analysis_depth_simulate): the benchmark's generator (scripts/benchmark/simulate.R) with the number of nested
# levels as a parameter. Level l = 1..depth has 2^l groups and 1000 / 2^(l-1) genes, as the benchmark's three levels
# (1000 genes in 2 groups, 500 in 4, 250 in 8), and the batch effects of the scenario are on the block of 250 genes,
# as in the benchmark: the 8-group block when depth >= 3, and a block of 250 genes without groups when depth = 2.
# Every block is simulated from the same splatter estimate and seed, so the groups of a level nest in those of the
# level above. With depth = 3 the script makes the benchmark's counts, labels and DE factors; the Seurat markers of
# the benchmark are not computed (the grid's scores do not read them).
log <- file(snakemake@log[[1]], open = "wt")
sink(log)
sink(log, type = "message")

suppressMessages(library(splatter))
suppressMessages(library(SingleCellExperiment))

depth <- as.integer(snakemake@params[["depth"]])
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
if (depth < 2 || depth > 4) stop("depth must be 2, 3 or 4")

params0 <- readRDS(snakemake@input[["params_rds"]])
level_names <- paste0("Group", LETTERS[seq_len(depth)])
n_groups <- 2^depth

# the blocks, in the benchmark's order: (genes, groups, level name or NA, batch effects of the scenario)
blocks <- lapply(seq_len(depth), function(l) list(genes = 1000 / 2^(l - 1), groups = 2^l, level = level_names[l],
                                                  batch = (1000 / 2^(l - 1)) == 250))
if (depth == 2) blocks[[3]] <- list(genes = 250, groups = 1, level = NA, batch = TRUE)

simulate_block <- function(b) {
  # the parameters the benchmark sets for each block, on a fresh copy of the estimate: the benchmark changes
  # batch.facScale only for the 250-gene block, which comes last in its sequence of blocks
  params <- params0
  params <- setParam(params, "nGenes", b$genes)
  params <- setParam(params, "batchCells", n_cells)
  params <- setParam(params, "de.prob", de_prob)
  params <- setParam(params, "de.facScale", de_fscale)
  params <- setParam(params, "seed", seed)
  if (coverage > 0)
    params <- setParam(params, "lib.loc", log(coverage * b$genes / 1750))
  if (b$groups > 1)
    params <- setParam(params, "group.prob", rep(1 / b$groups, b$groups))
  if (b$batch)
    params <- setParam(params, "batch.facScale", batch_facscale)
  s <- splatSimulate(params, method = if (b$groups > 1) "groups" else "single", verbose = FALSE)
  colData(s)$Cell <- paste0("Cell", seq(n_total_cells))
  colnames(s) <- colData(s)$Cell
  if (b$groups > 1) {
    colData(s)[[b$level]] <- colData(s)$Group
    colData(s) <- subset(colData(s), select = -c(Group, ExpLibSize))
  } else {
    colData(s) <- subset(colData(s), select = -c(ExpLibSize))
  }
  s
}
sims <- lapply(blocks, simulate_block)
print("Blocks done!")

# splatter's DE factors of every level (as the benchmark's defacs.csv): gene, level, group, factor, gene mean
offsets <- cumsum(c(0, sapply(blocks, function(b) b$genes)))
defac_rows <- function(s, level, offset) {
  rd <- as.data.frame(rowData(s))
  cols <- grep("^DEFacGroup", colnames(rd), value = TRUE)
  do.call(rbind, lapply(cols, function(cl) data.frame(
    gene = paste0("Gene", offset + seq_len(nrow(rd))), level = level,
    group = sub("^DEFac", "", cl), de_factor = rd[[cl]], gene_mean = rd$GeneMean)))
}
defacs <- do.call(rbind, lapply(seq_along(blocks), function(i)
  if (is.na(blocks[[i]]$level)) NULL else defac_rows(sims[[i]], blocks[[i]]$level, offsets[i])))
write.csv(defacs, snakemake@output[["defacs"]], row.names = FALSE)

# the blocks' colData agree on everything but their own level column; keep every level column on the joined object
sim <- do.call(rbind, lapply(sims, function(s) { colData(s) <- colData(s)[, c("Cell", "Batch")]; s }))
for (i in seq_along(blocks)) if (!is.na(blocks[[i]]$level))
  colData(sim)[[blocks[[i]]$level]] <- colData(sims[[i]])[[blocks[[i]]$level]]
rownames(sim) <- paste0("Gene", seq(nrow(sim)))
colData(sim)$Group <- do.call(paste0, lapply(level_names, function(l) colData(sim)[[l]]))
sim <- sim[, order(colData(sim)$Group)]
print("Sim done!")

set.seed(seed)   # as the benchmark: makes the draw of the batch-specific groups reproducible
group_list <- as.character(as.list(unique(sim$Group)))
if (length(group_list) != n_groups) stop(sprintf("%d groups, expected %d", length(group_list), n_groups))
n_shared <- round(frac_shared * n_groups)
shared <- if (n_shared > 0) group_list[1:n_shared] else character(0)
specific <- if (n_shared < n_groups) group_list[(n_shared + 1):n_groups] else character(0)
batches <- unique(sim$Batch)
tokeep_per_batch <- setNames(rep(list(list()), length(batches)), batches)
while (length(specific) > 0) {
  for (b in batches) {
    if (length(specific) > 0) {
      batch_groups <- sample(specific, 1, replace = FALSE)
      specific <- specific[!specific %in% batch_groups]
      tokeep_per_batch[[b]] <- append(tokeep_per_batch[[b]], batch_groups)
    }
  }
}
sub_sim <- sim[, sim$Batch == ""]
for (b in batches) {
  tokeep <- c(shared, unlist(tokeep_per_batch[[b]]))
  batch_sce <- sim[, sim$Batch == b]
  sub_sim <- cbind(sub_sim, batch_sce[, batch_sce$Group %in% tokeep])
}

# shared groups (every batch) and batch-specific groups (one batch each), with the finest label of each group
fine <- level_names[depth]
gmap <- unique(data.frame(Group = sim$Group, fine = colData(sim)[[fine]]))
grows <- data.frame(Group = shared, kind = rep("shared", length(shared)),
                    batches = rep(paste(sort(unique(sim$Batch)), collapse = ";"), length(shared)))
for (b in names(tokeep_per_batch)) for (g in unlist(tokeep_per_batch[[b]]))
  grows <- rbind(grows, data.frame(Group = g, kind = "specific", batches = b))
grows[[fine]] <- gmap$fine[match(grows$Group, gmap$Group)]
write.csv(grows, snakemake@output[["groups"]], row.names = FALSE)

# dense, as the benchmark writes them (it loads Seurat, whose methods make data.frame() accept the sparse matrix)
write.csv(data.frame(as.matrix(counts(sub_sim))), snakemake@output[["counts"]])
write.csv(data.frame(colData(sub_sim)), snakemake@output[["meta"]])
print(sprintf("depth %d: %d cells x %d genes", depth, ncol(sub_sim), nrow(sub_sim)))
