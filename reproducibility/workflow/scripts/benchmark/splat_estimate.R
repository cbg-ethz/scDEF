# splatter's parameters estimated from the pbmc3k reference counts (rule bench_sim_splat_estimate).
#   Rscript splat_estimate.R <reference counts .mtx> <output .rds>
# The estimate depends on OpenBLAS's thread count in its last digits (bcv.df); the rule fixes it (config
# benchmarks.sim.estimate_blas_threads: 24, the cores the paper's run had). The dropout parameters differ between runs
# in their 8th digit but are unused (dropout.type "none"), and the seed slot is random, overridden by each simulation.
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(splatter))
c <- as.matrix(Matrix::readMM(args[1]))
params <- splatEstimate(c)
print(params)
saveRDS(params, args[2])
