# Landscape of the `interference` deceptive basin (docs/91, Stage 1).
#
# Question (H1): is the true structure's intermediate ladder
#   a+b -> ... -> a+b+2*sqrt(a*b)*cos(d)
# strictly worse in attainable loss than the deceptive basin
#   (a+b)*(c1 + c2*cos(d)*h(b/a))
# at every complexity below the true form's? If yes, the basin is a property of the
# problem and the search is behaving correctly. If a ladder rung ties or wins at some
# complexity, the failure is in the search dynamics (H2/H3, Stage 2).
#
# Each candidate is a hand-written expression with free constants, fitted by
# multi-start BFGS/Nelder-Mead (R `optim`, an evaluation-only substitute for the core's
# self-LM: it bounds the ATTAINABLE loss; it does not touch the search). Complexity is
# the node count the core uses (variable/constant/operator each = 1).
# Positive control: the full true form must reach NMSE ~ 1e-29.
#
# Optionally overlays the best/median NMSE per complexity from a diag_interference.R
# front CSV (front=<path>).
#
# Usage: Rscript benchmarks/diag_basin_landscape.R [starts=50] [front=<csv>] [tag=s91]

script_dir <- tryCatch(dirname(sys.frame(1)$ofile), error = function(e) "benchmarks")
source(file.path(script_dir, "feynman_datasets.R"))
source(file.path(script_dir, "utils.R"))

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  hit <- regmatches(args, regexpr(paste0("^", name, "=.*"), args))
  hit <- hit[nzchar(hit)]
  if (length(hit) == 0L) return(default)
  sub(paste0("^", name, "="), "", hit[[1L]])
}
STARTS <- as.integer(get_arg("starts", "50"))
FRONT  <- get_arg("front", "")
TAG    <- get_arg("tag", "s91")

ds <- feynman_dataset("interference", n = 1000L, data_seed = 42L, split = "train")
a <- ds$X[, 1L]; b <- ds$X[, 2L]; d <- ds$X[, 3L]; y <- ds$y
denom <- (length(y) - 1L) * var(y)
nmse_of <- function(p, f) {
  r <- suppressWarnings(f(p) - y)
  s <- sum(r * r)
  if (!is.finite(s)) 1e300 else s / denom
}

# name, family, complexity (node count), n constants, model function of parameter vector.
cands <- list(
  list("a+b",                          "ladder", 3L,  0L, function(p) a + b),
  list("a+b+c*cos(d)",                 "ladder", 8L,  1L, function(p) a + b + p[1] * cos(d)),
  list("c*sqrt(a*b)",                  "ladder", 6L,  1L, function(p) p[1] * sqrt(a * b)),
  list("a+b+c*sqrt(a*b)",              "ladder", 10L, 1L, function(p) a + b + p[1] * sqrt(a * b)),
  list("c*sqrt(a*b)*cos(d)",           "ladder", 9L,  1L, function(p) p[1] * sqrt(a * b) * cos(d)),
  list("a+b+c*sqrt(a*b)*cos(d)",       "ladder", 13L, 1L, function(p) a + b + p[1] * sqrt(a * b) * cos(d)),
  list("a+b+c1*(a*b)^c2*cos(d)",       "ladder", 15L, 2L, function(p) a + b + p[1] * (a * b)^p[2] * cos(d)),
  # Rungs with free linear coefficients, so the ladder is not a straw man.
  list("c1*(a+b)",                     "ladder", 5L,  1L, function(p) p[1] * (a + b)),
  list("c1*(a+b)+c2*cos(d)",           "ladder", 10L, 2L, function(p) p[1] * (a + b) + p[2] * cos(d)),
  list("c1*(a+b)+c2*sqrt(a*b)",        "ladder", 12L, 2L, function(p) p[1] * (a + b) + p[2] * sqrt(a * b)),
  list("c1*(a+b)+c2*sqrt(a*b)*cos(d)", "ladder", 15L, 2L,
       function(p) p[1] * (a + b) + p[2] * sqrt(a * b) * cos(d)),
  list("(a+b)*(c1+cos(d))",            "basin",  8L,  1L, function(p) (a + b) * (p[1] + cos(d))),
  list("(a+b)*(c1+c2*cos(d))",         "basin",  10L, 2L, function(p) (a + b) * (p[1] + p[2] * cos(d))),
  list("(a+b)*(c1+c2*cos(d)*c3^log(b/a)^2)", "basin", 18L, 3L,
       function(p) (a + b) * (p[1] + p[2] * cos(d) * p[3]^(log(b / a)^2)))
)

fit_one <- function(f, k) {
  if (k == 0L) return(nmse_of(numeric(0), f))
  set.seed(1L)
  best <- Inf
  for (s in seq_len(STARTS)) {
    p0 <- rnorm(k, 0, 2)
    r <- tryCatch(optim(p0, function(p) nmse_of(p, f), method = "BFGS",
                        control = list(maxit = 500, reltol = 1e-14)),
                  error = function(e) NULL)
    if (!is.null(r) && is.finite(r$value) && r$value < best) best <- r$value
    r2 <- tryCatch(optim(p0, function(p) nmse_of(p, f), method = "Nelder-Mead",
                         control = list(maxit = 2000, reltol = 1e-14)),
                   error = function(e) NULL)
    if (!is.null(r2) && is.finite(r2$value) && r2$value < best) best <- r2$value
  }
  best
}

rows <- lapply(cands, function(cd) {
  data.frame(expr = cd[[1L]], family = cd[[2L]], complexity = cd[[3L]],
             n_const = cd[[4L]], best_nmse = fit_one(cd[[5L]], cd[[4L]]),
             stringsAsFactors = FALSE)
})
tab <- do.call(rbind, rows)
tab <- tab[order(tab$complexity), ]
cat("Attainable NMSE by hand-written candidate (", STARTS, " starts):\n", sep = "")
print(tab, row.names = FALSE, digits = 4)

if (nzchar(FRONT) && file.exists(FRONT)) {
  fr <- read.csv(FRONT, stringsAsFactors = FALSE)
  agg <- do.call(rbind, lapply(split(fr, fr$complexity), function(g) {
    data.frame(complexity = g$complexity[1L], n = nrow(g),
               front_best = min(g$nmse), front_median = median(g$nmse))
  }))
  cat("\nSearch fronts (", FRONT, "): NMSE per complexity across seeds\n", sep = "")
  print(agg, row.names = FALSE, digits = 4)
}

out_dir <- file.path(script_dir, "results")
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
write.csv(tab, file.path(out_dir, sprintf("diag_basin_landscape_%s.csv", TAG)),
          row.names = FALSE)
