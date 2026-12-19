test_that("n_populations=4 recovers linear target", {
  skip_on_cran()
  X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
  y <- 2.5 * X[, 1] + 1.7
  res <- symbolic_regression(
    X, y,
    unary_ops       = character(0),
    n_populations   = 4L,
    population_size = 200L,
    generations     = 40L,
    seed            = 42L
  )
  expect_lt(res$loss, 1e-6)
})

test_that("n_populations=4 with same seed gives identical result", {
  skip_on_cran()
  X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
  y <- 2.5 * X[, 1] + 1.7
  a <- symbolic_regression(X, y, unary_ops = character(0),
                           n_populations = 4L, population_size = 100L,
                           generations = 20L, seed = 99L)
  b <- symbolic_regression(X, y, unary_ops = character(0),
                           n_populations = 4L, population_size = 100L,
                           generations = 20L, seed = 99L)
  expect_equal(a$expression, b$expression)
})

test_that("n_threads does not change the result (pure wall-clock knob)", {
  skip_on_cran()
  X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
  y <- 2.5 * X[, 1] + 1.7
  auto <- symbolic_regression(X, y, unary_ops = character(0),
                              n_populations = 4L, population_size = 100L,
                              generations = 20L, seed = 99L)        # n_threads = NULL
  one  <- symbolic_regression(X, y, unary_ops = character(0),
                              n_populations = 4L, population_size = 100L,
                              generations = 20L, seed = 99L, n_threads = 1L)
  two  <- symbolic_regression(X, y, unary_ops = character(0),
                              n_populations = 4L, population_size = 100L,
                              generations = 20L, seed = 99L, n_threads = 2L)
  expect_equal(auto$expression, one$expression)
  expect_equal(auto$expression, two$expression)
})

test_that("n_threads rejects non-positive and non-integer-ish input", {
  X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
  y <- 2.5 * X[, 1] + 1.7
  expect_error(
    symbolic_regression(X, y, unary_ops = character(0), generations = 1L,
                        n_threads = 0L),
    "n_threads must be NULL or a positive integer"
  )
  expect_error(
    symbolic_regression(X, y, unary_ops = character(0), generations = 1L,
                        n_threads = -2L),
    "n_threads must be NULL or a positive integer"
  )
})

test_that("seed = 0 draws a fresh seed, reports it, and seed_used reproduces the run", {
  skip_on_cran()
  X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
  y <- 2.5 * X[, 1] + 1.7
  fit <- function(seed) {
    symbolic_regression(X, y, unary_ops = character(0), n_populations = 3L,
                        population_size = 30L, generations = 8L,
                        target_loss = 0, seed = seed, n_threads = 2L)
  }
  expect_equal(fit(42L)$seed_used, 42)
  a <- fit(0L)
  b <- fit(0L)
  expect_true(a$seed_used >= 1 && a$seed_used < 2^53)
  expect_false(a$seed_used == b$seed_used)
  again <- fit(a$seed_used)
  expect_equal(again$seed_used, a$seed_used)
  expect_equal(again$expression, a$expression)
  expect_equal(again$loss, a$loss)
  expect_equal(again$n_evals, a$n_evals)
})
