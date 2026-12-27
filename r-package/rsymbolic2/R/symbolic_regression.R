# SPDX-License-Identifier: Apache-2.0
# Part of rsymbolic2, Copyright 2026 Toshihiro Iguchi.
# Defaults matched to PySR / SymbolicRegression.jl (Apache-2.0); see NOTICE.

#' Symbolic Regression
#'
#' Discover a mathematical expression that fits the data using genetic
#' programming with Levenberg-Marquardt constant optimisation.
#'
#' \code{symbolic_regression} is generic. The default method takes a feature
#' matrix \code{X} and target vector \code{y}; a \code{\link[stats]{formula}}
#' method takes \code{formula} and \code{data} and is the idiomatic R entry
#' point. The formula method only accepts \emph{bare variables} on the
#' right-hand side: transformations (\code{log(x)}, \code{I(x^2)}), interactions
#' (\code{a:b}, \code{a*b}), and factor predictors are rejected, because
#' discovering such structure is the job of the search itself. An intercept term
#' (the implicit \code{+1}, or an explicit \code{-1}/\code{+0} to drop it) has no
#' effect: no design matrix is built and the constant offset, if any, is found by
#' the search.
#'
#' @section Degenerate data:
#' Some datasets are legal but carry no information for the search to find. These
#' are not refused -- the run is well defined and the caller may know exactly what
#' they are doing -- but each raises a \code{\link[base]{warning}}, because the
#' result would otherwise look like an ordinary answer (\code{docs/80}):
#' \itemize{
#'   \item a constant \code{y} (zero variance, using the weighted variance when
#'     \code{weights} is given): every constant fits it perfectly, so no expression
#'     is better than any other and \code{r_squared} is undefined. A single-row
#'     dataset lands here by construction.
#'   \item a constant feature column: it cannot explain any variation in \code{y},
#'     so it only enlarges the search space.
#'   \item a \code{y} whose total sum of squares is not finite: the values are each
#'     finite, but the sum-of-squares loss computed from them overflows, so the
#'     reported \code{loss} and \code{r_squared} are meaningless. Rescaling
#'     \code{y} fixes it and costs nothing.
#' }
#' Data with no defensible reading is refused instead, naming the argument: an
#' \code{X} with no rows or no columns, an all-zero \code{weights} vector, a
#' non-finite value in \code{X} or \code{y}, and a non-numeric or factor input.
#'
#' @param X Numeric matrix of input features (rows = observations, columns =
#'   features). A numeric vector is treated as a single-column matrix; a logical
#'   matrix is read as \code{0}/\code{1}. Must have at least one row and one
#'   column, and must not contain \code{NA}, \code{NaN} or infinite values.
#'   Passing a \code{formula} as the first argument dispatches to the formula
#'   method.
#' @param y Numeric vector of target values; \code{length(y)} must equal
#'   \code{nrow(X)}, and it must not contain \code{NA}, \code{NaN} or infinite
#'   values. A constant \code{y} is accepted with a warning: it has zero
#'   variance, so no expression can explain it and \code{r_squared} is
#'   \code{NA} (see Degenerate data).
#' @param formula A two-sided formula such as \code{y ~ x1 + x2} or \code{y ~ .}
#'   naming the response and the predictor columns in \code{data}. Predictors
#'   must be bare variables (see Details).
#' @param data A data frame (or environment) in which to evaluate the variables
#'   referenced by \code{formula}.
#' @param ... For the generic and the formula method, further arguments (such as
#'   \code{population_size}, \code{seed}, \code{weights}) passed on to the default
#'   method; ignored by the default method itself.
#' @param population_size Number of candidate expressions kept in each island
#'   population (default 27, PySR \code{population_size}).
#' @param n_populations Number of independent island populations to evolve in
#'   parallel (default 31, PySR \code{populations}). Values greater than 1 enable
#'   OpenMP-parallel island evolution with periodic ring migration. When OpenMP is
#'   unavailable the islands still run but sequentially.
#' @param n_threads Number of OpenMP worker threads for the island-parallel
#'   search. \code{NULL} (default) uses every available core (the OpenMP default,
#'   overridable with the \code{OMP_NUM_THREADS} environment variable); a positive
#'   integer requests exactly that many. The team is capped internally at
#'   \code{n_populations} (islands are the only unit of parallelism). This is a pure
#'   wall-clock knob: the island model is bit-deterministic across thread counts, so
#'   \code{n_threads} changes only speed, never the result. Has no effect when the
#'   package was built without OpenMP. Note that more logical (hyper-threaded) cores
#'   finish sooner than restricting to physical cores, so the default is intentionally
#'   "use all cores", not "physical cores" (see \code{docs/37}).
#' @param generations Number of evolution generations (default 2800). One
#'   generation performs \code{population_size} tournament-and-replace mutation
#'   steps. The default reproduces PySR's per-population mutation budget: PySR runs
#'   \code{niterations = 100} iterations of \code{ncycles_per_iteration = 380}
#'   reg-evolution cycles, each cycle doing
#'   \code{ceil(population_size / tournament_size)} mutations and migrating once per
#'   iteration, so one iteration is \code{380 * ceil(27/15) = 760} mutations =
#'   \code{round(760/27) = 28} generations and the whole run is
#'   \code{100 * 28 = 2800} (see \code{docs/28} \eqn{C}).
#'
#'   Raising \code{generations} is the sanctioned opt-in accuracy lever: recovery
#'   scales with budget on trajectory-limited problems (measured at 5x budget on
#'   the Feynman set: newtons_grav 0 to 0.9, center_mass 0.3 to 0.8,
#'   boltzmann_dist 0.1 to 0.4, interference 0 to 0.27 structurally-verified
#'   recovery; some problems do not respond — see \code{docs/44} and
#'   \code{docs/47}). Compute cost grows linearly. The default stays at PySR
#'   parity.
#' @param tournament_size Tournament size for selection and replacement
#'   (default 15, PySR \code{tournament_selection_n}).
#' @param unary_ops Character vector of unary operators to allow.  Recognised
#'   values: \code{"neg"}, \code{"exp"}, \code{"log"}, \code{"sin"},
#'   \code{"cos"}, \code{"sqrt"}, \code{"tanh"}, \code{"abs"}, \code{"square"},
#'   \code{"inv"}, \code{"erf"}, \code{"sinh"}, \code{"cosh"}.  Default uses the
#'   first five; the rest must be added explicitly when needed.  Every name is one
#'   \code{SymbolicRegression.jl} also provides, so the identical operator set can
#'   be handed to PySR in a comparison.
#'   \code{"square"} computes \eqn{x^2} as a single node (cheaper than
#'   \code{pow} for the common quadratic case), and \code{"inv"} computes
#'   \eqn{1/x} as a single node (cheaper than \code{div} with a fitted
#'   numerator).  \code{"inv"} is unguarded like \code{"div"}: a zero argument
#'   yields a non-finite value and the candidate is rejected by the loss guard.
#'   \code{"sqrt"} and \code{"log"} are domain-guarded, matching
#'   \code{SymbolicRegression.jl}'s \code{safe_sqrt}/\code{safe_log}: outside
#'   their domain (\eqn{x < 0} and \eqn{x \le 0} respectively) they yield
#'   \code{NaN}, rejecting the candidate rather than substituting a finite
#'   value.  See \code{docs/69} and \code{docs/77}.
#'   \code{"erf"}, \code{"sinh"} and \code{"cosh"} cover physical-science motifs
#'   (diffusion and Maxwell-Boltzmann profiles; Butler-Volmer and double-layer
#'   forms) that the other operators cannot build, because each needs its argument
#'   twice.  \code{"sinh"}/\code{"cosh"} are unguarded like \code{"exp"}: a large
#'   argument overflows, which makes the candidate's loss infinite.  See
#'   \code{docs/62}.
#' @param binary_ops Character vector of binary operators.  Recognised values:
#'   \code{"add"}, \code{"sub"}, \code{"mul"}, \code{"div"}, \code{"pow"}.
#'   Default is \code{c("add","sub","mul")}.
#'   \code{"pow"} is domain-guarded, matching \code{SymbolicRegression.jl}'s
#'   \code{safe_pow}: where \eqn{x^y} is undefined (a negative base under a
#'   fractional exponent, or 0 to a negative power) it yields \code{NaN}, which
#'   makes the candidate's loss infinite, so it is never reported.  That is
#'   the purpose of the guard; it does not substitute a finite value.  See
#'   \code{docs/69} and \code{docs/77}.
#' @param max_depth Maximum tree depth for randomly generated expressions
#'   (default 30, PySR \code{maxdepth}, which defaults to \code{maxsize}).
#' @param max_nodes Soft upper bound on expression-tree size (default 30, PySR
#'   \code{maxsize}). Also sizes the adaptive-parsimony frequency histogram.
#' @param target_loss Early-stop threshold: search halts once the best
#'   training loss falls below this value (default \code{1e-10}).
#' @param early_stop_condition Additional early-stop loss threshold (PySR
#'   \code{early_stop_condition}, numeric form), default \code{0} (off). When
#'   positive, the search also stops once the best loss falls below it, so the
#'   effective threshold is \code{max(target_loss, early_stop_condition)}; a value
#'   larger than \code{target_loss} stops the run sooner at a looser fit. Only the
#'   numeric form is supported (not PySR's loss/complexity function form).
#' @param max_evals Maximum number of candidate evaluations before the search
#'   stops (PySR \code{max_evals}), default \code{0} (no limit). Counts forward-pass
#'   loss evaluations and the residual evaluations consumed by constant-optimisation
#'   fits, summed across islands. Enforced via a deterministic per-island fair share
#'   plus a global check at epoch boundaries, so unlike \code{timeout_seconds} a
#'   capped run is still reproducible across machines and thread counts; the cap is
#'   coarse and may overshoot by up to one generation per island.
#' @param model_selection Which Pareto-front member is reported as
#'   \code{recommended}/\code{best_index} (PySR \code{model_selection}): one of
#'   \code{"best"} (default), \code{"accuracy"}, or \code{"score"}. \code{"accuracy"}
#'   picks the lowest-loss (most complex) member; \code{"score"} the highest
#'   loss-drop-per-complexity "knee" over the whole front; \code{"best"} the same
#'   knee but only among members within 1.5x of the most accurate loss.
#' @param weights Optional numeric vector of per-point weights for a weighted
#'   least-squares fit (PySR \code{weights}); \code{NULL} (default) fits unweighted.
#'   When supplied, \code{length(weights)} must equal \code{length(y)} and the loss
#'   becomes the weighted SSE \eqn{\sum_i w_i (\hat y_i - y_i)^2}. Weights must be
#'   finite and non-negative, and at least one must be positive: an all-zero vector
#'   makes every candidate's loss identically \code{0}, so the search would report a
#'   perfect fit it never found, and is rejected.
#' @param batching Evaluate the evolution and constant-optimisation passes on a
#'   random subsample of \code{batch_size} rows per iteration instead of the full
#'   dataset (PySR \code{batching}; default \code{FALSE}). This is the lever for
#'   large row counts: each candidate evaluation costs \eqn{O(\code{batch\_size})}
#'   rather than \eqn{O(\code{nrow(X)})}. The hall of fame, early-stop test and the
#'   reported result are \strong{always} computed on the full dataset, so batching
#'   changes only which candidates are explored, never the accuracy attributed to a
#'   returned model. Rows are sampled with replacement and re-sampled each iteration.
#'   For most problems fewer than ~10,000 rows are enough without batching; above
#'   that, an unbatched call emits an advisory \code{message()} pointing here.
#'   The message changes nothing about the search and
#'   \code{\link[base]{suppressMessages}} silences it.
#' @param batch_size Number of rows sampled per iteration when \code{batching} is
#'   \code{TRUE} (PySR \code{batch_size}; default 50). Must be a positive integer;
#'   values larger than \code{nrow(X)} are clamped to \code{nrow(X)}. Ignored when
#'   \code{batching} is \code{FALSE}.
#' @param warmup_maxsize_by Fraction of the run over which the maximum expression
#'   size grows linearly from 3 up to \code{max_nodes}, then stays there (PySR
#'   \code{warmup_maxsize_by}). Default \code{0} disables the ramp, so the size cap
#'   is \code{max_nodes} throughout (PySR's default). A value such as \code{0.5}
#'   reaches \code{max_nodes} halfway through the run; this biases the early search
#'   toward small expressions. Must be a single finite number \code{>= 0}. Only the
#'   mutation/crossover size cap ramps; the initial population is still drawn at
#'   \code{max_nodes}.
#' @param X_units Optional character vector of units, one per column of \code{X},
#'   enabling dimensional analysis (PySR \code{X_units}). Each entry is a
#'   DynamicQuantities-style unit string such as \code{"m/s^2"}, \code{"kg"}, or
#'   \code{"1"} (dimensionless). SI base units, common derived units (N, J, W, Pa,
#'   C, V, Ohm, T, Hz, ...), decimal prefixes and \code{* / ^ ( )} are supported.
#'   \code{NULL} (default) disables dimensional analysis, leaving the search
#'   identical to the PySR default.
#' @param y_units Optional single unit string for the target \code{y} (PySR
#'   \code{y_units}). Requires \code{X_units}. When given, expressions whose output
#'   dimension differs from \code{y_units} are penalised. \code{NULL} (default)
#'   leaves the output dimension unconstrained.
#' @param dimensional_constraint_penalty Penalty added to the loss of an expression
#'   that violates the declared units (PySR \code{dimensional_constraint_penalty}).
#'   \code{NULL} (default) uses PySR's effective default of \code{1000}. Inert
#'   unless \code{X_units}/\code{y_units} are set.
#' @param dimensionless_constants_only If \code{TRUE}, fitted constants are treated
#'   as dimensionless during dimensional analysis instead of adopting whatever
#'   dimension keeps the expression consistent (PySR
#'   \code{dimensionless_constants_only}). Default \code{FALSE}.
#' @param macro_ops Optional named character vector of \strong{macro operators}:
#'   single-argument expression templates built from the primitive operators, e.g.
#'   \code{c(gauss = "exp(neg(square(x)))")}. The body is written in infix over the
#'   argument \code{x} and is \emph{expanded} into the expression whenever a growth
#'   mutation creates a unary node, so the engine's node set stays closed
#'   (\code{docs/57}). Consequences: complexity is counted after expansion (a
#'   4-node macro costs 4 nodes), results print the expanded primitive form, and
#'   numeric literals in a body become ordinary tunable constants seeded at that
#'   value. Default \code{NULL} (off); with no macros the search is bit-identical
#'   to the PySR-parity default. rsymbolic2 has no runtime language, so macro
#'   bodies are the supported form of a user-defined operator; arbitrary functions
#'   are not.
#' @param eval_cache Enable an opt-in duplicate-evaluation cache (default
#'   \code{FALSE}). Implementation-only memoisation: each island keeps a small
#'   fixed-size table of recently evaluated expression trees and reuses the stored
#'   loss when an evaluation-identical tree recurs, instead of re-evaluating it.
#'   Results are \strong{bit-identical} with the cache on or off (a cache hit is
#'   charged to \code{n_evals}/\code{eval_counts} exactly like a real evaluation,
#'   so even \code{max_evals}-budgeted runs are unchanged) — this is a speed knob,
#'   never a search setting, and does not affect PySR parity. Ignored when
#'   \code{batching = TRUE} (each iteration's random subsample makes cached losses
#'   unreusable). The \code{cache_hits}/\code{cache_misses} entries of
#'   \code{eval_counts} report its effectiveness.
#' @param linear_scaling Enable Keijzer (2003) linear scaling (default
#'   \code{FALSE}). An opt-in high-accuracy option that \emph{deliberately diverges
#'   from PySR} (which has no such mechanism): every candidate is scored by the sum
#'   of squared errors of its best affine transform \eqn{a f(x) + b}, with the slope
#'   \eqn{a} and intercept \eqn{b} solved in closed form (the weighted least squares
#'   of \code{y} on the candidate's predictions), so the search only has to discover
#'   the \emph{shape} of the target, never its scale or offset. The fitted \eqn{a}
#'   and \eqn{b} are materialised into every returned expression as
#'   \code{((f * a) + b)} — skipped when they equal the identity to numerical
#'   precision — so \code{expression}, \code{loss}, \code{complexity} and
#'   \code{predict()} stay self-consistent; the wrap may push a returned expression
#'   up to 4 nodes past \code{max_nodes}. Not compatible with dimensional analysis
#'   (\code{X_units}/\code{y_units}). The default \code{FALSE} keeps the search at
#'   exact PySR parity.
#' @param strong_simplify Enable search-time strong simplification (default
#'   \code{FALSE}). An opt-in high-accuracy option (the project's second layer):
#'   it deliberately diverges from PySR, which has no such mechanism, but is
#'   \code{FALSE} by default so the search stays at exact PySR-parity behaviour.
#'   When enabled, applies \code{docs/54}'s display simplifier to candidates
#'   during the search itself (not just for display) under a small deterministic
#'   budget, and adopts the simplified form only when it is strictly smaller
#'   \emph{and} stays within the search's enabled operator set (e.g. a
#'   simplification that introduces \code{neg}, \code{square}, or \code{abs} is
#'   rejected unless that operator is already enabled, so simplification never
#'   grows the effective search space). See \code{docs/55} for the accuracy
#'   evidence backing this option.
#' @param simplify Algebraically simplify fitted candidates (default
#'   \code{TRUE}).
#' @param crossover_probability Probability of subtree crossover vs. mutation
#'   per evolution step (default 0.0259, PySR \code{crossover_probability}).
#' @param seed Whole-number random seed for reproducibility, in
#'   \eqn{[0, 2^{53}]}; 0 (the default) draws a fresh non-deterministic seed, like
#'   PySR's \code{random_state = None}; the seed actually used is returned as
#'   \code{seed_used}, and passing it back reproduces the run. NA, negative,
#'   fractional or larger values are rejected.
#' @param parsimony Complexity penalty added to the selection cost.
#'   Selection cost = \code{loss / y_norm + parsimony * complexity}, where
#'   \code{y_norm = sum((y - mean(y))^2)} (the NMSE denominator). This makes
#'   the penalty scale-stable across problems of different y-variance, so a
#'   given \code{parsimony} value transfers across datasets. Default \strong{0.0}
#'   to match PySR's \code{parsimony} default (\code{docs/28}): the
#'   frequency-adaptive term (\code{adaptive_parsimony_scaling}) carries the size
#'   pressure instead, so this fixed linear penalty is off. Positive values penalise
#'   large expressions in tournament selection and migration, which reduces
#'   bloat without changing the HallOfFame Pareto archive (which is still keyed
#'   on raw loss vs. complexity).
#' @param adaptive_parsimony_scaling Strength of frequency-based adaptive
#'   parsimony, borrowed from PySR / SymbolicRegression.jl (default \strong{1040},
#'   PySR's installed default; \code{0} disables it).
#'   When positive, tournament selection multiplies each candidate's base cost by
#'   \code{exp(adaptive_parsimony_scaling * f)}, where \code{f} is the normalised
#'   frequency of that candidate's complexity in a running histogram shared by all
#'   islands and updated once per iteration.
#'   This penalises \emph{over-represented} complexities rather than \emph{large}
#'   ones, so when the population piles up at a single size that size is pushed
#'   back. It is a self-balancing diversity pressure that counters the premature
#'   collapse the fixed-scalar \code{parsimony} causes on low-variance targets
#'   (see \code{docs/23}, \code{docs/24}). The cost factor matches
#'   SymbolicRegression.jl: \code{member.cost * exp(scaling * f)} with \code{f} the
#'   normalised frequency (sums to 1 over the \code{maxsize} bins). rsymbolic2 now
#'   matches PySR: ON at \strong{1040} with the histogram sized exactly by
#'   \code{maxsize} (= \code{max_nodes}), so the value transfers directly (see
#'   \code{docs/28}). The HallOfFame Pareto archive is unaffected (still keyed on
#'   raw loss).
#' @param optimize_probability Probability that a newly produced child
#'   expression has its constants refined by the Levenberg-Marquardt optimizer
#'   (default 0.14, PySR \code{optimize_probability}). Values less than 1 make
#'   constant optimization a probabilistic event, trading some fit quality for
#'   substantially faster generation on large or constant-heavy trees (cf. PySR
#'   \code{weight_optimize}). Children that skip optimization are still evaluated
#'   with their inherited constants and remain valid candidates for selection.
#'   Use \code{1.0} to optimize every child.
#' @param tournament_selection_p Probabilistic tournament strength (default 0.982,
#'   PySR's installed default). In each parent selection the rank-\eqn{r} best of the
#'   \code{tournament_size} sampled candidates is chosen with probability
#'   \eqn{p(1-p)^r}, so a slightly worse parent is occasionally taken to maintain
#'   diversity. \code{1.0} reproduces a deterministic best-of-k tournament.
#' @param should_optimize_constants Re-optimise the constants of every
#'   hall-of-fame member after each epoch (default \code{TRUE}, matching PySR's
#'   \code{should_optimize_constants}). Because \code{optimize_probability} < 1 lets
#'   most candidates enter the archive with un-tuned constants, this polish can push a
#'   structurally-correct near-miss below the recovery threshold.
#' @param fraction_replaced_hof Hall-of-fame migration fraction (default 0.0614,
#'   PySR's installed default). After each epoch the global elite archive is reinjected into every
#'   island population, replacing \code{round(fraction_replaced_hof * population_size)}
#'   of the worst members when the elite is better. \code{0} disables it.
#' @param mutation_weights Optional named numeric vector overriding the relative
#'   mutation-kind weights (defaults match PySR's \code{MutationWeights}). Recognised
#'   names: \code{mutate_constant}, \code{mutate_operator}, \code{swap_operands},
#'   \code{rotate_tree}, \code{add_node}, \code{insert_node}, \code{delete_node},
#'   \code{do_nothing}, \code{simplify}, \code{randomize}. Absent names keep their
#'   defaults; e.g. \code{c(rotate_tree = 0)} disables tree rotation only.
#' @param timeout_seconds Wall-clock time limit in seconds (default 0 = no
#'   limit). When positive, the search stops after approximately this many
#'   seconds and returns the best expression found so far. \strong{Note:} a run
#'   that hits the timeout is not reproducible across machines; only runs that
#'   complete within the budget are bit-reproducible for a fixed seed.
#' @param verbosity Integer verbosity level. Default 1 matches PySR's default
#'   (\code{verbosity=1}), printing one diagnostic line per epoch on stderr
#'   showing elapsed time, best loss, and population shape (median/max tree size
#'   and constant count); set to 0 for a silent run. \strong{Note:} the line is
#'   emitted from the C++ core via \code{stderr}, so it cannot be captured with
#'   R's \code{sink()}/\code{capture.output()}; redirect the process \code{stderr}
#'   at launch to log it. The rendering (a compact one-liner) differs from PySR's
#'   live table; only the on/off default is matched.
#'
#' @param keep_data Retain the training data on the returned object (default
#'   \code{TRUE}), storing the coerced numeric feature matrix as \code{X} and the
#'   response as \code{y}. This is what lets \code{\link[stats]{fitted}},
#'   \code{\link[stats]{residuals}}, \code{\link{predict.rsymbolic2}} with no
#'   \code{newdata}, and \code{\link{plot.rsymbolic2}} with no data work on the result
#'   -- the same reason \code{\link[stats]{lm}} keeps its model frame by default. Set
#'   \code{FALSE} for very large inputs, or when the object is to be serialised without
#'   the data; those four entry points then raise an error telling the caller to re-fit
#'   or to pass the data explicitly. The search itself is unaffected either way.
#' @return A list of class \code{"rsymbolic2"} with elements:
#'   \describe{
#'     \item{expression}{Best expression found, as an infix string.}
#'     \item{loss}{Training loss (sum of squared residuals) of the best
#'       expression.}
#'     \item{complexity}{Number of nodes in the expression tree.}
#'     \item{recommended}{Recommended expression chosen from the Pareto front
#'       according to \code{model_selection} (default \code{"best"}: the
#'       accuracy/complexity "knee").}
#'     \item{best_index}{Row of \code{pareto_front} the recommendation came from
#'       (1-based); \code{NA} if the front is empty.}
#'     \item{pareto_front}{Data frame of non-dominated trade-offs from the
#'       accuracy-vs-complexity Pareto front, with columns \code{complexity},
#'       \code{loss}, \code{score} (log-loss drop per unit of added complexity,
#'       the value \code{model_selection} ranks by; \code{0} for the simplest
#'       member), \code{expression}, \code{latex} (display-only LaTeX
#'       rendering; see \code{\link{to_latex.rsymbolic2}}) and \code{sympy}
#'       (display-only Python source that SymPy's \code{sympify()} parses; see
#'       \code{\link{to_sympy.rsymbolic2}}). \code{expression_simplified},
#'       \code{latex_simplified} and \code{sympy_simplified} are the same three
#'       renderings of the display-simplified form (docs/52).
#'       \code{expression_exact} is \code{expression} with constants at full
#'       precision, the form \code{\link{predict.rsymbolic2}} evaluates.}
#'     \item{expression_exact, recommended_exact}{\code{expression} and
#'       \code{recommended} with constants printed to 17 significant digits, so
#'       that they reproduce the fitted doubles exactly. The shorter strings are for
#'       display; prediction uses these.}
#'     \item{n_obs}{Number of training observations (rows of \code{X}).}
#'     \item{sst}{Total sum of squares of \code{y} about its (weighted) mean on
#'       the training data; basis for the \code{r_squared} column reported by
#'       \code{\link{summary.rsymbolic2}}.}
#'     \item{n_evals}{Total number of candidate evaluations spent by the search,
#'       in \code{max_evals} units: forward-pass loss evaluations plus the
#'       residual evaluations consumed by constant-optimisation fits, summed
#'       across islands. Deterministic for a fixed seed. Reported as a double
#'       (R has no native 64-bit integer).}
#'     \item{seed_used}{The seed the search actually ran with: \code{seed} when
#'       nonzero, otherwise the nonzero value drawn from OS entropy. Pass it as
#'       \code{seed} to reproduce the run. A double (exact, below \eqn{2^{53}}).}
#'     \item{eval_counts}{Named numeric vector breaking \code{n_evals} down:
#'       \code{forward} (forward-pass loss evaluations), \code{lm_resid}
#'       (Levenberg-Marquardt residual evaluations; \code{forward + lm_resid ==
#'       n_evals}), \code{lm_jac} (LM Jacobian builds, reported for
#'       accounting only — never charged to \code{n_evals} or the
#'       \code{max_evals} budget), \code{cache_hits}/\code{cache_misses}
#'       (duplicate-evaluation cache statistics; both \code{0} unless
#'       \code{eval_cache = TRUE}. A hit is still counted in \code{forward},
#'       so \code{cache_hits + cache_misses} is the number of forward passes
#'       routed through the cache, not extra work), and
#'       \code{strong_simplify_attempts}/\code{strong_simplify_adopted}
#'       (search-time strong-simplification statistics; both \code{0} unless
#'       \code{strong_simplify = TRUE}. \code{strong_simplify_adopted} is
#'       always \code{<= strong_simplify_attempts}: attempts count every
#'       candidate the simplifier was tried on, adopted counts how many passed
#'       both adoption gates).}
#'     \item{n_features}{Number of input features (columns of \code{X}) used
#'       during fitting; required by \code{\link{predict.rsymbolic2}}.}
#'     \item{feature_names}{Column names of \code{X}, or \code{NULL} when \code{X}
#'       has none. Display-only metadata used by \code{print}/\code{summary} to
#'       show an \code{x0 = name} legend; the fitted expression strings stay
#'       0-based (\code{x0, x1, ...}) and prediction is unaffected.}
#'     \item{X, y}{The training data, present only when \code{keep_data = TRUE}
#'       (the default). \code{X} is the coerced numeric matrix the search saw, not
#'       the caller's data frame.}
#'   }
#'
#' @seealso The methods that work on the returned fit:
#'   \code{\link{predict.rsymbolic2}} (and \code{\link{fitted.rsymbolic2}} /
#'   \code{\link{residuals.rsymbolic2}} for the training data kept by
#'   \code{keep_data}), \code{\link{print.rsymbolic2}},
#'   \code{\link{summary.rsymbolic2}}, \code{\link{as.data.frame.rsymbolic2}},
#'   \code{\link{plot.rsymbolic2}}, and \code{\link{to_latex.rsymbolic2}} /
#'   \code{\link{to_sympy.rsymbolic2}} for display-only renderings.
#'
#' @examples
#' # Single-variable linear: y = 2.5*x + 1.7
#' # (n_threads = 2 keeps the example within CRAN's two-core policy; it affects
#' # speed only -- the island model is bit-deterministic across thread counts.)
#' X <- matrix(seq(-5, 5, length.out = 20), ncol = 1)
#' y <- 2.5 * X[, 1] + 1.7
#' res <- symbolic_regression(X, y, unary_ops = character(0),
#'                            population_size = 200L, generations = 40L,
#'                            seed = 42L, n_threads = 2L)
#' cat(res$expression, "\n")
#'
#' # Same fit through the formula interface
#' df <- data.frame(z = X[, 1], y = y)
#' res2 <- symbolic_regression(y ~ z, data = df, unary_ops = character(0),
#'                             population_size = 200L, generations = 40L,
#'                             seed = 42L, n_threads = 2L)
#' cat(res2$expression, "\n")
#'
#' @export
symbolic_regression <- function(X, ...) {
    UseMethod("symbolic_regression")
}

# Row count above which an unbatched run is worth warning about. Not a limit and not
# a measured cliff: it is the figure the batching documentation already names ("for
# most problems fewer than ~10,000 rows are enough without batching"), kept in one
# place so the prose and the message cannot drift apart.
LARGE_DATA_ROWS <- 10000L

# Warn about the three exact, checkable degeneracies a dataset can carry (docs/80). No
# invented thresholds: each condition is either true or false of the data, and each one makes
# a specific reported number meaningless.
#
# `weights` is the already-validated vector (length 0 = unweighted), so the weighted mean and
# SST below use the same formula compute_y_norm() uses in the core -- a dataset that is
# constant under the core's own weighting is the one worth naming.
check_degenerate_data <- function(X, y, weights) {
    w    <- if (length(weights) == length(y)) weights else rep(1, length(y))
    sw   <- sum(w)
    mu   <- sum(w * y) / sw
    sst  <- sum(w * (y - mu)^2)

    if (!is.finite(sst)) {
        # The data itself is finite (checked above) but its squares are not, so the SSE loss
        # and every figure derived from it (R^2, score) overflow. Rescaling y is the fix, and
        # it costs the user nothing: symbolic regression is not scale-bound.
        warning("y's scale overflows the sum-of-squares loss (its total sum of squares is ",
                "not finite), so the reported loss and R-squared are meaningless. ",
                "Rescale y (for example y / max(abs(y))) before fitting.", call. = FALSE)
    } else if (sst <= 0) {
        # Zero variance: every constant fits perfectly, so no expression is better than any
        # other and R^2 (1 - loss/sst) is undefined -- which is why summary() prints NA for
        # it. This says why. A single-row dataset lands here too, by construction.
        warning("y is constant (zero variance), so no expression can explain it and ",
                "R-squared is undefined. The search will return an arbitrary constant.",
                call. = FALSE)
    }

    # A constant feature cannot explain any variation in y, so it only enlarges the search
    # space. Named as "x0 (colname)" because the fitted expression strings are 0-based.
    const <- which(vapply(seq_len(ncol(X)),
                          function(j) all(X[, j] == X[1L, j]), logical(1)))
    if (length(const) > 0L) {
        nm <- colnames(X)
        lab <- paste0("x", const - 1L,
                      if (!is.null(nm)) paste0(" (", nm[const], ")") else "")
        warning(if (length(const) == 1L) "feature " else "features ",
                paste(lab, collapse = ", "),
                if (length(const) == 1L) " is constant" else " are constant",
                " and cannot explain any variation in y; dropping ",
                if (length(const) == 1L) "that column " else "those columns ",
                "shrinks the search space.", call. = FALSE)
    }
    invisible(NULL)
}

#' @rdname symbolic_regression
#' @export
symbolic_regression.default <- function(
    X,
    y,
    population_size       = 27L,
    n_populations         = 31L,
    n_threads             = NULL,
    generations           = 2800L,
    tournament_size       = 15L,
    unary_ops             = c("neg", "exp", "log", "sin", "cos"),
    binary_ops            = c("add", "sub", "mul"),
    max_depth             = 30L,
    max_nodes             = 30L,
    target_loss           = 1e-10,
    simplify              = TRUE,
    crossover_probability = 0.0259,
    seed                  = 0L,
    parsimony             = 0.0,
    adaptive_parsimony_scaling = 1040.0,
    optimize_probability  = 0.14,
    tournament_selection_p     = 0.982,
    should_optimize_constants  = TRUE,
    fraction_replaced_hof      = 0.0614,
    mutation_weights      = NULL,
    early_stop_condition  = 0,
    max_evals             = 0,
    model_selection       = c("best", "accuracy", "score"),
    weights               = NULL,
    batching              = FALSE,
    batch_size            = 50L,
    warmup_maxsize_by     = 0.0,
    eval_cache            = FALSE,
    linear_scaling        = FALSE,
    strong_simplify       = FALSE,
    X_units               = NULL,
    y_units               = NULL,
    dimensional_constraint_penalty = NULL,
    dimensionless_constants_only   = FALSE,
    macro_ops             = NULL,
    timeout_seconds       = 0,
    verbosity             = 1L,
    keep_data             = TRUE,
    ...
) {
    # Name the offending columns BEFORE as.matrix() collapses a mixed data frame to a
    # character matrix, after which every column looks equally non-numeric and the message
    # can only say "X must be numeric" (docs/81 P3). The formula method has named its
    # columns all along; this closes the gap for the matrix spelling.
    if (is.data.frame(X)) {
        nonnum <- !vapply(X, function(col) is.numeric(col) || is.logical(col), logical(1))
        if (any(nonnum))
            stop("X must be numeric; non-numeric column(s): ",
                 paste(names(X)[nonnum], collapse = ", "),
                 ". rsymbolic2 discovers transformations itself and does not dummy-code ",
                 "categorical inputs, because that would enlarge the search space with ",
                 "columns you did not choose. Encode them explicitly first, e.g. ",
                 "model.matrix(~ f - 1, data)[, -1].", call. = FALSE)
    }

    X <- as.matrix(X)
    # A logical matrix is legitimate data -- a 0/1 indicator column -- but is.numeric() is
    # FALSE for it, so the character guard below rejected it too. It only ever fired on a
    # PURELY logical X: as.matrix() on a data frame mixing a logical column with a numeric
    # one promotes to numeric, so the same column was accepted or refused depending on what
    # sat next to it. Python has always accepted it (np.asarray(..., dtype=float)).
    # Promoting here makes the two interfaces and the two R spellings agree (docs/80).
    if (is.logical(X)) storage.mode(X) <- "double"
    # Reject a factor y BEFORE coercing. as.numeric() on a factor returns its level
    # CODES, not the values it displays, so factor(c(100, 20, 3)) would train on
    # c(1, 2, 3) — a wrong answer with no error anywhere. X is already protected by
    # the is.numeric() check below (as.matrix on a data.frame with a factor column
    # yields a character matrix), so this closes the same hole on the response.
    if (is.factor(y))
        stop("y must be numeric; a factor's as.numeric() gives level codes, not values. ",
             "Use as.numeric(as.character(y)) if the levels are numbers.")
    # A character (or other non-numeric) y would be coerced to NA with only a warning, or
    # silently parsed if it happens to look numeric; reject it by name instead.
    if (!(is.numeric(y) || is.logical(y)))
        stop("y must be numeric; got ", paste(class(y), collapse = "/"), ".",
             call. = FALSE)
    y <- as.numeric(y)

    if (nrow(X) == 0L) stop("X must have at least one row")
    # No feature columns means there is no function of X to discover: the search can only
    # ever return a constant, which it did -- silently, as expression "1" (docs/80). The
    # C++ bridge guards this too; checking here is what names the argument.
    if (ncol(X) == 0L) stop("X must have at least one column")
    if (nrow(X) != length(y)) stop("nrow(X) must equal length(y)")
    if (!is.numeric(X))
        stop("X must be numeric. rsymbolic2 discovers transformations itself and does ",
             "not dummy-code categorical inputs; encode them explicitly first, e.g. ",
             "model.matrix(~ f - 1, data)[, -1].", call. = FALSE)

    # NA/NaN/Inf in the data are rejected rather than carried into the search. The core
    # maps a non-finite prediction to an infinite loss per candidate, so a single bad
    # point does not stop the run — it quietly makes the result meaningless, and the
    # reported loss can still look ordinary (an NA in X gave a plausible-looking finite
    # loss and a nonsense expression). `weights` has been checked this way all along;
    # this is the same check on the data it weights (docs/74).
    #
    # There is deliberately no `na.action`: dropping rows is a decision worth making
    # visibly, and na.exclude's padded-prediction semantics are not worth the maintenance.
    # So the message says how to do it instead (docs/81 P3).
    if (anyNA(X) || !all(is.finite(X)))
        stop("X must not contain NA, NaN or infinite values. Drop the incomplete rows ",
             "first, keeping y aligned -- for example ok <- stats::complete.cases(X) & ",
             "is.finite(y); X[ok, , drop = FALSE] and y[ok], or na.omit(data) before ",
             "splitting.", call. = FALSE)
    if (anyNA(y) || !all(is.finite(y)))
        stop("y must not contain NA, NaN or infinite values. Drop the incomplete rows ",
             "first, keeping X aligned -- for example ok <- is.finite(y); ",
             "X[ok, , drop = FALSE] and y[ok].", call. = FALSE)

    # Count-like arguments must be positive integers. Each is cast to an unsigned type in
    # the C++ core, so a negative value wraps to an enormous count; population_size = -1
    # then aborted the whole R session from inside the OpenMP region (docs/74). The C++
    # binding guards these too; checking here is what makes the message useful.
    check_positive_int <- function(value, name) {
        v <- check_whole(value, name)
        if (is.na(v) || v < 1)
            stop(name, " must be a positive integer")
        as.integer(v)
    }
    # A count must be a whole number: 2.7 is rejected rather than truncated to 2.
    check_whole <- function(value, name) {
        if (!is.numeric(value) || length(value) != 1L || is.na(value) ||
            !is.finite(value) || value != floor(value) || abs(value) > .Machine$integer.max)
            stop(name, " must be a positive integer")
        as.numeric(value)
    }
    # NA/NaN is never a valid setting: as.double(NA) reaches the core as a NaN that
    # compares false against every bound, so a bad option would run silently.
    check_number <- function(value, name, lower = -Inf, upper = Inf, finite = TRUE) {
        if (!is.numeric(value) || length(value) != 1L || is.na(value) ||
            (finite && !is.finite(value)) || value < lower || value > upper) {
            what <- if (is.finite(lower) && is.finite(upper)) {
                sprintf("a single number in [%g, %g]", lower, upper)
            } else if (is.finite(lower)) {
                sprintf("a single finite number >= %g", lower)
            } else {
                "a single finite number"
            }
            stop(name, " must be ", what)
        }
        as.numeric(value)
    }
    check_flag <- function(value, name) {
        if (!is.logical(value) || length(value) != 1L || is.na(value))
            stop(name, " must be TRUE or FALSE")
        value
    }
    check_number(crossover_probability, "crossover_probability", 0, 1)
    check_number(optimize_probability,  "optimize_probability",  0, 1)
    check_number(tournament_selection_p, "tournament_selection_p", 0, 1)
    check_number(fraction_replaced_hof, "fraction_replaced_hof", 0, 1)
    check_number(parsimony, "parsimony")
    check_number(adaptive_parsimony_scaling, "adaptive_parsimony_scaling")
    check_number(target_loss, "target_loss", finite = FALSE)
    check_number(early_stop_condition, "early_stop_condition", finite = FALSE)
    check_number(timeout_seconds, "timeout_seconds", 0)
    check_number(max_evals, "max_evals", 0)
    simplify                   <- check_flag(simplify, "simplify")
    should_optimize_constants  <- check_flag(should_optimize_constants, "should_optimize_constants")
    check_flag(batching, "batching")
    check_flag(eval_cache, "eval_cache")
    check_flag(linear_scaling, "linear_scaling")
    check_flag(strong_simplify, "strong_simplify")
    check_flag(dimensionless_constants_only, "dimensionless_constants_only")
    check_flag(keep_data, "keep_data")
    verbosity <- as.integer(check_number(verbosity, "verbosity"))
    # seed reaches static_cast<std::uint64_t>(seed) in the bridge; NA, negative, fractional
    # and beyond-2^53 values are undefined or lossy there. 0 keeps its meaning (see docs).
    if (!is.numeric(seed) || length(seed) != 1L || is.na(seed) || !is.finite(seed) ||
        seed < 0 || seed != floor(seed) || seed > 2^53)
        stop("seed must be a single whole number between 0 and 2^53")
    if (!is.null(mutation_weights) &&
        (!is.numeric(mutation_weights) || anyNA(mutation_weights) ||
         any(!is.finite(mutation_weights)) || any(mutation_weights < 0)))
        stop("mutation_weights must be finite, non-negative numbers")
    population_size <- check_positive_int(population_size, "population_size")
    generations     <- check_positive_int(generations,     "generations")
    tournament_size <- check_positive_int(tournament_size, "tournament_size")
    max_depth       <- check_positive_int(max_depth,       "max_depth")
    max_nodes       <- check_positive_int(max_nodes,       "max_nodes")
    n_populations   <- check_positive_int(n_populations,   "n_populations")

    model_selection <- match.arg(model_selection)

    # PySR batching controls. batch_size must be a positive integer; PySR caps it at the
    # number of rows internally, so larger values are harmless (the core clamps to nrow(X)).
    batching <- isTRUE(batching)
    batch_size <- check_positive_int(batch_size, "batch_size")

    # Advisory only. Every candidate evaluation is O(nrow(X)) and the default budget
    # spends millions of them, so a large table turns a seconds-long run into an
    # hours-long one with nothing on screen to say why. batching is the lever, and it
    # is off by default because PySR's is (parity is not ours to trade) — so the next
    # best thing is to say so. Emitting a message changes no setting and no result;
    # suppressMessages() silences it.
    if (!batching && nrow(X) > LARGE_DATA_ROWS)
        message("rsymbolic2: fitting ", nrow(X), " rows. Every candidate evaluation ",
                "is O(rows), so this run may take a long time. Consider ",
                "batching = TRUE (evaluates the search on ", batch_size,
                " rows per iteration; the reported result is still computed on all ",
                "rows), a smaller subsample, or timeout_seconds.")

    # Opt-in duplicate-evaluation cache (implementation-only; results are bit-identical
    # on/off and the core ignores it when batching is TRUE).
    eval_cache <- isTRUE(eval_cache)

    # Opt-in Keijzer-2003 linear scaling (behaviour-changing high-accuracy option;
    # default FALSE keeps the search at exact PySR parity). Its units incompatibility
    # is checked after the X_units/y_units block below.
    linear_scaling <- isTRUE(linear_scaling)

    # Opt-in search-time strong simplification (behaviour-changing high-accuracy
    # option; default FALSE keeps the search at exact PySR parity). See docs/55.
    strong_simplify <- isTRUE(strong_simplify)

    # PySR warmup_maxsize_by: fraction (>= 0) of the run over which the size cap ramps from
    # 3 up to max_nodes. 0 (default) disables the ramp (fixed maxsize, PySR default).
    warmup_maxsize_by <- as.numeric(warmup_maxsize_by)
    if (length(warmup_maxsize_by) != 1L || is.na(warmup_maxsize_by) ||
        !is.finite(warmup_maxsize_by) || warmup_maxsize_by < 0)
        stop("warmup_maxsize_by must be a single finite number >= 0")

    # OpenMP team size. NULL (default) => 0 = auto (all cores, honouring OMP_NUM_THREADS);
    # a positive integer caps the worker threads. The core caps it at n_populations.
    if (is.null(n_threads)) {
        n_threads <- 0L
    } else {
        n_threads <- tryCatch(check_positive_int(n_threads, "n_threads"),
                              error = function(e)
                                  stop("n_threads must be NULL or a positive integer",
                                       call. = FALSE))
    }

    # Optional per-point weights; NULL => unweighted (passed as a length-0 vector).
    if (is.null(weights)) {
        weights <- numeric(0)
    } else {
        weights <- as.numeric(weights)
        if (length(weights) != length(y))
            stop("weights must have the same length as y")
        if (any(!is.finite(weights)) || any(weights < 0))
            stop("weights must be non-negative and finite")
        # Non-negative and finite was not enough: with every weight zero the weighted SSE is
        # identically 0, so every candidate ties at a perfect loss and the returned
        # expression is whichever one the tournament happened to hold. "loss = 0" is the
        # most confidence-inspiring number this API prints, and there it means the opposite
        # (docs/80).
        if (sum(weights) <= 0)
            stop("weights must not be all zero; their sum must be positive")
    }

    # Degeneracies: legal datasets the search runs on happily and returns a plausible result
    # for, but about which it cannot say anything. Warnings, not errors -- the run is
    # well-defined and a wide table with a constant column is ordinary -- but nothing else on
    # screen says the answer does not mean what it looks like. Kept as warning() rather than
    # message() to separate them from the large-data advisory below, which suggests a faster
    # way to do what was asked rather than doubting the answer (docs/80).
    check_degenerate_data(X, y, weights)

    # Opt-in dimensional analysis (PySR X_units / y_units / dimensional_constraint_penalty /
    # dimensionless_constants_only; docs/46). All default-off: with X_units = NULL the search
    # is unchanged. Units are strings parsed by the C++ core (DynamicQuantities-style).
    if (is.null(X_units)) {
        X_units <- character(0)
    } else {
        X_units <- as.character(X_units)
        if (length(X_units) != ncol(X))
            stop("X_units must have length ncol(X) (= ", ncol(X), "); got ", length(X_units))
    }
    if (is.null(y_units)) {
        y_units <- ""
    } else {
        y_units <- as.character(y_units)
        if (length(y_units) != 1L)
            stop("y_units must be a single unit string")
        if (length(X_units) == 0L)
            stop("y_units requires X_units to be specified")
    }
    dimensionless_constants_only <- isTRUE(dimensionless_constants_only)
    # linear_scaling refits (and materialises) a free affine transform of every
    # candidate, which has no defined dimensional semantics; the combination is
    # rejected here (bindings own validation; the core never sees it).
    if (linear_scaling && (length(X_units) > 0L || nzchar(y_units)))
        stop("linear scaling is not supported with dimensional analysis (X_units/y_units)")
    # PySR's signature default None maps to an effective penalty of 1000.0.
    if (is.null(dimensional_constraint_penalty)) {
        dimensional_constraint_penalty <- 1000.0
    } else {
        dimensional_constraint_penalty <- as.numeric(dimensional_constraint_penalty)
        if (length(dimensional_constraint_penalty) != 1L ||
            is.na(dimensional_constraint_penalty) ||
            !is.finite(dimensional_constraint_penalty) ||
            dimensional_constraint_penalty < 0)
            stop("dimensional_constraint_penalty must be a single finite number >= 0")
    }

    # The C++ bridge takes a named numeric vector; NULL means "use PySR defaults".
    if (is.null(mutation_weights)) {
        mutation_weights <- stats::setNames(numeric(0), character(0))
    } else if (is.null(names(mutation_weights)) ||
               any(names(mutation_weights) == "")) {
        stop("mutation_weights must be a named numeric vector")
    }

    # Macro operators: a named character vector, split into two parallel vectors for the
    # bridge. The C++ side parses and validates the bodies (one shared parser for every
    # interface), so a bad body raises the same message here as in Python.
    if (is.null(macro_ops) || length(macro_ops) == 0L) {
        macro_names  <- character(0)
        macro_bodies <- character(0)
    } else {
        if (is.null(names(macro_ops)) || any(names(macro_ops) == "")) {
            stop("macro_ops must be a named character vector, e.g. c(gauss = \"exp(neg(square(x)))\")")
        }
        macro_names  <- as.character(names(macro_ops))
        macro_bodies <- as.character(macro_ops)
    }

    result <- symbolic_regression_cpp(
        X,
        y,
        as.integer(population_size),
        as.integer(generations),
        as.integer(tournament_size),
        as.character(unary_ops),
        as.character(binary_ops),
        as.integer(max_depth),
        as.integer(max_nodes),
        as.double(target_loss),
        as.logical(simplify),
        as.double(crossover_probability),
        as.double(seed),
        as.integer(n_populations),
        as.double(timeout_seconds),
        as.integer(verbosity),
        as.double(optimize_probability),
        as.double(parsimony),
        as.double(adaptive_parsimony_scaling),
        as.double(tournament_selection_p),
        as.logical(should_optimize_constants),
        as.double(fraction_replaced_hof),
        mutation_weights,
        as.character(model_selection),
        as.double(max_evals),
        as.double(early_stop_condition),
        as.double(weights),
        as.logical(batching),
        as.integer(batch_size),
        as.double(warmup_maxsize_by),
        as.integer(n_threads),
        as.character(X_units),
        as.character(y_units),
        as.double(dimensional_constraint_penalty),
        as.logical(dimensionless_constants_only),
        as.logical(eval_cache),
        as.logical(linear_scaling),
        as.logical(strong_simplify),
        macro_names,
        macro_bodies
    )

    # The core returns a sentinel when the user interrupted the fit (the C++ frames are
    # already gone). Re-raise a genuine interrupt condition with public API only: calling
    # handlers and tryCatch(interrupt = ) see it as for a console Ctrl-C, and with no
    # handler the abort restart returns to the top level (docs/92 U1).
    if (isTRUE(result$interrupted)) {
        signalCondition(structure(list(message = "", call = NULL),
                                  class = c("interrupt", "condition")))
        invokeRestart("abort")
    }
    # Retaining the training data is what makes the R generic vocabulary work on the
    # returned object: fitted(), residuals(), predict() with no newdata, and plot() with
    # no data handed back. lm() keeps the model frame for exactly this reason (docs/81 P2).
    # `keep_data = FALSE` restores the older, data-free object for very wide or long
    # inputs. The stored X is the coerced numeric matrix the search actually saw, not the
    # caller's data frame, so it round-trips through fitted() without re-coercion.
    if (isTRUE(keep_data)) {
        result$X <- X
        result$y <- y
    }
    result$n_features <- ncol(X)
    # Display-only feature names: the column names of X, kept so print()/summary()
    # can show an "x0 = name" legend. The fitted expression strings remain 0-based
    # (x0, x1, ...) and predict() is unaffected; this is metadata, never fed back
    # into the evaluable expression. NULL when X carries no column names.
    result$feature_names <- colnames(X)
    result
}

#' @rdname symbolic_regression
#' @export
symbolic_regression.formula <- function(formula, data, ...) {
    if (missing(data)) data <- environment(formula)

    # terms() with `data` expands a `.` RHS to the data's columns and records the
    # response position and per-term interaction order. We deliberately do NOT use
    # model.matrix(): that would add an intercept column, evaluate transformations
    # like log(x)/I(x^2), expand interactions, and dummy-code factors -- all of
    # which fight symbolic regression's job of discovering that structure.
    tt <- stats::terms(formula, data = data)

    if (attr(tt, "response") == 0L)
        stop("formula must have a response on the left-hand side, e.g. y ~ x1 + x2")

    if (any(attr(tt, "order") > 1L))
        stop("interaction terms (e.g. a:b, a*b) are not supported; ",
             "rsymbolic2 discovers products itself, so list bare variables only")

    # Each predictor term must be a bare variable (a symbol). A call such as
    # log(x), I(x^2), or poly(x, 2) is rejected: the search is meant to discover
    # the transformation, not have it fixed in advance.
    labels <- attr(tt, "term.labels")
    is_bare <- vapply(labels, function(l) is.name(str2lang(l)), logical(1))
    if (!all(is_bare))
        stop("predictor term(s) must be bare variables, got: ",
             paste(labels[!is_bare], collapse = ", "),
             ". rsymbolic2 discovers transformations itself; ",
             "pass a pre-transformed column if a fixed transform is intended.")

    # na.pass keeps incomplete rows so the default method's NA check reports them; the
    # default na.omit would drop them silently and fit on fewer rows than the caller passed.
    mf   <- stats::model.frame(tt, data, na.action = stats::na.pass)
    resp <- attr(tt, "response")
    y_raw <- stats::model.response(mf)
    # Same factor guard as the default method: as.numeric() on a factor returns level
    # codes, not values, so a factor response would train on 1..nlevels with no error.
    # The predictors are checked for non-numeric columns a few lines below.
    if (is.factor(y_raw))
        stop("response must be numeric; a factor's as.numeric() gives level codes, ",
             "not values. Use as.numeric(as.character(.)) if the levels are numbers.")
    y     <- as.numeric(y_raw)
    preds <- mf[-resp]

    nonnum <- !vapply(preds, function(col) is.numeric(col) || is.logical(col), logical(1))
    if (any(nonnum))
        stop("non-numeric predictor(s): ", paste(names(preds)[nonnum], collapse = ", "),
             ". rsymbolic2 requires numeric features; ",
             "convert factors/characters to numeric columns first.")

    X <- as.matrix(preds)

    res <- symbolic_regression.default(X = X, y = y, ...)
    # Store the response-free terms so predict() can pull the right columns (by
    # name, in the fitted order) out of a data.frame newdata; keep the formula for
    # display/inspection.
    res$terms   <- stats::delete.response(tt)
    res$formula <- formula
    res
}
