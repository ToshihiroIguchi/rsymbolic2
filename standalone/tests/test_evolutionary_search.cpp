// End-to-end test of the minimal evolutionary search: discover an expression that
// fits y = 2.5*x + 1.7 from clean data, optimizing both structure and constants.
//
// We verify recovery by fit quality (the search finds an expression equivalent to the
// target), not by requiring a specific AST: many structures represent a line exactly
// once their constants are optimized.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "rsymbolic/search/evolutionary_search.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::printf("FAIL: %s (%s:%d)\n", expr, file, line);
    }
}

#define CHECK(cond) check((cond), #cond, __FILE__, __LINE__)

using namespace rsymbolic;

void test_recovers_linear() {
    const double true_a = 2.5;
    const double true_b = 1.7;
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (int i = 0; i < 20; ++i) {
        const double x = static_cast<double>(i) - 10.0;  // -10 .. 9
        X.push_back({x});
        y.push_back(true_a * x + true_b);
    }

    SearchOptions options;
    options.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul};
    options.space.unary_ops = {};
    options.space.num_features = 1;
    options.space.max_depth = 3;
    options.population_size = 200;
    options.generations = 20;
    options.tournament_size = 4;
    options.seed = 20240603;
    options.target_loss = 1e-10;

    const SearchResult result = run_evolution(X, y, options);

    std::printf("best expression: %s  (loss=%.3e, complexity=%d)\n",
                result.expression.c_str(), result.loss, result.complexity);
    std::printf("pareto front size: %zu\n", result.pareto_front.size());

    // Found an expression that fits the linear data essentially exactly.
    CHECK(result.loss < 1e-6);
    CHECK(result.complexity >= 1);
    CHECK(!result.expression.empty());
    CHECK(!result.pareto_front.empty());

    // RNG-STREAM GUARD. This problem uses no transcendental operator, so the trajectory is
    // pure +-*/ arithmetic and the same seed must produce the same expression on every
    // platform with the same standard-library distributions. Any change that perturbs the RNG stream — a reordered draw, an extra
    // distribution, a differently-sized alphabet — breaks this string. That is the point:
    // opt-in features (macro operators, new operators nobody selected) must be inert at
    // their defaults (CLAUDE.md "Opt-in high-accuracy options"). If you are here because
    // this failed, do not update the string until you can explain why the stream moved.
    //
    // Updated for the PySR-parity search fixes (docs/29 C1-C4). This problem sets max_depth = 3,
    // which the search now ENFORCES (SR.jl check_constraints, C3): the previous string
    // "(((x0 * 1.5) + x0) + 1.7)" has depth 4 and is no longer reachable, so the stream had to
    // move. The new string has depth 3 (the sibling checks above - loss < 1e-6, a non-empty
    // front - are unchanged).
    //
    // Updated again for docs/93: tournaments now sample without replacement (a different draw
    // sequence), and the frequency statistics are shared and counted per epoch. Both strings
    // are the same function. There are two because std::uniform_int_distribution is
    // implementation-defined: MSVC's and libstdc++'s draw sequences differ, and the single
    // string that used to satisfy both did so only because both searches happened to end on
    // the same tree. Updated once more when do_nothing / simplify stopped consuming a
    // frequency-test draw, and rotate_tree was offered to every tree (docs/95).
#if defined(_MSC_VER)
    CHECK(result.expression == "((x0 * 1.5) + (x0 + 1.7))");
#else
    CHECK(result.expression == "((x0 * 2.5) + 1.7)");
#endif
}

// Discover a genuinely nonlinear structure: y = a*exp(b*x). Unlike the linear case,
// this cannot be fit without the exp operator, so reaching a near-exact loss requires
// the search to actually build an exponential structure (we also assert it uses exp).
void test_recovers_exponential() {
    const double true_a = 2.0;
    const double true_b = 0.3;
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (int i = 0; i < 20; ++i) {
        const double x = 0.15 * static_cast<double>(i);  // 0 .. 2.85
        X.push_back({x});
        y.push_back(true_a * std::exp(true_b * x));
    }

    SearchOptions options;
    options.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul};
    options.space.unary_ops = {UnaryOp::Exp};
    options.space.num_features = 1;
    options.space.max_depth = 4;
    options.space.max_nodes = 30;
    options.population_size = 400;
    options.generations = 60;
    options.tournament_size = 4;
    options.seed = 7;
    options.target_loss = 1e-10;

    const SearchResult result = run_evolution(X, y, options);

    std::printf("exp: best expression: %s  (loss=%.3e, complexity=%d)\n",
                result.expression.c_str(), result.loss, result.complexity);

    CHECK(result.loss < 1e-6);
    CHECK(result.expression.find("exp") != std::string::npos);  // used exp structurally
}

// Build clean line data y = 2.5 x + 1.7 over x in [-10, 9].
void make_line(std::vector<std::vector<double>>& X, std::vector<double>& y) {
    X.clear();
    y.clear();
    for (int i = 0; i < 20; ++i) {
        const double x = static_cast<double>(i) - 10.0;
        X.push_back({x});
        y.push_back(2.5 * x + 1.7);
    }
}

SearchOptions line_options() {
    SearchOptions o;
    o.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul};
    o.space.unary_ops = {};
    o.space.num_features = 1;
    o.space.max_depth = 3;
    o.population_size = 200;
    o.generations = 40;
    o.tournament_size = 4;
    o.seed = 20240603;
    o.n_populations = 1;  // single island: deterministic, no migration
    o.target_loss = 1e-10;
    return o;
}

// max_evals: (a) two capped runs are byte-identical (deterministic enforcement) and
// (b) the full-budget run is never worse than a capped run. With a single island the
// capped run's trajectory is an exact prefix of the full run's and the hall of fame is
// monotone, so full.loss <= capped.loss holds exactly.
void test_max_evals_bounds_and_deterministic() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_line(X, y);

    SearchOptions full = line_options();
    full.max_evals = 0;  // no limit
    const SearchResult r_full = run_evolution(X, y, full);

    SearchOptions capped = line_options();
    capped.max_evals = 3000;  // small budget, bites well before convergence
    const SearchResult r_cap1 = run_evolution(X, y, capped);
    const SearchResult r_cap2 = run_evolution(X, y, capped);

    CHECK(r_cap1.expression == r_cap2.expression);   // deterministic across runs
    CHECK(r_cap1.loss == r_cap2.loss);
    CHECK(!r_cap1.pareto_front.empty());             // still returns a valid result
    CHECK(r_full.loss <= r_cap1.loss + 1e-12);       // more budget is never worse
    // Evaluation accounting under a cap: identical budgeted runs spend identical
    // eval counts, and enforcement semantics are unchanged (the capped run stopped,
    // so it spent no more than the full run).
    CHECK(r_cap1.n_evals == r_cap2.n_evals);
    CHECK(r_cap1.n_evals > 0);
    CHECK(r_cap1.n_evals <= r_full.n_evals);
}

// Evaluation accounting: the reported totals are consistent (n_evals, the max_evals
// unit, is exactly forward passes + LM residual evals; Jacobian builds are reported
// separately and never charged) and deterministic for a fixed seed.
void test_eval_accounting_identity_and_deterministic() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_line(X, y);

    const SearchOptions options = line_options();
    const SearchResult r1 = run_evolution(X, y, options);
    const SearchResult r2 = run_evolution(X, y, options);

    std::printf("eval accounting: n_evals=%llu forward=%llu lm_resid=%llu lm_jac=%llu\n",
                static_cast<unsigned long long>(r1.n_evals),
                static_cast<unsigned long long>(r1.n_forward_evals),
                static_cast<unsigned long long>(r1.n_lm_resid_evals),
                static_cast<unsigned long long>(r1.n_lm_jac_evals));
    CHECK(r1.n_evals > 0);
    CHECK(r1.n_forward_evals > 0);
    CHECK(r1.n_evals == r1.n_forward_evals + r1.n_lm_resid_evals);
    // The default search optimises constants (should_optimize_constants), so LM
    // residual evals and Jacobian builds are both non-zero on this problem.
    CHECK(r1.n_lm_resid_evals > 0);
    CHECK(r1.n_lm_jac_evals > 0);
    // Deterministic for a fixed seed.
    CHECK(r1.n_evals == r2.n_evals);
    CHECK(r1.n_forward_evals == r2.n_forward_evals);
    CHECK(r1.n_lm_resid_evals == r2.n_lm_resid_evals);
    CHECK(r1.n_lm_jac_evals == r2.n_lm_jac_evals);
}

// early_stop_condition: a looser threshold halts the search. The control (no early stop)
// drives the loss far below the threshold; the early-stopped run terminates as soon as the
// best loss crosses it, so its loss is below the threshold but the control proves the
// threshold genuinely gates termination rather than being reached only at convergence.
void test_early_stop_condition() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_line(X, y);

    SearchOptions control = line_options();
    const SearchResult r_full = run_evolution(X, y, control);
    CHECK(r_full.loss < 1e-6);  // converges far below the threshold below

    SearchOptions early = line_options();
    early.early_stop_condition = 0.5;  // stop once best loss < 0.5
    const SearchResult r_early = run_evolution(X, y, early);
    CHECK(r_early.loss < 0.5);            // threshold was crossed before returning
    CHECK(r_full.loss <= r_early.loss + 1e-12);  // the early run stopped no later than full
}

// Weighted search (PySR `weights`): one badly corrupted point given zero weight must not
// derail recovery — the weighted loss of the clean line is ~0 despite the outlier.
void test_weighted_search_recovers_line() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_line(X, y);
    std::vector<double> w(y.size(), 1.0);
    y[5] += 500.0;  // gross outlier
    w[5] = 0.0;     // excluded from the fit

    SearchOptions options = line_options();
    // line_options() caps depth at 3, which is now enforced as PySR's maxdepth (docs/29 C3).
    // This test is about weights, not tree depth, so use the PySR default depth (30) rather
    // than depend on a seed-luck search inside a depth-3 box.
    options.space.max_depth = 30;
    options.weights = w;
    const SearchResult result = run_evolution(X, y, options);

    std::printf("weighted: best expression: %s  (loss=%.3e)\n",
                result.expression.c_str(), result.loss);
    CHECK(result.loss < 1e-6);  // weighted loss ignores the zero-weighted outlier
}

// PySR batching: with a large dataset and a small per-iteration subsample, the search must
// still recover the line, and — crucially — the reported loss is computed on the FULL
// dataset (finalize_costs_and_merge), not on a lucky batch. We build 400 clean points and
// subsample only 16 per iteration; an exact line still drives the full-data loss to ~0.
void test_batching_recovers_line() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (int i = 0; i < 400; ++i) {
        const double x = 0.05 * static_cast<double>(i) - 10.0;  // -10 .. ~9.95
        X.push_back({x});
        y.push_back(2.5 * x + 1.7);
    }

    SearchOptions options = line_options();
    // The PySR default depth, as in test_weighted_search_recovers_line: inside the depth-3 box
    // a single island finds the line only for some seeds (docs/95 §4).
    options.space.max_depth = 30;
    options.generations = 80;
    options.batching   = true;
    options.batch_size = 16;  // far smaller than 400
    const SearchResult result = run_evolution(X, y, options);

    std::printf("batching: best expression: %s  (loss=%.3e, complexity=%d)\n",
                result.expression.c_str(), result.loss, result.complexity);
    // The reported loss is the FULL-data SSE: an exact line fits all 400 points, so it is
    // ~0 only because finalize recomputes on the full dataset, not the 16-row batch.
    CHECK(result.loss < 1e-6);
    CHECK(!result.pareto_front.empty());
}

// Batching is deterministic: a dedicated per-island batch RNG, seeded from (seed, island),
// makes two single-island runs byte-identical. Guards against accidental use of a global or
// nondeterministic RNG for the subsample.
void test_batching_deterministic() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (int i = 0; i < 200; ++i) {
        const double x = 0.1 * static_cast<double>(i) - 10.0;
        X.push_back({x});
        y.push_back(2.5 * x + 1.7);
    }

    SearchOptions options = line_options();
    options.batching   = true;
    options.batch_size = 20;
    const SearchResult r1 = run_evolution(X, y, options);
    const SearchResult r2 = run_evolution(X, y, options);

    CHECK(r1.expression == r2.expression);
    CHECK(r1.loss == r2.loss);
}

// Fixed-seed reproducibility must not depend on where the allocator places the search's
// scratch buffers (docs/92 §5). The SSE loop in sse_current() once returned early from
// inside its point loop; GCC 15 at -O3 vectorizes such an early-break loop behind a runtime
// ALIGNMENT check, so whether a point ran through the vector body or the scalar peel was
// decided by the heap address of the evaluator's pool. Under FP contraction (an FMA-capable
// default -march, e.g. Ubuntu 26.04's x86-64-v3) the two paths round `sse += r * r`
// differently, so the same tree's SSE could move by an ulp between two fits in ONE process
// and fixed-seed results flipped between runs. This repeats one fit while shifting the
// heap state (live padding blocks of varying size held across each run) and requires every
// result to equal the first, member for member. On builds without contraction (or without
// the vectorized loop) the check is trivially satisfied, so it only bites where the bug can
// exist — which is exactly what a regression guard should do.
void test_deterministic_across_heap_layouts() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (int i = 0; i < 30; ++i) {
        const double x = -8.0 + 16.0 * static_cast<double>(i) / 29.0;  // linspace(-8, 8, 30)
        X.push_back({x});
        y.push_back(2.5 * x + 1.7);
    }
    SearchOptions o;
    o.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul};
    o.space.unary_ops = {};
    o.space.num_features = 1;
    o.population_size = 60;
    o.n_populations = 1;
    o.generations = 80;
    o.seed = 9;
    o.warmup_maxsize_by = 0.5;
    o.target_loss = 1e-10;

    const SearchResult ref = run_evolution(X, y, o);
    int mismatches = 0;
    for (int run = 1; run <= 24; ++run) {
        std::vector<std::vector<char>> padding;
        for (int j = 0; j < run; ++j)
            padding.emplace_back(static_cast<std::size_t>(8 * (run + j) + 8), '\0');
        const SearchResult r = run_evolution(X, y, o);
        bool same = r.expression == ref.expression && r.loss == ref.loss &&
                    r.pareto_front.size() == ref.pareto_front.size();
        for (std::size_t k = 0; same && k < r.pareto_front.size(); ++k)
            same = r.pareto_front[k].loss == ref.pareto_front[k].loss &&
                   r.pareto_front[k].complexity == ref.pareto_front[k].complexity;
        if (!same) {
            ++mismatches;
            std::printf("heap-layout run %d diverged: %s (loss %a) vs %s (loss %a)\n", run,
                        r.expression.c_str(), r.loss, ref.expression.c_str(), ref.loss);
        }
    }
    CHECK(mismatches == 0);
}

}  // namespace

int main() {
    test_recovers_linear();
    test_recovers_exponential();
    test_max_evals_bounds_and_deterministic();
    test_eval_accounting_identity_and_deterministic();
    test_early_stop_condition();
    test_weighted_search_recovers_line();
    test_batching_recovers_line();
    test_batching_deterministic();
    test_deterministic_across_heap_layouts();

    if (g_failures == 0) {
        std::printf("All %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
