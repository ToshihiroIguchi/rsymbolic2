// Search-mechanism parity with SymbolicRegression.jl and the safety properties that go
// with it (docs/93): sampling without replacement, the frequency window, non-finite
// candidates, and thread-team sizing.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <vector>

#ifdef _OPENMP
#   include <omp.h>
#endif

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

void test_sample_without_replacement() {
    std::mt19937_64 rng(11);
    std::vector<std::size_t> out;
    for (int trial = 0; trial < 500; ++trial) {
        detail::sample_without_replacement(27, 15, rng, out);
        const std::set<std::size_t> distinct(out.begin(), out.end());
        CHECK(out.size() == 15);
        CHECK(distinct.size() == 15);
        CHECK(*distinct.rbegin() < 27);
    }
    // k >= n: every index exactly once.
    for (const std::size_t k : {std::size_t{5}, std::size_t{9}}) {
        detail::sample_without_replacement(5, k, rng, out);
        const std::set<std::size_t> distinct(out.begin(), out.end());
        CHECK(out.size() == 5);
        CHECK(distinct.size() == 5);
        CHECK(*distinct.rbegin() == 4);
    }
}

// With the whole population sampled and p = 1, the best member always wins.
void test_full_tournament_picks_best() {
    std::vector<PopMember> pop(12);
    for (std::size_t i = 0; i < pop.size(); ++i) {
        pop[i].loss = 100.0 + static_cast<double>(i);
        pop[i].complexity = 3;
    }
    pop[7].loss = 1.0;
    pop[2].loss = std::numeric_limits<double>::infinity();
    detail::RunningSearchStatistics stats;
    stats.init(30, 100000);
    std::mt19937_64 rng(5);
    std::vector<std::size_t> scratch;
    for (const std::size_t k : {pop.size(), pop.size() + 4}) {
        for (int trial = 0; trial < 200; ++trial) {
            CHECK(detail::tournament_best(pop, k, rng, 0.0, 1.0, stats, 1040.0, 1.0,
                                          scratch) == 7);
        }
    }
}

void test_move_window() {
    detail::RunningSearchStatistics s;
    s.init(5, 100);
    for (int c = 1; c <= 5; ++c) CHECK(s.normalized[static_cast<std::size_t>(c)] == 0.2);

    // Under the window: nothing moves.
    s.update(2);
    s.move_window();
    CHECK(s.total() == 6.0);

    s.update(0);   // out of range: ignored
    s.update(6);
    CHECK(s.total() == 6.0);

    for (int i = 0; i < 200; ++i) s.update(3);
    for (int i = 0; i < 2; ++i) s.update(4);
    s.move_window();
    CHECK(std::fabs(s.total() - 100.0) < 1e-9);
    for (int c = 1; c <= 5; ++c)
        CHECK(s.frequencies[static_cast<std::size_t>(c)] >= 1.0 - 1e-12);
    // The excess is taken evenly from the bins above 1, not proportionally: the small
    // bins hit the floor and the large one keeps the rest.
    CHECK(std::fabs(s.frequencies[2] - 1.0) < 1e-9);
    CHECK(std::fabs(s.frequencies[4] - 1.0) < 1e-9);
    CHECK(std::fabs(s.frequencies[3] - 96.0) < 1e-9);

    // A window smaller than the bin count cannot be reached; the loop must still end.
    detail::RunningSearchStatistics tiny;
    tiny.init(30, 3);
    tiny.update(1);
    tiny.move_window();
    for (int c = 1; c <= 30; ++c)
        CHECK(std::fabs(tiny.frequencies[static_cast<std::size_t>(c)] - 1.0) < 1e-12);
}

// fit_constants never returns the optimiser's sentinel loss, and reports whether it moved
// the constants (which decides the birth re-stamp).
void test_fit_constants() {
    const auto optimizer = OptimizerFactory::create(OptimizerType::SelfLM, OptimizerConfig{});
    OptimizerScratch scratch;
    std::vector<double> pool;
    std::vector<double*> stk;
    const auto data_for = [](double lo, const auto& f) {
        std::vector<double> x, y;
        for (int i = 0; i < 20; ++i) {
            x.push_back(lo + 0.3 * static_cast<double>(i));
            y.push_back(f(x.back()));
        }
        return std::make_shared<const Dataset>(Dataset{{x}, y});
    };
    const auto never = [] { return false; };
    const Tree log_times_c{variable_node(0), unary_node(UnaryOp::Log), constant_node(0, 1.0),
                           binary_node(BinaryOp::Mul)};

    // Invalid for every constant (x takes negative values): +Inf, tree untouched.
    Tree t = log_times_c;
    detail::FitResult r = detail::fit_constants(
        t, data_for(-3.0, [](double x) { return x; }), *optimizer, never, scratch, pool, stk);
    CHECK(std::isinf(r.loss));
    CHECK(!r.improved);
    CHECK(r.forward_evals == 1);
    CHECK(initial_constants(t) == std::vector<double>{1.0});

    // Valid and improvable: the constant moves to its optimum.
    t = log_times_c;
    r = detail::fit_constants(t, data_for(0.5, [](double x) { return 3.0 * std::log(x); }),
                              *optimizer, never, scratch, pool, stk);
    CHECK(r.improved);
    CHECK(r.loss < 1e-12);
    CHECK(std::fabs(initial_constants(t)[0] - 3.0) < 1e-6);

    // Already optimal: nothing to improve.
    t = log_times_c;
    r = detail::fit_constants(t, data_for(0.5, [](double x) { return std::log(x); }),
                              *optimizer, never, scratch, pool, stk);
    CHECK(!r.improved);
    CHECK(initial_constants(t) == std::vector<double>{1.0});
}

bool same_result(const SearchResult& a, const SearchResult& b) {
    if (a.expression != b.expression || a.loss != b.loss || a.n_evals != b.n_evals ||
        a.pareto_front.size() != b.pareto_front.size())
        return false;
    for (std::size_t i = 0; i < a.pareto_front.size(); ++i)
        if (a.pareto_front[i].loss != b.pareto_front[i].loss ||
            a.pareto_front[i].complexity != b.pareto_front[i].complexity)
            return false;
    return true;
}

// Data on which many candidates are invalid: log and sqrt of a variable that is negative
// on half of the points.
void make_signed_data(std::vector<std::vector<double>>& X, std::vector<double>& y) {
    for (int i = 0; i < 40; ++i) {
        const double x = -5.0 + 10.0 * static_cast<double>(i) / 39.0;
        X.push_back({x});
        y.push_back(2.0 * x + std::log(std::fabs(x) + 0.5));
    }
}

SearchOptions signed_options(std::uint64_t seed) {
    SearchOptions o;
    o.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div};
    o.space.unary_ops = {UnaryOp::Log, UnaryOp::Sqrt};
    o.space.num_features = 1;
    o.n_populations = 8;
    o.generations = 150;
    o.seed = seed;
    o.verbosity = 0;
    return o;
}

// Plain forward SSE of a reported member; +inf if any point is invalid.
double recompute_sse(const Tree& tree, const std::vector<std::vector<double>>& X,
                     const std::vector<double>& y) {
    const std::vector<double> c = initial_constants(tree);
    double sse = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double r = evaluate<double>(tree, X[i].data(), c.data()) - y[i];
        if (!std::isfinite(r)) return std::numeric_limits<double>::infinity();
        sse += r * r;
    }
    return sse;
}

// Every reported loss is the real loss of the reported tree: a non-finite candidate may
// live in a population, but no fabricated finite loss (the optimiser's sentinel) and no
// infinite one may be reported.
void check_front(const SearchResult& r, const std::vector<std::vector<double>>& X,
                 const std::vector<double>& y) {
    CHECK(!r.pareto_front.empty());
    CHECK(std::isfinite(r.loss));
    CHECK(r.best_index >= 0 &&
          static_cast<std::size_t>(r.best_index) < r.pareto_front.size());
    for (const PopMember& m : r.pareto_front) {
        const double real = recompute_sse(m.tree, X, y);
        CHECK(std::isfinite(m.loss));
        CHECK(std::fabs(m.loss - real) <= 1e-9 * (1.0 + std::fabs(real)));
    }
}

void test_invalid_candidates_report_real_losses() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_signed_data(X, y);
    for (const std::uint64_t seed : {1u, 2u, 3u}) {
        SearchOptions o = signed_options(seed);
        std::size_t snapshots_checked = 0;
        o.progress_callback = [&](const ProgressSnapshot& s) {
            for (std::size_t i = 0; i < s.loss.size(); ++i) {
                const double real = recompute_sse(s.tree[i], X, y);
                CHECK(std::fabs(s.loss[i] - real) <= 1e-9 * (1.0 + std::fabs(real)));
                ++snapshots_checked;
            }
        };
        check_front(run_evolution(X, y, o), X, y);
        CHECK(snapshots_checked > 0);
    }
    // Batching recomputes the population on the full data (finalize_costs_and_merge).
    SearchOptions batched = signed_options(4);
    batched.batching = true;
    batched.batch_size = 8;
    check_front(run_evolution(X, y, batched), X, y);
}

// do_nothing and simplify take the parent's loss (SR.jl return_immediately): they cost no
// evaluation, and what is reported is still the real loss of the reported tree.
void test_immediate_mutations() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_signed_data(X, y);
    SearchOptions o = signed_options(3);
    o.crossover_probability = 0.0;
    o.should_optimize_constants = false;
    o.fraction_replaced = o.fraction_replaced_hof = 0.0;
    o.mutation_weights.mutate_constant = o.mutation_weights.mutate_operator = 0.0;
    o.mutation_weights.swap_operands = o.mutation_weights.rotate_tree = 0.0;
    o.mutation_weights.add_node = o.mutation_weights.insert_node = 0.0;
    o.mutation_weights.delete_node = o.mutation_weights.randomize = 0.0;
    o.mutation_weights.simplify = 0.0;
    o.mutation_weights.do_nothing = 1.0;
    const std::uint64_t members = o.n_populations * o.population_size;
    const std::uint64_t steps = members * o.generations;
    // One evaluation per initial member and per member of each epoch's population pass.
    const std::uint64_t epochs = o.generations / o.migration_interval + 1;
    CHECK(run_evolution(X, y, o).n_evals <= members * (1 + epochs));
    CHECK(members * (1 + epochs) < steps / 10);

    // simplify dominating an otherwise normal menu.
    for (const std::uint64_t seed : {1u, 2u, 3u}) {
        SearchOptions s = signed_options(seed);
        s.mutation_weights.simplify = 5.0;
        check_front(run_evolution(X, y, s), X, y);
        s.batching = true;
        s.batch_size = 8;
        check_front(run_evolution(X, y, s), X, y);
    }
}

// n_threads may exceed omp_get_max_threads(); the per-worker scratch must be sized by the
// team actually started, and the result must not depend on the team size.
void test_thread_count_independence() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_signed_data(X, y);
    SearchOptions o = signed_options(9);
    o.generations = 60;
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    omp_set_num_threads(2);
#endif
    o.n_threads = 1;
    const SearchResult serial = run_evolution(X, y, o);
    for (const int threads : {3, 8}) {
        o.n_threads = threads;
        CHECK(same_result(serial, run_evolution(X, y, o)));
    }
#ifdef _OPENMP
    omp_set_num_threads(saved);
#endif
}

}  // namespace

int main() {
    test_sample_without_replacement();
    test_full_tournament_picks_best();
    test_move_window();
    test_fit_constants();
    test_invalid_candidates_report_real_losses();
    test_immediate_mutations();
    test_thread_count_independence();

    if (g_failures == 0) {
        std::printf("All %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
