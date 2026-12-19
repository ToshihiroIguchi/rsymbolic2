// seed = 0 means non-deterministic (PySR random_state=None): run_evolution draws a fresh
// nonzero seed from entropy and reports it as SearchResult::seed_used (docs/92 D2).
//
// Gates:
//   1. A nonzero seed is used verbatim and reported unchanged.
//   2. seed = 0 reports a nonzero seed below 2^53, and two seed = 0 runs draw different
//      seeds.
//   3. Re-running with seed = seed_used reproduces the seed = 0 run exactly.

#include <cstdint>
#include <cstdio>

#include "rsymbolic/benchmark/problems.hpp"
#include "rsymbolic/search/evolutionary_search.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s  (%s:%d)\n", expr, file, line);
    }
}
#define CHECK(c) check((c), #c, __FILE__, __LINE__)

rsymbolic::SearchOptions small_opts(std::uint64_t seed) {
    const auto prob = rsymbolic::problem_linear();
    rsymbolic::SearchOptions opts;
    opts.space               = prob.space;
    opts.population_size     = 30;
    opts.generations         = 8;
    opts.n_populations       = 3;
    opts.target_loss         = 0.0;  // never stop early: compare full runs
    opts.seed                = seed;
    return opts;
}

}  // namespace

int main() {
    using namespace rsymbolic;
    const auto prob = problem_linear();

    const auto fixed = run_evolution(prob.X, prob.y, small_opts(42));
    CHECK(fixed.seed_used == 42);

    const auto a = run_evolution(prob.X, prob.y, small_opts(0));
    const auto b = run_evolution(prob.X, prob.y, small_opts(0));
    CHECK(a.seed_used != 0);
    CHECK(b.seed_used != 0);
    CHECK(a.seed_used < (UINT64_C(1) << 53));
    CHECK(b.seed_used < (UINT64_C(1) << 53));
    CHECK(a.seed_used != b.seed_used);

    const auto again = run_evolution(prob.X, prob.y, small_opts(a.seed_used));
    CHECK(again.seed_used == a.seed_used);
    CHECK(again.expression == a.expression);
    CHECK(again.loss == a.loss);
    CHECK(again.n_evals == a.n_evals);
    CHECK(again.pareto_front.size() == a.pareto_front.size());

    if (g_failures == 0) {
        std::printf("seed entropy tests passed\n");
        return 0;
    }
    std::printf("%d seed entropy check(s) failed\n", g_failures);
    return 1;
}
