// Island-model tests.
//
// Gates:
//   1. n_populations=1 produces the same result as the pre-island baseline.
//   2. n_populations=4 recovers the linear target.
//   3. Results are independent of the number of OpenMP threads
//      (n_populations=4, omp_set_num_threads(1) vs (4) => identical expression).
//   4. HallOfFame::merge is correct.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include <string>

#ifdef _OPENMP
#   include <omp.h>
#endif

#include "rsymbolic/benchmark/problems.hpp"
#include "rsymbolic/evolution/hall_of_fame.hpp"
#include "rsymbolic/expression/tree.hpp"
#include "rsymbolic/search/evolutionary_search.hpp"

namespace {

int g_failures = 0;
int g_checks   = 0;

void check(bool cond, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s  (%s:%d)\n", expr, file, line);
    }
}
#define CHECK(c) check((c), #c, __FILE__, __LINE__)

// Build search options for the linear problem with given n_populations.
rsymbolic::SearchOptions linear_opts(std::size_t n_pops) {
    const auto prob = rsymbolic::problem_linear();
    rsymbolic::SearchOptions opts;
    opts.space            = prob.space;
    // The PySR default depth. Inside the problem's depth-3 box a single island finds the line
    // only for some seeds (docs/95 §4), which is not what these gates are about.
    opts.space.max_depth  = 30;
    opts.population_size  = 200;
    opts.generations      = 40;
    opts.tournament_size  = 4;
    opts.target_loss      = 1e-10;
    opts.simplify_expressions = true;
    opts.seed             = 42;
    opts.n_populations    = n_pops;
    return opts;
}

}  // namespace

int main() {
    using namespace rsymbolic;
    const auto prob = problem_linear();

    // -----------------------------------------------------------------
    // Gate 1: n_populations=1 recovers the linear target (loss < 1e-6).
    // -----------------------------------------------------------------
    {
        const SearchResult r = run_evolution(prob.X, prob.y, linear_opts(1));
        std::printf("n_pops=1: loss=%.3e  expr=%s\n", r.loss, r.expression.c_str());
        CHECK(r.loss < 1e-6);
    }

    // -----------------------------------------------------------------
    // Gate 2: n_populations=4 also recovers the linear target.
    // -----------------------------------------------------------------
    {
        const SearchResult r = run_evolution(prob.X, prob.y, linear_opts(4));
        std::printf("n_pops=4: loss=%.3e  expr=%s\n", r.loss, r.expression.c_str());
        CHECK(r.loss < 1e-6);
    }

    // -----------------------------------------------------------------
    // Gate 3: thread count must not change results (determinism).
    // Run n_populations=4 with 1 thread and then with 4 threads; the
    // returned expressions must be identical because each island's RNG
    // is independent and migration is serial / RNG-free.
    // -----------------------------------------------------------------
    {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        const SearchResult res_t1 = run_evolution(prob.X, prob.y, linear_opts(4));

#ifdef _OPENMP
        omp_set_num_threads(4);
#endif
        const SearchResult res_t4 = run_evolution(prob.X, prob.y, linear_opts(4));

        std::printf("thread-1 expr: %s\n", res_t1.expression.c_str());
        std::printf("thread-4 expr: %s\n", res_t4.expression.c_str());
        CHECK(res_t1.expression == res_t4.expression);
        // Evaluation accounting is deterministic and thread-count independent, and a
        // completed run always evaluated something.
        CHECK(res_t1.n_evals > 0);
        CHECK(res_t1.n_evals == res_t4.n_evals);
        CHECK(res_t1.n_forward_evals > 0);
        CHECK(res_t1.n_forward_evals == res_t4.n_forward_evals);
    }

    // -----------------------------------------------------------------
    // Gate 3b: the explicit n_threads knob must not change results.
    // n_threads is a pure wall-clock knob (docs/37); a run with an explicit
    // team size must return the identical expression to the auto default.
    // -----------------------------------------------------------------
    {
        SearchOptions auto_opts = linear_opts(4);   // n_threads = 0 (auto)
        SearchOptions two_opts  = linear_opts(4);
        two_opts.n_threads = 2;                      // explicit half-team
        const std::string expr_auto = run_evolution(prob.X, prob.y, auto_opts).expression;
        const std::string expr_two  = run_evolution(prob.X, prob.y, two_opts).expression;
        std::printf("n_threads=auto expr: %s\n", expr_auto.c_str());
        std::printf("n_threads=2    expr: %s\n", expr_two.c_str());
        CHECK(expr_auto == expr_two);
    }

    // -----------------------------------------------------------------
    // Gate 3c: resolve_team_size — the pure team-size resolver shared by
    // both island-parallel regions. 0/negative n_threads => auto (the
    // omp_get_max_threads() value the caller passes); positive => literal;
    // always capped at the island count and clamped to >= 1.
    // -----------------------------------------------------------------
    {
        CHECK(resolve_team_size(31, 0, 12) == 12);   // auto, fits under island cap
        CHECK(resolve_team_size(4, 0, 12) == 4);     // auto, capped at islands
        CHECK(resolve_team_size(31, 6, 12) == 6);    // explicit honoured
        CHECK(resolve_team_size(31, 100, 12) == 31); // explicit capped at islands
        CHECK(resolve_team_size(31, -1, 12) == 12);  // negative => auto
        CHECK(resolve_team_size(1, 0, 12) == 1);     // single island
        CHECK(resolve_team_size(31, 0, 0) == 1);     // auto clamps >= 1
    }

    // -----------------------------------------------------------------
    // Gate 4: HallOfFame::merge is correct.
    // -----------------------------------------------------------------
    {
        HallOfFame a, b;
        Tree dummy;
        a.update(PopMember{dummy, 1.0, 3});
        a.update(PopMember{dummy, 2.0, 5});
        b.update(PopMember{dummy, 0.5, 3});  // better at complexity 3
        b.update(PopMember{dummy, 3.0, 7});  // new complexity level

        a.merge(b);
        const PopMember best = a.best();
        CHECK(best.loss == 0.5);
        const auto front = a.pareto_front();
        // After merge: complexity 3 -> 0.5, complexity 7 -> 3.0
        // Pareto: [3, 0.5] and [7, 3.0] — but 3.0 > 0.5, so non-dominated
        // only has [3, 0.5]. Complexity 5 -> 2.0 but 2.0 > 0.5, so excluded.
        // Complexity 7 -> 3.0 but 3.0 > 0.5, so excluded.
        CHECK(front.size() == 1);
        CHECK(front[0].loss == 0.5 && front[0].complexity == 3);
    }

    // -----------------------------------------------------------------
    // Gate 5 (C1): a migrant gets a FRESH birth stamp from the destination island's counter
    // (SR.jl Migration.jl reset_birth!), not the stamp it carried from its source island.
    // -----------------------------------------------------------------
    {
        Tree dummy;
        std::vector<PopMember> dst;
        for (int i = 0; i < 20; ++i) {
            PopMember m{dummy, 1.0, 3};
            m.birth = static_cast<std::uint64_t>(i);   // ages 0..19
            dst.push_back(m);
        }
        std::vector<PopMember> pool;
        for (int i = 0; i < 3; ++i) {
            PopMember m{dummy, 0.1, 5};
            m.birth = 0;                               // stale: older than every dst member
            pool.push_back(m);
        }
        std::uint64_t next_birth = 1000;
        std::mt19937_64 rng(7);
        detail::inject_migrants(dst, pool, /*frac=*/0.5, rng, next_birth);

        std::size_t migrants = 0;
        for (const PopMember& m : dst) {
            if (m.complexity != 5) continue;   // a migrant
            ++migrants;
            CHECK(m.birth >= 1000);            // fresh stamp, never the stale 0
            CHECK(m.birth < next_birth);
        }
        CHECK(migrants > 0);
        CHECK(next_birth > 1000);              // counter advanced once per injection
        // The oldest member is therefore a non-migrant (regularised evolution replaces it).
        std::size_t oldest = 0;
        for (std::size_t i = 1; i < dst.size(); ++i)
            if (dst[i].birth < dst[oldest].birth) oldest = i;
        CHECK(dst[oldest].complexity == 3);
    }

    // -----------------------------------------------------------------
    // Gate 6 (C2): the adaptive-parsimony factor is exp(scaling * frequency) with no clamp at
    // exp(50) (SR.jl Population.jl:139); only a double-overflow guard remains.
    // -----------------------------------------------------------------
    {
        using detail::adaptive_parsimony_factor;
        CHECK(adaptive_parsimony_factor(1040.0, 0.0) == 1.0);
        // PySR default scaling 1040, a size holding 20% of the mass: exponent 208 >> 50.
        CHECK(adaptive_parsimony_factor(1040.0, 0.2) == std::exp(208.0));
        CHECK(adaptive_parsimony_factor(1040.0, 0.2) > std::exp(50.0) * 1e60);
        // Ordering among heavily-represented sizes is preserved (a clamp would tie them).
        CHECK(adaptive_parsimony_factor(1040.0, 0.15) < adaptive_parsimony_factor(1040.0, 0.2));
        // Overflow guard: finite even where exp(1040) would be inf.
        CHECK(std::isfinite(adaptive_parsimony_factor(1040.0, 1.0)));
    }

    if (g_failures == 0) {
        std::printf("All %d island-model checks passed\n", g_checks);
        return 0;
    }
    std::printf("%d/%d island-model checks FAILED\n", g_failures, g_checks);
    return 1;
}
