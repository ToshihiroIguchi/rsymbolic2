// Cooperative cancel hook (docs/92 U1). Verifies:
//   1. A hook that never fires leaves the result bit-identical to no hook (the hook
//      consumes no RNG and touches no search state).
//   2. A hook that returns true after N polls stops the run early (far fewer evaluations
//      than the full budget) and the result is still a valid, finite Pareto front.
//   3. The hook is only ever invoked on the thread that called run_evolution, even with
//      several islands running in an OpenMP parallel region (it may call into R/Python).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "rsymbolic/search/evolutionary_search.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        ++g_failures;
        std::printf("FAIL: %s (%s:%d)\n", expr, file, line);
    }
}
#define CHECK(cond) check((cond), #cond, __FILE__, __LINE__)

using namespace rsymbolic;

void make_data(std::vector<std::vector<double>>& X, std::vector<double>& y) {
    for (int i = 0; i < 40; ++i) {
        const double x = -2.0 + 0.1 * i;
        X.push_back({x});
        y.push_back(std::sin(3.0 * x) * x + 0.5);  // not solvable quickly: keeps running
    }
}

SearchOptions options() {
    SearchOptions o;
    o.space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul};
    o.space.unary_ops = {UnaryOp::Sin};
    o.space.num_features = 1;
    o.population_size = 40;
    o.generations = 2000;
    o.migration_interval = 20;  // up to 100 epochs
    o.n_populations = 4;
    o.seed = 7;
    o.target_loss = 0.0;  // never stops on loss: only the hook can end it early
    return o;
}

void test_inert_hook_is_bit_identical() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_data(X, y);
    SearchOptions base = options();
    base.generations = 200;
    const SearchResult a = run_evolution(X, y, base);
    SearchOptions hooked = base;
    std::size_t polls = 0;
    hooked.cancel_hook = [&polls] { ++polls; return false; };
    const SearchResult b = run_evolution(X, y, hooked);
    CHECK(polls > 0);
    CHECK(a.expression == b.expression);
    CHECK(a.loss == b.loss);
    CHECK(a.n_evals == b.n_evals);
    CHECK(a.pareto_front.size() == b.pareto_front.size());
}

void test_hook_stops_run_and_result_is_valid() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_data(X, y);
    SearchOptions full = options();
    full.generations = 200;
    const SearchResult r_full = run_evolution(X, y, full);

    SearchOptions o = options();  // 2000 generations if never stopped
    const std::thread::id caller = std::this_thread::get_id();
    bool wrong_thread = false;
    int polls = 0;
    o.cancel_hook = [&] {
        if (std::this_thread::get_id() != caller) wrong_thread = true;
        return ++polls >= 5;
    };
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r = run_evolution(X, y, o);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("cancelled after %d polls in %.2fs, n_evals=%llu (200-gen run: %llu)\n", polls,
                sec, static_cast<unsigned long long>(r.n_evals),
                static_cast<unsigned long long>(r_full.n_evals));

    CHECK(!wrong_thread);
    CHECK(polls >= 5);
    CHECK(r.n_evals < r_full.n_evals * 5);  // far below the 2000-generation budget (10x)
    CHECK(!r.pareto_front.empty());
    CHECK(std::isfinite(r.loss));
    for (const auto& m : r.pareto_front) CHECK(std::isfinite(m.loss));
    CHECK(!r.expression.empty());
}

void test_immediate_cancel_is_valid() {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    make_data(X, y);
    SearchOptions o = options();
    o.cancel_hook = [] { return true; };
    const SearchResult r = run_evolution(X, y, o);
    CHECK(!r.pareto_front.empty());
    CHECK(std::isfinite(r.loss));
}

}  // namespace

int main() {
    test_inert_hook_is_bit_identical();
    test_hook_stops_run_and_result_is_valid();
    test_immediate_cancel_is_valid();
    if (g_failures == 0) std::printf("test_cancel_hook: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
