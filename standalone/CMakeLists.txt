# Standalone C++ build harness (tests + benchmark executable).
#
# The shared algorithmic core lives in r-package/rsymbolic2/src/ — that
# directory is the single source of truth for all non-R code. This file
# references it directly; it does not duplicate or copy any sources.
#
# Which .cpp files make up the core is stated once in cmake/CoreSources.cmake,
# shared with the Python and WebAssembly builds. rsymbolic2_core_sources()
# checks that list against the directory before expanding it, so a core file
# added to src/ (which the R build picks up with no edit at all) stops this
# configure step instead of failing at link time (docs/86).
#
# Benchmark-only code (problems.hpp, runner.hpp, runner.cpp) lives here
# in standalone/benchmarks/ and is not distributed in the R package.

set(CORE_SRC "${CMAKE_SOURCE_DIR}/r-package/rsymbolic2/src")
set(BENCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks")

include("${CMAKE_SOURCE_DIR}/cmake/CoreSources.cmake")
rsymbolic2_core_sources("${CORE_SRC}" CORE_SOURCES)

# rsymbolic2_core: shared algorithmic core — identical to what the R package
# compiles via Makevars. No third-party C++ dependency: the constant optimizer is
# the self-contained self-LM (pure C++/STL).
add_library(rsymbolic2_core ${CORE_SOURCES})
target_include_directories(rsymbolic2_core PUBLIC ${CORE_SRC})
target_compile_features(rsymbolic2_core PUBLIC cxx_std_17)

find_package(Threads REQUIRED)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(rsymbolic2_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# rsymbolic2_bench: benchmark harness (runner + problem suite).
# Not part of the R package; depends on core for the search headers.
add_library(rsymbolic2_bench STATIC ${BENCH_DIR}/runner.cpp)
target_include_directories(rsymbolic2_bench PUBLIC ${BENCH_DIR})
target_link_libraries(rsymbolic2_bench PUBLIC rsymbolic2_core)

if(RSYMBOLIC2_BUILD_TESTS)
    function(add_core_test name src)
        add_executable(test_${name} ${src})
        target_link_libraries(test_${name} PRIVATE rsymbolic2_core)
        add_test(NAME ${name} COMMAND test_${name})
    endfunction()

    add_core_test(random_restart_optimizer tests/test_random_restart_optimizer.cpp)
    add_core_test(self_lm_optimizer        tests/test_self_lm_optimizer.cpp)
    add_core_test(dual                     tests/test_dual.cpp)
    add_core_test(multi_dual               tests/test_multi_dual.cpp)
    add_core_test(soa_eval                 tests/test_soa_eval.cpp)
    add_core_test(tree_eval                tests/test_tree_eval.cpp)
    add_core_test(constant_fitting         tests/test_constant_fitting.cpp)
    add_core_test(random_tree              tests/test_random_tree.cpp)
    add_core_test(hall_of_fame             tests/test_hall_of_fame.cpp)
    add_core_test(to_latex                 tests/test_to_latex.cpp)
    add_core_test(to_sympy                 tests/test_to_sympy.cpp)
    add_core_test(evolutionary_search      tests/test_evolutionary_search.cpp)
    # SR.jl search-mechanism parity, non-finite candidates and thread-team sizing (docs/93).
    add_core_test(search_parity            tests/test_search_parity.cpp)
    set_tests_properties(search_parity PROPERTIES TIMEOUT 120)
    # Progress callback (docs/53): bit-identity with the callback unset/attached,
    # fire-count bound, and per-snapshot Pareto-front invariants.
    add_core_test(progress_callback        tests/test_progress_callback.cpp)
    add_core_test(simplify                 tests/test_simplify.cpp)
    add_core_test(display_simplify         tests/test_display_simplify.cpp)
    add_core_test(structural_mutation      tests/test_structural_mutation.cpp)
    add_core_test(mutation_operators       tests/test_mutation_operators.cpp)
    add_core_test(macro_op                 tests/test_macro_op.cpp)
    add_core_test(crossover                tests/test_crossover.cpp)
    add_core_test(multivariate             tests/test_multivariate.cpp)
    # Phase 1 interruptible-evaluation tests (docs/22 §5.4).
    add_core_test(optimizer_stop           tests/test_optimizer_stop.cpp)
    # Opt-in dimensional analysis (docs/46): unit type, parser, propagation.
    add_core_test(dimension                tests/test_dimension.cpp)
    add_core_test(unit_parser              tests/test_unit_parser.cpp)
    add_core_test(dimensional_analysis     tests/test_dimensional_analysis.cpp)
    set_tests_properties(progress_callback PROPERTIES TIMEOUT 60)
    # Cooperative cancel hook (docs/92 U1): inert-hook bit-identity, early stop with a
    # valid result, and calling-thread-only invocation.
    add_core_test(cancel_hook              tests/test_cancel_hook.cpp)
    set_tests_properties(cancel_hook PROPERTIES TIMEOUT 120)

    # benchmark_quick uses the benchmark harness, not just core.
    add_executable(test_benchmark_quick tests/test_benchmark_quick.cpp)
    target_link_libraries(test_benchmark_quick PRIVATE rsymbolic2_bench)
    add_test(NAME benchmark_quick COMMAND test_benchmark_quick)
    set_tests_properties(benchmark_quick PROPERTIES TIMEOUT 120)

    # Island-model: n_populations=1 regression + n=4 recovery + thread-count determinism.
    add_executable(test_island_model tests/test_island_model.cpp)
    target_link_libraries(test_island_model PRIVATE rsymbolic2_bench)
    add_test(NAME island_model COMMAND test_island_model)
    set_tests_properties(island_model PROPERTIES TIMEOUT 120)

    # seed = 0 draws a nonzero entropy seed, reported as seed_used; seed_used reproduces the run.
    add_executable(test_seed_entropy tests/test_seed_entropy.cpp)
    target_link_libraries(test_seed_entropy PRIVATE rsymbolic2_bench)
    add_test(NAME seed_entropy COMMAND test_seed_entropy)
    set_tests_properties(seed_entropy PROPERTIES TIMEOUT 120)

    # warmup_maxsize_by: get_cur_maxsize formula + off-path regression + warmup determinism.
    add_executable(test_warmup_maxsize tests/test_warmup_maxsize.cpp)
    target_link_libraries(test_warmup_maxsize PRIVATE rsymbolic2_bench)
    add_test(NAME warmup_maxsize COMMAND test_warmup_maxsize)
    set_tests_properties(warmup_maxsize PROPERTIES TIMEOUT 60)

    # Duplicate-evaluation cache (opt-in eval_cache): hash/equality units, collision
    # guard, and on-vs-off bit-identity gates.
    add_executable(test_eval_cache tests/test_eval_cache.cpp)
    target_link_libraries(test_eval_cache PRIVATE rsymbolic2_bench)
    add_test(NAME eval_cache COMMAND test_eval_cache)
    set_tests_properties(eval_cache PROPERTIES TIMEOUT 120)

    # Keijzer-2003 linear scaling (opt-in linear_scaling): closed-form (a, b) vs a
    # brute-force normal-equations solve, degenerate/non-finite guards, search-level
    # recovery with materialised-wrap self-consistency, wrap-skip, off-path identity.
    add_executable(test_linear_scaling tests/test_linear_scaling.cpp)
    target_link_libraries(test_linear_scaling PRIVATE rsymbolic2_core)
    add_test(NAME linear_scaling COMMAND test_linear_scaling)
    set_tests_properties(linear_scaling PROPERTIES TIMEOUT 120)

    # Opt-in search-time strong simplification (opt-in strong_simplify; docs/55):
    # off-path bit-identity, on-path/thread-count determinism, recovery sanity,
    # telemetry, and the operator-set adoption gate.
    add_executable(test_strong_simplify tests/test_strong_simplify.cpp)
    target_link_libraries(test_strong_simplify PRIVATE rsymbolic2_bench)
    add_test(NAME strong_simplify COMMAND test_strong_simplify)
    set_tests_properties(strong_simplify PROPERTIES TIMEOUT 120)
endif()

option(RSYMBOLIC2_BUILD_BENCHMARKS "Build the standalone benchmark executable" ON)
if(RSYMBOLIC2_BUILD_BENCHMARKS)
    add_executable(benchmark_main benchmarks/benchmark_main.cpp)
    target_link_libraries(benchmark_main PRIVATE rsymbolic2_bench)

    add_executable(bench_parallel benchmarks/bench_parallel.cpp)
    target_link_libraries(bench_parallel PRIVATE rsymbolic2_core)

    add_executable(bench_evolve benchmarks/bench_evolve.cpp)
    target_link_libraries(bench_evolve PRIVATE rsymbolic2_core Threads::Threads)

    # Hot-path phase profiler (docs/30). The per-phase breakdown only prints when the
    # core is compiled with RSYMBOLIC2_PROFILE; configure with
    # -DCMAKE_CXX_FLAGS=-DRSYMBOLIC2_PROFILE so both the core and this driver see it.
    add_executable(bench_profile benchmarks/bench_profile.cpp)
    target_link_libraries(bench_profile PRIVATE rsymbolic2_core)
    # peak_rss_mb() uses GetProcessMemoryInfo (docs/60 Phase 2 memory budget).
    if(WIN32)
        target_link_libraries(bench_profile PRIVATE psapi)
    endif()

    # Peak working set of a full search (docs/65). Takes rows/features/populations
    # explicitly because the O(rows) terms are multiplied by the ISLAND count, so a
    # probe run at n_populations=1 understates the ceiling (docs/59 §3).
    add_executable(bench_memory benchmarks/bench_memory.cpp)
    target_link_libraries(bench_memory PRIVATE rsymbolic2_core)
    if(WIN32)
        target_link_libraries(bench_memory PRIVATE psapi)
    endif()

    # SoA point-batched residual evaluator evidence micro-benchmark (docs/30 "SoA
    # point-batched evaluator"). Header-only; links core only for its include path.
    # For the -O2-vs-O3 / -march=native / -fopt-info-vec comparison, compile it directly
    # with the documented g++ command in the file header, not just this default target.
    add_executable(bench_soa_eval benchmarks/bench_soa_eval.cpp)
    target_link_libraries(bench_soa_eval PRIVATE rsymbolic2_core)

    # Per-platform libm cost, and what a given accuracy buys (docs/67). Self
    # contained — it deliberately links nothing, because its whole purpose is to
    # compare the same source against two C libraries.
    add_executable(bench_libm benchmarks/bench_libm.cpp)

    # BFGS vs self-LM and Float32 vs Float64 constant-optimizer evidence harness
    # (docs/36). Header-only templated LM/BFGS driven by the production evaluate<T>;
    # links core only for its include path. As with bench_soa_eval, for the
    # -O2-vs-O3 comparison compile it directly with the g++ command in the file header.
    add_executable(bench_opt_precision benchmarks/bench_opt_precision.cpp)
    target_link_libraries(bench_opt_precision PRIVATE rsymbolic2_core)

    # Display-simplifier cost + reproducibility probe (docs/66). Reports the per-call time
    # distribution under a given iteration/e-node cap and asserts that the same tree renders
    # identically twice — the evidence behind dropping the e-graph's wall-clock budget.
    add_executable(bench_simplify benchmarks/bench_simplify.cpp)
    target_link_libraries(bench_simplify PRIVATE rsymbolic2_core)

    # Search-result digest (docs/65): diff-based external golden for refactors that must
    # leave the search bit-identical. Not a ctest target — it is run on the parent commit
    # and again after the change, and the two outputs are diffed.
    add_executable(diag_search_digest benchmarks/diag_search_digest.cpp)
    target_link_libraries(diag_search_digest PRIVATE rsymbolic2_bench)

    # Phase 0-C seed-expression oracle (docs/44): throwaway diagnostic driver
    # using the internal SearchOptions::seed_trees hook. Not a ctest target — it is run
    # manually with problem-specific CLI args (see the file header).
    add_executable(diag_seed_oracle benchmarks/diag_seed_oracle.cpp)
    target_link_libraries(diag_seed_oracle PRIVATE rsymbolic2_core)
endif()
