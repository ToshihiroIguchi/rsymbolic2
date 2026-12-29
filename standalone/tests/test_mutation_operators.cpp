// Tests for the PySR-parity mutation operators added in Stage A:
// insert_random_op, rotate_tree, swap_operands, and the weighted mutate() menu.
// The invariants under test are structural (well-formed postfix + contiguous constant
// indices) plus, for the deterministic cases, the exact value the rearranged tree
// evaluates to.

#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "rsymbolic/evolution/constraints.hpp"
#include "rsymbolic/evolution/mutation.hpp"
#include "rsymbolic/evolution/mutation_weights.hpp"
#include "rsymbolic/evolution/random_tree.hpp"
#include "rsymbolic/expression/tree.hpp"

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

bool structurally_valid(const Tree& tree) {
    if (tree.empty()) return false;
    if (!is_valid_postfix(tree)) return false;
    std::set<int> indices;
    for (const Node& n : tree) {
        if (n.kind == NodeKind::Constant) indices.insert(n.index);
    }
    const int k = count_constants(tree);
    if (static_cast<int>(indices.size()) != k) return false;
    int expected = 0;
    for (int idx : indices) {
        if (idx != expected++) return false;
    }
    return true;
}

double eval_at(const Tree& tree, const std::vector<double>& row) {
    const std::vector<double> c = initial_constants(tree);
    return evaluate<double>(tree, row.data(), c.data());
}

bool nodes_equal(const Tree& a, const Tree& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind) return false;
        if (a[i].kind == NodeKind::Constant &&
            (a[i].index != b[i].index || a[i].value != b[i].value))
            return false;
        if (a[i].kind == NodeKind::Variable && a[i].index != b[i].index) return false;
        if (a[i].kind == NodeKind::Unary && a[i].uop != b[i].uop) return false;
        if (a[i].kind == NodeKind::Binary && a[i].bop != b[i].bop) return false;
    }
    return true;
}

// ---- swap_operands ------------------------------------------------------------

void test_swap_operands_semantics() {
    // (x0 - c0) with x0=3, c0=1 -> 2; after swap -> (c0 - x0) = -2.
    Tree t = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Sub)};
    CHECK(std::fabs(eval_at(t, {3.0}) - 2.0) < 1e-12);
    std::mt19937_64 rng(1);
    CHECK(swap_operands(t, rng));
    CHECK(structurally_valid(t));
    CHECK(std::fabs(eval_at(t, {3.0}) - (-2.0)) < 1e-12);
}

void test_swap_operands_infeasible() {
    Tree t = {variable_node(0)};  // no binary node
    std::mt19937_64 rng(1);
    const Tree before = t;
    CHECK(!swap_operands(t, rng));
    CHECK(nodes_equal(t, before));  // unchanged on failure
}

// ---- rotate_tree --------------------------------------------------------------

void test_rotate_right_value_preserving() {
    // ((x0 + c0) + c1): left child is binary, right child (c1) is not -> right rotation
    // is the only candidate, so the move is deterministic. Add is associative, so the
    // value is preserved while the structure changes.
    Tree t = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add),
              constant_node(1, 2.0), binary_node(BinaryOp::Add)};
    const Tree before = t;
    CHECK(std::fabs(eval_at(t, {5.0}) - 8.0) < 1e-12);
    std::mt19937_64 rng(7);
    CHECK(rotate_tree(t, rng));
    CHECK(structurally_valid(t));
    CHECK(!nodes_equal(t, before));                       // structure changed
    CHECK(std::fabs(eval_at(t, {5.0}) - 8.0) < 1e-12);    // value preserved (assoc)
}

void test_rotate_left_value_preserving() {
    // (x0 + (c0 + c1)): right child binary, left child (x0) not -> left rotation only.
    Tree t = {variable_node(0), constant_node(0, 1.0), constant_node(1, 2.0),
              binary_node(BinaryOp::Add), binary_node(BinaryOp::Add)};
    const Tree before = t;
    CHECK(std::fabs(eval_at(t, {5.0}) - 8.0) < 1e-12);
    std::mt19937_64 rng(9);
    CHECK(rotate_tree(t, rng));
    CHECK(structurally_valid(t));
    CHECK(!nodes_equal(t, before));
    CHECK(std::fabs(eval_at(t, {5.0}) - 8.0) < 1e-12);
}

void test_rotate_infeasible() {
    Tree leaf = {variable_node(0)};
    Tree flat = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add)};
    std::mt19937_64 rng(3);
    CHECK(!rotate_tree(leaf, rng));   // no binary node
    CHECK(!rotate_tree(flat, rng));   // binary node but no binary child
}

// ---- insert_random_op ---------------------------------------------------------

void test_insert_grows_and_valid() {
    SearchSpace space;
    space.unary_ops = {UnaryOp::Exp};
    space.binary_ops = {BinaryOp::Add, BinaryOp::Mul};
    space.max_nodes = 40;
    std::mt19937_64 rng(13);
    Tree t = {variable_node(0)};
    const std::size_t before = t.size();
    CHECK(insert_random_op(t, space, rng));
    CHECK(t.size() > before);
    CHECK(structurally_valid(t));
}

void test_insert_respects_size_cap() {
    SearchSpace space;
    space.unary_ops = {};                       // only binary growth (adds 2)
    space.binary_ops = {BinaryOp::Add};
    std::mt19937_64 rng(5);
    Tree t = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add)};
    space.max_nodes = static_cast<int>(t.size());  // no room at all
    CHECK(!insert_random_op(t, space, rng));
    space.max_nodes = static_cast<int>(t.size()) + 1;  // room for 1, binary needs 2
    CHECK(!insert_random_op(t, space, rng));
}

// ---- weighted mutate() --------------------------------------------------------

void test_mutate_fuzz_valid() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div};
    space.unary_ops = {UnaryOp::Neg, UnaryOp::Exp, UnaryOp::Sin};
    space.max_depth = 4;
    space.max_nodes = 40;
    std::mt19937_64 rng(2025);
    for (int trial = 0; trial < 1000; ++trial) {
        Tree tree = generate_random_tree(space, rng);
        for (int step = 0; step < 40; ++step) {
            mutate(tree, space, rng, 0.5);  // default PySR MutationWeights
            if (!structurally_valid(tree)) {
                std::printf("invalid after trial %d step %d: %s\n", trial, step,
                            to_string(tree).c_str());
                CHECK(false);
                break;
            }
        }
    }
}

void test_mutate_deterministic() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add, BinaryOp::Mul};
    space.unary_ops = {UnaryOp::Sin};
    std::mt19937_64 rng_a(42), rng_b(42);
    Tree a = generate_random_tree(space, rng_a);
    Tree b = generate_random_tree(space, rng_b);
    for (int i = 0; i < 50; ++i) {
        mutate(a, space, rng_a, 0.5);
        mutate(b, space, rng_b, 0.5);
    }
    CHECK(nodes_equal(a, b));  // same seed -> identical mutation sequence
}

void test_mutate_weight_selects_kind() {
    // With all weight on add_node and only a unary operator available, a single-leaf tree
    // grows to exactly two nodes whether add_node picks append or prepend.
    SearchSpace space;
    space.unary_ops = {UnaryOp::Exp};
    space.binary_ops = {};
    MutationWeights w{};
    w.mutate_constant = 0; w.mutate_operator = 0; w.swap_operands = 0;
    w.rotate_tree = 0; w.insert_node = 0; w.delete_node = 0;
    w.do_nothing = 0; w.simplify = 0; w.randomize = 0;
    w.add_node = 1.0;
    std::mt19937_64 rng(99);
    Tree t = {variable_node(0)};
    mutate(t, space, rng, 0.5, w);
    CHECK(structurally_valid(t));
    CHECK(t.size() == 2);  // leaf wrapped in one unary operator
}

// ---- faithfulness to SR.jl MutationFunctions.jl 1.11.0 ------------------------

void test_prepend_wraps_whole_tree_on_left() {
    // SR.jl prepend_random_op: the ENTIRE tree becomes the LEFT operand of the new root.
    SearchSpace space;
    space.unary_ops = {};
    space.binary_ops = {BinaryOp::Add};
    space.max_nodes = 40;
    const Tree orig = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Mul)};
    Tree t = orig;
    std::mt19937_64 rng(17);
    CHECK(prepend_random_op(t, space, rng));
    CHECK(structurally_valid(t));
    CHECK(t.back().kind == NodeKind::Binary);  // a new binary root was added
    const std::size_t root = t.size() - 1;
    const std::size_t right_start = subtree_start(t, root - 1);
    const std::size_t left_end = right_start - 1;
    const std::size_t left_start = subtree_start(t, left_end);
    const Tree left(t.begin() + left_start, t.begin() + left_end + 1);
    CHECK(nodes_equal(left, orig));  // original tree preserved verbatim as the left operand
}

void test_insert_wraps_subtree_on_left() {
    // SR.jl insert_random_op: the wrapped subtree is ALWAYS the left operand of the new op.
    SearchSpace space;
    space.unary_ops = {};
    space.binary_ops = {BinaryOp::Add};
    space.max_nodes = 40;
    Tree t = {variable_node(0)};
    std::mt19937_64 rng(23);
    CHECK(insert_random_op(t, space, rng));
    CHECK(structurally_valid(t));
    CHECK(t.back().kind == NodeKind::Binary);
    const std::size_t root = t.size() - 1;
    const std::size_t right_start = subtree_start(t, root - 1);
    const std::size_t left_end = right_start - 1;
    const std::size_t left_start = subtree_start(t, left_end);
    CHECK(left_start == 0 && left_end == 0);                  // left operand is the original
    CHECK(t[0].kind == NodeKind::Variable && t[0].index == 0);
}

void test_append_binary_fraction_matches_op_counts() {
    // SR.jl make_new_bin_op: P(binary) = nbin/(nuna+nbin), not a fixed 50/50.
    SearchSpace space;
    space.unary_ops = {UnaryOp::Exp, UnaryOp::Sin, UnaryOp::Cos};  // nuna = 3
    space.binary_ops = {BinaryOp::Add};                            // nbin = 1
    space.max_nodes = 40;
    std::mt19937_64 rng(2026);
    const int N = 40000;
    int binary_count = 0;
    for (int i = 0; i < N; ++i) {
        Tree t = {variable_node(0)};
        CHECK(append_random_op(t, space, rng));
        if (t.size() == 3) ++binary_count;  // binary -> op + 2 leaves; unary -> leaf + op
    }
    const double frac = static_cast<double>(binary_count) / N;
    CHECK(std::fabs(frac - 0.25) < 0.02);  // nbin/(nuna+nbin) = 1/4
}

void test_rotate_fires_on_unary_node() {
    // exp(x0 + c0): the only valid rotation node is the unary exp (degree 1 with an operator
    // child). The generalized rotation must fire here; the old binary-only rotate could not.
    Tree t = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add),
              unary_node(UnaryOp::Exp)};
    const Tree before = t;
    std::mt19937_64 rng(31);
    CHECK(rotate_tree(t, rng));
    CHECK(structurally_valid(t));
    CHECK(!nodes_equal(t, before));  // structure changed
}

void test_delete_randomizes_leaf_same_size() {
    // (x0 + c0): the only operator is the parent and both children are leaves, so SR.jl's
    // delete replaces a leaf target with a fresh random leaf -> size unchanged, op retained.
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add};
    std::mt19937_64 rng(37);
    for (int i = 0; i < 50; ++i) {
        Tree t = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add)};
        const std::size_t before = t.size();
        CHECK(delete_random_op(space, t, rng));
        CHECK(t.size() == before);                 // leaf -> random leaf, never shrinks here
        CHECK(structurally_valid(t));
        CHECK(t.back().kind == NodeKind::Binary);   // the operator itself remains
    }
}

// ---- mutate_constant multiplicative kernel (PySR parity) ----------------------

// The constant kernel mirrors SymbolicRegression.jl 1.11.0 mutate_factor: the constant
// is MULTIPLIED by +/- maxChange^U[0,1) (or its reciprocal), never shifted additively.
// With perturbation_factor=0.129 and the fixed temperature 1.0, maxChange = 1.229, so
// the magnitude ratio |new/old| stays within [1/maxChange, maxChange]. The sign flips
// on ~(1 - probability_negate_constant) of calls — intentionally faithful, not a bug.
void test_mutate_constant_multiplicative_kernel() {
    const double perturbation_factor = 0.129;
    const double prob_negate = 0.00743;
    const double max_change = perturbation_factor * 1.0 + 1.0 + 0.1;  // 1.229
    const double base = 2.0;  // positive, so any negative result is a sign flip
    std::mt19937_64 rng(20260622);
    const int N = 200000;
    int sign_flips = 0;
    for (int i = 0; i < N; ++i) {
        Tree t = {constant_node(0, base)};
        CHECK(mutate_constant(t, rng, perturbation_factor, prob_negate));
        const double v = t[0].value;
        const double ratio = std::fabs(v) / base;
        CHECK(ratio >= 1.0 / max_change - 1e-9 && ratio <= max_change + 1e-9);
        if (v < 0.0) ++sign_flips;
    }
    const double flip_frac = static_cast<double>(sign_flips) / N;
    CHECK(std::fabs(flip_frac - (1.0 - prob_negate)) < 0.01);  // ~0.99257
}

void test_mutate_constant_infeasible() {
    SearchSpace space;
    std::mt19937_64 rng(1);
    Tree t = {variable_node(0)};  // no constant present
    CHECK(!mutate_constant(t, rng, 0.129, 0.00743));
}

}  // namespace

// rotate_tree builds a temporary pointer tree, walks it, and tears it down. All three
// steps used to recurse to the tree's STRUCTURAL depth (build_pnode was already iterative;
// the traversals and the unique_ptr teardown chain were not), so a deep unary chain — which
// max_nodes, being user-settable with no upper bound, permits — could overflow the stack
// (docs/73). A chain far deeper than any default maxsize must now rotate without crashing
// and produce a well-formed tree of the same size.
void test_rotate_deep_unary_chain() {
    // sin(sin(...sin(x0)...)) with 20000 unary nodes: well past the depth at which the
    // recursive traversal or the recursive teardown would exhaust a default stack.
    constexpr int kDepth = 20000;
    Tree t;
    t.reserve(kDepth + 1);
    t.push_back(variable_node(0));
    for (int i = 0; i < kDepth; ++i) t.push_back(unary_node(UnaryOp::Sin));

    const std::size_t size_before = t.size();
    std::mt19937_64 rng(20260802);
    CHECK(rotate_tree(t, rng));
    CHECK(structurally_valid(t));
    CHECK(t.size() == size_before);  // rotation permutes, never resizes
}

// The iterative traversals must emit in exactly the order the recursive ones did:
// serialize_pnode postfix, collect_pnodes preorder. collect_pnodes' order decides which
// node a rotation lands on, so a reordering would move the search even with identical RNG
// consumption. Pin it with a fixed seed over a batch of random trees.
void test_rotate_is_order_stable() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div};
    space.unary_ops  = {UnaryOp::Sin, UnaryOp::Exp};
    space.num_features = 2;

    std::mt19937_64 gen(4242);
    std::mt19937_64 rot(99);
    std::vector<std::string> got;
    for (int i = 0; i < 40; ++i) {
        Tree t = generate_random_tree(space, gen);
        if (rotate_tree(t, rot)) {
            CHECK(structurally_valid(t));
            got.push_back(to_string(t));
        }
    }
    CHECK(!got.empty());

    // Re-running from the same seeds must reproduce the identical sequence.
    std::mt19937_64 gen2(4242);
    std::mt19937_64 rot2(99);
    std::vector<std::string> again;
    for (int i = 0; i < 40; ++i) {
        Tree t = generate_random_tree(space, gen2);
        if (rotate_tree(t, rot2)) again.push_back(to_string(t));
    }
    CHECK(got == again);
}

// SR.jl next_generation (Mutate.jl:150-205): maxdepth rejects a too-deep mutated child, and the
// SAME sampled mutation kind is retried (up to 10 attempts) until a child passes.
void test_mutate_checked_depth_and_retries() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add};
    space.num_features = 1;
    space.max_nodes = 30;

    // ((x0 + c0) + x0): depth 3, size 5.
    Tree parent;
    parent.push_back(variable_node(0));
    parent.push_back(constant_node(0, 1.0));
    parent.push_back(binary_node(BinaryOp::Add));
    parent.push_back(variable_node(0));
    parent.push_back(binary_node(BinaryOp::Add));
    CHECK(tree_depth(parent) == 3);

    MutationWeights only_add{};
    only_add.mutate_constant = only_add.mutate_operator = only_add.swap_operands = 0.0;
    only_add.rotate_tree = only_add.insert_node = only_add.delete_node = 0.0;
    only_add.do_nothing = only_add.simplify = only_add.randomize = 0.0;
    only_add.add_node = 1.0;

    // max_depth == max_nodes (PySR default): every add_node child passes on attempt 1.
    space.max_depth = 30;
    for (int trial = 0; trial < 100; ++trial) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(trial + 100));
        Tree child;
        CHECK(mutate_checked(parent, child, space, rng, 0.5, only_add, 0.00743));
        CHECK(static_cast<int>(child.size()) > static_cast<int>(parent.size()));
    }

    // max_depth == 3: add_node (50% prepend = always depth 4; 50% append = depth 4 on the two
    // deepest leaves, depth 3 on the shallow x0) passes only ~1/6 of attempts. No accepted
    // child may exceed the depth; ten attempts rescue far more breeds than one.
    space.max_depth = 3;
    int ok1 = 0, ok10 = 0;
    const int trials = 300;
    for (int trial = 0; trial < trials; ++trial) {
        Tree c1, c10;
        std::mt19937_64 r1(static_cast<std::uint64_t>(trial + 900));
        std::mt19937_64 r10(static_cast<std::uint64_t>(trial + 900));
        if (mutate_checked(parent, c1, space, r1, 0.5, only_add, 0.00743, 1)) {
            ++ok1;
            CHECK(tree_depth(c1) <= 3);
        }
        if (mutate_checked(parent, c10, space, r10, 0.5, only_add, 0.00743, 10)) {
            ++ok10;
            CHECK(tree_depth(c10) <= 3);
        }
    }
    CHECK(ok1 < trials / 2);           // single attempt: mostly rejected (~17%)
    CHECK(ok10 > (trials * 7) / 10);   // ten attempts: ~84% succeed
    CHECK(ok10 > ok1);

    // A parent already at the limit with only growth available can never pass: false, no throw.
    space.max_depth = 2;
    Tree leafy;
    leafy.push_back(variable_node(0));
    leafy.push_back(constant_node(0, 1.0));
    leafy.push_back(binary_node(BinaryOp::Add));
    for (int trial = 0; trial < 50; ++trial) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(trial + 50));
        Tree child;
        CHECK(!mutate_checked(leafy, child, space, rng, 0.5, only_add, 0.00743));
    }
}

MutationWeights zero_weights() {
    MutationWeights w{};
    w.mutate_constant = w.mutate_operator = w.swap_operands = w.rotate_tree = 0.0;
    w.add_node = w.insert_node = w.delete_node = 0.0;
    w.do_nothing = w.simplify = w.randomize = 0.0;
    return w;
}

// SR.jl condition_mutation_weights! (Mutate.jl:99-111) on a single leaf: simplify is off, and
// mutate_constant keeps its full weight because the min(8, n)/8 scaling is not reached.
// With an operator present the scaling applies.
void test_leaf_mutation_weights() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add};
    space.num_features = 1;
    space.max_nodes = 30;
    space.max_depth = 30;
    Tree leaf;
    leaf.push_back(constant_node(0, 1.0));
    Tree sum;  // x0 + c0: one constant, one operator
    sum.push_back(variable_node(0));
    sum.push_back(constant_node(0, 1.0));
    sum.push_back(binary_node(BinaryOp::Add));

    MutationWeights w = zero_weights();
    w.mutate_constant = 1.0;
    w.do_nothing = 1.0;
    // Fraction of draws that pick mutate_constant (the other kind returns immediately).
    const auto constant_fraction = [&](const Tree& parent, const MutationWeights& weights) {
        std::mt19937_64 rng(5);
        int n = 0;
        for (int i = 0; i < 4000; ++i) {
            Tree child;
            bool immediate = false;
            CHECK(mutate_checked(parent, child, space, rng, 0.5, weights, 0.0, 10, &immediate));
            if (!immediate) ++n;
        }
        return n / 4000.0;
    };
    CHECK(std::fabs(constant_fraction(leaf, w) - 0.5) < 0.04);        // 1 : 1
    CHECK(std::fabs(constant_fraction(sum, w) - 1.0 / 9.0) < 0.03);   // 1/8 : 1

    w.do_nothing = 0.0;
    w.simplify = 1.0;
    CHECK(constant_fraction(leaf, w) == 1.0);  // simplify is never offered to a leaf
    CHECK(std::fabs(constant_fraction(sum, w) - 1.0 / 9.0) < 0.03);
}

// SR.jl leaves the rotate_tree weight alone on a tree that cannot be rotated and accepts the
// unchanged tree as a successful mutation (MutationFunctions.jl randomly_rotate_tree!).
void test_rotate_without_valid_node_is_applied() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add};
    space.num_features = 1;
    space.max_nodes = 30;
    space.max_depth = 30;
    const Tree leaf = {variable_node(0)};
    const Tree flat = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add)};
    MutationWeights w = zero_weights();
    w.rotate_tree = 3.0;
    w.do_nothing = 1.0;
    for (const Tree& parent : {leaf, flat}) {
        std::mt19937_64 rng(6);
        int rotated = 0;
        for (int i = 0; i < 4000; ++i) {
            Tree child;
            bool immediate = false;
            CHECK(mutate_checked(parent, child, space, rng, 0.5, w, 0.0, 10, &immediate));
            CHECK(nodes_equal(child, parent));
            if (!immediate) ++rotated;
        }
        CHECK(std::fabs(rotated / 4000.0 - 0.75) < 0.03);
    }
}

// SR.jl turns growth off only at complexity >= maxsize. One node below it, a binary-only
// operator set keeps the add_node weight and the attempt fails (a skipped step).
void test_growth_weight_one_below_cap() {
    SearchSpace space;
    space.binary_ops = {BinaryOp::Add};
    space.num_features = 1;
    space.max_depth = 30;
    const Tree flat = {variable_node(0), constant_node(0, 1.0), binary_node(BinaryOp::Add)};
    MutationWeights w = zero_weights();
    w.add_node = 1.0;
    w.do_nothing = 1.0;
    const auto applied_fraction = [&](int max_nodes) {
        space.max_nodes = max_nodes;
        std::mt19937_64 rng(8);
        int n = 0;
        for (int i = 0; i < 4000; ++i) {
            Tree child;
            if (mutate_checked(flat, child, space, rng, 0.5, w, 0.0)) ++n;
        }
        return n / 4000.0;
    };
    CHECK(applied_fraction(3) == 1.0);                     // at the cap: only do_nothing
    CHECK(std::fabs(applied_fraction(4) - 0.5) < 0.04);    // one below: growth always fails
    CHECK(applied_fraction(5) == 1.0);                     // room for a binary operator
}

int main() {
    test_rotate_without_valid_node_is_applied();
    test_growth_weight_one_below_cap();
    test_leaf_mutation_weights();
    test_rotate_deep_unary_chain();
    test_rotate_is_order_stable();
    test_swap_operands_semantics();
    test_swap_operands_infeasible();
    test_rotate_right_value_preserving();
    test_rotate_left_value_preserving();
    test_rotate_infeasible();
    test_insert_grows_and_valid();
    test_insert_respects_size_cap();
    test_mutate_fuzz_valid();
    test_mutate_deterministic();
    test_mutate_weight_selects_kind();
    test_prepend_wraps_whole_tree_on_left();
    test_insert_wraps_subtree_on_left();
    test_append_binary_fraction_matches_op_counts();
    test_rotate_fires_on_unary_node();
    test_delete_randomizes_leaf_same_size();
    test_mutate_constant_multiplicative_kernel();
    test_mutate_constant_infeasible();
    test_mutate_checked_depth_and_retries();

    if (g_failures == 0) {
        std::printf("All %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
