// SPDX-License-Identifier: Apache-2.0
// Part of rsymbolic2, Copyright 2026 Toshihiro Iguchi.
// Defaults and search/mutation mechanisms are matched to SymbolicRegression.jl /
// PySR (Apache-2.0, (C) Miles Cranmer); see the NOTICE file for attribution.

#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "rsymbolic/expression/tree.hpp"

namespace rsymbolic {

// Tree depth in SR.jl's convention (DynamicExpressions count_depth): a lone leaf has depth 1,
// and a node is one deeper than its deepest child. Iterative over the postfix array, so a
// pathologically deep chain cannot overflow the call stack.
inline int tree_depth(const Tree& tree) {
    std::vector<int> stack;
    stack.reserve(tree.size());
    for (const Node& node : tree) {
        const int a = arity(node);
        int deepest = 0;
        for (int k = 0; k < a && !stack.empty(); ++k) {
            deepest = std::max(deepest, stack.back());
            stack.pop_back();
        }
        stack.push_back(deepest + 1);
    }
    return stack.empty() ? 0 : stack.back();
}

// SR.jl check_constraints (CheckConstraints.jl:83-90) restricted to the two constraints
// rsymbolic2 has: size above the current cap (`curmaxsize`, here max_nodes) or depth above
// `maxdepth` rejects the candidate. Operator-complexity and nesting constraints are not
// supported by rsymbolic2 (PySR default: none).
inline bool satisfies_constraints(const Tree& tree, int max_nodes, int max_depth) {
    if (static_cast<int>(tree.size()) > max_nodes) return false;
    // Depth cannot exceed size, so with max_depth >= max_nodes (the PySR default, both 30)
    // the depth scan is skipped without changing any outcome.
    if (max_depth < max_nodes && tree_depth(tree) > max_depth) return false;
    return true;
}

}  // namespace rsymbolic
