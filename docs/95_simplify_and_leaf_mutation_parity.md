# 95. `simplify` / `do_nothing` acceptance, leaf mutation weights and `rotate_tree`

Date: 2026-12-29. Reference: SymbolicRegression.jl 1.11.0, `src/Mutate.jl`. Follow-up to
`docs/93`; all of these changes alter the default search trajectory by design.

## 1. Mutations that return immediately

In SR.jl `simplify` and `do_nothing` set `return_immediately`: the child receives the parent's
loss, is always accepted, and costs no evaluation. rsymbolic2 evaluated the child and applied
the frequency test to it. A `simplify` child, whose complexity changes, could therefore be
rejected; a `do_nothing` child could not, but it cost an evaluation and a random draw.

`mutate_checked` now reports such a kind through `returned_immediately`, and `evolve_island`
inserts the child with the parent's loss.

One deliberate difference, in reporting only: `simplify()` preserves the value up to rounding,
and SR.jl would record the simplified tree in the hall of fame with the parent's loss.
rsymbolic2 measures a changed tree once before archiving it, so a reported loss is always the
loss of the reported expression. The population member keeps the inherited loss, as in SR.jl.

`condition_mutation_weights!` also sets the `simplify` weight to 0 for a tree that is a single
leaf, and when `should_simplify` is false. rsymbolic2 did neither; it now does both (the
latter is the `simplify = FALSE` option).

## 2. `mutate_constant` on a single constant

For a single-leaf tree `condition_mutation_weights!` returns before the `min(8, n) / 8`
scaling, so a lone constant keeps the full `mutate_constant` weight. rsymbolic2 used 1/8.

## 3. `rotate_tree` without a valid rotation, and growth one node below the cap

`condition_mutation_weights!` never touches the `rotate_tree` weight, and
`randomly_rotate_tree!` returns the tree unchanged when no node can be rotated
(`MutationFunctions.jl:527-532`). `next_generation` treats that as a successful mutation: the
copy is evaluated, has the same complexity, so passes the frequency test, and replaces the
oldest member. rsymbolic2 did not offer the kind for such a tree (every tree of depth 2 or
less) and gave its weight, 4.26 and the largest, to the others. It is now always offered and
always applied.

The same rule applies to `add_node` / `insert_node`: SR.jl sets their weight to 0 only at
`complexity >= curmaxsize`. With a binary-only operator set a tree one node below the cap
cannot grow, but the kinds keep their weight and the step is skipped after failing the
constraint check. rsymbolic2 redistributed that weight; it now skips the step too. With any
unary operator selected this changes nothing.

With these two, the menu in `choose_mutation` was compared with every branch of
`condition_mutation_weights!` and no other difference was found.

## 4. Two test configurations changed

The extra parent copies slow the search down on very small trees. Two tests recovered
`2.5x + 1.7` inside a depth-3 box, a non-default setting that already depended on the seed:

| configuration (tests' settings) | before | after |
|---|---|---|
| 1 population, depth 3 | 193/300 | 161/300 |
| 4 populations, depth 3 | 298/300 | 293/300 |
| batching, 1 population, depth 3 | 197/200 | 169/200 |
| the same three at depth 30 (PySR default) | all recovered | all recovered |

"Before" here is sections 1 and 2 without section 3. `test_batching_recovers_line` and
`test_island_model` now use the default depth of 30; their thresholds are unchanged.

## Tests

`test_mutation_operators.cpp` (`test_leaf_mutation_weights`): sampled proportions for a lone
constant and for `x0 + c`. `test_search_parity.cpp` (`test_immediate_mutations`): `do_nothing`
costs no evaluation, and reported losses equal an independent recomputation when `simplify`
dominates, with and without batching. `test_mutation_operators.cpp` also checks that
`rotate_tree` keeps its weight on trees that cannot be rotated and leaves them unchanged, and
the growth weights at, one below and two below the cap. The fixed-seed strings in `test_evolutionary_search.cpp`
changed; the new ones are the same function with loss 0.

## Benchmark evidence

Same protocol as `docs/93` (25 Feynman problems, seeds 1-5, one thread per run, ten runs in
parallel, 900 s limit, never reached). "Before" is the `docs/93` "after" arm, which is the
search in commit `242340b`. The arms were run one after another over three days, not
interleaved, so CPU times are only roughly comparable; recovery does not depend on that.

| | before | + sections 1, 2 | + section 3 |
|---|---|---|---|
| runs recovered (NMSE < 1e-4) | 104/125 | 101/125 | 104/125 |
| problems recovered in a majority of seeds | 21/25 | 21/25 | 21/25 |
| total evaluations | 188.0 M | 186.9 M | 177.0 M |
| total CPU time | 14722 s | 17002 s | 17088 s |

Section 3 gained 12 runs and lost 9 against the middle column (two-sided sign test p = 0.66);
all changes together gained 8 and lost 8 against "before" (p = 1). There is no evidence of a
change in either direction, and the per-problem counts move both ways (for section 3:
bose_einstein 0 to 3, newtons_grav 1 to 3, harmonic_ke 3 to 1, center_mass 3 to 2, lens_eq 5
to 4). The changes are kept because parity requires them, not because they scored better.

CPU time is 16% above "before" although 6% fewer evaluations were made. No work was added per
step. An interleaved probe of sections 1 and 2 (rel_mom and interference, seeds 1-4, 280
generations) gave +10% in total with the direction differing between seeds (5 slower, 3
faster). The likely causes are which expressions the trajectories visit and the machine state
on different days; neither was isolated.
