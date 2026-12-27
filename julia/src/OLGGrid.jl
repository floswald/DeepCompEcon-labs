"""
Grid solution of the stochastic OLG model of Krueger and Kübler (2004), extended with labour
income at all ages and a borrowing constraint.

This is the standard approach (time iteration) that the neural networks of Lab 5 are compared
with. Symbols follow the lab: cohort `h` holds capital `k[h]`, faces prices `R` and `w`, and saves
`a[h]`, which it owns next period as cohort `h + 1`.

Vectors are ordered by age, but not all of them contain every cohort: income and consumption have
`A` entries, savings `A - 1` (the oldest do not save), and capital `A - 1` (newborns own nothing).
To line them up we add or drop a cohort at one end. These functions return a new static vector and
do not change their argument:

    pop(y)           drop the oldest       y[1:A-1]
    popfirst(c)      drop the newborns     c[2:A]
    push(s, 0)       add the oldest        [s; 0]
    pushfirst(k, 0)  add the newborns      [0; k]

Indexing with a range would give the same numbers, but it allocates memory at every grid point.
"""
module OLGGrid

using ForwardDiff
using Interpolations
using Random
using StaticArrays

export Economy, Solution, solve, savings_shares, optimal_savings_shares, simulate,
       equilibrium_errors

include("model.jl")
include("time_iteration.jl")
include("simulation.jl")

end
