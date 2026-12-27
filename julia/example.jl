# The economy with four cohorts from the Session 2 slides, solved on a grid.
# Run in the course folder: julia julia/example.jl
#
# On several cores it is faster: julia -t auto julia/example.jl

using Pkg
Pkg.activate(@__DIR__; io = devnull)

using OLGGrid

# Labour income by age. There are four shocks: recession or boom, each with low or high
# depreciation. Recessions hit the young.
recession = [0.3, 1.0, 1.2, 0.4]
boom      = [0.6, 1.1, 1.2, 0.4]
economy = Economy([recession, boom, recession, boom])

# 40 grid points for the capital of each cohort. The time grows quickly with `points`, and even
# faster with the number of cohorts.
seconds = @elapsed solution = solve(economy; points = 40, k_max = 0.1)
println("Solved in $(round(seconds, digits=1)) seconds")

# The policy in one state
z = 2                    # a boom
k = [0.0, 0.026, 0.06]   # capital of cohorts 2, 3 and 4. Newborns own nothing.
shares = savings_shares(solution, z, k)
println("Cohorts 1, 2 and 3 save (percent of income): ", round.(100shares, digits=1))

# How accurate is it? Errors in the optimality conditions, in states that the economy visits
path = simulate(solution, 1000)
errors = [maximum(abs, equilibrium_errors(solution, z, k)) for (z, k) in path]
println("Largest error, percent of consumption: ", round(100maximum(errors), digits=2))
