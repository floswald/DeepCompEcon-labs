"""
    simulate(solution, periods; burn_in = 100, rng = Xoshiro(1))

Shocks `z` and capital holdings `k` (of cohorts 2 to A) that the economy visits.
"""
function simulate(s::Solution{A,Z}, periods; burn_in = 100, rng = Xoshiro(1)) where {A,Z}
    k = SVector{A-1}(fill(0.1, A - 1))
    path = Tuple{Int,SVector{A-1,Float64}}[]
    for t in 1:burn_in+periods
        z = rand(rng, 1:Z)
        t > burn_in && push!(path, (z, k))
        y, _ = income(s.economy, z, k)
        # Savings of cohorts 1 to A-1 are the capital of cohorts 2 to A next period
        k = savings_shares(s, z, k) .* pop(y)
    end
    return path
end

"""
    equilibrium_errors(solution, z, k)

Fischer-Burmeister residual of each saving cohort in one state. Between grid points this measures
the interpolation error.
"""
function equilibrium_errors(s::Solution, z, k)
    y, _ = income(s.economy, z, k)
    a = savings_shares(s, z, k) .* pop(y)  # without the oldest, who do not save
    return fischer_burmeister.(optimality(s.economy, s.shares, y, a)...)
end
