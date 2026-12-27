"""
Savings shares of cohorts 1 to A-1 on a grid, with the same `knots` for the capital of every
cohort. `shares[z]` interpolates between them. Evaluate with [`savings_shares`](@ref).
"""
struct Solution{A,Z,I}
    economy::Economy{A,Z}
    knots::Vector{Float64}
    shares::NTuple{Z,I}
    iterations::Int
end

"""
    savings_shares(solution, z, k)

Share of income saved by cohorts 1 to A-1 if the shock is `z` and cohorts 2 to A own `k`. Linear
interpolation between grid points.
"""
savings_shares(s::Solution, z, k) = s.shares[z](k...)

interpolant(knots, values::Array{T,N}) where {T,N} =
    extrapolate(interpolate(ntuple(_ -> knots, N), values, Gridded(Linear())), Flat())

"""
    optimality(e, tomorrow, y, a)

Slack `1 / (β c E[R′/c′]) - 1` in the Euler equation and savings relative to consumption, `a / c`,
for cohorts 1 to A-1. `y` is income today, `a` savings, and `tomorrow[z′](k′...)` the shares saved
tomorrow. A household is optimising if both are non-negative and one of them is zero.
"""
function optimality(e::Economy{A,Z}, tomorrow, y, a) where {A,Z}
    c = pop(y) - a  # without the oldest: they do not save, so they have no Euler equation
    expected = zero(a)  # E[R′/c′] for each saving cohort
    for z′ in 1:Z
        y′, R′ = income(e, z′, a)  # savings today are the capital of cohorts 2 to A tomorrow
        shares′ = push(tomorrow[z′](a...), 0)  # the oldest save nothing
        c′ = y′ .* (1 .- shares′)
        # Cohort h today is cohort h + 1 tomorrow. Dropping tomorrow's newborns, who are not alive
        # today, puts everybody's consumption tomorrow in the same position as c today.
        expected += R′ ./ popfirst(c′) / Z
    end
    return 1 ./ (e.β * c .* expected) .- 1, a ./ c
end

"Savings that solve the optimality conditions of all cohorts at one grid point (Newton)."
function solve_point(e, tomorrow, y, a)
    conditions(a) = fischer_burmeister.(optimality(e, tomorrow, y, a)...)
    upper = 0.999 * pop(y)  # nobody can save more than their income (the oldest do not save)
    f = conditions(a)
    for _ in 1:100
        maximum(abs, f) < 1e-10 && return a
        step = ForwardDiff.jacobian(conditions, a) \ f
        damping = 1.0
        while true
            candidate = clamp.(a - damping * step, 0, upper)
            f_new = conditions(candidate)
            if sum(abs2, f_new) < sum(abs2, f)
                a, f = candidate, f_new
                break
            end
            damping /= 2
            damping > 1e-8 || return a  # no further progress; `equilibrium_errors` reports it
        end
    end
    return a
end

"""
    solve(e; points = 10, k_max = 1.0, tolerance = 1e-6)

Solve for the savings shares by time iteration: guess the shares used tomorrow, solve today's
optimality conditions at every grid point, use the result as the new guess, repeat.

The grid has `points` knots for the capital of each cohort but the first, so
`Z * points^(A - 1)` points in total. Runs in parallel on all Julia threads.
"""
function solve(e::Economy{A,Z}; points = 10, k_max = 1.0, tolerance = 1e-6) where {A,Z}
    # Denser where capital is scarce. Not exactly zero: a share of zero income is not defined.
    knots = k_max * max.(range(0, 1, points) .^ 2, 1e-6)
    states = CartesianIndices(ntuple(_ -> points, Val(A - 1)))
    shares = [fill(SVector{A-1}(ntuple(_ -> 0.3, Val(A - 1))), size(states)) for _ in 1:Z]
    updated = deepcopy(shares)

    for iteration in 1:1000
        tomorrow = ntuple(z -> interpolant(knots, shares[z]), Val(Z))
        change = maximum(update!(updated[z], shares[z], e, z, tomorrow, knots) for z in 1:Z)
        shares, updated = updated, shares
        change < tolerance &&
            return Solution(e, knots, ntuple(z -> interpolant(knots, shares[z]), Val(Z)), iteration)
    end
    error("Time iteration did not converge.")
end

"One step of time iteration for shock `z`. Returns the largest change in any savings share."
function update!(updated, shares, e, z, tomorrow, knots)
    Threads.@threads for i in CartesianIndices(shares)
        k = SVector(map(j -> knots[j], Tuple(i)))
        y, _ = income(e, z, k)
        y_savers = pop(y)  # without the oldest
        # Start Newton from the savings of the last iteration, and store the solution as shares
        updated[i] = solve_point(e, tomorrow, y, shares[i] .* y_savers) ./ y_savers
    end
    return maximum(i -> maximum(abs, updated[i] - shares[i]), eachindex(shares))
end
