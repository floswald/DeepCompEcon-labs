"""
    Economy(labour; α, β, productivity, depreciation)

An economy with `A = length(labour)` cohorts. The shock `z` is aggregate: all households face the
same draw, and all draws are equally likely. There is no individual risk, so households differ only
by age.

`labour` is relative labour supply by age, or one such vector for each shock if the shock affects
cohorts differently. It is scaled so that aggregate labour is always 1.
"""
struct Economy{A,Z}
    labour::SVector{Z,SVector{A,Float64}}
    α::Float64
    β::Float64
    productivity::SVector{Z,Float64}
    depreciation::SVector{Z,Float64}
end

function Economy(labour::AbstractVector{<:AbstractVector}; α = 0.3, β = 0.7,
                 productivity = (0.95, 1.05, 0.95, 1.05), depreciation = (0.5, 0.5, 0.9, 0.9))
    A, Z = length(first(labour)), length(productivity)
    Economy{A,Z}(SVector{Z}(SVector{A}(l) / sum(l) for l in labour), α, β, productivity,
                 depreciation)
end

function Economy(labour::AbstractVector{<:Real}; productivity = (0.95, 1.05, 0.95, 1.05), kwargs...)
    Economy([labour for _ in productivity]; productivity, kwargs...)
end

"Prices `(R, w)` in aggregate shock `z` with aggregate capital `K`."
function prices(e::Economy, z, K)
    K = max(K, 1e-6)  # Newton may try a point where nobody saves
    R = e.α * e.productivity[z] * K^(e.α - 1) + 1 - e.depreciation[z]
    w = (1 - e.α) * e.productivity[z] * K^e.α
    return R, w
end

"""
Income of all cohorts, and the return `R`, in aggregate shock `z`. `k` is the capital of cohorts 2
to A.
"""
function income(e::Economy, z, k)
    R, w = prices(e, z, sum(k))
    capital = pushfirst(k, zero(eltype(k)))  # newborns own nothing
    y = w * e.labour[z] + R * capital
    return y, R
end

"""
    optimal_savings_shares(e)

Closed form: share of income saved by cohorts 1 to A-1. Valid if only the youngest cohort works.
"""
function optimal_savings_shares(e::Economy{A}) where {A}
    all(l -> all(iszero, l[2:end]), e.labour) || error("The closed form needs labour income only at age 1.")
    return SVector{A-1}(e.β * (1 - e.β^(A - h)) / (1 - e.β^(A - h + 1)) for h in 1:A-1)
end

"""
Fischer-Burmeister function: zero if and only if `a ≥ 0`, `b ≥ 0` and `a * b = 0`. The tiny
constant keeps the derivative finite at the origin.
"""
fischer_burmeister(a, b) = a + b - sqrt(a^2 + b^2 + 1e-24)
