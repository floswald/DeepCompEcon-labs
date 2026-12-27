# Is Julia installed correctly? Run in the course folder: julia julia/check_install.jl

VERSION >= v"1.12" || error("Julia $VERSION is too old. Run `juliaup update`, and try again.")

using Pkg
# Installs the packages, the first time only: for the code of Session 1, then for the solver.
for folder in (joinpath(@__DIR__, "session1"), @__DIR__)
    Pkg.activate(folder)
    Pkg.instantiate()
end

using OLGGrid

# Three cohorts, only the youngest work: here we know the exact answer.
economy = Economy([1.0, 0.0, 0.0])
solution = solve(economy; points = 20, k_max = 0.5)
exact = optimal_savings_shares(economy)
largest_error = maximum(maximum(abs, savings_shares(solution, z, k) - exact)
                        for (z, k) in simulate(solution, 100))
largest_error < 1e-6 || error("The solver is wrong by $largest_error. Send me everything printed above.")

println("\nJulia $VERSION solves the model with three cohorts. Julia is ready.")
